//! Gives one made-up task of `scripts/ple/tasks` to a running `om-ple`, with
//! no Docker: the evaluator's side of the serve protocol, its commands run in
//! a scratch folder of this machine.
//!
//! ```text
//! local_task ADDRESS TASK_DIR WORK_DIR SECONDS
//! ```
//!
//! `TASK_DIR` holds `instruction.md`, `inputs/` (copied into `WORK_DIR`,
//! which must not exist yet) and `check.py`, run in `WORK_DIR` at the end.
//! Exit 0 means the server ended the task by itself and the check passed.
//!
//! It shows that a model endpoint and the harness work together. It measures
//! nothing, and **what the model asks for runs here with no sandbox**, so it
//! belongs on a machine that can be thrown away.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22), from
//! the kit's `docs/protocol.md`. No source file is carried.

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use serde_json::{json, Value};
use std::error::Error;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode, Stdio};
use std::time::{Duration, Instant};
use tungstenite::{Message, WebSocket};

type Failure = Box<dyn Error>;

const MAX_OUTPUT: usize = 100_000;
const EXEC_LIMIT: u64 = 600;

struct Evaluator {
    work: PathBuf,
    ends: Instant,
}

impl Evaluator {
    fn left(&self) -> u64 {
        self.ends
            .saturating_duration_since(Instant::now())
            .as_secs()
    }

    /// `bash -c` in the work folder, with none of this process's variables
    /// but the three a shell needs.
    fn exec(&self, request: &Value) -> Result<Value, Failure> {
        let command = request["command"].as_str().ok_or("no command")?;
        let asked = request["timeout_sec"].as_u64().unwrap_or(120);
        let limit = asked.min(EXEC_LIMIT).min(self.left().max(3) - 2);
        let out = Command::new("timeout")
            .args(["-k", "2", &limit.to_string(), "bash", "-c"])
            .arg(format!("exec 2>&1\n{command}"))
            .current_dir(&self.work)
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", &self.work)
            .env("LANG", "C.UTF-8")
            .stdin(Stdio::null())
            .output()?;
        let code = out.status.code().unwrap_or(137);
        let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
        let truncated = text.len() > MAX_OUTPUT;
        if truncated {
            let half = MAX_OUTPUT / 2;
            let head = (0..=half).rev().find(|i| text.is_char_boundary(*i));
            let tail = (text.len() - half..text.len()).find(|i| text.is_char_boundary(*i));
            text = format!(
                "{}\n[...]\n{}",
                &text[..head.unwrap_or(0)],
                &text[tail.unwrap_or(text.len())..]
            );
        }
        Ok(json!({"exit_code": code, "output": text, "truncated": truncated,
            "timed_out": code == 124}))
    }

    fn answer(&self, request: &Value) -> Result<Value, Failure> {
        let path = || -> Result<PathBuf, Failure> {
            Ok(self.work.join(request["path"].as_str().ok_or("no path")?))
        };
        match request["type"].as_str() {
            Some("exec") => self.exec(request),
            Some("read_file") => {
                let bytes = std::fs::read(path()?)?;
                Ok(json!({"ok": true, "content_b64": B64.encode(&bytes), "size": bytes.len(),
                    "truncated": false}))
            }
            Some("write_file") => {
                let path = path()?;
                let bytes = B64.decode(request["content_b64"].as_str().ok_or("no content")?)?;
                if let Some(folder) = path.parent() {
                    std::fs::create_dir_all(folder)?;
                }
                std::fs::write(&path, &bytes)?;
                Ok(json!({"ok": true, "size": bytes.len()}))
            }
            other => Err(format!("a request of type {other:?} is not served here").into()),
        }
    }
}

/// `text` on one line, at most 300 characters of it.
fn brief(text: &str) -> String {
    let line = text.replace('\n', " | ");
    match line.char_indices().nth(300) {
        Some((at, _)) => format!("{}... ({} bytes)", &line[..at], text.len()),
        None => line,
    }
}

/// Serves the task until `done`; true when the server ended it in time.
fn evaluate(ws: &mut WebSocket<TcpStream>, evaluator: &Evaluator) -> Result<bool, Failure> {
    let started = Instant::now();
    let mut cancelled = false;
    let (mut calls, mut input, mut output, mut cached) = (0u64, 0u64, 0u64, 0u64);
    loop {
        if !cancelled && Instant::now() >= evaluator.ends {
            cancelled = true;
            let cancel = json!({"type": "cancel", "reason": "timeout"});
            ws.send(Message::text(cancel.to_string()))?;
        }
        if Instant::now() >= evaluator.ends + Duration::from_secs(10) {
            return Err("no done came within 10 s of the end".into());
        }
        let text = match ws.read() {
            Ok(Message::Text(text)) => text,
            Ok(_) => continue,
            Err(tungstenite::Error::Io(e))
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                continue
            }
            Err(e) => return Err(format!("the connection ended before done: {e}").into()),
        };
        let frame: Value = serde_json::from_str(&text)?;
        let at = started.elapsed().as_secs();
        match frame["type"].as_str() {
            Some("log") => println!(
                "[{at:>4}s] log   {}",
                brief(frame["text"].as_str().unwrap_or(""))
            ),
            Some("usage") => {
                let count = |key: &str| frame[key].as_u64().unwrap_or(0);
                calls += 1;
                input += count("input_tokens");
                output += count("output_tokens");
                cached += count("cache_read_tokens");
            }
            Some("done") => {
                println!(
                    "[{at:>4}s] done  model calls {calls}, input tokens {input} ({cached} cached), output tokens {output}\n\n{}\n",
                    frame["final_message"].as_str().unwrap_or("")
                );
                return Ok(!cancelled);
            }
            Some("error") => return Err(format!("the server gave up: {}", frame["message"]).into()),
            _ => {
                let asked = frame["command"].as_str().or(frame["path"].as_str());
                println!(
                    "[{at:>4}s] {}  {}",
                    frame["type"].as_str().unwrap_or("?"),
                    brief(asked.unwrap_or(""))
                );
                let mut reply = match cancelled {
                    true => json!({"ok": false, "error": "cancelled: the time is up"}),
                    false => evaluator
                        .answer(&frame)
                        .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()})),
                };
                if let Some(shown) = reply["output"].as_str().or(reply["error"].as_str()) {
                    println!("        -> {}", brief(shown));
                }
                reply["type"] = json!("result");
                reply["id"] = frame["id"].clone();
                ws.send(Message::text(reply.to_string()))?;
            }
        }
    }
}

fn run() -> Result<bool, Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [address, task, work, seconds] = args.as_slice() else {
        return Err("usage: local_task ADDRESS TASK_DIR WORK_DIR SECONDS".into());
    };
    let task = Path::new(task).canonicalize()?;
    let seconds: u64 = seconds.parse()?;
    std::fs::create_dir(work)?;
    let work = Path::new(work).canonicalize()?;
    for input in std::fs::read_dir(task.join("inputs"))? {
        let input = input?;
        std::fs::copy(input.path(), work.join(input.file_name()))?;
    }
    let instruction = std::fs::read_to_string(task.join("instruction.md"))?;

    let stream = TcpStream::connect(address)?;
    let (mut ws, _) = tungstenite::client(format!("ws://{address}/"), stream.try_clone()?)?;
    stream.set_read_timeout(Some(Duration::from_millis(200)))?;
    let evaluator = Evaluator {
        work: work.clone(),
        ends: Instant::now() + Duration::from_secs(seconds),
    };
    let message = json!({"type": "task", "protocol": 1, "session": "local",
        "instruction": instruction, "workdir": work.to_string_lossy(),
        "limits": {"agent_timeout_sec": seconds, "exec_timeout_sec": EXEC_LIMIT,
            "max_output_bytes": MAX_OUTPUT, "max_write_bytes": 10_000_000},
        "mcp_servers": []});
    ws.send(Message::text(message.to_string()))?;
    let in_time = evaluate(&mut ws, &evaluator)?;
    let _ = ws.close(None);
    let checked = Command::new("python3")
        .args(["-I", "-B"])
        .arg(task.join("check.py"))
        .current_dir(&work)
        .status()?;
    if !in_time {
        println!("the time ran out before the server ended the task");
    }
    Ok(in_time && checked.success())
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("local_task: {e}");
            ExitCode::FAILURE
        }
    }
}
