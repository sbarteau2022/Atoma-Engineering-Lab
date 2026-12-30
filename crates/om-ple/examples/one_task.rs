//! Gives one task to a server that speaks the kit's serve protocol, with the
//! task's container already running: the evaluator's side of the protocol
//! over `docker exec`, without Harbor and with a time limit of one's own.
//!
//! ```text
//! one_task ADDRESS CONTAINER WORKDIR INSTRUCTION_FILE SECONDS RESULT_JSON [MCP_URL]
//! ```
//!
//! `scripts/ple/baseline.py` runs it once for each harness it compares, so
//! that every one of them meets the same evaluator. With MCP_URL the harness is told
//! of one MCP server there, inside the container, and its requests to that URL
//! are made from inside the container, as the kit makes them (the container
//! needs a python3). It runs up to eight requests at once, as the
//! kit does, because subagents ask at the same time.
//!
//! Provenance: written in this repository (packet PLE-2, 2026-12-22), from
//! the kit's `docs/protocol.md`. No source file is carried.

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use serde_json::{json, Value};
use std::error::Error;
use std::io::Write;
use std::net::TcpStream;
use std::process::{Command, ExitCode, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Message, WebSocket};

type Failure = Box<dyn Error>;

const MAX_OUTPUT: usize = 100_000;
const MAX_FILE: usize = 10_000_000;
const EXEC_LIMIT: u64 = 600;
const AT_ONCE: usize = 8;

/// One request from inside the container, through no proxy and with no
/// redirect followed.
const HTTP: &str = r#"
import base64, json, sys, urllib.error, urllib.request
req, cap = json.load(sys.stdin), int(sys.argv[1])
class Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), Stay())
asked = urllib.request.Request(
    req["url"], base64.b64decode(req.get("body_b64") or "") or None,
    req.get("headers") or {}, method=req.get("method") or "GET")
try:
    got = opener.open(asked, timeout=float(req.get("timeout_sec") or 120))
except urllib.error.HTTPError as e:
    got = e
body = got.read(cap + 1)
print(json.dumps({"ok": True, "status": got.code, "headers": dict(got.headers.items()),
    "body_b64": base64.b64encode(body[:cap]).decode(), "truncated": len(body) > cap}))
"#;

struct Container {
    name: String,
    workdir: String,
    mcp: Option<String>,
    ends: Instant,
}

impl Container {
    /// Runs `argv` in the container's working directory.
    fn docker(&self, argv: &[&str], input: &[u8]) -> Result<Output, Failure> {
        let mut child = Command::new("docker")
            .args(["exec", "-i", "-w", &self.workdir, &self.name])
            .args(argv)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        // What is written fits the pipe or goes to a program that reads it
        // all before it prints.
        let mut stdin = child.stdin.take().ok_or("no stdin")?;
        let _ = stdin.write_all(input);
        drop(stdin);
        Ok(child.wait_with_output()?)
    }

    fn exec(&self, request: &Value) -> Result<Value, Failure> {
        let command = request["command"].as_str().ok_or("no command")?;
        let asked = request["timeout_sec"].as_u64().unwrap_or(120);
        let left = self
            .ends
            .saturating_duration_since(Instant::now())
            .as_secs();
        let limit = asked.min(EXEC_LIMIT).min(left.max(3) - 2).to_string();
        // A long command does not fit an argument, so each goes through a file.
        let script =
            r#"f=$(mktemp) && cat > "$f" && exec timeout -k 2 "$0" bash "$f" 2>&1 </dev/null"#;
        let out = self.docker(&["bash", "-c", script, &limit], command.as_bytes())?;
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
        Ok(
            json!({"exit_code": code, "output": text, "truncated": truncated,
            "timed_out": code == 124}),
        )
    }

    fn answer(&self, request: &Value) -> Result<Value, Failure> {
        let path = || request["path"].as_str().ok_or("no path");
        let done = |out: &Output| -> Result<(), Failure> {
            match out.status.success() {
                true => Ok(()),
                false => Err(String::from_utf8_lossy(&out.stderr).trim().into()),
            }
        };
        match request["type"].as_str() {
            Some("exec") => self.exec(request),
            Some("read_file") => {
                let script = r#"test -f "$0" || { echo "$0: not a regular file" >&2; exit 1; }; cat -- "$0""#;
                let out = self.docker(&["bash", "-c", script, path()?], b"")?;
                done(&out)?;
                let size = out.stdout.len();
                Ok(
                    json!({"ok": true, "content_b64": B64.encode(&out.stdout[..size.min(MAX_FILE)]),
                    "size": size, "truncated": size > MAX_FILE}),
                )
            }
            Some("write_file") => {
                let bytes = B64.decode(request["content_b64"].as_str().ok_or("no content")?)?;
                let script = match request["append"].as_bool() {
                    Some(true) => r#"mkdir -p -- "$(dirname -- "$0")" && cat >> "$0""#,
                    _ => r#"mkdir -p -- "$(dirname -- "$0")" && cat > "$0""#,
                };
                let out = self.docker(&["bash", "-c", script, path()?], &bytes)?;
                done(&out)?;
                Ok(json!({"ok": true, "size": bytes.len()}))
            }
            Some("http") => {
                let url = request["url"].as_str().ok_or("no url")?;
                let served = self.mcp.as_deref().is_some_and(|m| {
                    url == m
                        || url.starts_with(&format!("{m}?"))
                        || url.starts_with(&format!("{}/", m.trim_end_matches('/')))
                });
                if !served {
                    return Err(format!("{url} is no MCP server of this task").into());
                }
                let cap = MAX_FILE.to_string();
                let asked = request.to_string();
                let out = self.docker(&["python3", "-c", HTTP, &cap], asked.as_bytes())?;
                done(&out)?;
                Ok(serde_json::from_slice(&out.stdout)?)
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

/// Serves the task until `done` and says what happened.
fn evaluate(
    ws: &mut WebSocket<TcpStream>,
    container: &Arc<Container>,
    result: &mut Value,
) -> Result<(), Failure> {
    let started = Instant::now();
    let (reply, replies) = mpsc::channel::<Value>();
    let running = Arc::new(AtomicUsize::new(0));
    let mut cancelled = false;
    loop {
        while let Ok(frame) = replies.try_recv() {
            ws.send(Message::text(frame.to_string()))?;
        }
        if !cancelled && Instant::now() >= container.ends {
            cancelled = true;
            result["ended"] = json!("time was up");
            let cancel = json!({"type": "cancel", "reason": "timeout"});
            ws.send(Message::text(cancel.to_string()))?;
        }
        if Instant::now() >= container.ends + Duration::from_secs(10) {
            return Err("no done came within 10 s of the end".into());
        }
        if running.load(Ordering::SeqCst) >= AT_ONCE {
            std::thread::sleep(Duration::from_millis(20));
            continue;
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
        result["seconds"] = json!(at);
        match frame["type"].as_str() {
            Some("log") => println!(
                "[{at:>5}s] log  {}",
                brief(frame["text"].as_str().unwrap_or(""))
            ),
            Some("usage") => {
                println!(
                    "[{at:>5}s] usage  in={} cached={} out={}",
                    frame["input_tokens"], frame["cache_read_tokens"], frame["output_tokens"]
                );
                let mut add = |key: &str, n: u64| {
                    result[key] = json!(result[key].as_u64().unwrap_or(0) + n);
                };
                add("model_calls", 1);
                for key in ["input_tokens", "output_tokens", "cache_read_tokens"] {
                    add(key, frame[key].as_u64().unwrap_or(0));
                }
            }
            Some("done") => {
                result["final_message"] = frame["final_message"].clone();
                return Ok(());
            }
            Some("error") => return Err(format!("the server gave up: {}", frame["message"]).into()),
            kind => {
                let asked = ["command", "path", "url"]
                    .iter()
                    .find_map(|k| frame[*k].as_str());
                println!(
                    "[{at:>5}s] {}  {}",
                    kind.unwrap_or("?"),
                    brief(asked.unwrap_or(""))
                );
                result["requests"] = json!(result["requests"].as_u64().unwrap_or(0) + 1);
                let (container, reply, slot) = (container.clone(), reply.clone(), running.clone());
                slot.fetch_add(1, Ordering::SeqCst);
                std::thread::spawn(move || {
                    let mut answer = match cancelled {
                        true => json!({"ok": false, "error": "cancelled: the time is up"}),
                        false => container
                            .answer(&frame)
                            .unwrap_or_else(|e| json!({"ok": false, "error": e.to_string()})),
                    };
                    if let Some(shown) = answer["output"].as_str().or(answer["error"].as_str()) {
                        println!("         -> {}", brief(shown));
                    }
                    answer["type"] = json!("result");
                    answer["id"] = frame["id"].clone();
                    let _ = reply.send(answer);
                    slot.fetch_sub(1, Ordering::SeqCst);
                });
            }
        }
    }
}

fn run() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (six, mcp) = args.split_at(args.len().min(6));
    let ([address, name, workdir, instruction, seconds, out], [] | [_]) = (six, mcp) else {
        return Err(
            "usage: one_task ADDRESS CONTAINER WORKDIR INSTRUCTION_FILE SECONDS RESULT_JSON \
             [MCP_URL]"
                .into(),
        );
    };
    let mcp = mcp.first().cloned();
    let seconds: u64 = seconds.parse()?;
    let instruction = std::fs::read_to_string(instruction)?;
    let stream = TcpStream::connect(address)?;
    let config = WebSocketConfig::default()
        .max_message_size(Some(32 << 20))
        .max_frame_size(Some(32 << 20));
    let (mut ws, _) = tungstenite::client::client_with_config(
        format!("ws://{address}/"),
        stream.try_clone()?,
        Some(config),
    )?;
    stream.set_read_timeout(Some(Duration::from_millis(20)))?;
    let container = Arc::new(Container {
        name: name.clone(),
        workdir: workdir.clone(),
        mcp: mcp.clone(),
        ends: Instant::now() + Duration::from_secs(seconds),
    });
    let servers: Vec<Value> = mcp
        .iter()
        .map(|url| json!({"name": "apps", "transport": "streamable-http", "url": url}))
        .collect();
    let message = json!({"type": "task", "protocol": 1, "session": "one-task",
        "instruction": instruction, "workdir": workdir,
        "limits": {"agent_timeout_sec": seconds, "exec_timeout_sec": EXEC_LIMIT,
            "max_output_bytes": MAX_OUTPUT, "max_write_bytes": MAX_FILE},
        "mcp_servers": servers});
    ws.send(Message::text(message.to_string()))?;
    let mut result = json!({"ended": "the harness said done"});
    if let Err(e) = evaluate(&mut ws, &container, &mut result) {
        result["ended"] = json!(e.to_string());
    }
    std::fs::write(out, format!("{result:#}\n"))?;
    let _ = ws.close(None);
    let _ = ws.flush();
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("one_task: {e}");
            ExitCode::FAILURE
        }
    }
}
