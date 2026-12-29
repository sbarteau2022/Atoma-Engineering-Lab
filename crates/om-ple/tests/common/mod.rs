//! What both ends of the server are played by in the tests: a stand-in model
//! endpoint and the evaluator's side of the socket.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried.

// Each test binary uses its own part of this.
#![allow(dead_code)]

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::LoopPlan;
use om_harness::{replay_loop, DirStore, LoopLog};
use om_ple::egress::Proxies;
use om_ple::model::Settings;
use om_ple::Server;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tungstenite::{Message, WebSocket};

/// Listens and answers the n-th POST with `reply(n, request body)`: a
/// status and a body (an SSE one when the status is 200).
pub fn model(
    reply: impl Fn(usize, &Value) -> (u16, String) + Send + 'static,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    model_keyed("test-key", reply)
}

/// As [`model`], for a server whose key is `key`.
pub fn model_keyed(
    key: &'static str,
    reply: impl Fn(usize, &Value) -> (u16, String) + Send + 'static,
) -> (String, Arc<Mutex<Vec<Value>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();
    std::thread::spawn(move || {
        for (n, stream) in listener.incoming().enumerate() {
            let mut reader = BufReader::new(stream.unwrap());
            let (mut len, mut authorized) = (0, false);
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let line = line.trim_end();
                if line.is_empty() {
                    break;
                }
                if let Some(v) = line.strip_prefix("Content-Length: ") {
                    len = v.parse().unwrap();
                }
                authorized |= line == format!("Authorization: Bearer {key}");
            }
            assert!(authorized, "a request came without the key");
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let (status, text) = reply(n, &body);
            record.lock().unwrap().push(body);
            let kind = if status == 200 {
                "text/event-stream"
            } else {
                "application/json"
            };
            let _ = write!(
                reader.get_mut(),
                "HTTP/1.1 {status} X\r\nContent-Type: {kind}\r\nContent-Length: {}\r\n\r\n{text}",
                text.len()
            );
        }
    });
    (base, seen)
}

pub fn sse(chunks: &[Value]) -> (u16, String) {
    let mut out: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
    out.push_str("data: [DONE]\n\n");
    (200, out)
}

pub fn usage() -> Value {
    json!({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 40}}})
}

/// A reply that makes one call, with a signature on it as Gemini's have.
pub fn call(id: &str, name: &str, arguments: Value) -> (u16, String) {
    let text = arguments.to_string();
    let (a, b) = text.split_at(1);
    sse(&[
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": id, "type": "function",
            "function": {"name": name, "arguments": a},
            "extra_content": {"google": {"thought_signature": format!("sig-{id}")}}}]}}]}),
        json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": b}}]},
            "finish_reason": "tool_calls"}]}),
        usage(),
    ])
}

pub fn say(text: &str) -> (u16, String) {
    sse(&[
        json!({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}),
        usage(),
    ])
}

/// Starts a server for `name` at `base` and connects to it as the evaluator.
pub fn connect(name: &str, base: &str) -> WebSocket<TcpStream> {
    connect_keeping(name, base, &[], false).0
}

/// With more settings of the environment; gives the folder of the records too.
pub fn connect_keeping(
    name: &str,
    base: &str,
    more: &[(&str, &str)],
    keep: bool,
) -> (WebSocket<TcpStream>, PathBuf) {
    connect_keyed("test-key", name, base, more, keep)
}

/// As [`connect_keeping`], with a key of one's own.
pub fn connect_keyed(
    model_key: &str,
    name: &str,
    base: &str,
    more: &[(&str, &str)],
    keep: bool,
) -> (WebSocket<TcpStream>, PathBuf) {
    // The tests' workspaces share one machine: each server has its own users.
    static SERVERS: AtomicU32 = AtomicU32::new(0);
    let first = 100_000
        + std::process::id() % 10_000 * 10_000
        + SERVERS.fetch_add(1, Ordering::Relaxed) % 100 * 100;
    let settings = Settings::read(|key| match key {
        "OM_PLE_FIRST_USER" => Some(first.to_string()),
        "OM_PLE_SUBAGENTS" if more.is_empty() => Some("0".to_string()),
        "MODEL_NAME" => Some(name.to_string()),
        "MODEL_BASE_URL" => Some(base.to_string()),
        key => more
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.to_string()),
    })
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let records = std::env::temp_dir().join(format!(
        "om-ple-test-{}-{}",
        std::process::id(),
        address.port()
    ));
    let server = Server {
        settings,
        key: model_key.to_string(),
        proxies: Proxies::default(),
        records: records.clone(),
        keep,
    };
    std::thread::spawn(move || server.serve(&listener));
    let stream = TcpStream::connect(address).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    let (ws, _) = tungstenite::client(format!("ws://{address}/"), stream).unwrap();
    (ws, records)
}

pub fn send(ws: &mut WebSocket<TcpStream>, value: Value) {
    ws.send(Message::text(value.to_string())).unwrap();
}

/// The next JSON frame.
pub fn next(ws: &mut WebSocket<TcpStream>) -> Value {
    loop {
        if let Message::Text(text) = ws.read().unwrap() {
            return serde_json::from_str(&text).unwrap();
        }
    }
}

pub fn task(seconds: u64, servers: Value) -> Value {
    json!({"type": "task", "protocol": 1, "session": "s", "instruction": "Size the beam.",
        "workdir": "/app", "mcp_servers": servers,
        "limits": {"agent_timeout_sec": seconds, "exec_timeout_sec": 600,
            "max_output_bytes": 100_000, "max_write_bytes": 1_000_000}})
}

/// What the evaluator saw of a run.
#[derive(Default)]
pub struct Seen {
    pub commands: Vec<String>,
    /// The seconds each command was given.
    pub given: Vec<u64>,
    pub files: HashMap<String, Vec<u8>>,
    pub usage: Vec<Value>,
    pub logs: Vec<String>,
    pub done: String,
}

/// Plays the evaluator until `done`: commands print their own text, files
/// are kept in memory, and `http` is one MCP server that answers in SSE.
pub fn evaluate(ws: &mut WebSocket<TcpStream>, files: HashMap<String, Vec<u8>>) -> Seen {
    let mut seen = Seen {
        files,
        ..Seen::default()
    };
    loop {
        let frame = next(ws);
        let id = frame["id"].clone();
        let path = frame["path"].as_str().unwrap_or("").to_string();
        match frame["type"].as_str().unwrap() {
            "exec" => {
                let command = frame["command"].as_str().unwrap().to_string();
                let output = if command.starts_with("date ") {
                    "1000.5\n".to_string()
                } else if let Some(list) = command.strip_prefix("for p in ") {
                    // The deliverables check: a size or `-` for each path.
                    let list = list.split("; do").next().unwrap();
                    list.split('\'')
                        .skip(1)
                        .step_by(2)
                        .map(|p| match seen.files.get(p) {
                            Some(bytes) => format!("{}\n", bytes.len()),
                            None => "-\n".to_string(),
                        })
                        .collect()
                } else if let Some(rest) = command.strip_prefix("[ -e '") {
                    let path = rest.split('\'').next().unwrap();
                    if seen.files.contains_key(path) {
                        "yes\n"
                    } else {
                        "no\n"
                    }
                    .to_string()
                } else if command.starts_with("find ") {
                    "/app/loads.csv\n/app/stray.txt\n".to_string()
                } else {
                    format!("ran {command}")
                };
                send(
                    ws,
                    json!({"type": "result", "id": id, "ok": true, "exit_code": 0,
                        "output": output, "truncated": false, "timed_out": false}),
                );
                seen.commands.push(command);
                seen.given.push(frame["timeout_sec"].as_u64().unwrap());
            }
            "read_file" => {
                let answer = match seen.files.get(&path) {
                    Some(bytes) => json!({"type": "result", "id": id, "ok": true,
                        "content_b64": B64.encode(bytes), "size": bytes.len(), "truncated": false}),
                    None => {
                        json!({"type": "result", "id": id, "ok": false, "error": "no such file"})
                    }
                };
                send(ws, answer);
            }
            "write_file" => {
                let bytes = B64.decode(frame["content_b64"].as_str().unwrap()).unwrap();
                send(
                    ws,
                    json!({"type": "result", "id": id, "ok": true, "size": bytes.len()}),
                );
                seen.files.insert(path, bytes);
            }
            "http" => send(ws, mcp(&frame, id)),
            "usage" => seen.usage.push(frame),
            "log" => seen.logs.push(frame["text"].as_str().unwrap().to_string()),
            "done" => {
                seen.done = frame["final_message"].as_str().unwrap().to_string();
                return seen;
            }
            other => panic!("an unknown frame came: {other}"),
        }
    }
}

pub fn mcp(frame: &Value, id: Value) -> Value {
    let body: Value =
        serde_json::from_slice(&B64.decode(frame["body_b64"].as_str().unwrap()).unwrap()).unwrap();
    let method = body["method"].as_str().unwrap();
    if method != "initialize" {
        assert_eq!(frame["headers"]["Mcp-Session-Id"], "m1");
        assert_eq!(frame["headers"]["MCP-Protocol-Version"], "2025-06-18");
    }
    let result = match method {
        "initialize" => json!({"protocolVersion": "2025-06-18", "capabilities": {}}),
        "tools/list" => json!({"tools": [{"name": "beam_mass", "description": "Mass of a beam",
            "inputSchema": {"type": "object", "properties": {"length": {"type": "number"}}}}]}),
        "tools/call" => {
            assert_eq!(body["params"]["arguments"], json!({"length": 2.5}));
            json!({"content": [{"type": "text", "text": "19.6 kg"}]})
        }
        _ => json!({}),
    };
    let reply = json!({"jsonrpc": "2.0", "id": body["id"], "result": result});
    json!({"type": "result", "id": id, "ok": true, "status": 200,
        "headers": {"Content-Type": "text/event-stream", "Mcp-Session-Id": "m1"},
        "body_b64": B64.encode(format!("event: message\ndata: {reply}\n\n")), "truncated": false})
}

/// The folders under `dir`, once the server has let go of the task.
pub fn records_after(ws: WebSocket<TcpStream>, dir: &Path) -> Vec<PathBuf> {
    drop(ws);
    std::thread::sleep(Duration::from_millis(1500));
    std::fs::read_dir(dir)
        .map(|d| d.map(|e| e.unwrap().path()).collect())
        .unwrap_or_default()
}

/// Reads one run back from its record and gives its final words.
pub fn replayed(run: &Path) -> Vec<u8> {
    let plan = LoopPlan::decode(&std::fs::read(run.join("plan.bin")).unwrap()).unwrap();
    let store = DirStore::open_recorded(run.join("store")).unwrap();
    let bytes = std::fs::read(run.join("loop.log")).unwrap();
    let head = std::fs::read_to_string(run.join("loop.head")).unwrap();
    let last: [u8; 32] = bytes[bytes.len() - 32..].try_into().unwrap();
    assert_eq!(head.trim(), Digest32(last).to_string());
    let log = LoopLog::decode_verified(&bytes, Digest32(last)).unwrap();
    replay_loop(&plan, &log, &store).unwrap().summary.unwrap().1
}
