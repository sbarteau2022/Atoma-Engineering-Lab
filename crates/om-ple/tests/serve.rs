//! The server end to end, over real sockets: a stand-in evaluator on one
//! side and a stand-in model endpoint on the other. The loop, the protocol,
//! the tools and both edges between them are the ones an entry runs.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. The stand-ins say what the kit's
//! `docs/protocol.md` and `docs/models.md` say an evaluator and a gateway
//! say; they test the plumbing and measure nothing.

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
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tungstenite::{Message, WebSocket};

/// Listens and answers the n-th POST with `reply(n, request body)`: a
/// status and a body (an SSE one when the status is 200).
fn model(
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
                authorized |= line == "Authorization: Bearer test-key";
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

fn sse(chunks: &[Value]) -> (u16, String) {
    let mut out: String = chunks.iter().map(|c| format!("data: {c}\n\n")).collect();
    out.push_str("data: [DONE]\n\n");
    (200, out)
}

fn usage() -> Value {
    json!({"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10,
        "prompt_tokens_details": {"cached_tokens": 40}}})
}

/// A reply that makes one call, with a signature on it as Gemini's have.
fn call(id: &str, name: &str, arguments: Value) -> (u16, String) {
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

fn say(text: &str) -> (u16, String) {
    sse(&[
        json!({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}),
        usage(),
    ])
}

/// Starts a server for `name` at `base` and connects to it as the evaluator.
fn connect(name: &str, base: &str) -> WebSocket<TcpStream> {
    connect_with(name, base, "0")
}

fn connect_with(name: &str, base: &str, subagents: &str) -> WebSocket<TcpStream> {
    connect_keeping(name, base, subagents, false).0
}

/// Gives the folder of the records too.
fn connect_keeping(
    name: &str,
    base: &str,
    subagents: &str,
    keep: bool,
) -> (WebSocket<TcpStream>, PathBuf) {
    let settings = Settings::read(|key| match key {
        "OM_PLE_SUBAGENTS" => Some(subagents.to_string()),
        "MODEL_NAME" => Some(name.to_string()),
        "MODEL_BASE_URL" => Some(base.to_string()),
        _ => None,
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
        key: "test-key".to_string(),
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

fn send(ws: &mut WebSocket<TcpStream>, value: Value) {
    ws.send(Message::text(value.to_string())).unwrap();
}

/// The next JSON frame.
fn next(ws: &mut WebSocket<TcpStream>) -> Value {
    loop {
        if let Message::Text(text) = ws.read().unwrap() {
            return serde_json::from_str(&text).unwrap();
        }
    }
}

fn task(seconds: u64, servers: Value) -> Value {
    json!({"type": "task", "protocol": 1, "session": "s", "instruction": "Size the beam.",
        "workdir": "/app", "mcp_servers": servers,
        "limits": {"agent_timeout_sec": seconds, "exec_timeout_sec": 600,
            "max_output_bytes": 100_000, "max_write_bytes": 1_000_000}})
}

/// What the evaluator saw of a run.
#[derive(Default)]
struct Seen {
    commands: Vec<String>,
    files: HashMap<String, Vec<u8>>,
    usage: Vec<Value>,
    logs: Vec<String>,
    done: String,
}

/// Plays the evaluator until `done`: commands print their own text, files
/// are kept in memory, and `http` is one MCP server that answers in SSE.
fn evaluate(ws: &mut WebSocket<TcpStream>, files: HashMap<String, Vec<u8>>) -> Seen {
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

fn mcp(frame: &Value, id: Value) -> Value {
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

const PNG: &[u8] = b"\x89PNG\r\n\x1a\n-not-really-a-picture";

#[test]
fn a_task_runs_from_its_first_frame_to_done() {
    let (base, asked) = model(|n, _| match n {
        0 => (429, r#"{"error":{"message":"slow down"}}"#.to_string()),
        1 => call("a", "bash", json!({"command": "ls"})),
        2 => call(
            "b",
            "write_file",
            json!({"path": "out.md", "content": "mass 10\n"}),
        ),
        3 => call(
            "c",
            "edit_file",
            json!({"path": "out.md", "old": "10", "new": "19.6"}),
        ),
        4 => call("d", "view_image", json!({"path": "plan.png"})),
        5 => call("e", "mcp_find", json!({"query": "mass"})),
        6 => call(
            "f",
            "mcp_call",
            json!({"server": "cad", "tool": "beam_mass", "arguments": {"length": 2.5}}),
        ),
        7 => call("g", "read_file", json!({"path": "missing.txt"})),
        _ => call("h", "finish", json!({"summary": "The mass is 19.6 kg."})),
    });
    let mut ws = connect("gemini-test", &base);
    let servers = json!([{"name": "cad", "transport": "streamable-http", "url": "http://127.0.0.1:8000/mcp"}]);
    send(&mut ws, task(3600, servers));
    let files = HashMap::from([("plan.png".to_string(), PNG.to_vec())]);
    let seen = evaluate(&mut ws, files);

    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
    assert_eq!(seen.commands, ["ls"]);
    assert_eq!(seen.files["out.md"], b"mass 19.6\n");
    assert_eq!(seen.usage.len(), 8);
    assert_eq!(seen.usage[0]["cache_read_tokens"], 40);
    assert!(!seen.logs.concat().contains("test-key"));

    let asked = asked.lock().unwrap();
    let first = &asked[1];
    assert_eq!(asked[0], *first, "a retry asks the same");
    assert_eq!(first["stream"], true);
    assert!(first.get("temperature").is_none());
    let prompt = first["messages"][1]["content"].as_str().unwrap();
    assert!(prompt.starts_with("Size the beam."));
    assert!(prompt.contains("- cad: beam_mass"));

    let last = asked.last().unwrap()["messages"].as_array().unwrap();
    // Every request but the retried one only adds to the one before it.
    for pair in asked[1..].windows(2) {
        let (a, b) = (&pair[0]["messages"], &pair[1]["messages"]);
        let a = a.as_array().unwrap();
        assert_eq!(a[..], b.as_array().unwrap()[..a.len()]);
    }
    // The endpoint's id and signature go back with the call they came on.
    let sent = &last[2]["tool_calls"][0];
    assert_eq!(sent["id"], "a");
    assert_eq!(
        sent["extra_content"]["google"]["thought_signature"],
        "sig-a"
    );
    assert_eq!(last[3]["tool_call_id"], "a");
    let results: Vec<&str> = last
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| m["content"].as_str().unwrap())
        .collect();
    assert!(results[0].starts_with("exit_code=0"));
    assert!(results[0].ends_with("ran ls"));
    assert!(results[4].contains("\"length\""));
    assert_eq!(results[5], "19.6 kg");
    assert!(results[6].contains("no such file"));
    let picture = last
        .iter()
        .find_map(|m| m["content"][0]["image_url"]["url"].as_str())
        .unwrap();
    assert_eq!(
        picture,
        format!("data:image/png;base64,{}", B64.encode(PNG))
    );
}

#[test]
fn a_model_with_no_eyes_is_offered_none() {
    let (base, asked) = model(|_, _| call("a", "finish", json!({"summary": "ok"})));
    let mut ws = connect("Beam-1.0-501B-A23B", &base);
    send(&mut ws, task(3600, json!([])));
    assert_eq!(evaluate(&mut ws, HashMap::new()).done, "ok");
    let asked = asked.lock().unwrap();
    let names: Vec<&str> = asked[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["function"]["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "finish",
            "bash",
            "read_file",
            "write_file",
            "edit_file",
            "calc",
            "recall"
        ]
    );
}

#[test]
fn a_refused_request_still_ends_in_done() {
    let (base, _) = model(|_, _| (400, r#"{"error":{"message":"no such model"}}"#.to_string()));
    let mut ws = connect("claude-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert!(seen.done.starts_with("No final answer was made"));
    assert!(
        seen.logs.concat().contains("no such model"),
        "logs: {:?}",
        seen.logs
    );
}

#[test]
fn when_the_time_is_up_the_model_is_asked_for_its_answer() {
    let (base, asked) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return say("Half done: the mass is 19.6 kg.");
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    let started = Instant::now();
    send(&mut ws, task(10, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(
        seen.done, "Half done: the mass is 19.6 kg.",
        "logs: {:?}",
        seen.logs
    );
    assert!(started.elapsed() < Duration::from_secs(10));
    let asked = asked.lock().unwrap();
    // The tools stay, so the endpoint takes the calls of the history.
    assert_eq!(asked.last().unwrap()["tools"], asked[0]["tools"]);
}

#[test]
fn a_missing_deliverable_is_named_until_the_end() {
    let (base, asked) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return say("");
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    let mut first = task(20, json!([]));
    first["instruction"] =
        json!("Read `/app/loads.csv`. Write one file, `/app/results.json`, holding the mass.");
    send(&mut ws, first);
    let mut inputs = HashMap::new();
    inputs.insert("/app/loads.csv".to_string(), b"span,4\n".to_vec());
    let seen = evaluate(&mut ws, inputs);
    // No answer came, so the state of the file the task asked for is said.
    assert!(
        seen.done.starts_with("No final answer was made"),
        "{}",
        seen.done
    );
    assert!(
        seen.done.contains("/app/results.json (not written)"),
        "{}",
        seen.done
    );
    let asked = asked.lock().unwrap();
    let opening = asked[0]["messages"].to_string();
    assert!(opening.contains("Files the task asks for, which do not exist yet: /app/results.json."));
    assert!(!opening.contains("exist yet: /app/loads.csv"));
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(
        last.contains("Notice from the harness: 25% of the work time is used and these deliverables are missing or empty: /app/results.json."),
        "{last}"
    );
}

#[test]
fn numbers_are_worked_in_the_calculator_and_kept_in_a_workbook() {
    let lines = json!([
        {"given": "q", "value": 250, "unit": "psf", "source": "loads.csv line 2"},
        {"given": "f", "value": "15", "unit": "psf", "source": "brief"},
        {"given": "s", "value": "12", "unit": "ft", "source": "plan"},
        {"line": "P", "formula": "(q + f) * s**2", "unit": "lb"}
    ]);
    let (base, asked) = model(move |n, _| match n {
        0 => call(
            "a",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl", "lines": lines}),
        ),
        1 => call(
            "b",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl",
            "lines": [{"recheck": "P", "formula": "q*s*s + f*s*s"}]}),
        ),
        2 => call(
            "c",
            "calc",
            json!({"action": "open", "book": "notes/book.jsonl"}),
        ),
        3 => call(
            "d",
            "calc",
            json!({"action": "run", "book": "notes/book.jsonl",
            "lines": [{"line": "W", "formula": "P * 1.6", "unit": "lb"}]}),
        ),
        _ => call("e", "finish", json!({"summary": "P = 38160 lb"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "P = 38160 lb");
    let book = String::from_utf8(seen.files["notes/book.jsonl"].clone()).unwrap();
    assert_eq!(book.lines().count(), 5, "{book}");
    assert!(book.contains(r#""recheck":"P","formula":"q*s*s + f*s*s","shows":"agrees""#));
    let asked = asked.lock().unwrap();
    let said = asked.last().unwrap()["messages"].to_string();
    assert!(said.contains("P = 38160 lb"), "{said}");
    assert!(said.contains("4 lines, 0 may not be used yet"), "{said}");
    assert!(
        said.contains("the bare number 1.6 needs a source"),
        "{said}"
    );
    // The refused line was not written.
    assert!(!book.contains("\"W\""));
    // The system prompt carries the rule.
    assert!(asked[0]["messages"][0]["content"]
        .to_string()
        .contains("Never do arithmetic in your head"));
}

#[test]
fn a_cancel_ends_the_task_with_what_the_model_last_said() {
    let (base, _) = model(|n, _| {
        if n > 0 {
            std::thread::sleep(Duration::from_secs(30));
        }
        sse(&[
            json!({"choices": [{"delta": {"content": "Starting with the loads.",
                "tool_calls": [{"index": 0, "id": "a", "function":
                    {"name": "bash", "arguments": "{\"command\":\"ls\"}"}}]},
                "finish_reason": "tool_calls"}]}),
            usage(),
        ])
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let mut answered = false;
    while !answered {
        let frame = next(&mut ws);
        if frame["type"] == "exec" {
            send(
                &mut ws,
                json!({"type": "result", "id": frame["id"], "ok": true, "exit_code": 0,
                    "output": "", "truncated": false, "timed_out": false}),
            );
            answered = true;
        }
    }
    std::thread::sleep(Duration::from_millis(300));
    let cancelled = Instant::now();
    send(&mut ws, json!({"type": "cancel", "reason": "timeout"}));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "Starting with the loads.");
    assert!(cancelled.elapsed() < Duration::from_secs(10));
}

#[test]
fn the_lead_gives_out_packets_and_checks_what_comes_back() {
    let (base, asked) = model(|_, body| {
        let messages = body["messages"].as_array().unwrap();
        let prompt = messages[1]["content"].as_str().unwrap();
        let first = messages.len() == 2;
        if prompt.starts_with("Your packet, \"loads\"") {
            return match (first, messages.len()) {
                (true, _) => call(
                    "l1",
                    "write_file",
                    json!({"path": "loads.csv", "content": "w,12\n"}),
                ),
                (_, 4) => call(
                    "l2",
                    "write_file",
                    json!({"path": "report.md", "content": "mine now"}),
                ),
                _ => call("l3", "finish", json!({"summary": "w is 12 kN/m."})),
            };
        }
        if prompt.starts_with("Your packet, \"check\"") {
            return call("c1", "finish", json!({"summary": "The span is 6 m."}));
        }
        if first {
            return call(
                "d",
                "delegate",
                json!({"minutes": 10, "packets": [
                    {"name": "loads", "brief": "Find w.", "owns": ["loads.csv"]},
                    {"name": "check", "brief": "Find the span.", "owns": []}]}),
            );
        }
        call("e", "finish", json!({"summary": "M is 54 kNm."}))
    });
    let mut ws = connect_with("Beam-1.0-501B-A23B", &base, "3");
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "M is 54 kNm.", "logs: {:?}", seen.logs);
    assert_eq!(seen.files["loads.csv"], b"w,12\n");
    assert!(
        !seen.files.contains_key("report.md"),
        "a packet wrote what it does not own"
    );
    // Every agent's calls are paid for, so every one is reported.
    assert_eq!(seen.usage.len(), 6);
    assert!(seen.logs.iter().any(|l| l.starts_with("[loads] ")));

    let asked = asked.lock().unwrap();
    let has_delegate = |body: &Value| {
        let tools = body["tools"].as_array().unwrap();
        tools.iter().any(|t| t["function"]["name"] == "delegate")
    };
    for body in asked.iter() {
        let prompt = body["messages"][1]["content"].as_str().unwrap();
        assert_eq!(has_delegate(body), !prompt.starts_with("Your packet"));
        assert!(prompt.contains("Size the beam."));
    }
    let last = asked.last().unwrap()["messages"].as_array().unwrap();
    let report = last[3]["content"].as_str().unwrap();
    for part in [
        "== loads report ==\nw is 12 kN/m.",
        "== check report ==\nThe span is 6 m.",
        "Files of loads changed: 1\n- /app/loads.csv",
        "no packet owned them; check these:\n- /app/stray.txt",
    ] {
        assert!(report.contains(part), "{part:?} is not in {report}");
    }
}

/// A task that asks for `/app/results.json`.
fn results_task(seconds: u64) -> Value {
    let mut first = task(seconds, json!([]));
    first["instruction"] = json!("Write the mass to `/app/results.json`.");
    first
}

#[test]
fn a_finish_is_refused_until_the_file_is_there() {
    let (base, asked) = model(|n, _| match n {
        0 => call("a", "finish", json!({"summary": "Done, trust me."})),
        1 => call(
            "b",
            "write_file",
            json!({"path": "/app/results.json", "content": "{\"kg\": 19.6}"}),
        ),
        _ => call("c", "finish", json!({"summary": "The mass is 19.6 kg."})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, results_task(3600));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
    assert_eq!(seen.files["/app/results.json"], b"{\"kg\": 19.6}");
    let asked = asked.lock().unwrap();
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(
        last.contains("missing or empty: /app/results.json"),
        "{last}"
    );
}

#[test]
fn a_file_the_model_never_writes_does_not_hold_it_for_ever() {
    let (base, asked) = model(|n, _| {
        call(
            &format!("c{n}"),
            "finish",
            json!({"summary": "No such file is asked for."}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, results_task(3600));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(
        seen.done, "No such file is asked for.",
        "logs: {:?}",
        seen.logs
    );
    assert_eq!(asked.lock().unwrap().len(), 4, "three refusals, then taken");
    assert!(
        seen.logs
            .concat()
            .contains("finish is taken with /app/results.json missing or empty"),
        "logs: {:?}",
        seen.logs
    );
}

fn pictures(body: &Value) -> usize {
    body["messages"].to_string().matches("data:image/").count()
}

#[test]
fn a_picture_the_endpoint_refuses_is_left_out_and_the_task_goes_on() {
    let bad = [PNG, b"-broken"].concat();
    let bad_b64 = B64.encode(&bad);
    let (base, asked) = model(move |_, body| {
        if body["messages"].to_string().contains(&bad_b64) {
            return (
                400,
                r#"{"error":{"message":"could not process image"}}"#.to_string(),
            );
        }
        match body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .count()
        {
            0 => call("a", "view_image", json!({"path": "good.png"})),
            1 => call("b", "view_image", json!({"path": "bad.png"})),
            2 => call("c", "bash", json!({"command": "ls"})),
            _ => call("d", "finish", json!({"summary": "ok"})),
        }
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([
        ("good.png".to_string(), PNG.to_vec()),
        ("bad.png".to_string(), bad),
    ]);
    let seen = evaluate(&mut ws, files);
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    let asked = asked.lock().unwrap();
    // Refused once, never sent again; the good picture stays.
    let sent: Vec<usize> = asked.iter().map(pictures).collect();
    assert_eq!(sent, [0, 1, 2, 1, 1]);
    let last = asked.last().unwrap()["messages"].to_string();
    assert!(last.contains("refused by the model's endpoint"), "{last}");
}

#[test]
fn pictures_taken_before_are_left_out_if_nothing_else_is_taken() {
    let (base, asked) = model(|n, body| match n {
        0 => call("a", "view_image", json!({"path": "good.png"})),
        1 => call("b", "bash", json!({"command": "ls"})),
        _ if pictures(body) > 0 => (400, r#"{"error":{"message":"no"}}"#.to_string()),
        _ => call("c", "finish", json!({"summary": "ok"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let files = HashMap::from([("good.png".to_string(), PNG.to_vec())]);
    let seen = evaluate(&mut ws, files);
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    let sent: Vec<usize> = asked.lock().unwrap().iter().map(pictures).collect();
    assert_eq!(sent, [0, 1, 1, 1, 0]);
}

#[test]
fn a_request_refused_once_is_asked_once_more() {
    let (base, asked) = model(|n, _| match n {
        0 => (400, r#"{"error":{"message":"try later"}}"#.to_string()),
        _ => call("a", "finish", json!({"summary": "ok"})),
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(3600, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert_eq!(asked.lock().unwrap().len(), 2);
}

/// A reply with neither text nor a call.
fn silence() -> (u16, String) {
    sse(&[
        json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        usage(),
    ])
}

#[test]
fn an_empty_reply_is_asked_again_with_a_word_about_it() {
    let (base, asked) = model(|_, body| {
        if body["messages"]
            .to_string()
            .contains("Your last reply was empty")
        {
            call("a", "finish", json!({"summary": "ok"}))
        } else {
            silence()
        }
    });
    let mut ws = connect("gemini-test", &base);
    let started = Instant::now();
    send(&mut ws, task(60, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!(asked.lock().unwrap().len(), 2);
    assert_eq!(seen.usage.len(), 2, "the empty reply was paid for too");
}

#[test]
fn an_empty_last_answer_is_asked_for_again() {
    let (base, _) = model(|n, body| {
        if body["tool_choice"] == "none" {
            return if body["messages"]
                .to_string()
                .contains("Your last reply was empty")
            {
                say("The mass is 19.6 kg.")
            } else {
                silence()
            };
        }
        std::thread::sleep(Duration::from_millis(300));
        call(
            &format!("c{n}"),
            "bash",
            json!({"command": format!("step {n}")}),
        )
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(10, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "The mass is 19.6 kg.", "logs: {:?}", seen.logs);
}

#[test]
fn a_stream_without_usage_is_asked_for_whole() {
    let (base, asked) = model(|_, body| {
        if body["stream"] == true {
            return sse(&[
                json!({"choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}),
            ]);
        }
        assert!(body.get("stream_options").is_none());
        let whole = json!({"choices": [{"message": {"role": "assistant", "content": null,
            "tool_calls": [{"id": "a", "type": "function", "function":
                {"name": "finish", "arguments": "{\"summary\":\"ok\"}"}}]},
            "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10}});
        // 201 keeps the stand-in's content type from saying it is a stream.
        (201, whole.to_string())
    });
    let mut ws = connect("gemini-test", &base);
    send(&mut ws, task(60, json!([])));
    let seen = evaluate(&mut ws, HashMap::new());
    assert_eq!(seen.done, "ok", "logs: {:?}", seen.logs);
    assert_eq!(asked.lock().unwrap().len(), 2);
}

/// The folders under `dir`, once the server has let go of the task.
fn records_after(ws: WebSocket<TcpStream>, dir: &PathBuf) -> Vec<PathBuf> {
    drop(ws);
    std::thread::sleep(Duration::from_millis(1500));
    std::fs::read_dir(dir)
        .map(|d| d.map(|e| e.unwrap().path()).collect())
        .unwrap_or_default()
}

#[test]
fn a_kept_record_replays_and_one_not_kept_is_removed() {
    for keep in [true, false] {
        let (base, _) = model(|n, _| match n {
            0 => call("a", "bash", json!({"command": "ls"})),
            _ => call("b", "finish", json!({"summary": "ok"})),
        });
        let (mut ws, dir) = connect_keeping("gemini-test", &base, "0", keep);
        send(&mut ws, task(3600, json!([])));
        assert_eq!(evaluate(&mut ws, HashMap::new()).done, "ok");
        let kept = records_after(ws, &dir);
        assert_eq!(kept.len(), usize::from(keep), "{kept:?}");
        if keep {
            let run = kept[0].join("0");
            let plan = LoopPlan::decode(&std::fs::read(run.join("plan.bin")).unwrap()).unwrap();
            let store = DirStore::open_recorded(run.join("store")).unwrap();
            let bytes = std::fs::read(run.join("loop.log")).unwrap();
            let head = std::fs::read_to_string(run.join("loop.head")).unwrap();
            let last: [u8; 32] = bytes[bytes.len() - 32..].try_into().unwrap();
            assert_eq!(head.trim(), Digest32(last).to_string());
            let log = LoopLog::decode_verified(&bytes, Digest32(last)).unwrap();
            let again = replay_loop(&plan, &log, &store).unwrap();
            assert_eq!(again.summary.unwrap().1, b"ok");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
