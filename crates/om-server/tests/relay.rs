//! `om-server relay`: an API model behind the edge (packet RELAY-1).
//!
//! The upstream in these tests is a **protocol fixture**, not a model: a
//! thread that reads one HTTP/1.1 request per connection and writes the reply
//! the test scripted for it, byte for byte. Nothing here decides anything.
//! The server under test is the real binary, started as a process, so the
//! flags, the start line, the record on disk and `relay-verify` are the ones
//! an operator gets.
//!
//! Provenance: written in this repository, 2026-12-19
//! (`evidence/review/relay-r22.txt`). No source file is carried.

mod common;

use common::process::*;
use common::*;
use om_server::relay;
use om_server::relay_report::{report, Inputs};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// What the fixture does with one connection.
#[derive(Clone)]
enum Reply {
    /// A whole reply with this status and JSON body.
    Json(u16, String),
    /// These bytes, head and body, as they stand.
    Raw(String),
    /// Reads the request, then closes without a byte.
    Close,
    /// Reads the request, then says nothing for this long.
    Stall(Duration),
    /// Reads the request, then says nothing and waits for the relay to close
    /// the connection; how long that took is left in the cell.
    Hold(Arc<Mutex<Option<Duration>>>),
}

/// The fixture: the nth connection gets the nth reply; every request's whole
/// bytes (head and body) are kept for the test to read.
struct Upstream {
    addr: SocketAddr,
    seen: Arc<Mutex<Vec<Vec<u8>>>>,
}

fn read_request(s: &mut std::net::TcpStream) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&buf[..at]).to_ascii_lowercase();
            let len: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .map_or(0, |v| v.trim().parse().unwrap());
            if buf.len() >= at + 4 + len {
                return buf;
            }
        }
        match s.read(&mut chunk) {
            Ok(0) | Err(_) => return buf,
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
        }
    }
}

impl Upstream {
    fn start(replies: Vec<Reply>) -> Upstream {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        std::thread::spawn(move || {
            for reply in replies {
                let Ok((mut s, _)) = listener.accept() else {
                    return;
                };
                s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
                let request = read_request(&mut s);
                log.lock().unwrap().push(request);
                match reply {
                    Reply::Json(status, body) => {
                        let _ = write!(
                            s,
                            "HTTP/1.1 {status} Fixture\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                    }
                    Reply::Raw(bytes) => {
                        let _ = s.write_all(bytes.as_bytes());
                    }
                    Reply::Close => {}
                    Reply::Stall(d) => std::thread::sleep(d),
                    Reply::Hold(closed) => {
                        let since = Instant::now();
                        let mut chunk = [0u8; 256];
                        // The 30 s read limit set above ends a wait the relay
                        // never closes; the cell then stays empty.
                        loop {
                            match s.read(&mut chunk) {
                                Ok(0) => {
                                    *closed.lock().unwrap() = Some(since.elapsed());
                                    break;
                                }
                                Ok(_) => {}
                                Err(_) => break,
                            }
                        }
                    }
                }
            }
        });
        Upstream { addr, seen }
    }

    fn base(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    fn requests(&self) -> Vec<Vec<u8>> {
        self.seen.lock().unwrap().clone()
    }
}

fn body_of(request: &[u8]) -> &[u8] {
    let at = request.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    &request[at + 4..]
}

/// A chat completion as an OpenAI-compatible server shapes one: fixture text.
fn completion(content: &str, prompt_tokens: u64, completion_tokens: u64) -> String {
    serde_json::json!({
        "id": "fixture", "object": "chat.completion", "model": "up-model",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens}
    })
    .to_string()
}

fn tool_call(name: &str, arguments: &str) -> String {
    serde_json::json!({
        "id": "fixture", "object": "chat.completion", "model": "up-model",
        "choices": [{"index": 0, "finish_reason": "tool_calls",
                     "message": {"role": "assistant", "content": null, "tool_calls": [
                         {"id": "call_1", "type": "function",
                          "function": {"name": name, "arguments": arguments}}]}}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    })
    .to_string()
}

const KEY: &str = "fixture-bearer-7f3a91";

/// Polls until `holds`, or fails naming `what` after `limit`.
fn wait_until(what: &str, limit: Duration, mut holds: impl FnMut() -> bool) {
    let since = Instant::now();
    while !holds() {
        assert!(since.elapsed() < limit, "not within {limit:?}: {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn outcomes(v: &relay::Verified) -> Vec<String> {
    v.exchanges
        .iter()
        .map(|e| match &e.outcome {
            Ok(a) => format!("status:{}", a.status),
            Err(w) => format!("fault:{w}"),
        })
        .collect()
}

fn live(upstream: &Upstream, run_dir: &Path, extra: &[&str]) -> (Server, SocketAddr) {
    let base = upstream.base();
    let dir = run_dir.to_str().unwrap();
    let mut args = vec![
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--upstream-url",
        &base,
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        dir,
        "--api-key-env",
        "OM_RELAY_TEST_KEY",
        "--unauthenticated-listen",
    ];
    args.extend_from_slice(extra);
    let mut srv = Server::start_env(&args, &[("OM_RELAY_TEST_KEY", KEY)]);
    let line = srv.wait_for("listening on");
    (srv, listen_addr(&line))
}

fn every_file(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            every_file(&p, out);
        } else {
            out.push(p);
        }
    }
}

#[test]
fn an_exchange_is_answered_byte_for_byte_recorded_before_the_answer_and_verifies() {
    let first = completion("four", 11, 1);
    let second = tool_call("read_file", r#"{"path":"a.txt"}"#);
    let upstream = Upstream::start(vec![
        Reply::Json(200, first.clone()),
        Reply::Json(200, second.clone()),
    ]);
    let run = Dir::new("relay-live");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    assert!(
        srv.seen
            .iter()
            .any(|l| l.contains("no engine in this process")
                && l.contains("relay: live -> ")
                && l.contains("bearer token set")
                && l.contains("model up-model; context_window 4096")),
        "{:#?}",
        srv.seen
    );

    // The harness asks for the model and its context window first.
    let (status, _, body) = http(addr, "GET", "/v1/models", "");
    assert_eq!(status, "HTTP/1.1 200 OK");
    let models: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["data"][0]["id"], "up-model");
    assert_eq!(models["data"][0]["context_length"], 4096);

    // Bodies that are not forwarded are refused by name, and the upstream
    // never sees them.
    for (body, why) in [
        (
            r#"{"model":"other","messages":[]}"#,
            "this server relays up-model only",
        ),
        (
            r#"{"stream":true,"messages":[]}"#,
            "the relay answers whole replies only",
        ),
        // What an upstream may take for true is not passed on.
        (
            r#"{"stream":1,"messages":[]}"#,
            "stream 1: the relay answers whole replies only",
        ),
        (
            r#"{"stream":"true","messages":[]}"#,
            "the relay answers whole replies only",
        ),
        ("[1,2]", "the body is not a JSON object"),
        ("{not json", "the body is not JSON"),
    ] {
        let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", body);
        assert_eq!(status, "HTTP/1.1 400 Bad Request", "{body}: {answer}");
        assert!(answer.contains(why), "{body}: {answer}");
    }
    assert!(upstream.requests().is_empty());

    let ask_1 = r#"{"messages":[{"role":"user","content":"two plus two"}],"temperature":0}"#;
    let (status, headers, answer) = http(addr, "POST", "/v1/chat/completions", ask_1);
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(answer, first, "the upstream's bytes, untouched");
    assert!(
        headers.to_lowercase().contains("x-om-request-id: 1"),
        "{headers}"
    );
    assert!(headers
        .to_lowercase()
        .contains("content-type: application/json"));

    let ask_2 = r#"{"model":"up-model","messages":[{"role":"user","content":"read a.txt"}]}"#;
    let (status, headers, answer) = http(addr, "POST", "/v1/chat/completions", ask_2);
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(answer, second);
    assert!(
        headers.to_lowercase().contains("x-om-request-id: 2"),
        "{headers}"
    );

    // What the upstream was sent: the path under the base, the bearer token,
    // and the client's object with the model set.
    let sent = upstream.requests();
    assert_eq!(sent.len(), 2);
    let head = String::from_utf8_lossy(&sent[0]).to_string();
    assert!(
        head.starts_with("POST /v1/chat/completions HTTP/1.1\r\n"),
        "{head}"
    );
    let lower = head.to_lowercase();
    for line in [
        format!("\r\nauthorization: bearer {KEY}\r\n"),
        "\r\naccept-encoding: identity\r\n".into(),
        "\r\nconnection: close\r\n".into(),
        "\r\nuser-agent: om-server-relay\r\n".into(),
    ] {
        assert!(lower.contains(&line), "{line:?}: {head}");
    }
    let forwarded: serde_json::Value = serde_json::from_slice(body_of(&sent[0])).unwrap();
    let mut want: serde_json::Value = serde_json::from_str(ask_1).unwrap();
    want["model"] = "up-model".into();
    assert_eq!(forwarded, want);

    // The engine route says what this process is.
    let (_, _, engine) = http(addr, "GET", "/v1/engine", "");
    let engine: serde_json::Value = serde_json::from_str(&engine).unwrap();
    assert_eq!(engine["relay"]["exchanges"], 2, "{engine}");
    assert_eq!(engine["relay"]["model"], "up-model");
    assert_eq!(
        engine["relay"]["relay"]["max_reply_bytes"],
        relay::MAX_REPLY_BYTES
    );
    // It counts no token, buffers no event and streams no reply, and claims no
    // such limit.
    assert!(engine["limits"]["max_body_bytes"].is_u64(), "{engine}");
    for name in [
        "max_prompt_tokens",
        "max_new_tokens",
        "event_buffer",
        "sse_keep_alive_ms",
        "stream_stall_timeout_ms",
    ] {
        assert!(engine["limits"].get(name).is_none(), "{name}: {engine}");
    }
    // Nor refuses a request by one: it has no engine, whatever is asked.
    for new in [4, 70_000] {
        let ask = format!(r#"{{"prompt_tokens":[1],"max_new_tokens":{new}}}"#);
        let (status, _, answer) = http(addr, "POST", "/v1/generate", &ask);
        assert_eq!(status, "HTTP/1.1 501 Not Implemented", "{new}: {answer}");
        assert!(answer.contains("H-ENGINE-01"), "{answer}");
    }

    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    let end = lines
        .iter()
        .find(|l| l.contains("relay record: exchanges=2 head="))
        .unwrap_or_else(|| panic!("{lines:#?}"));
    let head_hex = end
        .split("head=")
        .nth(1)
        .unwrap()
        .split(' ')
        .next()
        .unwrap();

    // The record on disk is the exchange, and it verifies to the same head.
    let ex = run.0.join("exchanges");
    assert_eq!(
        std::fs::read(ex.join("000001.request.json")).unwrap(),
        ask_1.as_bytes()
    );
    assert_eq!(
        std::fs::read(ex.join("000001.forwarded.json")).unwrap(),
        body_of(&sent[0])
    );
    assert_eq!(
        std::fs::read(ex.join("000001.response.body")).unwrap(),
        first.as_bytes()
    );
    assert_eq!(
        std::fs::read(ex.join("000002.response.body")).unwrap(),
        second.as_bytes()
    );
    let dir = run.0.to_str().unwrap();
    let (code, out, err) = run_cli(&["relay-verify", dir]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("exchanges: 2 (answered 2, faults 0)"), "{out}");
    assert!(out.contains(&format!("head: {head_hex}\nPASS\n")), "{out}");
    let verified = relay::verify(&run.0).unwrap();
    assert_eq!(verified.exchanges.len(), 2);
    assert_eq!(
        verified.exchanges[1].outcome.as_ref().unwrap().body,
        second.as_bytes()
    );
    assert!(verified.exchanges.iter().all(|e| e.upstream_ms.is_some()));

    // The bearer token is in no file of the record and on no line the server
    // printed.
    let mut files = Vec::new();
    every_file(&run.0, &mut files);
    assert!(files.len() >= 9, "{files:?}");
    for f in &files {
        let bytes = std::fs::read(f).unwrap();
        assert!(
            !bytes.windows(KEY.len()).any(|w| w == KEY.as_bytes()),
            "{} holds the bearer token",
            f.display()
        );
    }
    assert!(!lines.iter().any(|l| l.contains(KEY)), "{lines:#?}");

    // A record that was changed after the fact does not verify, and the
    // first thing that does not hold is named.
    let body = ex.join("000002.response.body");
    let kept = std::fs::read(&body).unwrap();
    let mut changed = kept.clone();
    changed[10] ^= 1;
    std::fs::write(&body, &changed).unwrap();
    let (code, out, err) = run_cli(&["relay-verify", dir]);
    assert_eq!(code, 1, "{out}");
    assert!(
        err.contains("000002.response.body: its bytes are not the ones relay.log line 3 recorded")
            && err.ends_with("FAIL\n"),
        "{err}"
    );
    std::fs::write(&body, &kept).unwrap();
    assert_eq!(run_cli(&["relay-verify", dir]).0, 0);
    let log = run.0.join("relay.log");
    let text = std::fs::read_to_string(&log).unwrap();
    let cut: Vec<&str> = text.lines().take(2).collect();
    std::fs::write(&log, cut.join("\n") + "\n").unwrap();
    let (code, _, err) = run_cli(&["relay-verify", dir]);
    assert_eq!(code, 1);
    assert!(
        err.contains("relay.head is not the chain digest of relay.log's last line"),
        "{err}"
    );
    std::fs::write(&log, text.replace("seq=2\t", "seq=3\t")).unwrap();
    let (code, _, err) = run_cli(&["relay-verify", dir]);
    assert_eq!(code, 1);
    assert!(
        err.contains("relay.log line 3: the chain digest does not follow"),
        "{err}"
    );
}

/// `common::process::run` under a name that does not shadow the run folder.
fn run_cli(args: &[&str]) -> (i32, String, String) {
    common::process::run(args)
}

#[test]
fn a_replay_answers_from_the_record_and_calls_nothing() {
    let first = completion("four", 11, 1);
    let upstream = Upstream::start(vec![Reply::Json(200, first.clone())]);
    let run = Dir::new("relay-replay-src");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    let ask = r#"{"messages":[{"role":"user","content":"two plus two"}],"temperature":0}"#;
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", ask);
    assert_eq!(
        (status.as_str(), answer.as_str()),
        ("HTTP/1.1 200 OK", first.as_str())
    );
    assert_eq!(srv.terminate().0, 0);
    let live_head = relay::verify(&run.0).unwrap().head;
    drop(upstream);

    // Another model than the record's is refused before anything listens.
    let again = Dir::new("relay-replay-dst");
    let (src, dst) = (run.0.to_str().unwrap(), again.0.to_str().unwrap());
    let (code, _, err) = run_cli(&[
        "relay",
        "--replay",
        src,
        "--upstream-model",
        "another",
        "--context-window",
        "4096",
        "--run-dir",
        dst,
    ]);
    assert_eq!(code, 1);
    assert!(
        err.contains("recorded for model up-model, asked to serve another"),
        "{err}"
    );

    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--replay",
        src,
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        dst,
    ]);
    let line = srv.wait_for("listening on");
    assert!(
        line.contains("relay: replay of ") && line.contains("(nothing is called)"),
        "{line}"
    );
    let addr = listen_addr(&line);
    // The same request, twice: the recorded answer, both times.
    for id in ["1", "2"] {
        let (status, headers, answer) = http(addr, "POST", "/v1/chat/completions", ask);
        assert_eq!(status, "HTTP/1.1 200 OK");
        assert_eq!(answer, first);
        assert!(headers
            .to_lowercase()
            .contains(&format!("x-om-request-id: {id}")));
    }
    // A request the record does not hold is a miss, not a call.
    let other = r#"{"messages":[{"role":"user","content":"three plus three"}]}"#;
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", other);
    assert_eq!(status, "HTTP/1.1 404 Not Found");
    let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["error"]["code"], "upstream_replay_miss");
    assert_eq!(srv.terminate().0, 0);

    // The replay's own record says what it replayed and what it answered.
    let v = relay::verify(&again.0).unwrap();
    let live_head: String = live_head.iter().map(|b| format!("{b:02x}")).collect();
    assert!(
        v.header.contains(&("mode".into(), "replay".into()))
            && v.header.contains(&("of".into(), live_head)),
        "{:?}",
        v.header
    );
    assert_eq!(v.exchanges.len(), 3);
    assert_eq!(v.exchanges[2].outcome, Err("replay_miss".to_string()));
    assert!(v.exchanges.iter().all(|e| e.upstream_ms.is_none()));
}

#[test]
fn what_goes_wrong_upstream_is_recorded_and_answered_as_what_it_was() {
    let refusal = r#"{"error":{"message":"fixture: overloaded","type":"server_error"}}"#;
    let upstream = Upstream::start(vec![
        Reply::Json(500, refusal.to_string()),
        Reply::Close,
        Reply::Stall(Duration::from_secs(4)),
    ]);
    let run = Dir::new("relay-faults");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "1"]);
    let ask = |n: u32| format!(r#"{{"messages":[{{"role":"user","content":"ask {n}"}}]}}"#);

    // The upstream's own error is its answer: status and body pass through.
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", &ask(1));
    assert_eq!(status, "HTTP/1.1 500 Internal Server Error");
    assert_eq!(answer, refusal);
    // A connection closed with no reply is a gateway fault.
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", &ask(2));
    assert_eq!(status, "HTTP/1.1 502 Bad Gateway");
    assert!(answer.contains(r#""code":"upstream_protocol""#), "{answer}");
    // An upstream that says nothing within the limit is a gateway timeout.
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", &ask(3));
    assert_eq!(status, "HTTP/1.1 504 Gateway Timeout");
    assert!(answer.contains(r#""code":"upstream_timeout""#), "{answer}");
    assert_eq!(srv.terminate().0, 0);

    let v = relay::verify(&run.0).unwrap();
    assert_eq!(
        outcomes(&v),
        ["status:500", "fault:protocol", "fault:timeout"]
    );
    let text = report(&run.0, &Inputs::default()).unwrap();
    assert!(text.contains("  exchanges: 3\n"), "{text}");
    assert!(text.contains("  by status: 500 1\n"), "{text}");
    assert!(text.contains("  faults: protocol 1, timeout 1\n"), "{text}");
}

/// A relay that answers from the record in `from`.
fn replaying(from: &Path, run_dir: &Path) -> (Server, SocketAddr) {
    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--replay",
        from.to_str().unwrap(),
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        run_dir.to_str().unwrap(),
    ]);
    let line = srv.wait_for("listening on");
    (srv, listen_addr(&line))
}

/// The value of a header in a block of them, if it is there.
fn header_of(headers: &str, name: &str) -> Option<String> {
    headers.lines().find_map(|l| {
        let (k, v) = l.split_once(':')?;
        k.eq_ignore_ascii_case(name).then(|| v.trim().to_string())
    })
}

/// Packet HARDEN-1: of the upstream's headers the client gets those the
/// record holds, and a replay gives the same ones. When to ask again (429)
/// and what a route takes (405) were dropped before; a 401 went on without
/// the challenge RFC 9110, 15.5.2 asks for.
#[test]
fn the_upstream_s_headers_that_go_on_are_the_ones_the_record_holds() {
    let said = |line: &str, fields: &str| {
        Reply::Raw(format!(
            "HTTP/1.1 {line}\r\ncontent-type: application/json\r\n{fields}set-cookie: a=b\r\n\
             x-upstream: 1\r\ncontent-length: 2\r\n\r\n{{}}"
        ))
    };
    let long = "x".repeat(relay::MAX_PASSED_HEADER_BYTES + 1);
    let upstream = Upstream::start(vec![
        said("429 Too Many Requests", "Retry-After: 7\r\n"),
        said("405 Method Not Allowed", "allow: GET,\tHEAD\r\n"),
        // One list on two lines is one list.
        said("405 Method Not Allowed", "allow: GET\r\nallow: HEAD\r\n"),
        said(
            "401 Unauthorized",
            "www-authenticate: Basic realm=\"x\"\r\n",
        ),
        said(
            "503 Service Unavailable",
            &format!("retry-after: {long}\r\n"),
        ),
    ]);
    let run = Dir::new("relay-headers");
    let again = Dir::new("relay-headers-replay");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    let ask = |n: u32| format!(r#"{{"messages":[{{"role":"user","content":"ask {n}"}}]}}"#);
    let names = ["retry-after", "allow", "www-authenticate"];
    let want: [(&str, [Option<&str>; 3]); 5] = [
        ("HTTP/1.1 429 Too Many Requests", [Some("7"), None, None]),
        (
            "HTTP/1.1 405 Method Not Allowed",
            [None, Some("GET, HEAD"), None],
        ),
        (
            "HTTP/1.1 405 Method Not Allowed",
            [None, Some("GET, HEAD"), None],
        ),
        (
            "HTTP/1.1 401 Unauthorized",
            [None, None, Some(r#"Bearer realm="upstream""#)],
        ),
        ("HTTP/1.1 503 Service Unavailable", [None, None, None]),
    ];
    let check = |addr: SocketAddr, how: &str| {
        for (n, (line, values)) in want.iter().enumerate() {
            let (status, headers, body) =
                http(addr, "POST", "/v1/chat/completions", &ask(n as u32));
            assert_eq!((status.as_str(), body.as_str()), (*line, "{}"), "{how}");
            for (name, value) in names.iter().zip(values) {
                assert_eq!(header_of(&headers, name).as_deref(), *value, "{how} {line}");
            }
            for dropped in ["set-cookie", "x-upstream"] {
                assert_eq!(header_of(&headers, dropped), None, "{how} {line}");
            }
        }
    };
    check(addr, "live");
    assert_eq!(srv.terminate().0, 0);
    let log = std::fs::read_to_string(run.0.join("relay.log")).unwrap();
    let lines: Vec<&str> = log.lines().collect();
    assert!(lines[1].contains("\tretry_after=7\tchain="), "{log}");
    assert!(lines[2].contains("\tallow=GET, HEAD\tchain="), "{log}");
    assert!(!log.contains("Basic") && !log.contains(&long), "{log}");

    let (srv, addr) = replaying(&run.0, &again.0);
    check(addr, "replay");
    assert_eq!(srv.terminate().0, 0);
    assert_eq!(
        outcomes(&relay::verify(&again.0).unwrap()),
        outcomes(&relay::verify(&run.0).unwrap())
    );
}

/// Packet HARDEN-1: a redirect would send the client past the record; 407 is
/// about a proxy it does not see; a coded body went on without a word that
/// it was coded; 101 is no answer to a request that asked for no upgrade. The
/// record holds what the upstream said and why it stayed here, and a replay
/// answers in the same bytes.
#[test]
fn an_answer_the_relay_does_not_pass_on_is_a_recorded_fault_of_its_own() {
    use relay::NotPassed::{ContentCoding, Interim, ProxyLogin, Redirect, TransferCoding};
    let said = |line: &str, fields: &str, length: &str, body: &str| {
        Reply::Raw(format!("HTTP/1.1 {line}\r\n{fields}\r\n{length}\r\n{body}"))
    };
    let two = "content-length: 2\r\n";
    let kept = [
        (
            "307 Temporary Redirect",
            "location: http://127.0.0.1:1/x",
            Redirect,
        ),
        ("304 Not Modified", "etag: \"a\"", Redirect),
        (
            "407 Proxy Authentication Required",
            "proxy-authenticate: Basic",
            ProxyLogin,
        ),
        ("200 OK", "content-encoding: gzip", ContentCoding),
        ("200 OK", "content-encoding: identity, br", ContentCoding),
        (
            "200 OK",
            "content-encoding: identity\r\ncontent-encoding: gzip",
            ContentCoding,
        ),
        (
            "101 Switching Protocols",
            "upgrade: x\r\nconnection: upgrade",
            Interim,
        ),
    ];
    let mut replies: Vec<Reply> = kept.iter().map(|(l, f, _)| said(l, f, two, "{}")).collect();
    let chunks = "2\r\n{}\r\n0\r\n\r\n";
    replies.push(said(
        "200 OK",
        "transfer-encoding: gzip, chunked",
        "",
        chunks,
    ));
    // The controls: a coding that is none, a field that names none, a coding
    // of no body, a chunked body, and an interim answer before the final one.
    let passed = [
        said("200 OK", "content-encoding: Identity", two, "{}"),
        said("200 OK", "content-encoding:", two, "{}"),
        said("204 No Content", "content-encoding: gzip", "", ""),
        said("200 OK", "Transfer-Encoding: Chunked", "", chunks),
        said("103 Early Hints\r\n\r\nHTTP/1.1 200 OK", "a: b", two, "{}"),
    ];
    let statuses = [200, 200, 204, 200, 200];
    replies.extend(passed);
    let upstream = Upstream::start(replies);
    let (run, again) = (
        Dir::new("relay-not-passed"),
        Dir::new("relay-not-passed-replay"),
    );
    let ask = |n: usize| format!(r#"{{"messages":[{{"role":"user","content":"ask {n}"}}]}}"#);
    let mut want: Vec<(u16, relay::NotPassed)> = kept
        .iter()
        .map(|(line, _, why)| (line[..3].parse().unwrap(), *why))
        .collect();
    want.push((200, TransferCoding));
    let answers = |addr: SocketAddr| -> Vec<(String, String)> {
        (0..want.len() + statuses.len())
            .map(|n| {
                let (status, headers, body) = http(addr, "POST", "/v1/chat/completions", &ask(n));
                for name in ["location", "proxy-authenticate", "content-encoding", "a"] {
                    assert_eq!(header_of(&headers, name), None, "{n}");
                }
                (status, body)
            })
            .collect()
    };
    let (srv, addr) = live(&upstream, &run.0, &[]);
    let got = answers(addr);
    assert_eq!(srv.terminate().0, 0);
    for ((status, body), (said, why)) in got.iter().zip(&want) {
        // The client is told why, in words of the kind.
        let words = match why {
            Interim => "below 200",
            Redirect => "follows no redirect",
            ProxyLogin => "about a proxy",
            ContentCoding => "content coding",
            TransferCoding => "transfer coding",
        };
        assert!(body.contains(words), "{said}: {body}");
        assert_eq!(status, "HTTP/1.1 502 Bad Gateway", "{said}: {body}");
        assert!(body.contains(r#""code":"upstream_not_passed""#), "{body}");
        assert!(
            body.contains(&format!("the upstream answered {said}, ")),
            "{body}"
        );
    }
    for ((status, _), want) in got[want.len()..].iter().zip(statuses) {
        assert_eq!(status[9..12], want.to_string());
    }
    let v = relay::verify(&run.0).unwrap();
    // The record says where it asked.
    assert!(
        v.header
            .iter()
            .any(|(k, at)| k == "upstream" && at.starts_with("http://127.0.0.1:")),
        "{:?}",
        v.header
    );
    let held: Vec<_> = v.exchanges.iter().filter_map(|e| e.not_passed).collect();
    assert_eq!(held, want);
    assert!(outcomes(&v)[..want.len()]
        .iter()
        .all(|o| o == "fault:not_passed"));
    let text = report(&run.0, &Inputs::default()).unwrap();
    assert!(text.contains("not_passed (307 redirect) 1"), "{text}");

    let (srv, addr) = replaying(&run.0, &again.0);
    assert_eq!(answers(addr), got, "a replay is answered in the same bytes");
    assert_eq!(srv.terminate().0, 0);
    let replayed = relay::verify(&again.0).unwrap();
    let held: Vec<_> = replayed
        .exchanges
        .iter()
        .filter_map(|e| e.not_passed)
        .collect();
    assert_eq!(held, want);
}

/// A record of an earlier build can hold a status below 200 as an answer. It
/// is none, so the replay answers and records the fault it is now; what such
/// a record holds of a redirect is answered as recorded, without a place to go.
#[test]
fn a_recorded_status_that_is_no_final_answer_is_replayed_as_a_gateway_fault() {
    let (src, dst) = (Dir::new("relay-old"), Dir::new("relay-old-replay"));
    let cfg = relay::RelayConfig {
        mode: relay::Mode::Live {
            url: relay::UpstreamUrl::parse("http://127.0.0.1:9/v1").unwrap(),
            bearer: None,
            timeout: Duration::from_secs(1),
        },
        model: "up-model".into(),
        context_window: 4096,
        run_dir: src.0.clone(),
    };
    let mut record = relay::Record::create(&src.0, &cfg).unwrap();
    let forwarded = serde_json::json!({"messages": [], "model": "up-model"}).to_string();
    for status in [101, 302] {
        let answer = relay::Answer {
            status,
            content_type: String::new(),
            passed: Vec::new(),
            body: b"{}".to_vec(),
        };
        record
            .exchange(b"{}", forwarded.as_bytes(), &Ok(answer), None)
            .unwrap();
    }
    let (srv, addr) = replaying(&src.0, &dst.0);
    let ask = || http(addr, "POST", "/v1/chat/completions", r#"{"messages":[]}"#);
    let (status, _, body) = ask();
    assert_eq!(status, "HTTP/1.1 502 Bad Gateway");
    assert!(body.contains(r#""code":"upstream_not_passed""#), "{body}");
    let (status, headers, body) = ask();
    assert_eq!(
        (status.as_str(), body.as_str()),
        ("HTTP/1.1 302 Found", "{}")
    );
    assert_eq!(header_of(&headers, "location"), None);
    assert_eq!(srv.terminate().0, 0);
    let v = relay::verify(&dst.0).unwrap();
    assert_eq!(outcomes(&v), ["fault:not_passed", "status:302"]);
    assert_eq!(
        v.exchanges[0].not_passed,
        Some((101, relay::NotPassed::Interim))
    );
}

/// Card 4.7 b (finding F-L5 of the live runs): a replay answers a recorded
/// fault as the live edge did, and the outcomes recorded for the same bytes
/// are given in the order they were recorded, the last one standing.
#[test]
fn a_replay_answers_recorded_faults_in_the_order_they_were_recorded() {
    let refusal = r#"{"error":{"message":"fixture: overloaded","type":"server_error"}}"#;
    let after = completion("second try", 9, 2);
    let upstream = Upstream::start(vec![
        Reply::Json(500, refusal.to_string()),
        Reply::Close,
        Reply::Json(200, after.clone()),
        Reply::Stall(Duration::from_secs(4)),
    ]);
    let run = Dir::new("relay-replay-faults-src");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "1"]);
    let ask = |n: u32| format!(r#"{{"messages":[{{"role":"user","content":"ask {n}"}}]}}"#);
    let post = |addr, n| {
        let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", &ask(n));
        (status, answer)
    };
    // Live: an upstream error, a retried request (closed, then answered), a
    // request the upstream never answers.
    assert_eq!(post(addr, 1).0, "HTTP/1.1 500 Internal Server Error");
    assert_eq!(post(addr, 2).0, "HTTP/1.1 502 Bad Gateway");
    assert_eq!(
        post(addr, 2),
        ("HTTP/1.1 200 OK".to_string(), after.clone())
    );
    assert_eq!(post(addr, 3).0, "HTTP/1.1 504 Gateway Timeout");
    assert_eq!(srv.terminate().0, 0);
    assert_eq!(
        outcomes(&relay::verify(&run.0).unwrap()),
        [
            "status:500",
            "fault:protocol",
            "status:200",
            "fault:timeout"
        ]
    );
    let called = upstream.requests().len();
    assert_eq!(called, 4);

    let again = Dir::new("relay-replay-faults-dst");
    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--replay",
        run.0.to_str().unwrap(),
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        again.0.to_str().unwrap(),
    ]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    let code = |answer: &str| {
        let v: serde_json::Value = serde_json::from_str(answer).unwrap();
        v["error"]["code"].as_str().unwrap().to_string()
    };
    // The retried request: the fault first, then the answer, which stands.
    let (status, answer) = post(addr, 2);
    assert_eq!(status, "HTTP/1.1 502 Bad Gateway");
    assert_eq!(code(&answer), "upstream_protocol");
    assert!(
        answer.contains("replay: the recorded exchange ended in the fault protocol"),
        "{answer}"
    );
    assert_eq!(
        post(addr, 2),
        ("HTTP/1.1 200 OK".to_string(), after.clone())
    );
    assert_eq!(
        post(addr, 2),
        ("HTTP/1.1 200 OK".to_string(), after.clone())
    );
    // The upstream's own error is replayed as the answer it was.
    assert_eq!(
        post(addr, 1),
        (
            "HTTP/1.1 500 Internal Server Error".to_string(),
            refusal.to_string()
        )
    );
    // The timeout is a timeout again, at once, as often as it is asked.
    for _ in 0..2 {
        let since = Instant::now();
        let (status, answer) = post(addr, 3);
        assert_eq!(status, "HTTP/1.1 504 Gateway Timeout");
        assert_eq!(code(&answer), "upstream_timeout");
        assert!(since.elapsed() < Duration::from_secs(1));
    }
    assert_eq!(srv.terminate().0, 0);
    assert_eq!(
        outcomes(&relay::verify(&again.0).unwrap()),
        [
            "fault:protocol",
            "status:200",
            "status:200",
            "status:500",
            "fault:timeout",
            "fault:timeout"
        ]
    );
    // Nothing was called.
    assert_eq!(upstream.requests().len(), called);
}

/// Card 4.7 a, H-RF2 (finding F-L4 of the live runs): when the client leaves
/// while the upstream is silent, the exchange is recorded then as
/// `client_gone`, the upstream connection is closed, and the relay goes on
/// serving. It does not wait out its own time limit (30 s here).
#[test]
fn a_client_that_leaves_ends_the_upstream_call_and_the_exchange_is_recorded() {
    let closed = Arc::new(Mutex::new(None));
    let after = completion("still serving", 5, 2);
    let upstream = Upstream::start(vec![
        Reply::Hold(closed.clone()),
        Reply::Json(200, after.clone()),
    ]);
    let run = Dir::new("relay-client-gone");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "30"]);
    let ask = r#"{"messages":[{"role":"user","content":"wait for me"}]}"#;
    let mut client = std::net::TcpStream::connect(addr).unwrap();
    write!(
        client,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{ask}",
        ask.len()
    )
    .unwrap();
    let limit = Duration::from_secs(5);
    wait_until("the upstream has the request", limit, || {
        upstream.requests().len() == 1
    });
    // Nothing is recorded while both sides wait.
    assert!(!std::fs::read_to_string(run.file("relay.log"))
        .unwrap()
        .contains("seq=1"));
    drop(client);
    wait_until("the exchange is recorded as client_gone", limit, || {
        std::fs::read_to_string(run.file("relay.log"))
            .unwrap()
            .contains("\toutcome=fault:client_gone\t")
    });
    wait_until("the upstream's connection is closed", limit, || {
        closed.lock().unwrap().is_some()
    });

    let (status, headers, answer) = http(addr, "POST", "/v1/chat/completions", ask);
    assert_eq!(
        (status.as_str(), answer.as_str()),
        ("HTTP/1.1 200 OK", after.as_str())
    );
    assert!(headers.to_lowercase().contains("x-om-request-id: 2"));
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0);
    assert!(
        lines
            .iter()
            .any(|l| l.contains("relay record: exchanges=2")),
        "{lines:?}"
    );
    let v = relay::verify(&run.0).unwrap();
    assert_eq!(outcomes(&v), ["fault:client_gone", "status:200"]);
    // The wait so far is kept beside the chain.
    assert!(v.exchanges[0].upstream_ms.is_some_and(|ms| ms < 5000));
    let text = report(&run.0, &Inputs::default()).unwrap();
    assert!(text.contains("  faults: client_gone 1\n"), "{text}");
}

/// Card 4.7 a, H-RF3: a relay told to stop does not leave a waiting exchange
/// out of the record. The exchange ends as `shutdown`, the client is told so,
/// and the process ends cleanly without waiting for the upstream.
#[test]
fn stopping_the_relay_records_and_answers_what_was_still_waiting() {
    let closed = Arc::new(Mutex::new(None));
    let upstream = Upstream::start(vec![Reply::Hold(closed.clone())]);
    let run = Dir::new("relay-stop-waiting");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "30"]);
    let client = std::thread::spawn(move || {
        http(
            addr,
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"are you there"}]}"#,
        )
    });
    let limit = Duration::from_secs(5);
    wait_until("the upstream has the request", limit, || {
        upstream.requests().len() == 1
    });
    let since = Instant::now();
    let (code, lines) = srv.terminate();
    assert!(since.elapsed() < limit, "{:?}", since.elapsed());
    assert_eq!(code, 0, "{lines:?}");
    assert!(
        lines
            .iter()
            .any(|l| l.contains("relay record: exchanges=1")),
        "{lines:?}"
    );
    let (status, headers, answer) = client.join().unwrap();
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable");
    assert!(answer.contains(r#""code":"upstream_shutdown""#), "{answer}");
    assert!(headers.to_lowercase().contains("x-om-request-id: 1"));
    wait_until("the upstream's connection is closed", limit, || {
        closed.lock().unwrap().is_some()
    });
    let v = relay::verify(&run.0).unwrap();
    assert_eq!(outcomes(&v), ["fault:shutdown"]);
    assert!(v.exchanges[0].upstream_ms.is_some());
}

/// Card 4.9 b, H-RF7 (finding F-L10 of the re-run): a recorded `client_gone`
/// has no answer to replay, because the live client was given none. A replay
/// that answered it handed the harness a 504 the recorded run never had, and
/// the harness retried. So the replay holds that exchange: a client that
/// waits gets nothing, a client that leaves is recorded as `client_gone`
/// again, and a stop with it held is the `shutdown` it would be live.
#[test]
fn a_replay_holds_an_exchange_the_live_client_abandoned() {
    let ask = r#"{"messages":[{"role":"user","content":"nobody answers this"}]}"#;
    let send = |addr: SocketAddr| {
        let mut client = std::net::TcpStream::connect(addr).unwrap();
        write!(
            client,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{ask}",
            ask.len()
        )
        .unwrap();
        client
    };
    let limit = Duration::from_secs(5);
    let gone = |run: &Dir, n: usize| {
        std::fs::read_to_string(run.file("relay.log"))
            .unwrap()
            .matches("\toutcome=fault:client_gone\t")
            .count()
            == n
    };

    // Live: the upstream is silent and the client leaves.
    let closed = Arc::new(Mutex::new(None));
    let upstream = Upstream::start(vec![Reply::Hold(closed.clone())]);
    let run = Dir::new("relay-replay-gone-src");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "30"]);
    let client = send(addr);
    wait_until("the upstream has the request", limit, || {
        upstream.requests().len() == 1
    });
    drop(client);
    wait_until(
        "the live exchange is recorded as client_gone",
        limit,
        || gone(&run, 1),
    );
    assert_eq!(srv.terminate().0, 0);
    assert_eq!(
        outcomes(&relay::verify(&run.0).unwrap()),
        ["fault:client_gone"]
    );

    let again = Dir::new("relay-replay-gone-dst");
    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--replay",
        run.0.to_str().unwrap(),
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        again.0.to_str().unwrap(),
    ]);
    let addr = listen_addr(&srv.wait_for("listening on"));

    // A client that waits a second is given nothing, and nothing is recorded
    // while it waits.
    let mut client = send(addr);
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .unwrap();
    let mut byte = [0u8; 1];
    let read = client.read(&mut byte);
    assert!(
        matches!(&read, Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)),
        "the replay answered an exchange nobody was answered in: {read:?} {byte:?}"
    );
    assert!(!std::fs::read_to_string(again.file("relay.log"))
        .unwrap()
        .contains("seq=1"));
    // It leaves: recorded as the live one was.
    drop(client);
    wait_until(
        "the replayed exchange is recorded as client_gone",
        limit,
        || gone(&again, 1),
    );

    // The same request again is held again (the last outcome stands), and a
    // stop with it held answers and records what a live stop does.
    let waiting = std::thread::spawn(move || http(addr, "POST", "/v1/chat/completions", ask));
    std::thread::sleep(Duration::from_secs(1));
    assert!(!waiting.is_finished(), "the second request was answered");
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:?}");
    let (status, _, answer) = waiting.join().unwrap();
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable");
    assert!(answer.contains(r#""code":"upstream_shutdown""#), "{answer}");
    assert_eq!(
        outcomes(&relay::verify(&again.0).unwrap()),
        ["fault:client_gone", "fault:shutdown"]
    );
    // Nothing was called by the replay.
    assert_eq!(upstream.requests().len(), 1);
}

#[test]
fn nothing_listening_upstream_is_a_recorded_connect_fault() {
    // An address nothing listens on. Dropping a bound listener frees its
    // port for the next bind(":0") in a parallel test (a fake upstream once
    // took it and answered 404, PR 171 CI). Instead the port stays held by the
    // client end of an open connection: that end is bound, so the kernel will
    // not hand the port to another bind, and it does not listen, so a connect
    // to it is refused.
    let lst = TcpListener::bind("127.0.0.1:0").unwrap();
    let held = std::net::TcpStream::connect(lst.local_addr().unwrap()).unwrap();
    let _peer = lst.accept().unwrap();
    drop(lst);
    let gone = held.local_addr().unwrap();
    let run = Dir::new("relay-dead");
    let mut srv = Server::start(&[
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--edge-threads",
        "2",
        "--upstream-url",
        &format!("http://{gone}"),
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        run.0.to_str().unwrap(),
    ]);
    let line = srv.wait_for("listening on");
    assert!(line.contains("bearer token not set"), "{line}");
    let (status, _, answer) = http(
        listen_addr(&line),
        "POST",
        "/v1/chat/completions",
        r#"{"messages":[]}"#,
    );
    assert_eq!(status, "HTTP/1.1 502 Bad Gateway");
    assert!(answer.contains(r#""code":"upstream_connect""#), "{answer}");
    assert_eq!(srv.terminate().0, 0);
    let v = relay::verify(&run.0).unwrap();
    assert_eq!(v.exchanges[0].outcome, Err("connect".to_string()));
}

/// Second review, finding SP-11a. A record folder that stood open to other
/// accounts (shared with a group on purpose, or made at the umask) is closed
/// before the record starts, and the server says so in one line: its
/// operator learns that the folder is not shared any more and that it could
/// be read until now. A folder that stood closed, and one the server makes,
/// are taken without that line.
#[cfg(unix)]
#[test]
fn a_record_folder_that_stood_open_is_closed_and_the_server_says_so() {
    use std::os::unix::fs::PermissionsExt;
    let top = Dir::new("relay-stood-open");
    let mode = |dir: &Path| std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777;
    let standing = |name: &str, mode: u32| {
        let dir = top.file(name);
        std::fs::create_dir(&dir).unwrap();
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
        dir
    };
    for (dir, said) in [
        (standing("group", 0o750), true),
        (standing("closed", 0o700), false),
        (top.file("new"), false),
    ] {
        let mut srv = Server::start(&[
            "relay",
            "--listen",
            "127.0.0.1:0",
            "--edge-threads",
            "2",
            "--upstream-url",
            "http://127.0.0.1:1",
            "--upstream-model",
            "up-model",
            "--context-window",
            "4096",
            "--run-dir",
            dir.to_str().unwrap(),
        ]);
        srv.wait_for("listening on");
        let line = format!(
            "om-server: {}: the directory stood open to other accounts; closed now (mode 0700)",
            dir.display()
        );
        let about: Vec<&String> = srv
            .seen
            .iter()
            .filter(|l| l.contains("stood open") || l.contains("closed now"))
            .collect();
        let expected: Vec<&String> = if said { vec![&line] } else { Vec::new() };
        assert_eq!(about, expected, "{}: {:#?}", dir.display(), srv.seen);
        assert_eq!(mode(&dir), 0o700, "{}", dir.display());
        assert_eq!(srv.terminate().0, 0);
    }
}

#[test]
fn a_start_the_relay_cannot_honour_is_refused_by_name() {
    let run = Dir::new("relay-refused");
    let dir = run.0.to_str().unwrap();
    let base = [
        "--upstream-model",
        "m",
        "--context-window",
        "8",
        "--run-dir",
        dir,
    ];
    let with = |head: &[&'static str]| -> Vec<&str> {
        let mut v = vec!["relay"];
        v.extend_from_slice(head);
        v.extend_from_slice(&base);
        v
    };
    for (args, code, message) in [
        (with(&[]), 2, "relay needs --upstream-url URL (call an API model) or --replay DIR"),
        (
            with(&["--upstream-url", "http://127.0.0.1:1", "--replay", "x"]),
            2,
            "--upstream-url and --replay were both given; one only",
        ),
        (
            with(&["--upstream-url", "ftp://host"]),
            2,
            "--upstream-url ftp://host: need http://HOST[:PORT][/PATH] or https://...",
        ),
        (
            with(&["--upstream-url", "https://user:pw@host/v1"]),
            2,
            "a query, a fragment or user info is not taken (a key goes in --api-key-env)",
        ),
        (
            with(&["--replay", "x", "--api-key-env", "K"]),
            2,
            "--api-key-env belongs to --upstream-url: a replay calls nothing",
        ),
        (
            with(&["--upstream-url", "http://127.0.0.1:1", "--api-key-env", "OM_RELAY_UNSET_VAR"]),
            2,
            "--api-key-env gives it the upstream's key and no token is asked for",
        ),
        (
            with(&[
                "--upstream-url",
                "http://127.0.0.1:1",
                "--unauthenticated-listen",
                "--api-key-env",
                "OM_RELAY_UNSET_VAR",
            ]),
            1,
            "--api-key-env: no variable of the name given is set",
        ),
        (
            vec!["relay", "--upstream-url", "http://127.0.0.1:1", "--upstream-model", "m", "--run-dir", dir],
            2,
            "relay needs --context-window TOKENS (the positions the upstream takes; it is not guessed)",
        ),
        (vec!["relay-verify"], 2, "relay-verify needs DIR (a relay record)"),
        (
            vec!["relay-report", dir, "--recall-store", "s.bin"],
            2,
            "--recall-store needs --tokenizer-dir DIR",
        ),
    ] {
        let (got, _, err) = run_cli(&args);
        assert_eq!(got, code, "{args:?}: {err}");
        assert!(err.contains(message), "{args:?}: {err}");
    }

    // A value that is a key, not a variable's name, is refused and not echoed.
    let secret = "sk-live.abc/123+xyz";
    let (code, out, err) = run_cli(&with(&[
        "--upstream-url",
        "http://127.0.0.1:1",
        "--api-key-env",
        secret,
    ]));
    assert_eq!(code, 2);
    assert!(
        err.contains("need the NAME of an environment variable"),
        "{err}"
    );
    assert!(!err.contains(secret) && !out.contains(secret), "{err}");

    // A URL that carries a credential is refused, and not said back.
    for url in [
        "https://user:pw-9f3a@host/v1",
        "https://user:pw-9f3a/v1",
        "https://user:pw-9f3a:443/v1",
        "ftp://user:pw-9f3a@host/v1",
        "https://host/v1?key=pw-9f3a",
    ] {
        let mut args = vec!["relay", "--upstream-url", url];
        args.extend_from_slice(&base);
        let (code, out, err) = run_env(&args, &[]);
        assert_eq!(code, Some(2), "{err}");
        assert!(err.contains("--upstream-url (not shown): "), "{err}");
        assert!(
            !err.contains("pw-9f3a") && !out.contains("pw-9f3a"),
            "{err}"
        );
    }

    // A path or a key no request can carry is refused here, not at each
    // exchange, and before the record is made.
    for path in ["a b", "\u{e9}", "{a}", "a|b", "a%2", "a%zz", "a\"", "[a]"] {
        let url = format!("http://127.0.0.1:1/{path}");
        let mut args = vec!["relay", "--upstream-url", &url];
        args.extend_from_slice(&base);
        let (code, _, err) = run_env(&args, &[]);
        assert_eq!(code, Some(2), "{path}: {err}");
        assert!(
            err.contains("the path holds a character a URL cannot"),
            "{path}: {err}"
        );
    }
    // The control: every character a path can hold.
    let whole = "/v1/A-z.0_~!$&'()*+,;=:%2F";
    let url = relay::UpstreamUrl::parse(&format!("http://127.0.0.1:1{whole}")).unwrap();
    assert_eq!(url.prefix, whole);

    // A URL whose flag was forgotten is not said back either.
    let mut args = vec!["relay", "https://user:pw-9f3a@host/v1"];
    args.extend_from_slice(&base);
    let (code, out, err) = run_env(&args, &[]);
    assert_eq!(code, Some(2), "{err}");
    assert!(err.contains("relay: unknown argument (not shown"), "{err}");
    assert!(
        !err.contains("pw-9f3a") && !out.contains("pw-9f3a"),
        "{err}"
    );
    let args = with(&[
        "--upstream-url",
        "http://127.0.0.1:1",
        "--api-key-env",
        "OM_RELAY_TEST_KEY",
        "--unauthenticated-listen",
    ]);
    let (code, _, err) = run_env(&args, &[("OM_RELAY_TEST_KEY", "pw-9f3a\nx: y")]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("the upstream key: it holds a byte a header cannot carry"),
        "{err}"
    );
    assert!(!err.contains("pw-9f3a"), "{err}");
    assert_eq!(std::fs::read_dir(&run.0).unwrap().count(), 0);

    // An https upstream needs the feature, and the refusal names the build.
    // (A build with the feature starts and listens, so there is nothing to
    // refuse; its transport is the hand-run test at the end of this file.)
    #[cfg(not(feature = "upstream-tls"))]
    {
        let (code, _, err) = run_cli(&with(&["--upstream-url", "https://api.example.invalid/v1"]));
        assert_eq!(code, 1);
        assert!(
            err.contains("an https upstream needs a build with the cargo feature upstream-tls"),
            "{err}"
        );
        // The refusal came before the record: the directory is still empty.
        assert_eq!(std::fs::read_dir(&run.0).unwrap().count(), 0);
    }

    // A token is not sent in the clear to another machine.
    let args = with(&[
        "--upstream-url",
        "http://api.example.invalid/v1",
        "--api-key-env",
        "OM_RELAY_TEST_KEY",
        "--unauthenticated-listen",
    ]);
    let (code, _, err) = run_env(&args, &[("OM_RELAY_TEST_KEY", KEY)]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains(
            "a bearer token is not sent over plain http to a host that is not this machine"
        ),
        "{err}"
    );
    assert!(!err.contains(KEY));

    // Nor to a name that usually means this machine: `localhost` is resolved
    // when the connection is made, and a hosts file or a resolver can point
    // it elsewhere (review N-135-1). Only a written loopback address counts.
    let args = with(&[
        "--upstream-url",
        "http://localhost:9/v1",
        "--api-key-env",
        "OM_RELAY_TEST_KEY",
        "--unauthenticated-listen",
    ]);
    let (code, _, err) = run_env(&args, &[("OM_RELAY_TEST_KEY", KEY)]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("write this machine as 127.0.0.1")
            && err.contains("localhost included, is resolved and is not trusted"),
        "{err}"
    );
    assert!(!err.contains(KEY));
    // Refused before the record: nothing was written.
    assert_eq!(std::fs::read_dir(&run.0).unwrap().count(), 0);

    // A directory that holds anything is not written over.
    std::fs::write(run.0.join("kept.txt"), "kept").unwrap();
    let (code, _, err) = run_cli(&with(&["--upstream-url", "http://127.0.0.1:1"]));
    assert_eq!(code, 1);
    assert!(
        err.contains("not empty; a record is written to a new or empty directory"),
        "{err}"
    );

    // HARDEN-1 review, SE-3: a link at the record's name is refused, and
    // nothing is written where it points.
    #[cfg(unix)]
    {
        let far = Dir::new("relay-link-far");
        let link = far.0.with_extension("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&far.0, &link).unwrap();
        let linked = link.display().to_string();
        let mut args = with(&["--upstream-url", "http://127.0.0.1:1"]);
        let at = args.iter().position(|a| *a == "--run-dir").unwrap() + 1;
        args[at] = &linked;
        let (code, _, err) = run_cli(&args);
        assert_eq!(code, 1);
        assert!(err.contains("the name is a link"), "{err}");
        assert_eq!(std::fs::read_dir(&far.0).unwrap().count(), 0);
        std::fs::remove_file(&link).unwrap();
    }
}

#[test]
fn an_exchange_that_cannot_be_recorded_is_not_answered() {
    let upstream = Upstream::start(vec![Reply::Json(200, completion("four", 11, 1))]);
    let run = Dir::new("relay-unrecorded");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    // The record loses its folder while the server runs.
    std::fs::remove_dir_all(run.0.join("exchanges")).unwrap();
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", r#"{"messages":[]}"#);
    assert_eq!(status, "HTTP/1.1 500 Internal Server Error");
    let answer: serde_json::Value = serde_json::from_str(&answer).unwrap();
    assert_eq!(answer["error"]["code"], "relay_record");
    // The upstream was called and did answer; the client was not given what
    // the record does not hold.
    assert_eq!(upstream.requests().len(), 1);
    assert!(!answer.to_string().contains("four"), "{answer}");
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    assert!(
        lines
            .iter()
            .any(|l| l.contains("relay record: exchanges=0 ")),
        "{lines:#?}"
    );
}

#[test]
fn the_report_reads_the_record_through_this_servers_own_edge_and_lane_r() {
    use om_torus::recall_store::{Rule, Store, CARD_PARAMS};
    // The small vocabulary of `common`: bytes, "ab" 256, "abc" 257, "aa" 258,
    // "<x>" 259. A user turn is "<x>u:" content ";", the generation prompt is
    // "<x>a:", an assistant turn after a query is "<x>A:|" content ";".
    let ask_1 = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":4}"#;
    let ask_2 = r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"ab"},{"role":"user","content":"aa"}],"temperature":0,"max_tokens":4}"#;
    // A request the small template has no layout for (it declares no tools).
    let ask_3 = r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":1,"tools":[{"type":"function","function":{"name":"f"}}]}"#;
    let upstream = Upstream::start(vec![
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("abcabaa", 19, 3)),
        Reply::Json(200, tool_call("f", "{}")),
    ]);
    let run = Dir::new("relay-report");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for ask in [ask_1, ask_2, ask_3] {
        let (status, _, _) = http(addr, "POST", "/v1/chat/completions", ask);
        assert_eq!(status, "HTTP/1.1 200 OK");
    }
    assert_eq!(srv.terminate().0, 0);

    let edge = text_edge();
    // Prompt 1 is [259 u : 257 ; 259 a :], 8 ids. Prompt 2 is
    // [259 u : 257 ; 259 a : 256 ; 259 u : 258 ; 259 a :], 18 ids: prompt 1
    // whole (its generation prompt opens the assistant turn that followed),
    // then the reply, the next user turn and the generation prompt. So a
    // cache holding request 1 held 8 of request 2's 18.
    // The store holds one earlier session in which "abcabaa" (257 256 258)
    // followed the generation prompt.
    let (x, u, a, colon, semi) = (
        259,
        u32::from(b'u'),
        u32::from(b'a'),
        u32::from(b':'),
        u32::from(b';'),
    );
    let session = vec![x, u, colon, 258, semi, x, a, colon, 257, 256, 258, semi];
    let store = Store::build(CARD_PARAMS, &[session]).unwrap();
    let limits = om_server::ServerConfig::default();
    let text = report(
        &run.0,
        &Inputs {
            text: Some(&edge),
            recall: Some((&store, Rule::Freq)),
            harness_run: None,
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
        },
    )
    .unwrap();
    println!("{text}");
    for line in [
        "  exchanges: 3\n",
        "  by status: 200 3\n",
        "  faults: none\n",
        "  finish reasons: stop 2, tool_calls 1\n",
        "  tool calls by name: f 1\n",
        "  upstream's stated usage (3 replies state one): prompt_tokens 34, completion_tokens 7, cached prompt tokens 0\n",
        "  prepared: 2 of 3; refused by reason: \"transduce.chat: the chat template build does not implement a tool list\" 1\n",
        "  prompt tokens, prepared requests in order: 8 18\n",
        "  prompt tokens: min 8 / median 8 / p90 8 / max 18 (n=2)\n",
        "  requests after the first that hold an earlier request's whole context as their prefix: 1 of 1\n",
        "  requests that rewrite earlier context (exchange: tokens kept of the context of the prepared request before it): none\n",
        "  requests that keep an earlier context whole and do not go on with its generation prompt (exchange: tokens kept of the generation prompt): none\n",
        "  prefix an earlier request already held: 8 of 18 prompt tokens after the first request (0.4444)\n",
        "  replies walked: 2; replies whose text the tokenizer refused: 0\n",
        // Reply 1 is [256]: the store drafts [257 256 258 ;] after "<x>a:",
        // none accepted, one step. Reply 2 is [257 256 258]: the same draft,
        // three accepted, one step. 4 tokens in 2 steps; 3 of 8 drafted.
        "  reply tokens 4, steps 2, tokens per step 2.0000; drafted 8, accepted 3 (precision 0.3750)\n",
    ] {
        assert!(text.contains(line), "no line {line:?} in:\n{text}");
    }
    // The same record, the same report: nothing in it is measured.
    let again = report(
        &run.0,
        &Inputs {
            text: Some(&edge),
            recall: Some((&store, Rule::Freq)),
            harness_run: None,
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
        },
    )
    .unwrap();
    let strip = |t: &str| -> String {
        t.lines()
            .filter(|l| !l.contains("upstream_ms"))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(strip(&text), strip(&again));
}

/// A request that does not begin with the prompt before it is named, with how
/// much of that prompt it keeps: the report has to say which exchange broke a
/// prefix cache and where, or the count alone sends a reader to a debugger.
#[test]
fn the_report_names_the_request_that_rewrites_earlier_context() {
    // Prompt 1 is "<x>u:abc;<x>a:" = [259 u : 257 ; 259 a :], 8 ids, of which
    // the last 3 are the generation prompt and the first 5 the context.
    // Prompt 2 is "<x>u:ab;<x>a:" = [259 u : 256 ; 259 a :], 8 ids, and shares
    // only [259 u :] with prompt 1: 3 of its 5 context ids. Prompt 3 extends
    // prompt 2 by its reply and a second user turn, so it is not named.
    let ask_1 = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":4}"#;
    let ask_2 = r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":4}"#;
    let ask_3 = r#"{"messages":[{"role":"user","content":"ab"},{"role":"assistant","content":"ab"},{"role":"user","content":"aa"}],"temperature":0,"max_tokens":4}"#;
    let upstream = Upstream::start(vec![
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("ab", 18, 1)),
    ]);
    let run = Dir::new("relay-report-break");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for ask in [ask_1, ask_2, ask_3] {
        let (status, _, _) = http(addr, "POST", "/v1/chat/completions", ask);
        assert_eq!(status, "HTTP/1.1 200 OK");
    }
    assert_eq!(srv.terminate().0, 0);
    let edge = text_edge();
    let limits = om_server::ServerConfig::default();
    let text = report(
        &run.0,
        &Inputs {
            text: Some(&edge),
            recall: None,
            harness_run: None,
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
        },
    )
    .unwrap();
    println!("{text}");
    for line in [
        "  prepared: 3 of 3; refused by reason: none\n",
        "  prompt tokens, prepared requests in order: 8 8 18\n",
        "  requests after the first that hold an earlier request's whole context as their prefix: 1 of 2\n",
        "  requests that rewrite earlier context (exchange: tokens kept of the context of the prepared request before it): 2: 3 of 5\n",
        "  requests that keep an earlier context whole and do not go on with its generation prompt (exchange: tokens kept of the generation prompt): none\n",
        // 3 held by request 2, 8 by request 3, of 8 + 18.
        "  prefix an earlier request already held: 11 of 26 prompt tokens after the first request (0.4231)\n",
    ] {
        assert!(text.contains(line), "no line {line:?} in:\n{text}");
    }
}

/// Packet HAR-LATE: a rewrite whose request offers other tools than the
/// request before it is marked with that cause. The test template renders
/// no tool list, so the two requests differ in `tools` by an empty list
/// against none: what the mark compares is the request's `tools` value.
#[test]
fn a_rewrite_whose_tool_list_changed_is_marked() {
    let ask_1 = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":4}"#;
    let ask_2 = r#"{"messages":[{"role":"user","content":"ab"}],"tools":[],"temperature":0,"max_tokens":4}"#;
    let ask_3 =
        r#"{"messages":[{"role":"user","content":"a"}],"tools":[],"temperature":0,"max_tokens":4}"#;
    let upstream = Upstream::start(vec![
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("ab", 8, 1)),
    ]);
    let run = Dir::new("relay-report-tools");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for ask in [ask_1, ask_2, ask_3] {
        let (status, _, _) = http(addr, "POST", "/v1/chat/completions", ask);
        assert_eq!(status, "HTTP/1.1 200 OK");
    }
    assert_eq!(srv.terminate().0, 0);
    let edge = text_edge();
    let limits = om_server::ServerConfig::default();
    let text = report(
        &run.0,
        &Inputs {
            text: Some(&edge),
            recall: None,
            harness_run: None,
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
        },
    )
    .unwrap();
    println!("{text}");
    // Request 2 rewrites request 1's context and offers another tool list;
    // request 3 rewrites request 2's with the same list, and is not marked.
    let line = "  requests that rewrite earlier context (exchange: tokens kept of the context of the prepared request before it): 2: 3 of 5 (tool list changed), 3: 3 of 5\n";
    assert!(text.contains(line), "no line {line:?} in:\n{text}");
}

/// Card 4.9 a (finding F-L8 of the re-run): the generation prompt is the
/// server opening the reply, not context the client sent. A later request
/// that keeps every earlier message and puts something else where the
/// generation prompt stood (the reply's own reasoning block, or the next user
/// turn after a call nobody answered) rewrites nothing, and is listed apart
/// from the requests that do.
#[test]
fn a_request_that_leaves_only_the_generation_prompt_is_not_a_rewrite() {
    // Prompt 1 is "<x>u:abc;<x>a:" = [259 u : 257 ; 259 a :]: context 5 ids,
    // generation prompt [259 a :]. Request 2 follows with no reply between
    // (the call was abandoned): "<x>u:abc;<x>u:aa;<x>a:" keeps the 5 context
    // ids and [259] of the generation prompt, then goes on with a user turn.
    // Request 3 changes the first message: 3 of request 2's 10 context ids.
    let ask_1 = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":4}"#;
    let ask_2 = r#"{"messages":[{"role":"user","content":"abc"},{"role":"user","content":"aa"}],"temperature":0,"max_tokens":4}"#;
    let ask_3 = r#"{"messages":[{"role":"user","content":"ab"},{"role":"user","content":"aa"}],"temperature":0,"max_tokens":4}"#;
    let upstream = Upstream::start(vec![
        Reply::Json(200, completion("ab", 8, 1)),
        Reply::Json(200, completion("ab", 13, 1)),
        Reply::Json(200, completion("ab", 13, 1)),
    ]);
    let run = Dir::new("relay-report-generation-prompt");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for ask in [ask_1, ask_2, ask_3] {
        let (status, _, _) = http(addr, "POST", "/v1/chat/completions", ask);
        assert_eq!(status, "HTTP/1.1 200 OK");
    }
    assert_eq!(srv.terminate().0, 0);
    let edge = text_edge();
    let limits = om_server::ServerConfig::default();
    let text = report(
        &run.0,
        &Inputs {
            text: Some(&edge),
            recall: None,
            harness_run: None,
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
        },
    )
    .unwrap();
    println!("{text}");
    for line in [
        "  prepared: 3 of 3; refused by reason: none\n",
        "  prompt tokens, prepared requests in order: 8 13 13\n",
        "  requests after the first that hold an earlier request's whole context as their prefix: 1 of 2\n",
        "  requests that rewrite earlier context (exchange: tokens kept of the context of the prepared request before it): 3: 3 of 10\n",
        "  requests that keep an earlier context whole and do not go on with its generation prompt (exchange: tokens kept of the generation prompt): 2: 1 of 3\n",
        // A cache holds the generation prompt's tokens too: 6 of request 1's
        // 8 by request 2, 3 by request 3, of 13 + 13.
        "  prefix an earlier request already held: 9 of 26 prompt tokens after the first request (0.3462)\n",
    ] {
        assert!(text.contains(line), "no line {line:?} in:\n{text}");
    }
}

/// The groups of the first hello on this connection, by their registered
/// numbers (RFC 8446, 4.2.7), in the order offered.
#[cfg(feature = "upstream-tls")]
fn groups_of_hello(s: &mut std::net::TcpStream) -> Vec<u16> {
    let two = |b: &[u8], at: usize| usize::from(u16::from_be_bytes([b[at], b[at + 1]]));
    // Record headers taken off, until the handshake message is whole.
    let mut hello = Vec::new();
    while hello.len() < 4 || hello.len() < 4 + two(&hello, 2) {
        let mut head = [0u8; 5];
        s.read_exact(&mut head).unwrap();
        assert_eq!(head[0], 22, "a handshake record");
        let mut part = vec![0u8; two(&head, 3)];
        s.read_exact(&mut part).unwrap();
        hello.extend_from_slice(&part);
    }
    assert_eq!(hello[0], 1, "a client hello");
    // Type and length, version and random; then three lists to step over.
    let mut at = 4 + 2 + 32;
    at += 1 + usize::from(hello[at]);
    at += 2 + two(&hello, at);
    at += 1 + usize::from(hello[at]);
    let end = at + 2 + two(&hello, at);
    at += 2;
    while at < end {
        let (kind, len) = (two(&hello, at), two(&hello, at + 2));
        at += 4;
        if kind == 10 {
            return hello[at + 2..at + len]
                .chunks(2)
                .map(|g| u16::from_be_bytes([g[0], g[1]]))
                .collect();
        }
        at += len;
    }
    panic!("the hello names no groups");
}

/// What the relay sends, read off a loopback listener: the pair with a
/// lattice key stands first (X25519MLKEM768, 0x11ec), so a server that has it
/// uses it, and the curves follow for one that has not.
#[cfg(feature = "upstream-tls")]
#[test]
fn the_relay_s_tls_hello_offers_the_post_quantum_pair_first() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("https://{}/v1", listener.local_addr().unwrap());
    let hello = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        groups_of_hello(&mut s)
    });
    let run = Dir::new("relay-hello");
    let args = [
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--upstream-url",
        &base,
        "--upstream-model",
        "up-model",
        "--context-window",
        "4096",
        "--run-dir",
        run.0.to_str().unwrap(),
    ];
    // Whatever proxy this machine uses is not asked for a loopback address.
    let mut srv = Server::start_env(&args, &[("NO_PROXY", "127.0.0.1")]);
    let addr = listen_addr(&srv.wait_for("listening on"));
    let (status, _, body) = http(addr, "POST", "/v1/chat/completions", r#"{"messages":[]}"#);
    assert_eq!(status, "HTTP/1.1 502 Bad Gateway", "{body}");
    assert!(body.contains(r#""code":"upstream_tls""#), "{body}");
    assert_eq!(hello.join().unwrap(), [0x11ec, 0x0018, 0x001d, 0x0017]);
    assert_eq!(srv.terminate().0, 0);
}

/// The TLS transport against a real HTTPS host: the proxy tunnel (when
/// `HTTPS_PROXY` is set), the platform's trust roots (`SSL_CERT_FILE` is
/// honoured) and one request read whole. Nothing on a build machine is an
/// API model, so this is run by hand where the network allows a host:
///
/// ```text
/// OM_RELAY_TLS_URL=https://HOST OM_RELAY_TLS_PATH=/path \
///   cargo test -p om-server --features upstream-tls --test relay -- --ignored tls_transport
/// ```
///
/// With either variable unset it panics, naming both: an ignored test that
/// runs and quietly passes without a host would be a lie about what was
/// tested.
#[cfg(feature = "upstream-tls")]
#[test]
#[ignore = "needs the network: set OM_RELAY_TLS_URL and OM_RELAY_TLS_PATH"]
fn the_tls_transport_reads_a_real_https_host() {
    let get = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let (Some(url), Some(path)) = (get("OM_RELAY_TLS_URL"), get("OM_RELAY_TLS_PATH")) else {
        panic!(
            "this test needs a real HTTPS host: set OM_RELAY_TLS_URL (for example \
             https://HOST) and OM_RELAY_TLS_PATH (a path that answers GET with 200)"
        );
    };
    let url = relay::UpstreamUrl::parse(&url).unwrap();
    assert!(url.tls, "OM_RELAY_TLS_URL is not https");
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let answer = rt
        .block_on(async {
            tokio::time::timeout(
                Duration::from_secs(60),
                relay::request(&url, "GET", &path, None, Vec::new()),
            )
            .await
        })
        .expect("an answer within 60 s")
        .unwrap_or_else(|f| panic!("{}: {}", f.word(), f.message()));
    println!(
        "tls_transport: {}{path} -> status {} content_type {:?} bytes {}",
        url.display(),
        answer.status,
        answer.content_type,
        answer.body.len()
    );
    assert_eq!(answer.status, 200);
    assert!(!answer.body.is_empty());
}

/// `POST /v1/chat/completions` with this `Authorization` value, if any;
/// status and body.
fn ask_as(addr: SocketAddr, credential: Option<&str>, body: &str) -> (String, String) {
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
    let auth = credential.map_or(String::new(), |c| format!("Authorization: Bearer {c}\r\n"));
    write!(
        s,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\n{auth}Connection: close\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (head, body) = raw.split_once("\r\n\r\n").expect("a response");
    (head[9..12].to_string(), body.to_string())
}

/// Packet SEC-1. A relay behind a token calls nobody and records no exchange
/// for a caller without it, and the caller's token stays here: the upstream
/// is shown the operator's key and never the client's.
#[test]
fn auth_on_a_relay_refuses_before_any_upstream_call_and_forwards_no_credential() {
    const TOKEN: &str = "clients-token-0123456789abcdef0123456789";
    let upstream = Upstream::start(vec![Reply::Json(200, completion("four", 11, 1))]);
    let dir = Dir::new("relay-auth");
    let (run, log) = (dir.file("run"), dir.file("auth.log"));
    let who = principals_file(&dir.file("who"), &[("operator", "harness", TOKEN)]);
    let base = upstream.base();
    let args = |run: &Path, log: &Path, key: &str| -> Vec<String> {
        [
            "relay",
            "--listen",
            "127.0.0.1:0",
            "--upstream-url",
            &base,
            "--upstream-model",
            "up-model",
            "--context-window",
            "4096",
            "--run-dir",
            run.to_str().unwrap(),
            "--api-key-env",
            key,
            "--principals",
            who.to_str().unwrap(),
            "--auth-log",
            log.to_str().unwrap(),
        ]
        .map(String::from)
        .to_vec()
    };
    let env = [("OM_RELAY_TEST_KEY", KEY)];
    let given = args(&run, &log, "OM_RELAY_TEST_KEY");
    let given: Vec<&str> = given.iter().map(String::as_str).collect();
    let mut srv = Server::start_env(&given, &env);
    let addr = listen_addr(&srv.wait_for("listening on"));

    let ask = r#"{"messages":[{"role":"user","content":"two plus two"}]}"#;
    // No credential, a wrong one, and the upstream's own key.
    for credential in [None, Some("nobody"), Some(KEY)] {
        let (status, body) = ask_as(addr, credential, ask);
        assert_eq!(status, "401", "{credential:?}: {body}");
    }
    assert!(upstream.requests().is_empty(), "an upstream call was made");
    let (status, body) = ask_as(addr, Some(TOKEN), ask);
    assert_eq!(status, "200", "{body}");
    let sent = upstream.requests();
    assert_eq!(sent.len(), 1);
    let sent = String::from_utf8_lossy(&sent[0]).to_string();
    assert!(!sent.contains(TOKEN), "{sent}");
    let shown: Vec<String> = sent
        .lines()
        .map(str::to_ascii_lowercase)
        .filter(|l| l.starts_with("authorization:"))
        .collect();
    assert_eq!(shown, [format!("authorization: bearer {KEY}")]);

    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    for words in ["relay record: exchanges=1 ", "auth: 4 decisions, head "] {
        assert!(lines.iter().any(|l| l.contains(words)), "{lines:#?}");
    }
    // Nothing was refused too fast to record, so nothing is said of it.
    let spared = "more requests with no right credential";
    assert!(!lines.iter().any(|l| l.contains(spared)), "{lines:#?}");
    // Neither secret is in any file: the record, the log or its head.
    let mut files = Vec::new();
    every_file(&dir.0, &mut files);
    assert!(files.len() >= 5, "{files:?}");
    for f in files {
        let bytes = std::fs::read(&f).unwrap();
        for secret in [TOKEN, KEY] {
            let found = bytes.windows(secret.len()).any(|w| w == secret.as_bytes());
            assert!(!found, "{}", f.display());
        }
    }

    // The key is a principal's token: that client would hold the key.
    let (run, log) = (dir.file("run-2"), dir.file("auth-2.log"));
    let given = args(&run, &log, "OM_RELAY_TEST_KEY");
    let given: Vec<&str> = given.iter().map(String::as_str).collect();
    let (got, _, err) = run_env(&given, &[("OM_RELAY_TEST_KEY", TOKEN)]);
    assert_eq!(got, Some(1), "{err}");
    let words = "the token of the principal harness is the value of --api-key-env";
    assert!(err.contains(words) && !err.contains(TOKEN), "{err}");
    assert!(!run.exists(), "refused before the record was opened");
}

/// Packet XPORT-1: a body whose length nobody declared is set aside whole
/// (8 MiB) and, once read, holds what it is. Eight of them would be the whole
/// budget for as long as the upstream is silent.
#[test]
fn a_waiting_exchange_holds_its_body_s_bytes_and_no_more_of_the_budget() {
    let ask = r#"{"messages":[{"role":"user","content":"nobody answers this"}]}"#;
    let upstream = Upstream::start(vec![Reply::Stall(Duration::from_secs(20))]);
    let run = Dir::new("relay-body-budget");
    let (srv, addr) = live(&upstream, &run.0, &["--timeout-seconds", "30"]);
    let mut waiting = Vec::new();
    for _ in 0..9 {
        let mut client = std::net::TcpStream::connect(addr).unwrap();
        write!(
            client,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{ask}\r\n0\r\n\r\n",
            ask.len()
        )
        .unwrap();
        waiting.push(client);
        // Its body is read before the next one asks for a share.
        std::thread::sleep(Duration::from_millis(100));
    }
    // An answer now would be the refusal: the upstream has said nothing.
    for client in &mut waiting {
        client
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        let mut buf = [0u8; 256];
        if let Ok(n) = client.read(&mut buf) {
            panic!("answered: {}", String::from_utf8_lossy(&buf[..n]));
        }
    }
    drop(waiting);
    assert_eq!(srv.terminate().0, 0);
}

const ASK: &str = r#"{"messages":[]}"#;

fn one_reply_each(n: usize) -> Upstream {
    Upstream::start(
        (0..n)
            .map(|_| Reply::Json(200, completion("four", 11, 1)))
            .collect(),
    )
}

/// `/dev/full` in the log's place stands for a disk that refuses the write.
/// Once the record takes no more, no further upstream call is made, which may
/// cost money, the health answer says so, and no answer names the record's
/// folder.
#[cfg(target_os = "linux")]
#[test]
fn a_record_that_takes_no_more_stops_the_upstream_calls_and_the_health_answer() {
    let upstream = one_reply_each(3);
    let run = Dir::new("relay-closed");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    let ask = || http(addr, "POST", "/v1/chat/completions", ASK);
    assert_eq!(ask().0, "HTTP/1.1 200 OK");
    assert_eq!(http(addr, "GET", "/healthz", "").0, "HTTP/1.1 200 OK");
    std::fs::remove_file(run.0.join("relay.log")).unwrap();
    std::os::unix::fs::symlink("/dev/full", run.0.join("relay.log")).unwrap();
    let refused = [ask(), ask()];
    for (status, _, answer) in &refused {
        assert_eq!(status, "HTTP/1.1 500 Internal Server Error", "{answer}");
    }
    assert_eq!(upstream.requests().len(), 2);
    let (status, _, said) = http(addr, "GET", "/healthz", "");
    assert_eq!(status, "HTTP/1.1 503 Service Unavailable", "{said}");
    assert!(said.starts_with("record closed"), "{said}");
    for (_, _, answer) in &refused {
        assert!(!answer.contains(run.0.to_str().unwrap()), "{answer}");
    }
    assert_eq!(srv.terminate().0, 0);
}

/// A log that lost its last newline is not whole: verify refuses it, and a
/// relay does not put its next line on the end of the one before.
#[test]
fn a_log_changed_under_the_relay_is_not_written_after() {
    let upstream = one_reply_each(2);
    let run = Dir::new("relay-no-end");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    assert_eq!(
        http(addr, "POST", "/v1/chat/completions", ASK).0,
        "HTTP/1.1 200 OK"
    );
    let log = run.0.join("relay.log");
    let mut bytes = std::fs::read(&log).unwrap();
    assert_eq!(bytes.pop(), Some(b'\n'));
    std::fs::write(&log, &bytes).unwrap();
    let cut = relay::verify(&run.0).map(|v| v.exchanges.len());
    let (status, _, _) = http(addr, "POST", "/v1/chat/completions", ASK);
    assert_eq!(status, "HTTP/1.1 500 Internal Server Error");
    assert_eq!(std::fs::read(&log).unwrap(), bytes);
    assert!(cut.is_err(), "{cut:?}");
    assert_eq!(srv.terminate().0, 0);
}

/// The exchange is recorded before its duration is written, so a duration
/// that cannot be written is a warning. A verify reads a record without the
/// file, and not one whose file cannot be read.
#[test]
fn a_duration_that_cannot_be_written_does_not_fail_a_recorded_exchange() {
    let upstream = one_reply_each(1);
    let run = Dir::new("relay-no-timing");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    let timings = run.0.join("timings.log");
    std::fs::create_dir(&timings).unwrap();
    let (status, _, answer) = http(addr, "POST", "/v1/chat/completions", ASK);
    assert_eq!(status, "HTTP/1.1 200 OK", "{answer}");
    assert_eq!(srv.terminate().0, 0);
    let said = relay::verify(&run.0).map(|v| v.exchanges.len());
    assert!(
        said.as_ref().is_err_and(|e| e.contains("timings.log")),
        "{said:?}"
    );
    std::fs::remove_dir(&timings).unwrap();
    assert_eq!(relay::verify(&run.0).unwrap().exchanges.len(), 1);
}

/// What a crash between the steps of one exchange leaves: the files, then the
/// line, then the head. Each state is read or refused by name. A relay never
/// starts on an earlier record, so verify is what meets these.
#[test]
fn a_crash_between_the_steps_of_an_exchange_is_read_or_named_by_verify() {
    let upstream = one_reply_each(2);
    let run = Dir::new("relay-crash");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for _ in 0..2 {
        assert_eq!(
            http(addr, "POST", "/v1/chat/completions", ASK).0,
            "HTTP/1.1 200 OK"
        );
    }
    assert_eq!(srv.terminate().0, 0);
    let at = |f: &str| run.0.join(f);
    let log = std::fs::read_to_string(at("relay.log")).unwrap();
    let lines: Vec<&str> = log.split_inclusive('\n').collect();
    let head_before_the_last = lines[1].rsplit_once("chain=").unwrap().1;
    let verified = || relay::verify(&run.0).map(|v| v.exchanges.len());

    // The second exchange's files are there, its line is not yet.
    let head = std::fs::read(at("relay.head")).unwrap();
    std::fs::write(at("relay.log"), lines[..2].concat()).unwrap();
    std::fs::write(at("relay.head"), head_before_the_last).unwrap();
    std::fs::write(at("relay.head.tmp"), &head).unwrap();
    assert_eq!(verified(), Ok(1));
    // Part of the line.
    std::fs::write(at("relay.log"), &log[..log.len() - 9]).unwrap();
    assert!(verified().is_err_and(|e| e.starts_with("relay.log")));
    // The whole line, the head of the one before.
    std::fs::write(at("relay.log"), &log).unwrap();
    assert!(verified().is_err_and(|e| e.starts_with("relay.head is not")));
    // The new head in place.
    std::fs::write(at("relay.head"), &head).unwrap();
    assert_eq!(verified(), Ok(2));
}

/// One record, and what each reader of it prints: the report, the drafting
/// walk and the load on an engine. Its exchanges are a reply, a longer reply
/// to the same context, a call, a body that is no chat completion, a refusal
/// of the upstream and a request this template cannot render.
#[test]
fn the_readers_of_one_record_print_these() {
    use om_torus::recall_store::{Pieces, Rule, Store, CARD_PARAMS};
    let ask = |messages: &str| {
        format!(r#"{{"model":"up-model","messages":[{messages}],"temperature":0,"max_tokens":64}}"#)
    };
    let user = |c: &str| format!(r#"{{"role":"user","content":"{c}"}}"#);
    let long = "xyzxyzxyzxyzxyzxyzxyzxyzxyzxyzxyzq";
    let asks = [
        ask(&user("abc")),
        ask(&format!(
            r#"{},{{"role":"assistant","content":"ab"}},{}"#,
            user("abc"),
            user("aa")
        )),
        ask(&user("b")),
        ask(&user("bb")),
        ask(&user("c")),
        ask(&user("ab")).replace(
            r#""temperature":0"#,
            r#""tools":[{"type":"function","function":{"name":"f"}}],"temperature":0"#,
        ),
    ];
    let usage = |text: &str| {
        completion(text, 10, 2).replace(
            r#""total_tokens":12"#,
            r#""total_tokens":12,"prompt_tokens_details":{"cached_tokens":4}"#,
        )
    };
    let upstream = Upstream::start(vec![
        Reply::Json(200, usage(long)),
        Reply::Json(200, usage("xyzxyzxyzxyzxyz")),
        Reply::Json(200, tool_call("f", "{}")),
        Reply::Json(200, "{}".into()),
        Reply::Json(429, "{}".into()),
        Reply::Json(200, completion("ab", 8, 1)),
    ]);
    let run = Dir::new("relay-readers");
    let (srv, addr) = live(&upstream, &run.0, &[]);
    for ask in &asks {
        http(addr, "POST", "/v1/chat/completions", ask);
    }
    assert_eq!(srv.terminate().0, 0);

    // A harness run of two requests, one of them in the record.
    let harness = Dir::new("relay-readers-harness");
    std::fs::create_dir(harness.file("transcript")).unwrap();
    std::fs::write(harness.file("transcript/1-request.json"), &asks[0]).unwrap();
    std::fs::write(harness.file("transcript/2-request.json"), "{}").unwrap();
    std::fs::write(harness.file("run.txt"), "one\ntwo\n").unwrap();

    let edge = om_server::TextEdge::new(
        om_transduce::compile(&vocabulary()).unwrap(),
        tool_template(),
        vec![259],
    )
    // A served name: the report asks its own edge without the upstream's.
    .named("served");
    // A template that does not render the reply after its prompt says where.
    let reply = serde_json::json!({"role": "assistant", "content": long});
    let e = text_edge()
        .forced_reply(asks[0].as_bytes(), &reply)
        .unwrap_err();
    assert!(e.to_string().contains("first_difference=6)"), "{e}");
    let program = edge.program();
    let ids = |s: &str| program.ingress(s.as_bytes()).unwrap().ids;
    let session = ids(&format!("a:{long}"));
    let pieces = Pieces::from_fn(program.id_count(), |id| program.bytes_of(id)).unwrap();
    let store = Store::build_named(CARD_PARAMS, &[session], pieces, vec![[5; 32]]).unwrap();
    let limits = om_server::ServerConfig::default();
    let inputs = |rule, harness_run| Inputs {
        text: Some(&edge),
        recall: Some((&store, rule)),
        harness_run,
        max_prompt_tokens: limits.max_prompt_tokens,
        max_new_tokens: limits.max_new_tokens,
    };
    // What names this run (its head, its folders, its times) is left out.
    let steady = |text: String| -> String {
        let lines = text.lines().filter(|l| {
            ![
                "relay record",
                "  verified:",
                "  mode=",
                "  upstream_ms",
                "record head",
                "relay-load ",
                "harness run",
            ]
            .iter()
            .any(|p| l.starts_with(p))
        });
        lines.map(|l| format!("{l}\n")).collect()
    };
    let with_harness = steady(report(&run.0, &inputs(Rule::Freq, Some(&harness.0))).unwrap());
    let scoped = steady(report(&run.0, &inputs(Rule::Scope, None)).unwrap());
    let stores = [("a".to_string(), store.clone())];
    let walked = steady(om_server::draft_walk::report(&run.0, &edge, &stores).unwrap());

    // The load: an engine that commits what it is given, and one that does not.
    let load = |wrong: bool| {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (engine, mut asked) = om_server::EngineHandle::channel(1);
        let answer = async {
            let mut n = 0;
            while let Some(sub) = asked.recv().await {
                n += 1;
                let mut reply = sub.request.forced.clone().unwrap();
                if wrong {
                    reply[1] += 1;
                }
                sub.ticket.set(n).unwrap();
                for t in reply {
                    sub.events.send(om_server::Event::Token(t)).await.unwrap();
                }
                let done = om_server::Event::Done {
                    reason: om_server::FinishReason::Stop,
                    prefix_hit_tokens: n as u32,
                };
                sub.events.send(done).await.unwrap();
            }
        };
        rt.block_on(async {
            let drive = async {
                let load = om_server::relay_load::drive(&run.0, &edge, &engine).await;
                drop(engine);
                load
            };
            tokio::join!(drive, answer).0
        })
    };
    let refused = load(true).unwrap_err();
    assert!(refused.contains("first_difference=1)"), "{refused}");
    let loaded = steady(load(false).unwrap().render(&run.0));

    let all = [with_harness, scoped, walked, loaded].join("----\n");
    let want = include_str!("fixtures/relay-readers.txt");
    assert_eq!(all, want, "{all}");
}

/// The report lists at most 32 requests that rewrite their context, says so
/// only past 32, and has no such line for a single request.
#[test]
fn the_report_lists_thirty_two_rewrites_and_says_when_there_are_more() {
    let edge = text_edge();
    let limits = om_server::ServerConfig::default();
    for (n, want) in [(1, None), (33, Some(false)), (34, Some(true))] {
        let upstream = Upstream::start((0..n).map(|_| Reply::Json(429, "{}".into())).collect());
        let run = Dir::new("relay-rewrites");
        let (srv, addr) = live(&upstream, &run.0, &[]);
        for i in 0..n {
            let ask = format!(
                r#"{{"messages":[{{"role":"user","content":"{i} other"}}],"temperature":0,"max_tokens":4}}"#
            );
            http(addr, "POST", "/v1/chat/completions", &ask);
        }
        assert_eq!(srv.terminate().0, 0);
        let inputs = Inputs {
            text: Some(&edge),
            max_prompt_tokens: limits.max_prompt_tokens,
            max_new_tokens: limits.max_new_tokens,
            ..Inputs::default()
        };
        let text = report(&run.0, &inputs).unwrap();
        // A refusal of the upstream is no reply of a wrong shape.
        assert!(
            text.contains("not in the chat-completion shape: 0\n"),
            "{text}"
        );
        let line = text.lines().find(|l| l.contains("that rewrite earlier"));
        assert_eq!(line.map(|l| l.contains("(first 32)")), want, "{n}: {text}");
    }
}
