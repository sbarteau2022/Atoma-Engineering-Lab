//! The MCP test server over Streamable HTTP, for this crate's and
//! `om-loop`'s tests (packet MCP-HTTP, 2026-12-24).
//!
//! Provenance: written in this repository. An example target, never shipped
//! or installed, like `test_server.rs`.
//!
//! It listens on a loopback port, writes the port to `--port-file`, and
//! carries each `POST` body as one line to a child it starts (the program
//! and arguments after `--`, normally `om-mcp-test-server` with any of its
//! modes), reading the child's lines back until the response to that
//! request's id. So the tools and every fault mode are the stdio test
//! server's, and what this adds is the HTTP side:
//!
//! - `--sse`: answers are `text/event-stream` with a priming event (an id
//!   and empty data) first and every line the child wrote, the answer last,
//!   one event each; without it, `application/json` with the answer alone.
//! - Sessions: `initialize` gets a `mcp-session-id`; a request with another
//!   id, or any request after `--expire-after N` requests, gets `404`; a
//!   request after `initialize` without the id gets `400`. `DELETE` ends the
//!   session (`204`).
//! - A notification gets `202` and is written to the child.
//! - `--log PATH` appends one line per request: method, session id and the
//!   `mcp-protocol-version` and `accept` headers.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};

struct Request {
    method: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

fn read_request(stream: &mut TcpStream) -> Option<Request> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        if stream.read(&mut byte).ok()? == 0 {
            return None;
        }
        buf.push(byte[0]);
    }
    let head = String::from_utf8(buf).ok()?;
    let mut lines = head.split("\r\n");
    let method = lines.next()?.split(' ').next()?.to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(n, v)| (n.trim().to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    let len: usize = headers
        .iter()
        .find(|(n, _)| n == "content-length")
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0);
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).ok()?;
    Some(Request {
        method,
        headers,
        body,
    })
}

fn respond(stream: &mut TcpStream, status: &str, headers: &[(&str, String)], body: &[u8]) {
    let mut out = format!(
        "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    for (n, v) in headers {
        out.push_str(&format!("{n}: {v}\r\n"));
    }
    out.push_str("\r\n");
    let _ = stream.write_all(out.as_bytes());
    let _ = stream.write_all(body);
}

// The bridge serves until it is killed; its child ends with it, when its
// input closes.
#[allow(clippy::zombie_processes)]
fn main() {
    let mut sse = false;
    let mut port_file = None;
    let mut log = None;
    let mut expire_after: Option<usize> = None;
    let mut args = std::env::args().skip(1);
    let mut child_cmd: Vec<String> = Vec::new();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--sse" => sse = true,
            "--port-file" => port_file = args.next(),
            "--log" => log = args.next(),
            "--expire-after" => expire_after = args.next().and_then(|v| v.parse().ok()),
            "--" => {
                child_cmd = args.by_ref().collect();
                break;
            }
            other => panic!("unknown option {other}"),
        }
    }
    let mut child = Command::new(&child_cmd[0])
        .args(&child_cmd[1..])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("the test server did not start");
    let mut to_child = child.stdin.take().unwrap();
    let mut from_child = BufReader::new(child.stdout.take().unwrap());

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    if let Some(p) = &port_file {
        std::fs::write(format!("{p}.tmp"), port.to_string()).unwrap();
        std::fs::rename(format!("{p}.tmp"), p).unwrap();
    }
    let session = format!("bridge-{}", std::process::id());
    let mut started = false;
    let mut requests = 0usize;
    for stream in listener.incoming() {
        let Ok(mut stream) = stream else { continue };
        let Some(req) = read_request(&mut stream) else {
            continue;
        };
        let header = |n: &str| {
            req.headers
                .iter()
                .find(|(k, _)| k == n)
                .map(|(_, v)| v.clone())
        };
        let message: serde_json::Value =
            serde_json::from_slice(&req.body).unwrap_or(serde_json::Value::Null);
        let rpc = message["method"].as_str().unwrap_or("").to_string();
        if let Some(path) = &log {
            let line = format!(
                "{} {} sid={} proto={} accept={}\n",
                req.method,
                rpc,
                header("mcp-session-id").unwrap_or("-".into()),
                header("mcp-protocol-version").unwrap_or("-".into()),
                header("accept").unwrap_or("-".into()),
            );
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
                .unwrap();
            f.write_all(line.as_bytes()).unwrap();
        }
        if req.method == "DELETE" {
            respond(&mut stream, "204 No Content", &[], b"");
            continue;
        }
        if rpc == "initialize" {
            started = true;
        } else {
            match header("mcp-session-id") {
                None if started => {
                    respond(&mut stream, "400 Bad Request", &[], b"no session id");
                    continue;
                }
                Some(s) if s != session => {
                    respond(&mut stream, "404 Not Found", &[], b"unknown session");
                    continue;
                }
                _ => {}
            }
            requests += 1;
            if expire_after.is_some_and(|n| requests > n) {
                respond(&mut stream, "404 Not Found", &[], b"session expired");
                continue;
            }
        }
        // The client's message ends with a newline (it is the stdio line);
        // one line goes to the child.
        let line = req.body.trim_ascii_end();
        to_child.write_all(line).unwrap();
        to_child.write_all(b"\n").unwrap();
        to_child.flush().unwrap();
        if message.get("id").is_none() {
            respond(&mut stream, "202 Accepted", &[], b"");
            continue;
        }
        let mut lines: Vec<String> = Vec::new();
        loop {
            let mut line = String::new();
            if from_child.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            let line = line.trim_end_matches('\n').to_string();
            let parsed: serde_json::Value =
                serde_json::from_str(&line).unwrap_or(serde_json::Value::Null);
            // Any response ends the wait (the client judges its id); lines
            // the child wrote in the same write go in the same answer.
            let is_answer = parsed.get("method").is_none() && parsed.get("id").is_some();
            let unparsed = parsed.is_null();
            lines.push(line);
            if (is_answer || unparsed) && !from_child.buffer().contains(&b'\n') {
                break;
            }
        }
        let mut headers = Vec::new();
        if rpc == "initialize" {
            headers.push(("mcp-session-id", session.clone()));
        }
        if sse {
            let mut body = String::from("id: 0\ndata:\n\n");
            for (n, l) in lines.iter().enumerate() {
                body.push_str(&format!("id: {}\nevent: message\ndata: {l}\n\n", n + 1));
            }
            headers.push(("content-type", "text/event-stream".to_string()));
            respond(&mut stream, "200 OK", &headers, body.as_bytes());
        } else {
            let last = lines.last().cloned().unwrap_or_default();
            headers.push(("content-type", "application/json".to_string()));
            respond(&mut stream, "200 OK", &headers, last.as_bytes());
        }
    }
}
