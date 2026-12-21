//! Shared helpers of the om-hosted tests: scratch folders, the recorded runs,
//! and a loopback byte-capture fixture. The tests of `om-loop --library` in
//! `om-harness-model` include this file by path (packet LIB-PORT), so the
//! library's REST surface has one fixture in the repository.
//!
//! The capture fixture is not a server of either protocol and is never
//! presented as one: it reads one request's bytes, answers with bytes the
//! test fixed, and hands the request back, so a test can hold every byte that
//! went on the wire to a rule. The live proof against a real Qdrant and a
//! real OpenTelemetry Collector is `tests/live.rs`.
//!
//! Provenance: written in this repository (2026-12-20) for the om-hosted tests.
//! `point_json` came here from `tests/library_faults.rs`
//! on 2026-12-21.

#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::mpsc;

/// A fresh scratch folder for one test.
pub fn scratch(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("om-hosted-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The three runs recorded on a real model in `evidence/m1/harness/`,
/// copied into `into`.
pub fn recorded_runs(into: &Path) -> Vec<PathBuf> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/harness");
    ["three-step", "finish-beside", "no-executor"]
        .into_iter()
        .map(|n| {
            let to = into.join(n);
            copy_dir(&root.join(n), &to);
            to
        })
        .collect()
}

/// Every file of a folder with its bytes, sorted by path.
pub fn snapshot(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut out = Vec::new();
    fn walk(d: &Path, out: &mut Vec<(PathBuf, Vec<u8>)>) {
        let mut entries: Vec<_> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                walk(&p, out);
            } else {
                let b = std::fs::read(&p).unwrap();
                out.push((p, b));
            }
        }
    }
    walk(dir, &mut out);
    out
}

/// A loopback listener that answers `answers` in turn, one per connection,
/// and sends each request's bytes back on the channel.
pub fn capture(answers: Vec<Vec<u8>>) -> (u16, mpsc::Receiver<Vec<u8>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for answer in answers {
            let Ok((mut s, _)) = listener.accept() else {
                return;
            };
            let mut req = Vec::new();
            let mut buf = [0u8; 65536];
            // Read the head, then as many body bytes as Content-Length says.
            loop {
                let n = s.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                req.extend_from_slice(&buf[..n]);
                if let Some(end) = req.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&req[..end]).to_ascii_lowercase();
                    let len = head
                        .lines()
                        .find_map(|l| {
                            l.strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    if req.len() >= end + 4 + len {
                        break;
                    }
                }
            }
            let _ = s.write_all(&answer);
            let _ = tx.send(req);
        }
    });
    (port, rx)
}

/// An HTTP/1.1 answer with a JSON body.
pub fn answer(status: u16, body: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .into_bytes()
}

/// One point as the server returns it: the id and the payload of the exact
/// body the client writes for `e`.
pub fn point_json(
    e: &om_hosted::entry::ResearchEntry,
    supersedes: &[om_hosted::entry::PointId],
) -> String {
    let body = String::from_utf8(om_hosted::library::Library::upsert_body(e, supersedes)).unwrap();
    let at = body.find("\"payload\":").unwrap() + "\"payload\":".len();
    let payload = &body[at..body.len() - 3];
    format!("{{\"id\":\"{}\",\"payload\":{payload}}}", e.point().text())
}

/// The two answer bodies of one query whose points are `points` and which
/// nothing supersedes: the query's, then the superseding scroll's one
/// page.
pub fn query_bodies(points: &[String]) -> (String, String) {
    (
        format!(
            "{{\"result\":{{\"points\":[{}]}},\"status\":\"ok\"}}",
            points.join(",")
        ),
        "{\"result\":{\"points\":[],\"next_page_offset\":null},\"status\":\"ok\"}".to_string(),
    )
}
