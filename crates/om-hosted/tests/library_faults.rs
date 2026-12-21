//! The library client's refusals that need a peer but not a real Qdrant: a
//! key in an answer, a failed write that stays pending, a non-TLS remote host.
//! The peer is the byte-capture fixture of `common`; the live proof is
//! `tests/live.rs`.
//!
//! Provenance: written in this repository (2026-12-20, packet LIB-H).

mod common;

use common::{answer, capture, scratch};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::entry::ResearchEntry;
use om_hosted::http::Client;
use om_hosted::library::{Library, KEY_HEADER};
use om_hosted::queue::{Kind, Queue, Role};
use om_ir::harness::Digest32;
use std::time::Duration;

const KEY: &str = "qdr-key-7c1e2b9d4f";

fn library(port: u16, env: &str) -> Library {
    std::env::set_var(env, KEY);
    let c = Client::new(
        Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
        Some((KEY_HEADER.into(), Secret::from_env(env).unwrap())),
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    Library::new(c, "research").unwrap()
}

#[test]
fn a_key_echoed_by_a_server_never_reaches_an_error() {
    // An answer that repeats the key (a misbehaving proxy, a verbose server).
    let body = format!("{{\"status\":{{\"error\":\"Invalid api-key: {KEY}\"}},\"time\":0}}");
    let (port, got) = capture(vec![answer(401, &body)]);
    let lib = library(port, "OM_HOSTED_TEST_KEY_ECHO");
    let why = lib.query("bm25 ranking", 4).unwrap_err().to_string();
    assert!(why.contains("status=401"), "{why}");
    assert!(!why.contains(KEY), "{why}");
    assert!(why.contains("[key withheld]"), "{why}");
    let req = String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap();
    assert!(req.contains(&format!("api-key: {KEY}\r\n")));
    assert!(!format!("{lib:?}").contains(KEY));
}

#[test]
fn a_write_that_fails_is_recorded_and_stays_pending() {
    let dir = scratch("failed-write");
    let mut q = Queue::open(&dir).unwrap();
    let e = ResearchEntry::new(
        "https://a.example/p",
        "2026-12-20",
        Digest32([2; 32]),
        "a finding",
        &[],
    )
    .unwrap();
    q.enqueue(Role::Orchestrator, e).unwrap();
    // Collection there; the read-by-id fails with 500.
    let (port, _got) = capture(vec![
        answer(200, "{\"result\":{},\"status\":\"ok\"}"),
        answer(500, &format!("{{\"status\":{{\"error\":\"boom {KEY}\"}}}}")),
    ]);
    let lib = library(port, "OM_HOSTED_TEST_KEY_FAIL");
    let r = q.send(&lib).unwrap();
    assert_eq!((r.sent.len(), r.failed.len()), (0, 1));
    assert!(r.failed[0].1.contains("status=500") && !r.failed[0].1.contains(KEY));
    assert!(matches!(
        q.records().last().unwrap().kind,
        Kind::Failed { status: 500, .. }
    ));
    assert_eq!(q.pending().len(), 1, "a failed send is retried, not lost");
    // The file holds no server words and no key.
    let bytes = std::fs::read(dir.join("queue.bin")).unwrap();
    assert!(!bytes.windows(KEY.len()).any(|w| w == KEY.as_bytes()));
    assert!(!bytes.windows(4).any(|w| w == b"boom"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_remote_plain_host_is_refused_before_any_connection() {
    for url in [
        "http://203.0.113.7:6333",
        "http://library.example.org",
        "http://[2001:db8::2]:6333",
    ] {
        let why = Endpoint::parse(url, "--url").unwrap_err().to_string();
        assert!(why.contains("loopback host only"), "{url}: {why}");
    }
}
