//! The library client's refusals that need a peer but not a real Qdrant: a
//! key in an answer, a failed write that stays pending, a non-TLS remote host.
//! The peer is the byte-capture fixture of `common`; the live proof is
//! `tests/live.rs`.
//!
//! Provenance: written in this repository (2026-12-20, packet LIB-H).

mod common;

use common::{answer, capture, point_json, scratch};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::entry::ResearchEntry;
use om_hosted::http::Client;
use om_hosted::library::{Library, KEY_HEADER};
use om_hosted::queue::{Kind, Queue, Role};
use om_ir::digest::Digest32;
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

fn requests(got: &std::sync::mpsc::Receiver<Vec<u8>>, n: usize) -> Vec<String> {
    (0..n)
        .map(|_| String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap())
        .collect()
}

// The three rules below are proven on a real Qdrant in `tests/live.rs`; these
// hold them in the default suite, where no server binary is present.

#[test]
fn an_entry_the_library_holds_is_not_sent_again() {
    let dir = scratch("present");
    let mut q = Queue::open(&dir).unwrap();
    let e = ResearchEntry::new(
        "https://a.example/p",
        "2026-12-20",
        Digest32([5; 32]),
        "held",
        &[],
    )
    .unwrap();
    q.enqueue(Role::Orchestrator, e.clone()).unwrap();
    let (port, got) = capture(vec![
        answer(200, "{\"result\":{},\"status\":\"ok\"}"),
        answer(
            200,
            &format!("{{\"result\":[{}],\"status\":\"ok\"}}", point_json(&e, &[])),
        ),
    ]);
    let r = q
        .send(&library(port, "OM_HOSTED_TEST_KEY_PRESENT"))
        .unwrap();
    assert_eq!(
        (r.sent.len(), r.present, r.failed.len()),
        (0, vec![e.point()], 0)
    );
    let reqs = requests(&got, 2);
    assert!(
        reqs.iter().all(|r| !r.starts_with("PUT ")),
        "nothing is written"
    );
    assert!(matches!(
        q.records().last().unwrap().kind,
        Kind::Present { .. }
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_changed_source_is_written_superseding_the_older_point() {
    let dir = scratch("supersede");
    let mut q = Queue::open(&dir).unwrap();
    let src = "https://a.example/p";
    let old =
        ResearchEntry::new(src, "2026-12-19", Digest32([6; 32]), "first reading", &[]).unwrap();
    let new =
        ResearchEntry::new(src, "2026-12-20", Digest32([7; 32]), "second reading", &[]).unwrap();
    q.enqueue(Role::Orchestrator, new.clone()).unwrap();
    let (port, got) = capture(vec![
        answer(200, "{\"result\":{},\"status\":\"ok\"}"),
        answer(200, "{\"result\":[],\"status\":\"ok\"}"),
        answer(
            200,
            &format!(
                "{{\"result\":{{\"points\":[{}],\"next_page_offset\":null}},\"status\":\"ok\"}}",
                point_json(&old, &[])
            ),
        ),
        answer(
            200,
            "{\"result\":{\"status\":\"completed\"},\"status\":\"ok\"}",
        ),
    ]);
    let r = q
        .send(&library(port, "OM_HOSTED_TEST_KEY_SUPERSEDE"))
        .unwrap();
    assert_eq!(r.sent, vec![(new.point(), vec![old.point()])]);
    let put = requests(&got, 4).pop().unwrap();
    assert!(put.starts_with("PUT "), "{put}");
    assert!(
        put.contains(&format!("\"supersedes\":[\"{}\"]", old.point().text())),
        "{put}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_superseded_point_is_taken_out_of_the_answer() {
    let src = "https://a.example/p";
    let old =
        ResearchEntry::new(src, "2026-12-19", Digest32([6; 32]), "first reading", &[]).unwrap();
    let new =
        ResearchEntry::new(src, "2026-12-20", Digest32([7; 32]), "second reading", &[]).unwrap();
    let newer = point_json(&new, &[old.point()]);
    let (port, _got) = capture(vec![
        answer(
            200,
            &format!(
                "{{\"result\":{{\"points\":[{},{newer}]}},\"status\":\"ok\"}}",
                point_json(&old, &[])
            ),
        ),
        answer(
            200,
            &format!("{{\"result\":{{\"points\":[{newer}],\"next_page_offset\":null}},\"status\":\"ok\"}}"),
        ),
    ]);
    let ans = library(port, "OM_HOSTED_TEST_KEY_GONE")
        .query("reading", 4)
        .unwrap();
    assert_eq!(
        ans.hits.iter().map(|h| h.point).collect::<Vec<_>>(),
        vec![new.point()]
    );
    assert_eq!(ans.superseded, vec![old.point()]);
}

/// HOS-10: the status a failed send records is the answer's, never a number
/// read out of the error's words.
#[test]
fn a_failed_send_does_not_take_its_status_from_the_server_s_words() {
    let dir = scratch("typed-status");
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
    // Answered with 200 and a point whose id holds the word.
    let (port, _got) = capture(vec![
        answer(200, "{\"result\":{},\"status\":\"ok\"}"),
        answer(
            200,
            "{\"result\":[{\"id\":\"status=777\",\"payload\":{}}],\"status\":\"ok\"}",
        ),
    ]);
    let r = q.send(&library(port, "OM_HOSTED_TEST_KEY_TYPED")).unwrap();
    assert_eq!(r.failed.len(), 1);
    assert!(matches!(
        q.records().last().unwrap().kind,
        Kind::Failed { status: 0, .. }
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

fn scroll_page(points: &[String], next: &str) -> Vec<u8> {
    answer(
        200,
        &format!(
            "{{\"result\":{{\"points\":[{}],\"next_page_offset\":{next}}},\"status\":\"ok\"}}",
            points.join(",")
        ),
    )
}

/// HOS-7: a server that always names a next page is refused.
#[test]
fn a_scroll_is_bounded_and_no_page_comes_twice() {
    let same = vec![scroll_page(&[], "\"a\""); 3];
    let (port, _got) = capture(same);
    let why = library(port, "OM_HOSTED_TEST_SCROLL_SAME")
        .by_source("https://a.example/p")
        .unwrap_err();
    assert!(why.error.to_string().contains("twice"), "{why:?}");

    let ever = (0..80)
        .map(|i| scroll_page(&[], &format!("\"{i}\"")))
        .collect();
    let (port, _got) = capture(ever);
    let why = library(port, "OM_HOSTED_TEST_SCROLL_EVER")
        .by_source("https://a.example/p")
        .unwrap_err();
    assert!(why.error.to_string().contains("pages"), "{why:?}");

    let e = ResearchEntry::new(
        "https://a.example/p",
        "2026-12-20",
        Digest32([2; 32]),
        "a finding",
        &[],
    )
    .unwrap();
    let over = vec![point_json(&e, &[]); 257];
    let (port, _got) = capture(vec![scroll_page(&over, "null")]);
    let why = library(port, "OM_HOSTED_TEST_SCROLL_OVER")
        .by_source("https://a.example/p")
        .unwrap_err();
    assert!(why.error.to_string().contains("more points"), "{why:?}");
}
