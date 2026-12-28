//! The key's value is in no error and no `{:?}`, whatever a server echoes
//! back (prediction A3 of `evidence/crate-audit/om-hosted/PREREG.txt`). The
//! records are held to it in `library_faults.rs`.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).

mod common;

use common::{answer, capture};
use om_hosted::port::HostedLibrary;
use std::time::Duration;

/// Not a key of anything. The quote and the backslash are what `{:?}` escapes.
const KEY: &str = "k\"\\value-0123456789abcdef";

fn head(rest: &str) -> Vec<u8> {
    format!("HTTP/1.1 200 OK\r\n{rest}\r\n").into_bytes()
}

#[test]
fn no_refusal_repeats_the_key() {
    let env = "OM_HOSTED_TEST_NEVER_THE_KEY";
    std::env::set_var(env, KEY);
    let json = KEY.replace('\\', "\\\\").replace('"', "\\\"");
    let cut_at_200 = format!("{{\"status\":{{\"error\":\"{}{json}\"}}}}", "x".repeat(188));
    let answers = [
        format!("{KEY}\r\n\r\n").into_bytes(),
        format!("HTTP/1.1 {KEY}\r\n\r\n").into_bytes(),
        head(&format!("{KEY}\r\n")),
        head(&format!("{KEY}: x\r\n")),
        head(&format!("a: {KEY}\rx\r\n")),
        head(&format!("Content-Encoding: {KEY}\r\n")),
        head(&format!("Transfer-Encoding: {KEY}\r\n")),
        head(&format!("Content-Length: {KEY}\r\n")),
        head(&format!("Transfer-Encoding: chunked\r\n\r\n{KEY}\r\n")),
        answer(401, &cut_at_200),
        answer(401, &format!("{{\"status\":{{\"error\":\"{json}\"}}}}")),
        format!("HTTP/1.1 {json}\r\n\r\n").into_bytes(),
        head(&format!("Content-Length: {}\r\n", KEY.escape_unicode())),
        answer(200, KEY),
        answer(200, &format!("{{\"{json}\":1,\"{json}\":2}}")),
        answer(
            200,
            &format!("{{\"result\":{{\"points\":[{{\"id\":\"{json}\",\"payload\":{{}}}}]}}}}"),
        ),
        answer(
            200,
            &format!("{{\"result\":{{\"points\":[{{\"id\":\"{json}\"}}]}}}}"),
        ),
    ];
    for (i, said) in answers.into_iter().enumerate() {
        let (port, _got) = capture(vec![said]);
        let lib = HostedLibrary::open(
            &format!("http://127.0.0.1:{port}"),
            "--library",
            "research",
            Some(env),
            None,
            Duration::from_secs(5),
        )
        .unwrap();
        let e = lib.library().query_recorded("a query", 4).unwrap_err();
        let shown = format!("{} {e:?} {lib:?}", e.error);
        for part in ["value-01", "0123456789"] {
            assert!(!shown.contains(part), "answer {i}: {shown}");
        }
    }
}
