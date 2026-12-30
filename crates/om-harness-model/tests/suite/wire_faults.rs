//! The poster of `--mcp-url` and the identity of a model port: what each
//! answer is told as, and the bytes an identity is the digest of.
//!
//! Provenance: written in this repository (2026-12-30).

use om_harness_mcp::{HttpPost, PostFault};
use om_harness_model::mcp_http::HostedPost;
use om_harness_model::port::stated_identity;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::time::Duration;

/// A server on this machine that reads one request and writes `reply`.
fn serves(reply: &'static str) -> HostedPost {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut request = Vec::new();
        let mut piece = [0; 1024];
        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = stream.read(&mut piece).unwrap();
            request.extend_from_slice(&piece[..n]);
        }
        stream.write_all(reply.as_bytes()).ok();
    });
    HostedPost::new(&format!("http://127.0.0.1:{port}/mcp"), None, None).unwrap()
}

#[test]
fn an_answer_too_long_is_told_from_one_that_failed() {
    let wait = Duration::from_secs(10);
    let mut long = serves("HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\nabcdefghi");
    let said = long.post(&[], b"", 4, wait).map(|a| a.status);
    assert!(matches!(said, Err(PostFault::TooLarge(_))), "{said:?}");
    let mut broken = serves("nonsense\r\n\r\n");
    let said = broken.post(&[], b"", 4, wait).map(|a| a.status);
    assert!(matches!(said, Err(PostFault::Failed(_))), "{said:?}");
    let mut ends = serves("HTTP/1.1 405 No\r\nContent-Length: 0\r\n\r\n");
    assert!(format!("{ends:?}").starts_with("HostedPost"));
    assert!(matches!(ends.delete(&[], wait), Ok(405)));
}

/// An identity is recorded in every plan, so the same settings give the same
/// one from build to build.
#[test]
fn a_port_s_stated_identity_does_not_change() {
    let id = stated_identity("http://127.0.0.1:1", "m", false, 8192).unwrap();
    let is = "e2eaee90a783107a599b573c6c517ae955f2e1c3e246f3231d8ca7d95e403bd8";
    assert_eq!(id.to_string(), is);
}
