//! The listener under a record that is not the stated one (packet XPORT-1):
//! what each field does when it is changed, in the process of the test.
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1, card
//! evidence/review/xport-r22.txt).

mod common;

use common::h2raw::H2;
use common::process::http;
use common::serve::{start, Running};
use common::text_edge;
use om_server::engine::Submission;
use om_server::limits::{EdgeLimits, LimitField};
use om_server::{serve, EngineHandle, ServerConfig};
use std::io::{ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;
use tokio::runtime::Runtime;
use tokio::sync::mpsc::Receiver;

const LONG: Duration = Duration::from_secs(10);
const BODY: usize = 4096;
const ASK: &str = r#"{"prompt_tokens":[1,2],"max_new_tokens":4,"stream":true}"#;
const COMPLETION: &str = r#"{"prompt":"ab","temperature":0,"max_tokens":4,"stream":true}"#;

/// Small numbers, none of them the stated one, and room for one body.
fn small() -> EdgeLimits {
    EdgeLimits {
        max_connections: 9,
        h1_header_read_timeout: Duration::from_millis(400),
        h1_max_headers: 50,
        h1_max_buf_bytes: 9_000,
        h2_max_concurrent_streams: 7,
        h2_max_header_list_bytes: 5_000,
        h2_max_frame_bytes: 20_000,
        h2_stream_window_bytes: 70_000,
        h2_connection_window_bytes: 80_000,
        h2_max_send_buf_bytes: 6_000,
        h2_max_pending_accept_resets: 5,
        h2_max_local_error_resets: 6,
        h2_keep_alive_interval: Duration::from_secs(8),
        h2_keep_alive_timeout: Duration::from_secs(3),
        body_read_timeout: Duration::from_millis(300),
        body_budget_bytes: BODY as u64,
    }
}

/// A server of these limits on a runtime of its own, the engine's far side in
/// the test's hands.
fn serving(limits: EdgeLimits) -> (Runtime, Running, Receiver<Submission>) {
    let rt = Runtime::new().unwrap();
    let (engine, asked) = EngineHandle::channel(16);
    let cfg = ServerConfig {
        max_body_bytes: BODY,
        limits,
        text: Some(text_edge()),
        ..ServerConfig::default()
    };
    let srv = rt.block_on(start(engine, cfg));
    (rt, srv, asked)
}

fn send(addr: SocketAddr, path: &str, head: &str, body: &str) -> TcpStream {
    let mut s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(LONG)).unwrap();
    write!(
        s,
        "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n\
         {head}\r\n\r\n{body}"
    )
    .unwrap();
    s
}

fn first_line(s: &mut TcpStream) -> String {
    let mut buf = [0; 512];
    let n = s.read(&mut buf).unwrap();
    let text = String::from_utf8_lossy(&buf[..n]).into_owned();
    text.lines().next().unwrap_or_default().to_string()
}

#[test]
fn the_route_and_the_server_s_own_settings_show_the_record_it_was_given() {
    let limits = small();
    let (_rt, srv, _asked) = serving(limits);
    let body = http(srv.addr, "GET", "/v1/engine", "").2;
    let info: serde_json::Value = serde_json::from_str(&body).unwrap();
    for &field in LimitField::ALL {
        assert_ne!(
            limits.get(field),
            EdgeLimits::STATED.get(field),
            "{field:?}"
        );
        assert_eq!(info["limits"][field.name()], limits.get(field), "{field:?}");
    }
    // RFC 9113 §6.5.2: 3 streams, 4 stream window, 5 frame, 6 header list.
    let mut h2 = H2::open(srv.addr);
    assert!(h2.settled(LONG));
    for (id, field) in [
        (3, LimitField::H2MaxConcurrentStreams),
        (4, LimitField::H2StreamWindowBytes),
        (5, LimitField::H2MaxFrameBytes),
        (6, LimitField::H2MaxHeaderListBytes),
    ] {
        assert_eq!(h2.setting(id), Some(limits.get(field) as u32), "{field:?}");
    }
}

#[test]
fn a_record_that_cannot_be_honoured_starts_no_server() {
    let rt = Runtime::new().unwrap();
    let cfg = ServerConfig {
        limits: EdgeLimits {
            h2_max_frame_bytes: 1,
            ..EdgeLimits::STATED
        },
        ..ServerConfig::default()
    };
    let e = rt.block_on(async {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let never = std::future::pending::<()>();
        tokio::time::timeout(LONG, serve(l, EngineHandle::unlinked(), cfg, never))
            .await
            .expect("refused at once")
            .unwrap_err()
    });
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
    assert!(e.to_string().contains("h2_max_frame_bytes"), "{e}");
}

#[test]
fn a_head_that_stalls_ends_the_connection() {
    let (_rt, srv, _asked) = serving(small());
    let mut s = TcpStream::connect(srv.addr).unwrap();
    s.set_read_timeout(Some(LONG)).unwrap();
    write!(s, "GET /healthz HTTP/1.1\r\nHost: x\r\nX-Slow: ").unwrap();
    let mut rest = Vec::new();
    s.read_to_end(&mut rest)
        .expect("closed, and not by the test's clock");
    assert!(!rest.starts_with(b"HTTP/1.1 200"), "{rest:?}");
}

#[test]
fn a_stalled_body_gives_its_share_back() {
    let (_rt, srv, _asked) = serving(small());
    let mut stalled = send(
        srv.addr,
        "/v1/generate",
        &format!("Content-Length: {BODY}"),
        "{",
    );
    assert_eq!(first_line(&mut stalled), "HTTP/1.1 408 Request Timeout");
    let (status, _, body) = http(srv.addr, "POST", "/v1/generate", "{}");
    assert_eq!(status, "HTTP/1.1 400 Bad Request", "{body}");
}

/// The budget is for bodies, and a reply can stream for minutes.
#[test]
fn a_body_that_was_read_is_let_go_before_the_reply_begins() {
    let (rt, srv, mut asked) = serving(small());
    for (path, ask) in [("/v1/generate", ASK), ("/v1/completions", COMPLETION)] {
        let _streaming = send(
            srv.addr,
            path,
            &format!("Content-Length: {}", ask.len()),
            ask,
        );
        // The engine holds the request and has said nothing yet.
        let held = rt.block_on(async { tokio::time::timeout(LONG, asked.recv()).await });
        let held = held.expect("in time").expect("a submission");
        let (status, _, body) = http(srv.addr, "POST", "/v1/generate", "{}");
        assert_eq!(status, "HTTP/1.1 400 Bad Request", "{path} {body}");
        drop(held);
    }
}
