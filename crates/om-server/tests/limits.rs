//! The listener under a record that is not the stated one (packet XPORT-1):
//! what each field does when it is changed, in the process of the test.
//!
//! Provenance: written in this repository (2026-12-24, packet XPORT-1, card
//! evidence/review/xport-r22.txt).

mod common;

use common::h2raw::{H2, WINDOW_UPDATE};
use common::process::http;
use common::serve::{start, Running};
use common::text_edge;
use om_edge::limits::{EdgeLimits, LimitField};
use om_server::engine::Submission;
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
        tls_handshake_timeout: Duration::from_secs(7),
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
        sse_keep_alive: Duration::from_secs(11),
        stream_stall_timeout: Duration::from_secs(12),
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
        // This server speaks clear text, so nothing of TLS is said of it.
        if field == LimitField::TlsHandshakeTimeout {
            assert_eq!(info["limits"].get(field.name()), None);
            assert_eq!(info["tls"], serde_json::Value::Null);
            continue;
        }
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

/// Review R15, planted faults 7, 8, 9, 11 and 12: a field that no SETTINGS
/// frame carries, and that could be lost without a word.
#[test]
fn the_fields_a_peer_is_not_told_are_set_too() {
    let mut limits = small();
    limits.h2_keep_alive_interval = Duration::from_millis(300);
    limits.h2_keep_alive_timeout = Duration::from_millis(400);
    // Far enough over the first 65,535 that the library says so at once.
    limits.h2_connection_window_bytes = 1_000_000;
    let (_rt, srv, _asked) = serving(limits);
    let get = |fields: &str| {
        let mut s = TcpStream::connect(srv.addr).unwrap();
        s.set_read_timeout(Some(LONG)).unwrap();
        write!(
            s,
            "GET /healthz HTTP/1.1\r\nHost: localhost\r\n{fields}\r\n"
        )
        .unwrap();
        first_line(&mut s)
    };
    let many = |n: usize| (0..n).map(|n| format!("X-{n}: y\r\n")).collect::<String>();
    assert_eq!(get(&many(49)), "HTTP/1.1 200 OK");
    let refused = "HTTP/1.1 431 Request Header Fields Too Large";
    assert_eq!(get(&many(50)), refused, "h1_max_headers");
    let long = |n: usize| format!("X: {}\r\n", "y".repeat(n));
    assert_eq!(get(&long(8_000)), "HTTP/1.1 200 OK");
    // Looked at between reads, so it is met within one more read of the limit;
    // the library's own would let 400,000 through.
    assert_eq!(get(&long(40_000)), refused, "h1_max_buf_bytes");

    // RFC 9113 §6.9.2: a connection begins with 65,535 bytes, and what is
    // added to it is said on stream 0.
    let mut h2 = H2::open(srv.addr);
    let began = std::time::Instant::now();
    let (mut window, mut pinged) = (None, None);
    while let Some(f) = h2.read(began + LONG) {
        match f.kind {
            WINDOW_UPDATE if f.stream == 0 => window = f.payload.try_into().ok(),
            // 6 is PING; this driver does not answer it.
            6 if pinged.is_none() => pinged = Some(began.elapsed()),
            _ => {}
        }
    }
    let ended = began.elapsed();
    let window = window.map(u32::from_be_bytes);
    assert_eq!(window, Some(limits.h2_connection_window_bytes - 65_535));
    let pinged = pinged.expect("a PING on a quiet connection");
    assert!(
        pinged >= Duration::from_millis(250) && pinged < LONG / 5,
        "{pinged:?}"
    );
    assert!(ended - pinged < LONG / 5, "an unanswered PING: {ended:?}");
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
    write!(s, "GET /healthz HTTP/1.1\r\nHost: localhost\r\nX-Slow: ").unwrap();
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

/// A body has the time its own field gives: no other time of the record takes
/// its place, where the others are longer, or cuts it short, where they are
/// shorter. The binary's own 30 seconds are waited out in `limits_attack`, by the
/// system gate.
#[test]
fn a_body_has_the_time_its_own_field_gives_and_the_answer_says_it() {
    let given = Duration::from_secs(2);
    let asked_with = |other: Duration| {
        let limits = EdgeLimits {
            tls_handshake_timeout: other,
            h1_header_read_timeout: other,
            h2_keep_alive_interval: other,
            h2_keep_alive_timeout: other,
            sse_keep_alive: other,
            stream_stall_timeout: other,
            body_read_timeout: given,
            ..small()
        };
        for &field in LimitField::ALL.iter().filter(|f| f.name().ends_with("_ms")) {
            let own = field == LimitField::BodyReadTimeout;
            let time = if own { given } else { other };
            assert_eq!(limits.get(field), time.as_millis() as u64, "{field:?}");
        }
        let (_rt, srv, _asked) = serving(limits);
        let began = std::time::Instant::now();
        let head = format!("Content-Length: {BODY}\r\nConnection: close");
        let mut s = send(srv.addr, "/v1/generate", &head, "{");
        let mut said = String::new();
        s.read_to_string(&mut said).unwrap();
        let took = began.elapsed();
        let (head, body) = said.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 408 "), "{head}");
        assert!(took >= given && took < given * 3 / 2, "{other:?}: {took:?}");
        let said: serde_json::Value = serde_json::from_str(body).unwrap();
        let message = "the request body did not arrive in 2 s";
        let error = serde_json::json!({"code": "body_timeout", "message": message});
        assert_eq!(said["error"], error);
    };
    std::thread::scope(|s| {
        s.spawn(|| asked_with(LONG));
        s.spawn(|| asked_with(given / 2));
    });
}

/// Review R15, planted fault 3: a byte now and then does not start the clock
/// again.
#[test]
fn a_trickled_body_meets_the_same_deadline() {
    let (_rt, srv, _asked) = serving(small());
    let mut s = send(
        srv.addr,
        "/v1/generate",
        &format!("Content-Length: {BODY}"),
        "{",
    );
    s.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
    let began = std::time::Instant::now();
    let mut said = [0; 64];
    let n = loop {
        assert!(began.elapsed() < Duration::from_secs(3), "still open");
        match s.read(&mut said) {
            Ok(n) => break n,
            Err(_) => s.write_all(b" ").unwrap(),
        }
    };
    let said = String::from_utf8_lossy(&said[..n]).into_owned();
    assert!(said.starts_with("HTTP/1.1 408 "), "{said}");
}

/// Review R15, finding 4: who declares a body and sends none, or sends its
/// chunks later, holds no room for it; who sends one does.
#[test]
fn only_a_body_that_came_takes_room() {
    let mut limits = small();
    limits.body_read_timeout = LONG;
    let (_rt, srv, _asked) = serving(limits);
    let silent: Vec<_> = (0..3)
        .map(|n| {
            let head = match n {
                0 => "Transfer-Encoding: chunked".to_string(),
                _ => format!("Content-Length: {BODY}"),
            };
            send(srv.addr, "/v1/generate", &head, "")
        })
        .collect();
    let ask = || http(srv.addr, "POST", "/v1/generate", "{}");
    std::thread::sleep(Duration::from_millis(100));
    assert_eq!(ask().0, "HTTP/1.1 400 Bad Request");
    // One unit is all there is. A body that meets a question of ours at the
    // gate may be the one refused, so it is begun again.
    let mut begun = Vec::new();
    let until = std::time::Instant::now() + LONG;
    let (status, head, body) = loop {
        begun.push(send(
            srv.addr,
            "/v1/generate",
            "Transfer-Encoding: chunked",
            "1\r\n{\r\n",
        ));
        std::thread::sleep(Duration::from_millis(50));
        let said = ask();
        if said.0 != "HTTP/1.1 400 Bad Request" {
            break said;
        }
        assert!(std::time::Instant::now() < until, "nothing was held");
    };
    assert_eq!(status, "HTTP/1.1 429 Too Many Requests");
    assert!(head.to_lowercase().contains("retry-after: 1"), "{head}");
    assert!(
        body.contains("bodies_full") && !body.contains("queue"),
        "{body}"
    );
    drop(silent);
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

/// What is exactly at a limit is taken: the prompt, the new tokens and the
/// body's bytes. One over each is refused.
#[test]
fn a_request_exactly_at_the_limits_is_taken() {
    let rt = Runtime::new().unwrap();
    let (engine, mut asked) = EngineHandle::channel(4);
    let cfg = ServerConfig {
        max_body_bytes: 80,
        max_prompt_tokens: 3,
        max_new_tokens: 4,
        ..ServerConfig::default()
    };
    let srv = rt.block_on(start(engine, cfg));
    let said = |tokens: &str, new: u32, bytes: usize| {
        let body = format!(r#"{{"prompt_tokens":{tokens},"max_new_tokens":{new},"stream":true}}"#);
        let body = format!("{body:bytes$}");
        let head = format!("Content-Length: {}", body.len());
        send(srv.addr, "/v1/generate", &head, &body)
    };
    let held = said("[1,2,3]", 4, 80);
    let until = std::time::Instant::now() + LONG;
    while asked.try_recv().is_err() {
        assert!(std::time::Instant::now() < until, "not taken at the limits");
        std::thread::sleep(Duration::from_millis(5));
    }
    for (tokens, new, bytes, status) in [
        ("[1,2,3,4]", 4, 80, "400 Bad Request"),
        ("[1,2,3]", 5, 80, "400 Bad Request"),
        ("[1,2,3]", 4, 81, "413 Payload Too Large"),
    ] {
        let line = first_line(&mut said(tokens, new, bytes));
        assert_eq!(line, format!("HTTP/1.1 {status}"), "{tokens} {new} {bytes}");
    }
    held.shutdown(std::net::Shutdown::Both).unwrap();
}

/// Packet XPORT-2: a real TCP client that stops reading mid-stream has its
/// connection closed and its engine request cancelled within
/// `stream_stall_timeout`, releasing its connection slot; a healthy reader on
/// a stream whose engine produces tokens slower than `stream_stall_timeout`
/// completes cleanly.
#[test]
fn a_stalled_stream_reader_is_closed_within_stream_stall_timeout() {
    let stall = Duration::from_millis(250);
    let mut limits = small();
    limits.max_connections = 1;
    limits.stream_stall_timeout = stall;
    limits.h1_header_read_timeout = LONG;
    let (rt, srv, mut asked) = serving(limits);

    // 1. Healthy slow-generation stream: tokens arrive every 350ms (> 250ms
    //    stall bound), but the reader drains them, so writes never stall.
    let mut healthy = send(
        srv.addr,
        "/v1/generate",
        &format!("Content-Length: {}\r\nConnection: close", ASK.len()),
        ASK,
    );
    let sub = rt
        .block_on(async { tokio::time::timeout(LONG, asked.recv()).await })
        .unwrap()
        .unwrap();
    let producer = rt.spawn(async move {
        sub.events
            .send(om_server::engine::Event::Admitted)
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(350)).await;
        sub.events
            .send(om_server::engine::Event::Token(7))
            .await
            .unwrap();
        sub.events
            .send(om_server::engine::Event::Done {
                reason: om_server::engine::FinishReason::Length,
                prefix_hit_tokens: 0,
            })
            .await
            .unwrap();
    });
    let mut ok_body = String::new();
    healthy.read_to_string(&mut ok_body).unwrap();
    rt.block_on(producer).unwrap();
    assert!(ok_body.contains("event: done"), "{ok_body}");

    // 2. Stalled reader: opens the stream, reads nothing, and never closes.
    //    As the engine streams tokens, the TCP send buffer fills and writes
    //    stall; the server must close the connection and cancel the request
    //    within `stream_stall_timeout`, freeing the sole connection slot.
    let stalled = send(
        srv.addr,
        "/v1/generate",
        &format!("Content-Length: {}", ASK.len()),
        ASK,
    );
    let sub = rt
        .block_on(async { tokio::time::timeout(LONG, asked.recv()).await })
        .unwrap()
        .unwrap();
    let began = std::time::Instant::now();
    let cancelled = rt.block_on(async move {
        let _ = sub.events.send(om_server::engine::Event::Admitted).await;
        // Stream tokens until the server drops the body (closing `events`).
        let mut t = 0u32;
        loop {
            assert!(
                began.elapsed() < Duration::from_secs(5),
                "stalled stream was not closed within bound"
            );
            match tokio::time::timeout(
                Duration::from_secs(4),
                sub.events.send(om_server::engine::Event::Token(t)),
            )
            .await
            {
                Ok(Ok(())) => t = t.wrapping_add(1),
                Ok(Err(_)) => return began.elapsed(),
                Err(_) => panic!("stalled stream pinned the server task"),
            }
        }
    });
    assert!(
        cancelled >= stall && cancelled < Duration::from_secs(4),
        "expected cancellation near {stall:?}, got {cancelled:?}"
    );
    // Keep `stalled` alive until after proving the sole connection slot was
    // freed by the server (not by client drop).
    let (status, _, body) = http(srv.addr, "GET", "/healthz", "");
    assert_eq!(status, "HTTP/1.1 200 OK", "{body}");
    drop(stalled);
}
