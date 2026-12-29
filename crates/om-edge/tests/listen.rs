//! The accept loop and the framing of answers, on real sockets.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-edge).

mod common;

use common::{again, get, listen, ANSWER, CHILD, WAIT};
use om_edge::limits::EdgeLimits;
use om_edge::listen::{accept, Framing};
use std::fs::File;
use std::process::Stdio;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};

#[tokio::test]
async fn a_place_first_and_a_closed_listener_after_shutdown() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let (taken, mut takes) = mpsc::unbounded_channel();
    let serving = tokio::spawn(async move {
        let stopped = async move {
            let _ = stopped.await;
        };
        accept(listener, 1, "test", stopped, |stream, place| {
            taken.send((stream, place)).unwrap();
        })
        .await;
    });
    let _first = TcpStream::connect(addr).await.unwrap();
    let _second = TcpStream::connect(addr).await.unwrap();
    let held = tokio::time::timeout(WAIT, takes.recv()).await.unwrap();
    let (stream, place) = held.unwrap();
    assert!(stream.nodelay().unwrap());
    let early = tokio::time::timeout(Duration::from_millis(200), takes.recv()).await;
    assert!(early.is_err(), "taken without a place");
    drop(place);
    let next = tokio::time::timeout(WAIT, takes.recv()).await.unwrap();
    assert!(next.is_some());
    stop.send(()).unwrap();
    tokio::time::timeout(WAIT, serving).await.unwrap().unwrap();
    assert!(TcpStream::connect(addr).await.is_err(), "still listening");
}

/// In the child: a connection waits while no file descriptor is free, so
/// every accept fails for a while; then two are taken. macOS drops a
/// connection it has no descriptor for, so two more come afterwards.
async fn starved() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let at = listener.local_addr().unwrap();
    let two = move || [(); 2].map(|()| std::net::TcpStream::connect(at).unwrap());
    let _waiting = two();
    let mut held = Vec::new();
    while let Ok(f) = File::open("/dev/null") {
        held.push(f);
    }
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(400)).await;
        drop(held);
        let _late = two();
        std::future::pending::<()>().await;
    });
    let (stop, stopped) = oneshot::channel::<()>();
    let (mut stop, mut taken) = (Some(stop), 0);
    let stopped = async move {
        let _ = stopped.await;
    };
    let serving = accept(listener, 8, "child", stopped, |_, _| {
        taken += 1;
        if let Some(stop) = stop.take_if(|_| taken == 2) {
            stop.send(()).unwrap();
        }
    });
    tokio::time::timeout(WAIT, serving)
        .await
        .expect("the loop took the connection once it could");
}

#[tokio::test]
async fn a_fault_that_lasts_is_said_once_and_its_end_once() {
    if std::env::var_os(CHILD).is_some() {
        return starved().await;
    }
    let name = "a_fault_that_lasts_is_said_once_and_its_end_once";
    let out = again(name, "ulimit -n 64").output().unwrap();
    let said = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{said}");
    let lines: Vec<_> = said.lines().filter(|l| l.starts_with("child: ")).collect();
    assert_eq!(lines.len(), 2, "{said}");
    assert!(lines[0].starts_with("child: accept failed: "), "{said}");
    assert_eq!(lines[1], "child: accepting again");
}

#[tokio::test]
async fn a_standard_error_nobody_reads_does_not_end_the_listener() {
    if std::env::var_os(CHILD).is_some() {
        return starved().await;
    }
    let name = "a_standard_error_nobody_reads_does_not_end_the_listener";
    let mut child = again(name, "ulimit -n 64")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stderr.take());
    let out = child.wait_with_output().unwrap();
    let said = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{said}");
}

/// Everything the listener says to `bytes`, up to its close or `quiet`.
async fn raw(stream: &mut TcpStream, bytes: &str, quiet: Duration) -> (String, bool) {
    stream.write_all(bytes.as_bytes()).await.unwrap();
    let (mut said, mut buf) = (Vec::new(), [0; 1024]);
    loop {
        match tokio::time::timeout(quiet, stream.read(&mut buf)).await {
            Ok(Ok(n)) if n > 0 => said.extend(&buf[..n]),
            end => return (String::from_utf8(said).unwrap(), end.is_ok()),
        }
    }
}

const QUIET: Duration = Duration::from_millis(300);

#[tokio::test]
async fn a_body_left_unread_closes_the_connection_and_the_answer_says_so() {
    let (addr, _stop) = listen(EdgeLimits::STATED).await;
    for version in ["1.1", "1.0"] {
        let mut s = TcpStream::connect(addr).await.unwrap();
        let head =
            format!("POST /leave HTTP/{version}\r\nHost: localhost\r\nContent-Length: 9\r\n\r\n");
        let (said, closed) = raw(&mut s, &head, QUIET).await;
        assert!(said.contains("connection: close\r\n"), "{said}");
        assert!(said.ends_with(ANSWER) && closed, "{said}");
    }
    // Read to its end, or none at all: the connection is kept.
    let mut s = TcpStream::connect(addr).await.unwrap();
    for ask in [
        "POST /read HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\nhi",
        "GET /leave HTTP/1.1\r\nHost: localhost\r\n\r\n",
        "GET /leave HTTP/1.1\r\nHost: localhost\r\n\r\n",
    ] {
        let (said, closed) = raw(&mut s, ask, QUIET).await;
        assert!(said.ends_with(ANSWER) && !closed, "{said}");
        assert!(!said.contains("connection: close"), "{said}");
    }
}

#[test]
fn a_body_is_due_only_on_an_http1_request_that_has_one() {
    use http_body_util::Full;
    use hyper::{Request, Version};

    for (version, body, due) in [
        (Version::HTTP_10, "x", true),
        (Version::HTTP_11, "x", true),
        (Version::HTTP_11, "", false),
        (Version::HTTP_2, "x", false),
    ] {
        let body = Full::new(bytes::Bytes::from_static(body.as_bytes()));
        let req = Request::builder().version(version).body(body).unwrap();
        assert_eq!(Framing::of(&req).body_due(), due, "{version:?}");
    }
}

#[tokio::test]
async fn head_has_the_length_and_no_body_on_both_protocols() {
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};
    use hyper_util::rt::{TokioExecutor, TokioIo};

    let (addr, _stop) = listen(EdgeLimits::STATED).await;
    let mut s = TcpStream::connect(addr).await.unwrap();
    let (said, _) = raw(&mut s, "HEAD / HTTP/1.1\r\nHost: localhost\r\n\r\n", QUIET).await;
    assert!(said.contains("content-length: 5\r\n"), "{said}");
    assert!(said.ends_with("\r\n\r\n"), "{said}");

    let io = TokioIo::new(TcpStream::connect(addr).await.unwrap());
    let (mut send, conn) = hyper::client::conn::http2::handshake(TokioExecutor::new(), io)
        .await
        .unwrap();
    tokio::spawn(conn);
    // HEAD with a body too: on HTTP/2 an unread body closes nothing, and the
    // connection serves the next request.
    for (method, length, sent) in [("HEAD", Some("5"), ""), ("POST", None, ANSWER)] {
        let req = hyper::Request::builder()
            .method(method)
            .uri(format!("http://{addr}/leave"))
            .body(Full::new(Bytes::from_static(b"unread")))
            .unwrap();
        let resp = send.send_request(req).await.unwrap();
        assert!(!resp.headers().contains_key("connection"));
        if let Some(n) = length {
            assert_eq!(resp.headers()["content-length"], n);
        }
        let body = resp.into_body().collect().await.expect("a whole stream");
        assert_eq!(body.to_bytes(), sent.as_bytes(), "{method}");
    }
    assert_eq!(get(addr, hyper::Version::HTTP_2).await.unwrap().0, 200);
}
