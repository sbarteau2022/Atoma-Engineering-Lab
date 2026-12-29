//! The client's rules that show from outside: where it connects and how long
//! it waits.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/http.rs`.

mod common;

#[cfg(feature = "tls")]
use common::scratch;
use common::{answer, capture};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::http::{Client, Fault};
use std::time::Duration;

/// The connect-time rule holds on its own: an endpoint that reached the
/// client without `Endpoint::parse` (a name that resolved to loopback at
/// parse time and to another address at connect) is refused before any
/// byte is sent. 192.0.2.1 is TEST-NET-1 (RFC 5737), never routed.
#[test]
fn a_plain_endpoint_off_loopback_is_refused_at_connect() {
    let ep = Endpoint {
        tls: false,
        host: "192.0.2.1".into(),
        port: 9,
        prefix: String::new(),
    };
    let c = Client::new(ep, None, Duration::from_millis(200), None).unwrap();
    let why = c.call("GET", "/x", None, 1024).unwrap_err().to_string();
    assert!(
        why.contains("resolved to an address that is not loopback"),
        "{why}"
    );
    assert!(why.contains("rule=tls"), "{why}");
}

/// HOS-1 under TLS: rustls reads the socket several times inside one call
/// of its own, and the budget holds over all of them.
#[cfg(feature = "tls")]
#[test]
fn a_trickled_handshake_ends_with_the_budget() {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let server = std::thread::spawn(move || {
        let (mut s, _) = listener.accept().unwrap();
        let _ = s.read(&mut [0; 4096]);
        // The head of a 4096 byte handshake record, then a byte at a time.
        let _ = s.write_all(&[0x16, 3, 3, 0x10, 0]);
        for _ in 0..40 {
            std::thread::sleep(Duration::from_millis(100));
            if s.write_all(&[0]).is_err() {
                break;
            }
        }
    });
    let ep = Endpoint::parse(&format!("https://127.0.0.1:{port}"), "--url").unwrap();
    let c = Client::new(ep, None, Duration::from_millis(500), None).unwrap();
    let began = std::time::Instant::now();
    let e = c.try_call("GET", "/x", None, 10).unwrap_err();
    let took = began.elapsed();
    assert_eq!(e.fault, Fault::Unreachable, "{}", e.text);
    assert!(took < Duration::from_secs(2), "{took:?}");
    drop(server);
}

/// Connecting, waiting and reading share one limit: a server whose queue is
/// full until half of it has passed, and which then says nothing, gets no
/// second one.
#[test]
fn a_late_connection_leaves_only_the_rest_of_the_time() {
    use std::net::TcpStream;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap();
    let mut waiting = Vec::new();
    while let Ok(s) = TcpStream::connect_timeout(&at, Duration::from_millis(100)) {
        waiting.push(s);
        assert!(waiting.len() < 10_000, "the queue never filled");
    }
    let server = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        let taken: Vec<_> = (0..waiting.len()).map(|_| listener.accept()).collect();
        std::thread::sleep(Duration::from_secs(3));
        drop((taken, waiting));
    });
    let ep = Endpoint::parse(&format!("http://{at}"), "--url").unwrap();
    let c = Client::new(ep, None, Duration::from_millis(1500), None).unwrap();
    let began = std::time::Instant::now();
    c.try_call("GET", "/x", None, 10).unwrap_err();
    let took = began.elapsed();
    assert!(took < Duration::from_millis(1900), "{took:?}");
    server.join().unwrap();
}

/// The answer to one request, and the request's bytes.
fn exchange(c: impl Fn(u16) -> Client, method: &str, headers: &[(&str, &str)]) -> String {
    let (port, got) = capture(vec![answer(200, "")]);
    c(port)
        .try_exchange(method, "/x", headers, None, 10, Duration::from_secs(5))
        .unwrap();
    String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap()
}

fn keyed(port: u16) -> Client {
    std::env::set_var("OM_HOSTED_TEST_CLIENT_KEY", "k1");
    let ep = Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap();
    let key = Secret::from_env("OM_HOSTED_TEST_CLIENT_KEY").unwrap();
    Client::new(
        ep,
        Some(("api-key".into(), key)),
        Duration::from_secs(5),
        None,
    )
    .unwrap()
}

#[test]
fn what_is_sent_and_what_is_not() {
    let sent = exchange(keyed, "GET", &[("mcp-session-id", "s 1")]);
    assert!(sent.contains("\r\nAccept: application/json\r\n"), "{sent}");
    assert!(sent.contains("\r\nmcp-session-id: s 1\r\n"), "{sent}");
    assert!(!sent.contains("Content-Length"), "{sent}");
    let sent = exchange(keyed, "DELETE", &[]);
    assert!(sent.contains("\r\nContent-Length: 0\r\n"), "{sent}");
    let c = keyed(9);
    let wait = Duration::from_secs(1);
    for (path, headers) in [
        ("x", &[][..]),
        ("/a b", &[]),
        ("/x", &[("api-key", "other")]),
    ] {
        let e = c
            .try_exchange("GET", path, headers, None, 10, wait)
            .unwrap_err();
        assert_eq!(e.fault, Fault::NotSent, "{path}: {}", e.text);
    }
    let debug = format!("{c:?}");
    assert!(
        debug.starts_with("Client {") && debug.contains("OM_HOSTED_TEST_CLIENT_KEY"),
        "{debug}"
    );
}

/// The budget holds on a plain socket: a peer that says nothing, and one
/// that takes nothing.
#[test]
fn a_silent_peer_ends_with_the_budget_reading_and_writing() {
    for body in [None, Some(vec![0; 64 << 20])] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        std::thread::spawn(move || {
            let held = listener.accept();
            std::thread::sleep(Duration::from_secs(8));
            drop(held);
        });
        let ep = Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap();
        let c = Client::new(ep, None, Duration::from_millis(500), None).unwrap();
        let began = std::time::Instant::now();
        let e = c.try_call("POST", "/x", body.as_deref(), 10).unwrap_err();
        assert_eq!(e.fault, Fault::Unreachable, "{}", e.text);
        assert!(
            began.elapsed() < Duration::from_secs(4),
            "{:?}",
            began.elapsed()
        );
    }
}

/// `--ca` adds the certificates of a PEM file, and a file with none is
/// refused. The certificate is a throwaway authority made for this test.
#[cfg(feature = "tls")]
#[test]
fn a_trust_root_file_holds_a_certificate_or_is_refused() {
    let dir = scratch("ca");
    let ep = Endpoint::parse("https://127.0.0.1:9", "--url").unwrap();
    let with = |pem: &str| {
        let path = dir.join("ca.pem");
        std::fs::write(&path, pem).unwrap();
        Client::new(ep.clone(), None, Duration::from_secs(1), Some(&path))
    };
    with(AUTHORITY).unwrap();
    with(&format!("{AUTHORITY}{AUTHORITY}")).unwrap();
    let why = with("no certificate here\n").unwrap_err().to_string();
    assert!(why.contains("holds no certificate"), "{why}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(feature = "tls")]
const AUTHORITY: &str = "\
-----BEGIN CERTIFICATE-----
MIIBmzCCAUGgAwIBAgIUWlLV0eKrw6swgBb/BZIssoxMAqIwCgYIKoZIzj0EAwIw
IzEhMB8GA1UEAwwYb20taG9zdGVkIHRlc3QgYXV0aG9yaXR5MB4XDTI2MTIyODIy
NDMxNFoXDTM2MTIyNTIyNDMxNFowIzEhMB8GA1UEAwwYb20taG9zdGVkIHRlc3Qg
YXV0aG9yaXR5MFkwEwYHKoZIzj0CAQYIKoZIzj0DAQcDQgAEBw/rwBHADkXPngb7
1q51Njt6Kwfukb7Er1P+ULTkbt6N3vgDVg0T762GGaVz355a2sewi64H0b2BloBY
Ln2wzqNTMFEwHQYDVR0OBBYEFFQZh20jxMSK4xML4LgA1ymVxlnKMB8GA1UdIwQY
MBaAFFQZh20jxMSK4xML4LgA1ymVxlnKMA8GA1UdEwEB/wQFMAMBAf8wCgYIKoZI
zj0EAwIDSAAwRQIgb4iLA6bIAyEYMY5SOK6BH5nAIBgZrpHvPGL9dziIycECIQCT
fI7jBK5/8QngLd1liVXW+BZ5e5vH1Rc//L0xXUwZIA==
-----END CERTIFICATE-----
";
