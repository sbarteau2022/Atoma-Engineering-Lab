//! The client's rules that show from outside: where it connects and how long
//! it waits.
//!
//! Provenance: written in this repository (2026-12-28, crate audit of om-hosted).
//! The older cases are moved whole from the unit tests of `src/http.rs`.

use om_hosted::endpoint::Endpoint;
use om_hosted::http::Client;
#[cfg(feature = "tls")]
use om_hosted::http::Fault;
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
