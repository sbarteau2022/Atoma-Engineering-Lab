//! The hosted library behind the loop's library port (packet LIB-PORT),
//! against the byte-capture fixture of `common`: a query crosses as typed
//! hits with the raw reply's digest, every request on the wire is a read,
//! and each way the library can fail is a fault of its own kind whose words
//! never hold the key. The live proof of the client is `tests/live.rs`.
//!
//! Provenance: written in this repository (2026-12-21, packet LIB-PORT).

mod common;

use common::{answer, capture, point_json, query_bodies};
use om_harness::agent::LibraryPort;
use om_harness::ir::harness_loop::{LibraryFault, LibraryItem};
use om_harness::sha256;
use om_hosted::endpoint::Endpoint;
use om_hosted::entry::ResearchEntry;
use om_hosted::http::{Client, Fault};
use om_hosted::library::Library;
use om_hosted::port::HostedLibrary;
use om_ir::digest::Digest32;
use std::sync::mpsc::Receiver;
use std::time::Duration;

/// Not a key of anything: a value the tests look for in every text.
const KEY: &str = "library-test-key-value";

fn open(port: u16, env: Option<&str>) -> HostedLibrary {
    if let Some(env) = env {
        std::env::set_var(env, KEY);
    }
    HostedLibrary::open(
        &format!("http://127.0.0.1:{port}"),
        "--library",
        "research",
        env,
        None,
        Duration::from_secs(5),
    )
    .unwrap()
}

fn entry(source: &str, date: &str, receipt: u8, text: &str) -> ResearchEntry {
    ResearchEntry::new(source, date, Digest32([receipt; 32]), text, &[]).unwrap()
}

fn requests(got: &Receiver<Vec<u8>>, n: usize) -> Vec<String> {
    let all = (0..n)
        .map(|_| String::from_utf8(got.recv_timeout(Duration::from_secs(5)).unwrap()).unwrap())
        .collect();
    // The fixture answers one connection per answer it was given: nothing
    // more arrived.
    assert!(got.recv_timeout(Duration::from_millis(200)).is_err());
    all
}

/// The digest `Library::query_recorded` documents for these reply bodies.
fn raw_of(bodies: &[&str]) -> Digest32 {
    let mut b = b"om-hosted-library-raw-v1\0".to_vec();
    for body in bodies {
        b.extend_from_slice(&(body.len() as u64).to_le_bytes());
        b.extend_from_slice(body.as_bytes());
    }
    sha256(&b)
}

/// A query crosses as the library gave it: each hit's source, date read,
/// receipt and text, in the server's order, with the digest of the raw
/// reply. The wire carried two requests, both reads (the query and the
/// superseding scroll), each once, with the key in its header and nowhere
/// else; nothing was written to the library.
#[test]
fn a_query_crosses_as_typed_hits_with_the_raw_reply_s_digest_and_only_reads() {
    let a = entry(
        "https://a.example/one",
        "2026-12-19",
        3,
        "the first finding",
    );
    let b = entry(
        "https://b.example/two",
        "2026-12-20",
        4,
        "the second finding",
    );
    let (first, second) = query_bodies(&[point_json(&a, &[]), point_json(&b, &[])]);
    let (port, got) = capture(vec![answer(200, &first), answer(200, &second)]);
    let mut lib = open(port, Some("OM_HOSTED_TEST_PORT_KEY_OK"));
    assert_eq!(lib.asked(), 0);
    let identity = lib.identity();
    assert_eq!(identity, lib.library().identity());
    let got_answer = lib.query(b"finding", 4).unwrap();
    assert_eq!(lib.asked(), 1);
    assert_eq!(got_answer.library, identity);
    assert_eq!(got_answer.raw, raw_of(&[&first, &second]));
    assert_eq!(
        got_answer.hits,
        vec![
            LibraryItem {
                source: b"https://a.example/one".to_vec(),
                date_read: b"2026-12-19".to_vec(),
                receipt: Digest32([3; 32]),
                text: b"the first finding".to_vec(),
            },
            LibraryItem {
                source: b"https://b.example/two".to_vec(),
                date_read: b"2026-12-20".to_vec(),
                receipt: Digest32([4; 32]),
                text: b"the second finding".to_vec(),
            },
        ]
    );
    // The loop's encoding takes it.
    got_answer.encode().unwrap();
    let sent = requests(&got, 2);
    assert!(
        sent[0].starts_with("POST /collections/research/points/query HTTP/1.1\r\n"),
        "{}",
        sent[0]
    );
    assert!(sent[0].ends_with(
        "{\"query\":{\"text\":\"finding\",\"model\":\"qdrant/bm25\"},\"using\":\"text\",\"limit\":4,\"with_payload\":true}"
    ));
    assert!(
        sent[1].starts_with("POST /collections/research/points/scroll HTTP/1.1\r\n"),
        "{}",
        sent[1]
    );
    for r in &sent {
        assert_eq!(r.matches(KEY).count(), 1, "{r}");
        assert!(r.contains(&format!("api-key: {KEY}\r\n")));
        assert!(!r.starts_with("PUT ") && !r.contains("/points?wait"), "{r}");
    }
    assert!(!format!("{lib:?}").contains(KEY));
    // The raw digest is of the bytes that came: another reply body, the
    // same hits, another digest.
    let (first_again, second_again) = query_bodies(&[point_json(&a, &[]), point_json(&b, &[])]);
    let spaced = format!("{first_again} ");
    let (port, _got) = capture(vec![answer(200, &spaced), answer(200, &second_again)]);
    let mut lib = open(port, None);
    let again = lib.query(b"finding", 4).unwrap();
    assert_eq!(again.hits, got_answer.hits);
    assert_ne!(again.raw, got_answer.raw);
    assert_eq!(again.raw, raw_of(&[&spaced, &second_again]));
}

/// Each way the library can fail is its own kind, asked once, and its words
/// never hold the key.
#[test]
fn each_failure_is_a_fault_of_its_kind_and_no_words_hold_the_key() {
    let good = entry(
        "https://a.example/one",
        "2026-12-19",
        3,
        "the first finding",
    );
    let (one, _) = query_bodies(&[point_json(&good, &[])]);
    let three = query_bodies(&[
        point_json(&good, &[]),
        point_json(&entry("https://b.example/2", "2026-12-19", 4, "b"), &[]),
        point_json(&entry("https://c.example/3", "2026-12-19", 5, "c"), &[]),
    ])
    .0;
    // A point whose text is not the text its entry digest was made from.
    let planted = one.replace("the first finding", "another finding");
    let cases: Vec<(&str, Vec<Vec<u8>>, LibraryFault, &str)> = vec![
        (
            "status",
            vec![answer(
                401,
                &format!("{{\"status\":{{\"error\":\"Invalid api-key: {KEY}\"}}}}"),
            )],
            LibraryFault::Refused,
            "status=401",
        ),
        (
            "not-json",
            vec![answer(200, "<html>a proxy's page</html>")],
            LibraryFault::BadReply,
            "the answer is not JSON",
        ),
        (
            "no-points",
            vec![answer(200, "{\"result\":{},\"status\":\"ok\"}")],
            LibraryFault::BadReply,
            "a query answer has no result.points array",
        ),
        (
            "planted",
            vec![answer(200, &planted)],
            LibraryFault::BadReply,
            "no longer hashes to its entry",
        ),
        (
            "too-many",
            vec![answer(200, &three)],
            LibraryFault::BadReply,
            "a query answer holds more points than were asked for",
        ),
        (
            "not-http",
            vec![b"SSH-2.0-other\r\n\r\n".to_vec()],
            LibraryFault::BadReply,
            "http protocol",
        ),
        (
            "cut",
            vec![b"HTTP/1.1 200 OK\r\nContent-Length: 400\r\n\r\n{\"result\"".to_vec()],
            LibraryFault::Unreachable,
            "http cut",
        ),
        (
            "scroll-status",
            vec![answer(200, &one), answer(503, "{}")],
            LibraryFault::Refused,
            "status=503",
        ),
    ];
    for (tag, answers, fault, words) in cases {
        let n = answers.len();
        let (port, got) = capture(answers);
        let mut lib = open(port, Some("OM_HOSTED_TEST_PORT_KEY_FAULTS"));
        let e = lib.query(b"finding", 2).unwrap_err();
        assert_eq!(e.fault, fault, "{tag}: {e}");
        let text = e.to_string();
        assert!(text.contains(words), "{tag}: {text}");
        assert!(text.contains(fault.word()), "{tag}: {text}");
        assert!(!text.contains(KEY), "{tag}: {text}");
        assert_eq!(lib.asked(), 1, "{tag}");
        // Exactly the calls made before the failure: nothing was retried.
        assert_eq!(requests(&got, n).len(), n, "{tag}");
    }
}

/// Nothing listens: the library is unreachable, and the port says so once.
#[test]
fn a_library_nothing_listens_at_is_unreachable() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let mut lib = open(port, None);
    let e = lib.query(b"finding", 2).unwrap_err();
    assert_eq!(e.fault, LibraryFault::Unreachable, "{e}");
    assert!(e.to_string().contains("cannot connect"), "{e}");
    assert!(
        e.to_string()
            .contains(&format!("endpoint=127.0.0.1:{port}")),
        "{e}"
    );
}

/// The TLS rule at connect time: a plain endpoint that is not loopback (one
/// that reached the client without `Endpoint::parse`) is refused by the
/// rule, before any byte is sent. 192.0.2.1 is TEST-NET-1 (RFC 5737).
#[test]
fn a_plain_endpoint_off_loopback_is_a_tls_refusal() {
    let ep = Endpoint {
        tls: false,
        host: "192.0.2.1".into(),
        port: 9,
        prefix: String::new(),
    };
    let client = Client::new(ep, None, Duration::from_millis(200), None).unwrap();
    let e = client.try_call("GET", "/x", None, 64).unwrap_err();
    assert_eq!(e.fault, Fault::Tls);
    let mut lib = HostedLibrary::new(Library::new(client, "research").unwrap());
    let e = lib.query(b"finding", 2).unwrap_err();
    assert_eq!(e.fault, LibraryFault::TlsRefused, "{e}");
    assert!(e.to_string().contains("rule=tls"), "{e}");
}

/// A query the library does not take is not sent: bytes that are not
/// UTF-8, white space alone, more than 4096 bytes, or a hit bound outside
/// 1 to 64. No connection is made (nothing listens at the port).
#[test]
fn a_query_the_library_does_not_take_is_not_asked() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut lib = open(port, None);
    let long = vec![b'a'; 4097];
    for (query, k, words) in [
        (&b"a\xff"[..], 2, "not UTF-8"),
        (b" \t", 2, "1 to 4096 bytes"),
        (&long, 2, "1 to 4096 bytes"),
        (b"finding", 0, "k is 1 to 64"),
        (b"finding", 65, "k is 1 to 64"),
    ] {
        let e = lib.query(query, k).unwrap_err();
        assert_eq!(e.fault, LibraryFault::NotAsked, "{e}");
        assert!(e.to_string().contains(words), "{e}");
    }
    // Nothing connected: the listener has no pending connection.
    listener.set_nonblocking(true).unwrap();
    assert!(listener.accept().is_err());
    // 4096 bytes and 64 hits are taken (and here fail at the wire, since
    // nothing listens any more).
    drop(listener);
    let e = lib.query(&long[..4096], 64).unwrap_err();
    assert_eq!(e.fault, LibraryFault::Unreachable, "{e}");
}

/// The rules of `om-loop library` hold for the port's endpoint: https is
/// refused without the `tls` feature (naming it), plain http off loopback
/// is refused, a trust root file with a plain endpoint is refused, and a
/// key variable that is not set is refused naming the variable.
#[test]
fn the_endpoint_rules_hold_when_the_port_is_opened() {
    let open = |url: &str, env: Option<&str>, ca: Option<&str>| {
        HostedLibrary::open(
            url,
            "--library",
            "research",
            env,
            ca.map(std::path::Path::new),
            Duration::from_secs(1),
        )
        .map(|_| ())
        .unwrap_err()
        .to_string()
    };
    #[cfg(not(feature = "tls"))]
    {
        let why = open("https://library.example.org", None, None);
        assert!(why.contains("--library") && why.contains("tls"), "{why}");
    }
    let why = open("http://library.example.org:6333", None, None);
    assert!(why.contains("loopback host only"), "{why}");
    let why = open("http://127.0.0.1:6333", None, Some("roots.pem"));
    assert!(
        why.contains("a trust root file was given for a plain loopback endpoint"),
        "{why}"
    );
    let why = open(
        "http://127.0.0.1:6333",
        Some("OM_HOSTED_TEST_PORT_KEY_UNSET"),
        None,
    );
    assert!(why.contains("OM_HOSTED_TEST_PORT_KEY_UNSET"), "{why}");
    let why = HostedLibrary::open(
        "http://127.0.0.1:6333",
        "--library",
        "bad/name",
        None,
        None,
        Duration::from_secs(1),
    )
    .map(|_| ())
    .unwrap_err()
    .to_string();
    assert!(why.contains("a collection name is"), "{why}");
}

/// With TLS built: a peer that does not speak TLS is a TLS refusal by
/// kind, not a write that failed. The peer here is a listener that sends
/// plain bytes at once and closes, where a TLS server's hello belongs.
#[cfg(feature = "tls")]
#[test]
fn a_peer_that_fails_the_handshake_is_a_tls_refusal() {
    use std::io::Write;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        if let Ok((mut s, _)) = listener.accept() {
            let _ = s.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n");
        }
    });
    let mut lib = match HostedLibrary::open(
        &format!("https://127.0.0.1:{port}"),
        "--library",
        "research",
        None,
        None,
        Duration::from_secs(5),
    ) {
        Ok(lib) => lib,
        // A machine with no platform trust roots refuses before any
        // connection; that is the endpoint's rule, not this test's.
        Err(e) => {
            assert!(e.to_string().contains("no trust roots"), "{e}");
            return;
        }
    };
    let e = lib.query(b"finding", 2).unwrap_err();
    assert_eq!(e.fault, LibraryFault::TlsRefused, "{e}");
    assert!(e.to_string().contains("the TLS handshake failed"), "{e}");
}
