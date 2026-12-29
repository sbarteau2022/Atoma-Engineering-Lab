//! TLS 1.3 on the listener, end to end over loopback sockets (packet XPORT-3,
//! ONE_MIND.md §8.4.56): what a client and the server agree on, that tokens
//! stream inside it on both protocols, what is refused, and the two files.
//!
//! The client is the same library as the server's (`common/tls.rs`). What
//! another implementation says of the server is in `evidence/xport/tls/`. The
//! engine's side of the channel is played by the test.
//!
//! Provenance: written in this repository (2026-12-25, packet XPORT-3).

mod common;

use common::process::{listen_addr, run_env, Server, BIN};
use common::serve::{start, Running, WAIT};
use common::tls::*;
use common::{checkpoint, parse_sse, principals_file, BOTH};
use http_body_util::BodyExt;
use hyper::body::{Bytes, Incoming};
use hyper::{Response, StatusCode, Version};
use om_edge::limits::EdgeLimits;
use om_server::tls::{TlsEdge, TlsRefusal};
use om_server::{EngineHandle, Event, FinishReason, ServerConfig};
use std::io::{BufRead, BufReader};
use std::net::SocketAddr;
use std::path::Path;
use std::pin::Pin;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::TcpStream;
use tokio_rustls::client::TlsStream;
use tokio_rustls::rustls::client::{KeyShareSelection, KeyShareSelector};
use tokio_rustls::rustls::crypto::aws_lc_rs::{cipher_suite, default_provider, kx_group};
use tokio_rustls::rustls::crypto::{CryptoProvider, SupportedKxGroup};
use tokio_rustls::rustls::pki_types::CertificateDer;
use tokio_rustls::rustls::{HandshakeKind, NamedGroup, ProtocolVersion};

/// A client that sends a share of its first group and of no other.
#[derive(Debug)]
struct FirstAlone;

impl KeyShareSelector for FirstAlone {
    fn select_key_shares(
        &self,
        _hint: Option<usize>,
        _supported: &[&'static dyn SupportedKxGroup],
    ) -> KeyShareSelection {
        let mut one = KeyShareSelection::new();
        one.insert(0);
        one
    }
}

async fn status(stream: TlsStream<TcpStream>, v: Version, scheme: &str) -> u16 {
    tokio::time::timeout(WAIT, ask(stream, v, request(v, scheme, "/healthz", "")))
        .await
        .unwrap()
        .unwrap()
        .status()
        .as_u16()
}

/// What is left of a body, which must end.
async fn whole(body: Incoming) -> Bytes {
    let end = tokio::time::timeout(WAIT, body.collect()).await;
    end.expect("the body ends").unwrap().to_bytes()
}

async fn unlinked(edge: &Arc<TlsEdge>) -> Running {
    start(EngineHandle::unlinked(), over_tls(edge)).await
}

/// The error stream says so at the first, so the count is what is waited for.
async fn failures(edge: &TlsEdge, want: u64) {
    let until = Instant::now() + WAIT;
    while edge.failed() < want && Instant::now() < until {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(edge.failed(), want);
}

/// Over TLS 1.3, on HTTP/2 and on HTTP/1.1, a token is in the client's hands before the engine has made the next one.
#[tokio::test]
async fn tls_streams_each_token_as_it_is_made_on_both_protocols() {
    for v in BOTH {
        let (_dir, edge) = edge("one");
        let (engine, mut rx) = EngineHandle::channel(4);
        let srv = start(engine, over_tls(&edge)).await;
        let stream = connect(srv.addr, client(None, &[named(v)])).await.unwrap();
        let (_, tls) = stream.get_ref();
        assert_eq!(tls.protocol_version(), Some(ProtocolVersion::TLSv1_3));
        assert_eq!(tls.alpn_protocol(), Some(named(v)));
        assert_eq!(
            tls.negotiated_key_exchange_group().unwrap().name(),
            NamedGroup::X25519MLKEM768
        );
        // The chain came with the certificate: the client knows the root alone.
        assert_eq!(tls.peer_certificates().unwrap().len(), 2);
        assert_eq!(tls.peer_certificates().unwrap()[0], own_certificate("one"));
        let body = r#"{"prompt_tokens":[1],"max_new_tokens":3,"stream":true}"#;
        let call = tokio::spawn(ask(stream, v, request(v, "https", "/v1/generate", body)));
        let sub = tokio::time::timeout(WAIT, rx.recv())
            .await
            .unwrap()
            .unwrap();
        let mut answer = None;
        let mut call = Some(call);
        for token in [41u32, 42, 43] {
            sub.events.send(Event::Token(token)).await.unwrap();
            if let Some(call) = call.take() {
                let resp = tokio::time::timeout(WAIT, call).await.unwrap().unwrap();
                let resp: Response<Incoming> = resp.unwrap();
                assert_eq!((resp.status(), resp.version()), (StatusCode::OK, v));
                answer = Some(resp.into_body());
            }
            let frame = tokio::time::timeout(WAIT, answer.as_mut().unwrap().frame())
                .await
                .expect("the token comes before the next one is made");
            let events = parse_sse(&frame.unwrap().unwrap().into_data().unwrap());
            assert_eq!(events.len(), 1, "{v:?} {events:?}");
            assert_eq!(events[0].1["t"], serde_json::json!([token]), "{v:?}");
        }
        sub.events
            .send(Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: 0,
            })
            .await
            .unwrap();
        let rest = whole(answer.unwrap()).await;
        assert_eq!(parse_sse(&rest).last().unwrap().0, "done", "{v:?}");
        srv.shutdown().await.unwrap();
        assert_eq!(edge.failed(), 0);
    }
}

/// RFC 7301, 3.2: what was agreed is what is spoken, and no protocol in common
/// ends the handshake with an alert that says so.
#[tokio::test]
async fn tls_speaks_the_agreed_protocol_and_no_other() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    let both: [&[u8]; 2] = [b"http/1.1", b"h2"];
    for (offered, want) in [
        (&both[..], Version::HTTP_2),
        (&both[..1], Version::HTTP_11),
        (&both[1..], Version::HTTP_2),
        (&[], Version::HTTP_11),
    ] {
        let stream = connect(srv.addr, client(None, offered)).await.unwrap();
        let agreed = (!offered.is_empty()).then(|| named(want));
        assert_eq!(stream.get_ref().1.alpn_protocol(), agreed);
        assert_eq!(status(stream, want, "https").await, 200, "{offered:?}");
    }
    // One that agreed on HTTP/1.1 and then writes the preface of HTTP/2 is not
    // answered in HTTP/2.
    let mut stream = connect(srv.addr, client(None, &[b"http/1.1"]))
        .await
        .unwrap();
    stream
        .write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\x00\x00\x00\x04\x00\x00\x00\x00\x00")
        .await
        .unwrap();
    let mut out = Vec::new();
    let _ = tokio::time::timeout(WAIT, stream.read_to_end(&mut out)).await;
    assert!(out.is_empty() || out.starts_with(b"HTTP/1.1 "), "{out:?}");

    let e = connect(srv.addr, client(None, &[b"spdy/3"]))
        .await
        .unwrap_err();
    assert!(e.to_string().contains("NoApplicationProtocol"), "{e}");
    failures(&edge, 1).await;
    srv.shutdown().await.unwrap();
}

/// Each group on its own; the hybrid one where the client has it but guessed
/// a curve, which the server asks for (one more round trip); and the list of
/// an ordinary client with curves alone (OpenSSL 3.0), which is served from
/// its first message.
#[tokio::test]
async fn tls_takes_the_hybrid_group_wherever_the_client_has_it() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    let (hybrid, x, p256, p384) = (
        kx_group::X25519MLKEM768,
        kx_group::X25519,
        kx_group::SECP256R1,
        kx_group::SECP384R1,
    );
    for (groups, want, kind) in [
        (&[hybrid, x][..], hybrid, HandshakeKind::Full),
        (
            &[x, hybrid],
            hybrid,
            HandshakeKind::FullWithHelloRetryRequest,
        ),
        (&[x], x, HandshakeKind::Full),
        (&[p256], p256, HandshakeKind::Full),
        (&[x, p256, p384], x, HandshakeKind::Full),
    ] {
        let mut config = client(Some(groups), &[b"http/1.1"]);
        config.kx_selector = &FirstAlone;
        let stream = connect(srv.addr, config).await.unwrap();
        let tls = stream.get_ref().1;
        assert_eq!(
            tls.negotiated_key_exchange_group().unwrap().name(),
            want.name()
        );
        assert_eq!(tls.handshake_kind(), Some(kind), "{:?}", want.name());
        assert_eq!(
            format!("{:?}", tls.negotiated_cipher_suite().unwrap().suite()),
            "TLS13_AES_256_GCM_SHA384"
        );
        assert_eq!(status(stream, Version::HTTP_11, "https").await, 200);
    }
    // Groups this server does not take.
    for group in [kx_group::MLKEM768, p384] {
        let e = connect(srv.addr, client(Some(&[group]), &[]))
            .await
            .unwrap_err();
        assert!(e.to_string().contains("HandshakeFailure"), "{e}");
    }
    srv.shutdown().await.unwrap();
}

/// Of the ciphers both sides have, the server's first is taken, whatever the
/// client puts first.
#[tokio::test]
async fn tls_takes_the_ciphers_in_the_servers_order() {
    use cipher_suite::{
        TLS13_AES_128_GCM_SHA256 as AES_128, TLS13_AES_256_GCM_SHA384 as AES_256,
        TLS13_CHACHA20_POLY1305_SHA256 as CHACHA,
    };
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    for (offered, want) in [
        (&[AES_128, CHACHA, AES_256][..], AES_256),
        (&[AES_128, CHACHA], CHACHA),
        (&[AES_128], AES_128),
    ] {
        let provider = CryptoProvider {
            cipher_suites: offered.to_vec(),
            ..default_provider()
        };
        let stream = connect(srv.addr, client_with(provider, &[b"h2"]))
            .await
            .unwrap();
        let took = stream.get_ref().1.negotiated_cipher_suite().unwrap();
        assert_eq!(took.suite(), want.suite());
    }
    srv.shutdown().await.unwrap();
}

/// Nothing a client keeps from one connection opens the next: no ticket was
/// given, so the second handshake is a full one and takes no early data.
#[tokio::test]
async fn tls_resumes_nothing_and_takes_no_early_data() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    let mut config = client(None, &[b"http/1.1"]);
    config.enable_early_data = true;
    let config = Arc::new(config);
    for _ in 0..2 {
        let mut stream = connect(srv.addr, config.clone()).await.unwrap();
        // The whole answer is read, so a ticket would have been taken in.
        stream
            .write_all(b"GET /healthz HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut out = String::new();
        // RFC 9846, 6.1: the server says that it closes, so an answer that was
        // cut on the way is told from one that ended.
        tokio::time::timeout(WAIT, stream.read_to_string(&mut out))
            .await
            .unwrap()
            .expect("a close_notify before the end");
        assert!(out.starts_with("HTTP/1.1 200 "), "{out}");
        let tls = stream.get_mut().1;
        assert_eq!(tls.handshake_kind(), Some(HandshakeKind::Full));
        assert_eq!(tls.tls13_tickets_received(), 0);
        assert!(tls.early_data().is_none() && !tls.is_early_data_accepted());
    }
    srv.shutdown().await.unwrap();
}

/// A first message of TLS 1.2 (RFC 5246, 7.4.1.2) with a suite and a curve
/// the library knows, and no word of 1.3.
fn hello_of_1_2() -> Vec<u8> {
    let mut body = vec![3, 3];
    body.extend([7; 32]);
    body.push(0);
    body.extend([0, 2, 0xc0, 0x2b]);
    body.extend([1, 0]);
    let mut ext = vec![0, 10, 0, 4, 0, 2, 0, 0x17];
    ext.extend([0, 11, 0, 2, 1, 0]);
    ext.extend([0, 13, 0, 4, 0, 2, 4, 3]);
    body.extend([0, ext.len() as u8]);
    body.extend(ext);
    let mut hello = vec![1, 0, 0, body.len() as u8];
    hello.extend(body);
    let mut record = vec![22, 3, 1, 0, hello.len() as u8];
    record.extend(hello);
    record
}

/// Says `bytes` to the port and returns all it answers until it closes.
async fn say(addr: SocketAddr, bytes: &[u8]) -> Vec<u8> {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(bytes).await.unwrap();
    let mut out = Vec::new();
    let _ = tokio::time::timeout(WAIT, s.read_to_end(&mut out))
        .await
        .expect("the server closes");
    out
}

/// In every build, also one where the relay's client has turned the library's
/// TLS 1.2 on: alert 70, `protocol_version`, fatal. And clear text on the port
/// is no request: nothing of HTTP comes back.
#[tokio::test]
async fn tls_refuses_an_older_version_and_clear_text() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    assert_eq!(
        say(srv.addr, &hello_of_1_2()).await,
        [21, 3, 3, 0, 2, 2, 70]
    );
    failures(&edge, 1).await;
    for (n, clear) in [
        &b"GET /healthz HTTP/1.1\r\nhost: localhost\r\n\r\n"[..],
        b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n",
    ]
    .into_iter()
    .enumerate()
    {
        let out = say(srv.addr, clear).await;
        // At most one alert record (RFC 9846, 5.1 and 6).
        assert!(
            out.is_empty() || (out.len() == 7 && out[0] == 21),
            "{out:?}"
        );
        failures(&edge, 2 + n as u64).await;
    }
    srv.shutdown().await.unwrap();
}

/// RFC 9110, 7.4: over TLS a target that asks for `http` was meant for
/// somewhere else.
#[tokio::test]
async fn tls_takes_https_targets_alone() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    for (scheme, want) in [("https", 200), ("http", 421)] {
        let h2 = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
        assert_eq!(status(h2, Version::HTTP_2, scheme).await, want, "{scheme}");
        let mut h1 = connect(srv.addr, client(None, &[])).await.unwrap();
        let ask = format!(
            "GET {scheme}://localhost/healthz HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n"
        );
        h1.write_all(ask.as_bytes()).await.unwrap();
        let mut out = String::new();
        tokio::time::timeout(WAIT, h1.read_to_string(&mut out))
            .await
            .unwrap()
            .unwrap();
        assert!(out.starts_with(&format!("HTTP/1.1 {want} ")), "{out}");
        if want == 421 {
            assert!(out.contains("other than https"), "{out}");
        }
    }
    srv.shutdown().await.unwrap();
}

/// A client that says nothing keeps the one place for the stated time and no
/// longer; then the next is served.
#[tokio::test]
async fn tls_a_quiet_connection_gives_its_place_back() {
    let (_dir, edge) = edge("one");
    let limit = Duration::from_millis(300);
    let cfg = ServerConfig {
        limits: EdgeLimits {
            max_connections: 1,
            tls_handshake_timeout: limit,
            ..EdgeLimits::STATED
        },
        ..over_tls(&edge)
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let begun = Instant::now();
    assert!(say(srv.addr, b"").await.is_empty());
    assert!(begun.elapsed() >= limit, "{:?}", begun.elapsed());
    failures(&edge, 1).await;
    // Nor may one keep it that agreed on HTTP/2 and then says nothing, or
    // begins to say it.
    for (n, begun) in [(2, &b""[..]), (3, b"PRI * HTTP")] {
        let since = Instant::now();
        let mut quiet = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
        quiet.write_all(begun).await.unwrap();
        quiet.flush().await.unwrap();
        let mut out = Vec::new();
        let _ = tokio::time::timeout(WAIT, quiet.read_to_end(&mut out))
            .await
            .expect("closed");
        assert!(since.elapsed() >= limit, "{:?}", since.elapsed());
        assert_eq!(out.len(), 0);
        failures(&edge, n).await;
    }
    let stream = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
    assert_eq!(status(stream, Version::HTTP_2, "https").await, 200);
    srv.shutdown().await.unwrap();
}

/// A connection that speaks keeps its place for as long as it is open, not only
/// for its handshake: with room for one, the next waits until it has gone.
#[tokio::test]
async fn tls_an_open_connection_holds_its_place() {
    let (_dir, edge) = edge("one");
    let cfg = ServerConfig {
        limits: EdgeLimits {
            max_connections: 1,
            ..EdgeLimits::STATED
        },
        ..over_tls(&edge)
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut open = connect(srv.addr, client(None, &[])).await.unwrap();
    open.write_all(b"GET /healthz HTTP/1.1\r\nhost: localhost\r\n\r\n")
        .await
        .unwrap();
    open.flush().await.unwrap();
    let mut head = [0; 12];
    tokio::time::timeout(WAIT, open.read_exact(&mut head))
        .await
        .expect("answered")
        .unwrap();
    assert_eq!(&head, b"HTTP/1.1 200");
    let mut next = Box::pin(connect(srv.addr, client(None, &[b"h2"])));
    let early = tokio::time::timeout(Duration::from_millis(300), &mut next).await;
    assert!(early.is_err(), "there was no room for it");
    drop(open);
    let next = tokio::time::timeout(WAIT, next)
        .await
        .expect("room")
        .unwrap();
    assert_eq!(status(next, Version::HTTP_2, "https").await, 200);
    srv.shutdown().await.unwrap();
}

/// A client that ends its connection before it has said all of its HTTP/2
/// preface has finished its handshake, so it is not counted among those that
/// did not. With room for one, the next is served after it has been dealt with.
#[tokio::test]
async fn tls_a_client_that_leaves_early_is_no_failed_handshake() {
    let (_dir, edge) = edge("one");
    let cfg = ServerConfig {
        limits: EdgeLimits {
            max_connections: 1,
            ..EdgeLimits::STATED
        },
        ..over_tls(&edge)
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    for begun in [&b""[..], b"PRI * HTTP"] {
        let mut early = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
        early.write_all(begun).await.unwrap();
        early.shutdown().await.unwrap();
        drop(early);
        let next = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
        assert_eq!(status(next, Version::HTTP_2, "https").await, 200);
        assert_eq!(edge.failed(), 0);
    }
    srv.shutdown().await.unwrap();
}

/// Writes at most ten bytes at a time.
struct Trickle<S>(S);

impl<S: AsyncRead + Unpin> AsyncRead for Trickle<S> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_read(cx, buf)
    }
}

impl<S: AsyncWrite + Unpin> AsyncWrite for Trickle<S> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        Pin::new(&mut self.0).poll_write(cx, &buf[..buf.len().min(10)])
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.0).poll_shutdown(cx)
    }
}

/// The first bytes of a connection may come in any pieces.
#[tokio::test]
async fn tls_takes_a_request_that_comes_in_pieces() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    for v in BOTH {
        let stream = connect(srv.addr, client(None, &[named(v)])).await.unwrap();
        let req = request(v, "https", "/healthz", "");
        let resp = tokio::time::timeout(WAIT, ask(Trickle(stream), v, req))
            .await
            .unwrap()
            .unwrap();
        assert_eq!((resp.status(), resp.version()), (StatusCode::OK, v));
    }
    srv.shutdown().await.unwrap();
}

/// A handshake that has not ended carries no request, nor does a connection
/// whose client has agreed on HTTP/2 and said nothing yet, so a server that
/// stops waits for neither, and it is no failure of the client's.
#[tokio::test]
async fn tls_a_server_that_stops_does_not_wait_for_a_handshake() {
    let (_dir, edge) = edge("one");
    let cfg = ServerConfig {
        limits: EdgeLimits {
            tls_handshake_timeout: Duration::from_secs(600),
            ..EdgeLimits::STATED
        },
        ..over_tls(&edge)
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut quiet = TcpStream::connect(srv.addr).await.unwrap();
    let mut agreed = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
    // Both have been accepted once a later connection is served.
    let stream = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
    assert_eq!(status(stream, Version::HTTP_2, "https").await, 200);
    srv.shutdown().await.unwrap();
    let mut out = Vec::new();
    let _ = tokio::time::timeout(WAIT, quiet.read_to_end(&mut out))
        .await
        .expect("closed");
    let _ = tokio::time::timeout(WAIT, agreed.read_to_end(&mut out))
        .await
        .expect("closed");
    assert_eq!((out.len(), edge.failed()), (0, 0));
}

/// An answer that is being streamed when the server stops is finished, over
/// TLS as in clear text.
#[tokio::test]
async fn tls_a_stream_that_is_open_when_the_server_stops_is_finished() {
    for v in BOTH {
        let (_dir, edge) = edge("one");
        let (engine, mut rx) = EngineHandle::channel(4);
        let srv = start(engine, over_tls(&edge)).await;
        let stream = connect(srv.addr, client(None, &[named(v)])).await.unwrap();
        let body = r#"{"prompt_tokens":[1],"max_new_tokens":2,"stream":true}"#;
        let call = tokio::spawn(ask(stream, v, request(v, "https", "/v1/generate", body)));
        let sub = tokio::time::timeout(WAIT, rx.recv())
            .await
            .unwrap()
            .unwrap();
        sub.events.send(Event::Token(1)).await.unwrap();
        let resp = tokio::time::timeout(WAIT, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let stopped = tokio::spawn(srv.shutdown());
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!stopped.is_finished(), "{v:?}");
        sub.events.send(Event::Token(2)).await.unwrap();
        let reason = FinishReason::Length;
        let done = Event::Done {
            reason,
            prefix_hit_tokens: 0,
        };
        sub.events.send(done).await.unwrap();
        let body = whole(resp.into_body()).await;
        assert_eq!(parse_sse(&body).last().unwrap().0, "done", "{v:?}");
        stopped.await.unwrap().unwrap();
    }
}

/// The engine's report says what is spoken and whose certificate it is.
#[tokio::test]
async fn tls_the_engine_report_says_what_is_spoken() {
    let (_dir, edge) = edge("one");
    let srv = unlinked(&edge).await;
    let v = Version::HTTP_2;
    let stream = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
    let resp = tokio::time::timeout(WAIT, ask(stream, v, request(v, "https", "/v1/engine", "")))
        .await
        .expect("answered")
        .unwrap();
    let body = whole(resp.into_body()).await;
    let info: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(info["protocols"], serde_json::json!(["http/1.1", "h2"]));
    assert_eq!(info["limits"]["tls_handshake_timeout_ms"], 10_000);
    assert_eq!(
        info["tls"],
        serde_json::json!({
            "versions": ["TLSv1.3"],
            "groups": ["X25519MLKEM768", "X25519", "secp256r1"],
            "ciphers": [
                "TLS13_AES_256_GCM_SHA384",
                "TLS13_CHACHA20_POLY1305_SHA256",
                "TLS13_AES_128_GCM_SHA256",
            ],
            "early_data": false,
            "resumption": false,
            "client_certificates": false,
            "certificate_sha256": edge.certificate().to_string(),
            "connections_not_opened": 0,
        })
    );
    srv.shutdown().await.unwrap();
}

/// A renewed certificate is given to the connections that come after it; one
/// that is open goes on; a pair that is not taken changes nothing.
#[tokio::test]
async fn tls_a_renewed_certificate_is_taken_and_a_bad_one_is_not() {
    let (dir, edge) = edge("one");
    let (cert, key) = (dir.file("cert.pem"), dir.file("key.pem"));
    let srv = unlinked(&edge).await;
    let shown = || async {
        let stream = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
        stream.get_ref().1.peer_certificates().unwrap()[0].clone()
    };
    let first = edge.certificate();
    let open = connect(srv.addr, client(None, &[b"h2"])).await.unwrap();
    assert_eq!(shown().await, own_certificate("one"));
    // Half of a renewal: the new certificate with the old key.
    lay("two.pem", &cert, 0o644);
    let e = edge.reload().unwrap_err();
    assert!(matches!(e, TlsRefusal::Pair { .. }), "{e}");
    assert_eq!(
        (edge.certificate(), shown().await),
        (first, own_certificate("one"))
    );
    lay("two.key", &key, 0o600);
    edge.reload().unwrap();
    assert_ne!(edge.certificate(), first);
    assert_eq!(shown().await, own_certificate("two"));
    assert_eq!(status(open, Version::HTTP_2, "https").await, 200);
    srv.shutdown().await.unwrap();
}

/// The two files, and that no refusal repeats a line of either.
#[test]
fn tls_files_that_are_not_taken_are_named_and_not_repeated() {
    let (dir, cert, key) = files("one");
    let refused = |c: &Path, k: &Path| {
        let e = TlsEdge::load(c, k).unwrap_err();
        let said = format!("{e} {e:?}");
        for held in ["BEGIN", "MIG", "MII", "MHc", "password"] {
            assert!(!said.contains(held), "{said}");
        }
        e
    };
    // Whoever else can read or write the key.
    for mode in [0o640, 0o604, 0o620, 0o610, 0o601, 0o644, 0o777] {
        lay("one.key", &key, mode);
        let e = refused(&cert, &key);
        let want = matches!(&e, TlsRefusal::KeyOpen { mode: m, .. } if *m == mode);
        assert!(want && e.to_string().contains("chmod 600"), "{mode:o}: {e}");
    }
    for mode in [0o600, 0o400] {
        lay("one.key", &key, mode);
        TlsEdge::load(&cert, &key).unwrap_or_else(|e| panic!("{mode:o}: {e}"));
    }
    // The one that is named is the server's own, whatever follows it.
    let own = TlsEdge::load(&cert, &key).unwrap().certificate();
    let chain = dir.file("chain.pem");
    let both = [fixture("one.pem"), fixture("root.pem")].map(|f| std::fs::read(f).unwrap());
    std::fs::write(&chain, both.concat()).unwrap();
    assert_eq!(TlsEdge::load(&chain, &key).unwrap().certificate(), own);
    // Text around a block counts to the file's size; some kilobytes of it are
    // taken. What is printed of the edge names the certificate.
    let noted = dir.file("noted.pem");
    let note = "a note\n".repeat(600);
    std::fs::write(&noted, [note.into_bytes(), both[0].clone()].concat()).unwrap();
    let edge = TlsEdge::load(&noted, &key).unwrap();
    assert!(format!("{edge:?}").contains(&format!("certificate: {:?}", edge.certificate())));
    // A link is followed, and the file behind it is what is judged.
    let link = dir.file("link.pem");
    std::os::unix::fs::symlink(&key, &link).unwrap();
    TlsEdge::load(&cert, &link).unwrap();
    lay("one.key", &key, 0o644);
    assert!(matches!(refused(&cert, &link), TlsRefusal::KeyOpen { .. }));

    let two = dir.file("two.key");
    lay("two.key", &two, 0o600);
    let e = refused(&cert, &two);
    assert!(matches!(e, TlsRefusal::Pair { .. }), "{e}");
    let locked = dir.file("locked.key");
    lay("one-locked.key", &locked, 0o600);
    let no_key = |path: &Path| TlsRefusal::NoKey { path: path.into() };
    assert_eq!(refused(&cert, &locked), no_key(&locked));
    // The files the wrong way round, and one that holds nothing.
    lay("one.pem", &two, 0o600);
    assert_eq!(refused(&cert, &two), no_key(&two));
    let empty = dir.file("empty");
    std::fs::write(&empty, "").unwrap();
    let no_cert = |path: &Path| TlsRefusal::NoCertificate { path: path.into() };
    lay("one.key", &key, 0o600);
    assert_eq!(refused(&empty, &key), no_cert(&empty));
    assert_eq!(refused(&key, &key), no_cert(&key));
    // Two keys: which one is meant is not guessed.
    let keys = [
        std::fs::read(fixture("one.key")).unwrap(),
        std::fs::read(fixture("two.key")).unwrap(),
    ];
    std::fs::write(&key, keys.concat()).unwrap();
    let e = refused(&cert, &key);
    assert!(matches!(e, TlsRefusal::ManyKeys { count: 2, .. }), "{e}");
    // What is no file, and what is too large.
    let gone = dir.file("gone");
    assert!(matches!(refused(&gone, &key), TlsRefusal::Read { .. }));
    assert!(matches!(refused(&dir.0, &key), TlsRefusal::NotAFile { .. }));
    // A pipe is told from a file before it is opened: opening waits for a writer.
    let pipe = dir.file("pipe");
    let made = Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let (say, said) = std::sync::mpsc::channel();
    let of_the_pipe = key.clone();
    std::thread::spawn(move || say.send(TlsEdge::load(&pipe, &of_the_pipe).unwrap_err()));
    let why = said.recv_timeout(WAIT).expect("it does not wait");
    assert!(matches!(why, TlsRefusal::NotAFile { .. }));
    std::fs::write(&gone, vec![b'\n'; 1024 * 1024 + 1]).unwrap();
    assert!(matches!(refused(&gone, &key), TlsRefusal::TooLarge { .. }));
}

fn as_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

/// The certificate a request is answered with.
async fn shown(addr: SocketAddr) -> CertificateDer<'static> {
    let stream = connect(addr, client(None, &[b"h2"])).await.unwrap();
    let own = stream.get_ref().1.peer_certificates().unwrap()[0].clone();
    assert_eq!(status(stream, Version::HTTP_2, "https").await, 200);
    own
}

fn hangup(pid: u32) {
    let sent = Command::new("kill")
        .args(["-HUP", &pid.to_string()])
        .status();
    assert!(sent.unwrap().success());
}

/// The program: the flags, what it says, the listen rule and SIGHUP.
#[test]
fn tls_binary_serves_https_and_reads_the_files_again_on_sighup() {
    let (dir, cert, key) = files("one");
    let args = [
        "--listen",
        "0.0.0.0:0",
        "--unauthenticated-listen",
        "--tls-cert",
        as_str(&cert),
        "--tls-key",
        as_str(&key),
    ];
    let mut srv = Server::start(&args);
    let line = srv.wait_for("listening on");
    assert!(line.contains("(TLS 1.3 only: HTTP/1.1 and h2)"), "{line}");
    let first = TlsEdge::load(&cert, &key).unwrap().certificate();
    let says = format!(
        "om-server: tls: 1.3 only; certificate sha256 {first} from {}",
        cert.display()
    );
    assert!(srv.seen.contains(&says), "{:#?}", srv.seen);
    let addr = SocketAddr::from(([127, 0, 0, 1], listen_addr(&line).port()));
    let rt = tokio::runtime::Runtime::new().unwrap();
    let shown = || rt.block_on(shown(addr));
    assert_eq!(shown(), own_certificate("one"));
    // A key that others can read is not taken, and the server goes on.
    lay("two.pem", &cert, 0o644);
    lay("two.key", &key, 0o644);
    hangup(srv.child.id());
    let kept = srv.wait_for("the certificate in use stays");
    assert!(kept.contains(&format!("(sha256 {first})")), "{kept}");
    assert_eq!(shown(), own_certificate("one"));
    lay("two.key", &key, 0o600);
    hangup(srv.child.id());
    srv.wait_for("tls: files read again");
    assert_eq!(shown(), own_certificate("two"));
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    drop(dir);
}

/// Loading a model takes minutes and a certificate may be renewed in them. The
/// checkpoint here names one weight file of a 16 MB header 4,000 times, and
/// each is read, so the program stays where it loads.
#[test]
fn tls_binary_takes_a_sighup_while_it_loads() {
    let (dir, cert, key) = files("one");
    let model = checkpoint("tls-loads", 260);
    let run_dir = dir.file("run");
    let header = format!(r#"{{"__metadata__":{{"a":"{}"}}}}"#, "a".repeat(16 << 20));
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(header.as_bytes());
    std::fs::write(model.file("long"), file).unwrap();
    for i in 0..4000 {
        std::os::unix::fs::symlink("long", model.file(&format!("{i}.safetensors"))).unwrap();
    }
    let mut srv = Server::start(&[
        "--listen",
        "127.0.0.1:0",
        "--tls-cert",
        as_str(&cert),
        "--tls-key",
        as_str(&key),
        "--engine",
        "reference",
        "--model",
        as_str(&model.0),
        "--run-dir",
        as_str(&run_dir),
    ]);
    srv.wait_for("om-server: reading ");
    lay("two.pem", &cert, 0o644);
    lay("two.key", &key, 0o600);
    let fresh = TlsEdge::load(&cert, &key).unwrap().certificate();
    hangup(srv.child.id());
    let said = srv.wait_for("tls: files read again");
    assert!(said.contains(&fresh.to_string()), "{said}");
    assert!(srv.child.try_wait().unwrap().is_none(), "it still loads");
}

/// A process that does not outlive the test, passed or failed.
struct Killed(std::process::Child);

impl Drop for Killed {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Whoever closes the terminal or the log pipe the server writes to does not
/// end the renewals: the second one is taken as the first was.
#[test]
fn tls_binary_goes_on_renewing_when_its_error_stream_is_gone() {
    let (_dir, cert, key) = files("one");
    let child = Command::new(BIN)
        .args(["--listen", "127.0.0.1:0", "--tls-cert", as_str(&cert)])
        .args(["--tls-key", as_str(&key)])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut child = Killed(child);
    let said = BufReader::new(child.0.stderr.take().unwrap());
    let (told, line) = std::sync::mpsc::channel();
    // It ends, and closes the stream, at the line that is waited for.
    let reader = std::thread::spawn(move || {
        let mut lines = said.lines().map_while(Result::ok);
        let _ = told.send(lines.find(|l| l.contains("listening on")));
    });
    let line = line.recv_timeout(Duration::from_secs(60)).expect("a line");
    let addr = listen_addr(&line.expect("it listens"));
    reader.join().unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();
    let mut renewed = Vec::new();
    for pair in ["two", "one", "two"] {
        lay(&format!("{pair}.pem"), &cert, 0o644);
        lay(&format!("{pair}.key"), &key, 0o600);
        hangup(child.0.id());
        let until = Instant::now() + WAIT;
        while rt.block_on(shown(addr)) != own_certificate(pair) && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(5));
        }
        renewed.push(rt.block_on(shown(addr)) == own_certificate(pair));
    }
    assert_eq!(renewed, [true; 3]);
}

#[test]
fn tls_binary_does_not_start_on_what_it_cannot_keep() {
    let (dir, cert, key) = files("one");
    let log = dir.file("auth.log");
    let who = [("operator", "ci", "a-token-for-this-test-0123456789")];
    let who = principals_file(&dir.file("who"), &who);
    let gated = ["--principals", as_str(&who), "--auth-log", as_str(&log)];
    // A token alone does not make an address other machines reach safe.
    let (code, _, err) = run_env(&[&["--listen", "0.0.0.0:0"], &gated[..]].concat(), &[]);
    assert_eq!(code, Some(2), "{err}");
    for words in ["clear text", "--tls-cert FILE", "--clear-text-listen"] {
        assert!(err.contains(words), "{words}: {err}");
    }
    lay("one.key", &key, 0o640);
    let tls = ["--tls-cert", as_str(&cert), "--tls-key", as_str(&key)];
    let (code, _, err) = run_env(&[&tls[..], &gated].concat(), &[]);
    assert_eq!(code, Some(1), "{err}");
    assert!(
        err.contains("other accounts can reach the private key"),
        "{err}"
    );
    assert!(!log.exists(), "refused before the log was opened");
}
