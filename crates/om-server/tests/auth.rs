//! The authentication gate in front of every route (packet SEC-1), over real
//! loopback sockets, on HTTP/1.1 and cleartext HTTP/2, and once through the
//! binary itself.
//!
//! No engine is scripted: where a test needs the far side of the engine's
//! channel it holds the receiver, so "reached no engine" is read off a queue
//! that would have filled. The control, the same requests with the right
//! credential, does fill it.
//!
//! Provenance: written in this repository (2026-12-23, packet SEC-1, card
//! evidence/review/sec-r22.txt). No source file is carried.

mod common;

use bytes::Bytes;
use common::process::{listen_addr, run_env, Server, BIN};
use common::serve::start;
use common::{text_edge, Answer, Dir, BOTH};
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame};
use hyper::client::conn::{http1, http2};
use hyper::{Method, Request, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use om_server::auth::{head_path, verify_log, CredentialDigest, EdgePolicy, Gate, RefusalRate};
use om_server::engine::Liveness;
use om_server::{BackendInfo, EngineHandle, EngineKind, Event, FinishReason, ServerConfig};
use std::net::SocketAddr;
use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const WAIT: Duration = Duration::from_secs(10);
const TOKEN: &str = "qT7~vK2>mX9?dR4wLz8+Hy3/Bn6_Js1-Gf5cPu0eWa.ViNoE";
const GENERATE: [&str; 3] = ["/v1/generate", "/v1/completions", "/v1/chat/completions"];
const ASK: &str = r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#;

fn bearer(token: &str) -> String {
    format!("Bearer {token}")
}

fn token_policy() -> EdgePolicy {
    EdgePolicy::token(CredentialDigest::of(TOKEN.as_bytes()))
}

/// A gate over a log in `dir`, and the configuration that carries it. The
/// text routes have a tokenizer, so a request they took would reach an engine.
fn gated(dir: &Dir, policy: EdgePolicy) -> (Arc<Gate>, ServerConfig) {
    let gate = Arc::new(Gate::open(policy, &dir.file("auth.log")).unwrap());
    let cfg = ServerConfig {
        auth: Some(gate.clone()),
        text: Some(text_edge()),
        ..ServerConfig::default()
    };
    (gate, cfg)
}

/// The log's frames, after the whole file verified against the gate's head.
fn frames(dir: &Dir, gate: &Gate) -> u64 {
    let bytes = std::fs::read(dir.file("auth.log")).unwrap();
    let (frames, head) = gate.head();
    assert_eq!(verify_log(&bytes, gate.policy(), &head), Ok(frames));
    frames
}

/// One kept connection. An HTTP/1.1 answer that says `connection: close` (a
/// request refused before its body was read) ends it, and the next request
/// opens another, as a client does.
enum Conn {
    One(http1::SendRequest<Full<Bytes>>, SocketAddr),
    Two(http2::SendRequest<Full<Bytes>>, SocketAddr),
}

impl Conn {
    async fn open(v: Version, addr: SocketAddr) -> Conn {
        let io = TokioIo::new(TcpStream::connect(addr).await.unwrap());
        if v == Version::HTTP_2 {
            let (send, conn) = http2::handshake(TokioExecutor::new(), io).await.unwrap();
            tokio::spawn(conn);
            Conn::Two(send, addr)
        } else {
            let (send, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(conn);
            Conn::One(send, addr)
        }
    }

    /// One request with these `Authorization` fields, and its whole answer.
    async fn ask(&mut self, method: Method, path: &str, auth: &[&str], body: &[u8]) -> Answer {
        let uri = match self {
            Conn::One(..) => path.to_string(),
            Conn::Two(_, addr) => format!("http://{addr}{path}"),
        };
        let mut req = Request::builder().method(method).uri(uri);
        if let Conn::One(..) = self {
            req = req.header("host", "localhost");
        }
        for a in auth {
            req = req.header("authorization", *a);
        }
        let req = req.body(Full::new(Bytes::copy_from_slice(body))).unwrap();
        let answer = async {
            let resp = match self {
                Conn::One(send, _) => {
                    send.ready().await.unwrap();
                    send.send_request(req).await.unwrap()
                }
                Conn::Two(send, _) => send.send_request(req).await.unwrap(),
            };
            let (head, body) = resp.into_parts();
            Answer {
                status: head.status,
                headers: head.headers,
                body: body.collect().await.unwrap().to_bytes(),
            }
        };
        let answer = tokio::time::timeout(WAIT, answer).await.expect("an answer");
        if let Conn::One(_, addr) = *self {
            if (answer.headers.get("connection")).is_some_and(|v| v == "close") {
                *self = Conn::open(Version::HTTP_11, addr).await;
            }
        }
        answer
    }
}

fn message(a: &Answer) -> String {
    a.json()["error"]["message"].as_str().unwrap().to_string()
}

/// What is shown, and the words the refusal must say.
fn not_right() -> Vec<(&'static str, Vec<String>, &'static str)> {
    let near = format!("{}w", &TOKEN[..TOKEN.len() - 1]);
    let malformed = "the Authorization field is not one Bearer credential";
    let wrong = "the credential is not this server's";
    vec![
        (
            "absent",
            vec![],
            "this route needs an Authorization: Bearer credential",
        ),
        ("no scheme", vec![TOKEN.into()], malformed),
        (
            "a second space",
            vec![format!("Bearer  {TOKEN}")],
            malformed,
        ),
        (
            "comma joined",
            vec![format!("Bearer x, Bearer {TOKEN}")],
            malformed,
        ),
        (
            "too long",
            vec![bearer(&"a".repeat(513))],
            "the credential is longer than any this server takes",
        ),
        ("wrong", vec![bearer(&"b".repeat(64))], wrong),
        ("near", vec![bearer(&near)], wrong),
        ("cut short", vec![bearer(&TOKEN[..TOKEN.len() - 1])], wrong),
        ("in capitals", vec![bearer(&TOKEN.to_uppercase())], wrong),
        ("doubled", vec![bearer("x"), bearer(TOKEN)], malformed),
        ("twice right", vec![bearer(TOKEN), bearer(TOKEN)], malformed),
    ]
}

#[tokio::test]
async fn auth_denied_request_reaches_no_engine() {
    for v in BOTH {
        let dir = Dir::new("auth-denied");
        let (gate, cfg) = gated(&dir, token_policy());
        let (engine, mut rx) = EngineHandle::channel(64);
        let srv = start(engine, cfg).await;
        let mut asked = 0;
        for (what, auth, words) in not_right() {
            let auth: Vec<&str> = auth.iter().map(String::as_str).collect();
            for (method, path) in GENERATE.map(|p| (Method::POST, p)).into_iter().chain([
                (Method::GET, "/v1/engine"),
                (Method::GET, "/v1/models"),
                (Method::POST, "/no-such-route"),
                (Method::DELETE, "/v1/generate"),
            ]) {
                let mut c = Conn::open(v, srv.addr).await;
                let a = c.ask(method, path, &auth, ASK.as_bytes()).await;
                assert_eq!(a.status, 401, "{v:?} {what} {path}");
                // Only a token that was read as one and is not right.
                let shown = if words.contains("Authorization") {
                    ""
                } else {
                    r#", error="invalid_token""#
                };
                assert_eq!(
                    a.header("www-authenticate"),
                    format!(r#"Bearer realm="om-server"{shown}"#),
                    "{what}"
                );
                assert_eq!(a.header("x-om-auth-seq"), asked.to_string());
                assert_eq!(a.json()["error"]["code"], "unauthenticated");
                assert_eq!(message(&a), format!("edge.auth: {words}"), "{what}");
                asked += 1;
            }
        }
        assert!(
            rx.try_recv().is_err(),
            "a denied request reached the engine"
        );
        assert_eq!(frames(&dir, &gate), asked);

        // The control: the same queue fills when the credential is right.
        let chat =
            r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":2}"#;
        let text = r#"{"prompt":"abc","temperature":0,"max_tokens":2}"#;
        for (path, body) in GENERATE.into_iter().zip([ASK, text, chat]) {
            let addr = srv.addr;
            let call = tokio::spawn(async move {
                let mut c = Conn::open(v, addr).await;
                c.ask(Method::POST, path, &[&bearer(TOKEN)], body.as_bytes())
                    .await
            });
            let sub = tokio::time::timeout(WAIT, rx.recv()).await;
            let sub = sub.unwrap_or_else(|_| panic!("{path}: nothing reached the engine"));
            drop(sub);
            let _ = call.await;
        }
        srv.shutdown().await.unwrap();
    }
}

/// A body that is declared and never comes.
struct Never;

impl Body for Never {
    type Data = Bytes;
    type Error = std::convert::Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        _: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Self::Error>>> {
        Poll::Pending
    }
}

/// Everything the server says to `bytes` on a new connection, up to its close
/// or half a second of silence.
async fn raw(addr: SocketAddr, bytes: &[u8]) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(bytes).await.unwrap();
    heard(&mut s, Duration::from_millis(500)).await
}

async fn heard(s: &mut TcpStream, quiet: Duration) -> String {
    let mut out = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut wait = WAIT;
    while let Ok(Ok(n)) = tokio::time::timeout(wait, s.read(&mut chunk)).await {
        if n == 0 {
            break;
        }
        out.extend(&chunk[..n]);
        wait = quiet;
    }
    String::from_utf8(out).unwrap()
}

/// The status of every answer in `text`, in order.
fn statuses(text: &str) -> Vec<u16> {
    text.split("HTTP/1.1 ")
        .skip(1)
        .map(|r| r[..3].parse().unwrap())
        .collect()
}

#[tokio::test]
async fn auth_refuses_before_the_body_is_read() {
    let limit = Duration::from_secs(2);
    let dir = Dir::new("auth-head-only");
    let (_, cfg) = gated(&dir, token_policy());
    let (engine, _rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg).await;
    for path in GENERATE {
        for framing in [
            "content-length: 1048576",
            "content-length: 1048576\r\nexpect: 100-continue",
            "content-length: 99999999999",
            "transfer-encoding: chunked",
        ] {
            let head = format!("POST {path} HTTP/1.1\r\nhost: localhost\r\n{framing}\r\n\r\n");
            let said = tokio::time::timeout(limit, raw(srv.addr, head.as_bytes()))
                .await
                .unwrap_or_else(|_| panic!("{path} {framing}: waited for the body"));
            // No `100 Continue` either: nobody asks for a body to refuse it.
            assert_eq!(statuses(&said), [401], "{path} {framing}: {said}");
        }
        let io = TokioIo::new(TcpStream::connect(srv.addr).await.unwrap());
        let (mut send, conn) = http2::handshake(TokioExecutor::new(), io).await.unwrap();
        tokio::spawn(conn);
        let req = Request::post(format!("http://{}{path}", srv.addr))
            .body(Never)
            .unwrap();
        let resp = tokio::time::timeout(limit, send.send_request(req))
            .await
            .unwrap_or_else(|_| panic!("{path} h2: waited for the body"));
        assert_eq!(resp.unwrap().status(), 401);
    }
    srv.shutdown().await.unwrap();

    // The instrument: with no gate the same head waits for its body.
    let (engine, _rx) = EngineHandle::channel(4);
    let cfg = ServerConfig {
        drain_timeout: Duration::from_millis(100),
        ..ServerConfig::default()
    };
    let srv = start(engine, cfg).await;
    let mut s = TcpStream::connect(srv.addr).await.unwrap();
    s.write_all(b"POST /v1/generate HTTP/1.1\r\nhost: localhost\r\ncontent-length: 9\r\n\r\n")
        .await
        .unwrap();
    let early = tokio::time::timeout(Duration::from_millis(500), s.read_u8()).await;
    assert!(early.is_err(), "answered without a body");
}

#[tokio::test]
async fn auth_right_credential_reaches_the_engine() {
    for v in BOTH {
        for scheme in ["Bearer", "bearer", "BEARER"] {
            let dir = Dir::new("auth-right");
            let (gate, cfg) = gated(&dir, token_policy());
            let (engine, mut rx) = EngineHandle::channel(4);
            let srv = start(engine, cfg).await;
            let addr = srv.addr;
            let shown = format!("{scheme} {TOKEN}");
            let call = tokio::spawn(async move {
                let mut c = Conn::open(v, addr).await;
                c.ask(Method::POST, "/v1/generate", &[&shown], ASK.as_bytes())
                    .await
            });
            let sub = tokio::time::timeout(WAIT, rx.recv())
                .await
                .expect("a submission")
                .unwrap();
            assert_eq!(sub.request.prompt_tokens, [1, 2]);
            sub.events.send(Event::Token(7)).await.unwrap();
            let done = Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: 0,
            };
            sub.events.send(done).await.unwrap();
            let a = call.await.unwrap();
            assert_eq!(a.status, 200);
            assert_eq!(a.header("x-om-auth-seq"), "0");
            assert_eq!(frames(&dir, &gate), 1);
            srv.shutdown().await.unwrap();
        }
    }
}

#[tokio::test]
async fn auth_healthz_stays_public() {
    let dir = Dir::new("auth-health");
    let (gate, cfg) = gated(&dir, token_policy());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut asked = 0;
    for v in BOTH {
        let mut c = Conn::open(v, srv.addr).await;
        let mut every = not_right();
        every.push(("right", vec![bearer(TOKEN)], ""));
        for (what, auth, _) in every {
            let auth: Vec<&str> = auth.iter().map(String::as_str).collect();
            let a = c.ask(Method::GET, "/healthz", &auth, b"").await;
            assert_eq!((a.status.as_u16(), &a.body[..]), (200, &b"ok\n"[..]));
            assert_eq!(a.header("x-om-auth-seq"), asked.to_string(), "{what}");
            asked += 1;
        }
        // An answer to HEAD has no body on either protocol.
        let a = c.ask(Method::HEAD, "/healthz", &[], b"").await;
        assert_eq!((a.status.as_u16(), a.body.len()), (200, 0));
        asked += 1;
    }
    assert_eq!(frames(&dir, &gate), asked);
    // Nothing shown was examined, so no digest of it is kept: every frame is
    // the shortest one, whatever was sent.
    let log = std::fs::read(dir.file("auth.log")).unwrap();
    assert_eq!(log.len() as u64, 13 + asked * (4 + 94 + 32));
    srv.shutdown().await.unwrap();
}

/// Forty requests on one connection, in this order.
fn mix() -> Vec<(Method, &'static str, Vec<String>, u16)> {
    let none = Vec::new;
    let right = || vec![bearer(TOKEN)];
    let wrong = || vec![bearer("nobody")];
    let one = [
        (Method::GET, "/healthz", none(), 200),
        (Method::GET, "/v1/engine", right(), 200),
        // The credential of the request before does not stay behind.
        (Method::GET, "/v1/engine", none(), 401),
        (Method::POST, "/v1/generate", wrong(), 401),
        (Method::GET, "/v1/models", right(), 200),
        (Method::GET, "/no-such-route", right(), 404),
        (Method::GET, "/no-such-route", none(), 401),
        (Method::PUT, "/v1/generate", right(), 405),
        (Method::POST, "/v1/chat/completions", vec!["x".into()], 401),
        (Method::HEAD, "/v1/engine", wrong(), 401),
    ];
    one.iter().cloned().cycle().take(40).collect()
}

#[tokio::test]
async fn auth_every_decision_is_one_frame() {
    let mut logs = Vec::new();
    for v in [Version::HTTP_11, Version::HTTP_11, Version::HTTP_2] {
        let dir = Dir::new("auth-frames");
        let (gate, cfg) = gated(&dir, token_policy());
        let srv = start(EngineHandle::unlinked(), cfg).await;
        let mut c = Conn::open(v, srv.addr).await;
        for (i, (method, path, auth, status)) in mix().into_iter().enumerate() {
            let auth: Vec<&str> = auth.iter().map(String::as_str).collect();
            let a = c.ask(method, path, &auth, b"").await;
            assert_eq!(a.status, status, "{i} {path}");
            assert_eq!(a.header("x-om-auth-seq"), i.to_string());
        }
        assert_eq!(frames(&dir, &gate), 40);
        srv.shutdown().await.unwrap();
        logs.push(std::fs::read(dir.file("auth.log")).unwrap());
    }
    // No clock, no address, no protocol: the same requests, the same bytes.
    assert!(logs[0] == logs[1] && logs[0] == logs[2]);
}

/// Requests in flight together, on many connections: still one frame each,
/// each answer with its own number.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn auth_frames_are_one_each_when_requests_race() {
    let dir = Dir::new("auth-race");
    // 640 requests at once, most of them refused: a rate that leaves none of
    // them out, so that every one is a frame and the numbers can be counted.
    let wide = RefusalRate {
        per_second: 1,
        burst: 1_000_000,
    };
    let gate = Gate::open_at_rate(token_policy(), &dir.file("auth.log"), wide).unwrap();
    let gate = Arc::new(gate);
    let cfg = ServerConfig {
        auth: Some(gate.clone()),
        text: Some(text_edge()),
        ..ServerConfig::default()
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut calls = Vec::new();
    for n in 0..16 {
        let addr = srv.addr;
        calls.push(tokio::spawn(async move {
            let mut c = Conn::open(BOTH[n % 2], addr).await;
            let mut seen = Vec::new();
            for (method, path, auth, status) in mix() {
                let auth: Vec<&str> = auth.iter().map(String::as_str).collect();
                let a = c.ask(method, path, &auth, b"").await;
                assert_eq!(a.status, status);
                seen.push(a.header("x-om-auth-seq").parse::<u64>().unwrap());
            }
            assert!(seen.is_sorted(), "{seen:?}");
            seen
        }));
    }
    let mut all = Vec::new();
    for c in calls {
        all.extend(c.await.unwrap());
    }
    all.sort_unstable();
    assert!(all.into_iter().eq(0..640));
    assert_eq!(frames(&dir, &gate), 640);
    srv.shutdown().await.unwrap();
}

fn base64(bytes: &[u8], alphabet_end: &[u8; 2]) -> String {
    let mut alphabet: Vec<u8> = (b'A'..=b'Z')
        .chain(b'a'..=b'z')
        .chain(b'0'..=b'9')
        .collect();
    alphabet.extend(alphabet_end);
    let mut out = String::new();
    // The token's length is a multiple of three, so nothing is padded.
    for c in bytes.as_chunks::<3>().0 {
        let n = u32::from(c[0]) << 16 | u32::from(c[1]) << 8 | u32::from(c[2]);
        for shift in [18, 12, 6, 0] {
            out.push(alphabet[(n >> shift & 63) as usize] as char);
        }
    }
    out
}

/// The token as it is, in hex, in base64 and in base64url.
fn forms() -> [String; 4] {
    assert_eq!(TOKEN.len() % 3, 0);
    [
        TOKEN.to_string(),
        TOKEN.bytes().map(|b| format!("{b:02x}")).collect(),
        base64(TOKEN.as_bytes(), b"+/"),
        base64(TOKEN.as_bytes(), b"-_"),
    ]
}

/// Not the whole of it, and no sixteen characters of it either.
fn assert_no_token(what: &str, bytes: &[u8]) {
    for form in forms() {
        for part in form.as_bytes().windows(16) {
            let found = bytes.windows(16).any(|w| w == part);
            assert!(!found, "{what} holds a part of the token, as in {form}");
        }
    }
}

#[tokio::test]
async fn auth_token_bytes_appear_nowhere() {
    assert_eq!(base64(b"Man>>>???", b"+/"), "TWFuPj4+Pz8/");
    let near = format!("{TOKEN}x");
    for v in BOTH {
        let dir = Dir::new("auth-secret");
        let (gate, cfg) = gated(&dir, token_policy());
        assert_no_token("Debug of the configuration", format!("{cfg:?}").as_bytes());
        let srv = start(EngineHandle::unlinked(), cfg).await;
        let mut c = Conn::open(v, srv.addr).await;
        let every = [
            vec![bearer(TOKEN)],
            vec![TOKEN.to_string()],
            vec![format!("Bearer  {TOKEN}")],
            vec![bearer(TOKEN), bearer(TOKEN)],
            vec![bearer(&near)],
            vec![bearer(&TOKEN.repeat(20))],
        ];
        for auth in &every {
            let auth: Vec<&str> = auth.iter().map(String::as_str).collect();
            for (method, path) in [
                (Method::GET, "/healthz"),
                (Method::GET, "/v1/engine"),
                (Method::POST, "/v1/generate"),
                (Method::GET, "/v1/chat/completions"),
                (Method::GET, "/nowhere"),
            ] {
                let a = c.ask(method, path, &auth, b"").await;
                assert_no_token(path, &a.body);
                assert_no_token(path, format!("{:?}", a.headers).as_bytes());
            }
        }
        srv.shutdown().await.unwrap();
        assert_no_token("Debug of the gate", format!("{gate:?}").as_bytes());
        let (_, head) = gate.finish().unwrap();
        let log = dir.file("auth.log");
        assert_no_token("the log", &std::fs::read(&log).unwrap());
        assert_no_token("the head", &std::fs::read(head_path(&log)).unwrap());
        let cut = std::fs::read(&log).unwrap();
        let refusal = verify_log(&cut[..cut.len() - 1], gate.policy(), &head).unwrap_err();
        assert_no_token("a refusal", format!("{refusal} {refusal:?}").as_bytes());
    }
}

#[tokio::test]
async fn auth_open_gate_records_anonymous() {
    let dir = Dir::new("auth-open");
    let (gate, cfg) = gated(&dir, EdgePolicy::open());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    for v in BOTH {
        let mut c = Conn::open(v, srv.addr).await;
        let a = c.ask(Method::GET, "/v1/engine", &[], b"").await;
        assert_eq!(a.status, 200);
        assert_eq!(a.json()["auth"]["open"], true);
        assert_eq!(a.json()["auth"]["policy"], gate.policy_digest().to_string());
        // A client's key for some other service: served, and not recorded.
        let a = c
            .ask(
                Method::POST,
                "/v1/generate",
                &["Bearer sk-other"],
                ASK.as_bytes(),
            )
            .await;
        assert_eq!(a.status, 501);
        assert_eq!(c.ask(Method::GET, "/nope", &["x"], b"").await.status, 404);
    }
    assert_eq!(frames(&dir, &gate), 6);
    let log = std::fs::read(dir.file("auth.log")).unwrap();
    assert_eq!(log.len(), 13 + 6 * (4 + 94 + 32));
    srv.shutdown().await.unwrap();
}

/// A server that was given no gate answers as it did: the same whether a
/// credential is shown or not, and nothing of the gate in any answer. (The
/// transport suite, unchanged, holds the bodies.)
#[tokio::test]
async fn auth_no_gate_changes_no_answer() {
    let cfg = ServerConfig {
        max_body_bytes: 256,
        ..ServerConfig::default()
    };
    assert_eq!(ServerConfig::default().auth, None);
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let big = "7".repeat(300);
    for v in BOTH {
        for (method, path, body, status, code) in [
            (Method::GET, "/healthz", "", 200, None),
            (Method::GET, "/v1/engine", "", 200, None),
            (Method::GET, "/v1/models", "", 200, None),
            (Method::POST, "/v1/generate", ASK, 501, Some("hole")),
            (Method::POST, "/v1/generate", "no", 400, Some("invalid")),
            (Method::POST, "/v1/generate", &big, 413, Some("too_large")),
            (Method::POST, "/v1/completions", "{}", 501, Some("hole")),
            (Method::GET, "/v1/generate", "", 405, Some("method")),
            (Method::GET, "/nope", "", 404, Some("not_found")),
        ] {
            let mut answers = Vec::new();
            for auth in [&[][..], &["Bearer x"], &["", "y"]] {
                let mut c = Conn::open(v, srv.addr).await;
                let mut a = c.ask(method.clone(), path, auth, body.as_bytes()).await;
                assert_eq!(a.status, status, "{path}: {:?}", a.body);
                if let Some(code) = code {
                    let said = a.json()["error"]["code"].as_str().unwrap().to_string();
                    assert!(said.starts_with(code), "{path}: {said}");
                }
                assert!(!a.headers.contains_key("x-om-auth-seq"));
                assert!(!a.headers.contains_key("www-authenticate"));
                a.headers.remove("date");
                answers.push((a.headers, a.body));
            }
            assert!(answers.iter().all(|a| *a == answers[0]), "{v:?} {path}");
            if path == "/v1/engine" {
                let info: serde_json::Value = serde_json::from_slice(&answers[0].1).unwrap();
                assert!(info.get("auth").is_none());
            }
        }
    }
    srv.shutdown().await.unwrap();
}

/// Packet HARDEN-1, over the wire. A caller with no right credential cannot
/// make the log grow as fast as it asks: past the rate it is answered 429 and
/// counted. Through the same flood the health route answers, the operator is
/// served and recorded, and the log verifies.
#[tokio::test]
async fn auth_a_flood_without_the_credential_does_not_fill_the_log() {
    const ASKS: u64 = 60;
    for v in BOTH {
        let dir = Dir::new("auth-flood");
        let rate = RefusalRate {
            per_second: 1,
            burst: 8,
        };
        let gate = Gate::open_at_rate(token_policy(), &dir.file("auth.log"), rate).unwrap();
        let gate = Arc::new(gate);
        let cfg = ServerConfig {
            auth: Some(gate.clone()),
            ..ServerConfig::default()
        };
        let srv = start(EngineHandle::unlinked(), cfg).await;
        let began = std::time::Instant::now();
        let mut c = Conn::open(v, srv.addr).await;
        let wrong = bearer("this-is-not-the-token-of-this-server-0000");
        let (mut written, mut spared) = (0u64, 0u64);
        for n in 0..ASKS {
            let auth: &[&str] = if n % 2 == 0 { &[&wrong] } else { &[] };
            let a = c
                .ask(Method::POST, "/v1/generate", auth, ASK.as_bytes())
                .await;
            if a.status == 401 {
                assert_eq!(a.header("x-om-auth-seq"), written.to_string());
                written += 1;
            } else {
                assert_eq!(a.status, 429, "{v:?} request {n}");
                assert_eq!(a.json()["error"]["code"], "refusals_over_rate");
                assert_eq!(a.header("retry-after"), "1");
                assert!(a.headers.get("x-om-auth-seq").is_none());
                assert!(a.headers.get("www-authenticate").is_none());
                spared += 1;
            }
        }
        // The burst, and one more for each second the test took.
        let most = 8 + began.elapsed().as_secs() + 1;
        assert!((8..=most).contains(&written), "{v:?}: {written} written");
        assert_eq!(written + spared, ASKS);
        assert_eq!(gate.unrecorded(), spared);

        // The health route is public and is answered through the flood.
        let health = c.ask(Method::GET, "/healthz", &[], b"").await;
        assert_eq!(health.status, 200, "{v:?}");
        written += u64::from(health.headers.contains_key("x-om-auth-seq"));

        // The operator is served, and always written.
        let right = bearer(TOKEN);
        for _ in 0..20 {
            let a = c.ask(Method::GET, "/v1/engine", &[&right], b"").await;
            assert_eq!(a.status, 200, "{v:?}");
            assert_eq!(a.header("x-om-auth-seq"), written.to_string());
            written += 1;
            let auth = &a.json()["auth"];
            assert_eq!(auth["refusals_recorded_per_second"], 1);
            assert_eq!(auth["refusals_recorded_at_once"], 8);
            assert_eq!(auth["unrecorded"], gate.unrecorded());
        }
        assert!(gate.unrecorded() >= spared);
        assert_eq!(frames(&dir, &gate), written);
        srv.shutdown().await.unwrap();
    }
}

/// HARDEN-1 review, SE-1, over the wire. A flood that asks faster than the
/// rate's clock counts is still written at the rate, for as long as it runs:
/// the log does not stop at the burst. The asks go out as fast as one
/// connection carries them for a second and a half; what was written is the
/// burst and the rate for that time, not the burst alone.
///
/// Second review, finding SP-8. The least that must be written is counted
/// from the time the bucket could really fill, not from the whole time. The
/// bucket holds 4 frames, which at 40 a second is 100 ms: while nothing is
/// asked for longer than that (this process stopped, a machine that stalls)
/// it is full and gains nothing. So each gap between two asks counts for
/// 100 ms at most. With the whole time, a stop of half a second failed the
/// test though the gate was right. A gate that writes the burst and no more
/// (4 frames) still fails. Without a stop the least is 48 frames on most
/// runs: the gap after the last ask is not counted, so the gaps add up to a
/// little under 1500 ms, which at 40 a second is 59 whole frames, three
/// quarters of that is 44, and the burst is 4. It is 49 only when the gaps
/// add up to the whole 1500 ms.
#[tokio::test]
async fn auth_a_fast_flood_is_still_recorded_at_the_rate() {
    for v in BOTH {
        let dir = Dir::new("auth-fast-flood");
        let rate = RefusalRate {
            per_second: 40,
            burst: 4,
        };
        let gate = Gate::open_at_rate(token_policy(), &dir.file("auth.log"), rate).unwrap();
        let gate = Arc::new(gate);
        let cfg = ServerConfig {
            auth: Some(gate.clone()),
            ..ServerConfig::default()
        };
        let srv = start(EngineHandle::unlinked(), cfg).await;
        let mut c = Conn::open(v, srv.addr).await;
        let began = std::time::Instant::now();
        let (mut written, mut asked) = (0u64, 0u64);
        // The time the bucket could fill, in microseconds: the gaps between
        // one ask and the next, each for the 100 ms the bucket holds at most.
        let (mut last, mut fill_micros) = (began, 0u64);
        while began.elapsed() < std::time::Duration::from_millis(1500) {
            let now = std::time::Instant::now();
            let gap = u64::try_from(now.duration_since(last).as_micros()).unwrap();
            fill_micros += gap.min(100_000);
            last = now;
            let a = c
                .ask(Method::POST, "/v1/generate", &[], ASK.as_bytes())
                .await;
            asked += 1;
            if a.status == 401 {
                assert_eq!(a.header("x-om-auth-seq"), written.to_string());
                written += 1;
            } else {
                assert_eq!(a.status, 429, "{v:?} request {asked}");
            }
        }
        let ms = u64::try_from(began.elapsed().as_millis()).unwrap();
        // At least the burst and the rate for the time the bucket could
        // fill, less a quarter for a slow machine's gaps; and never more
        // than the burst and the rate for the whole time.
        let (least, most) = (
            4 + fill_micros * 40 / 1_000_000 * 3 / 4,
            4 + ms * 40 / 1000 + 1,
        );
        assert!(
            (least..=most).contains(&written),
            "{v:?}: {written} of {asked} written in {ms} ms ({} ms in which the bucket \
             could fill), {least}..={most} expected",
            fill_micros / 1000
        );
        assert_eq!(gate.unrecorded(), asked - written);
        assert_eq!(frames(&dir, &gate), written);
        srv.shutdown().await.unwrap();
    }
}

/// No spelling of a path is classed as the public route and served as another,
/// and no method, target form or protocol word goes round the gate.
#[tokio::test]
async fn auth_paths_have_no_second_spelling() {
    let dir = Dir::new("auth-paths");
    let (gate, cfg) = gated(&dir, token_policy());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut asked = 0;
    for (line, status) in [
        ("GET /healthz HTTP/1.1", 200),
        ("GET /healthz?token=1 HTTP/1.1", 200),
        ("GET http://localhost/healthz HTTP/1.1", 200),
        ("GET /healthz HTTP/1.0", 200),
        ("DELETE /healthz HTTP/1.1", 405),
        ("GET http://localhost/v1/engine HTTP/1.1", 401),
        // A target whose host is not the Host field's is no request (packet
        // HARDEN-1): refused before the gate, with no frame.
        ("GET http://healthz/v1/engine HTTP/1.1", 400),
        ("GET http://localhost HTTP/1.1", 401),
        ("GET //healthz HTTP/1.1", 401),
        ("GET /healthz/ HTTP/1.1", 401),
        ("GET /healthz/../v1/engine HTTP/1.1", 401),
        ("GET /%68ealthz HTTP/1.1", 401),
        ("GET /v1/%65ngine HTTP/1.1", 401),
        ("GET /HEALTHZ HTTP/1.1", 401),
        ("GET /v1/engine?x=/healthz HTTP/1.1", 401),
        ("GET /v1/engine;/healthz HTTP/1.1", 401),
        ("HEAD /v1/engine HTTP/1.1", 401),
        ("OPTIONS /v1/generate HTTP/1.1", 401),
        ("OPTIONS * HTTP/1.1", 401),
        ("CONNECT healthz:80 HTTP/1.1", 400),
        ("CONNECT localhost HTTP/1.1", 401),
        ("TRACE /v1/engine HTTP/1.1", 401),
        ("GET /v1/engine HTTP/1.0", 401),
    ] {
        for more in [
            "",
            "upgrade: h2c\r\nconnection: upgrade, http2-settings\r\nhttp2-settings: \r\n",
            "upgrade: websocket\r\nconnection: upgrade\r\n",
            "x-original-url: /healthz\r\nx-http-method-override: GET\r\n",
        ] {
            let said = raw(
                srv.addr,
                format!("{line}\r\nhost: localhost\r\nconnection: close\r\n{more}\r\n").as_bytes(),
            )
            .await;
            // An HTTP/1.0 answer says 1.0; every other says 1.1.
            let said = said.replace("HTTP/1.0 ", "HTTP/1.1 ");
            assert_eq!(statuses(&said), [status], "{line} {more}: {said}");
            asked += u64::from(status != 400);
        }
    }
    assert_eq!(frames(&dir, &gate), asked);
    srv.shutdown().await.unwrap();
}

/// Header shapes only a raw client can send. What the parser refuses is no
/// request: it is answered 400 and no decision is recorded.
#[tokio::test]
async fn auth_header_shapes_on_the_wire() {
    let dir = Dir::new("auth-headers");
    let (gate, cfg) = gated(&dir, token_policy());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut asked = 0;
    for (fields, status) in [
        (format!("Authorization: Bearer {TOKEN}"), 200),
        (format!("aUTHORIZATION:Bearer {TOKEN}  "), 200),
        (format!("Authorization: \t Bearer {TOKEN}"), 200),
        (format!("Authorization: Bearer\t{TOKEN}"), 401),
        (format!("Authorization: Bearer {TOKEN},"), 401),
        (
            format!("Authorization: Bearer {TOKEN}\r\nauthorization: x"),
            401,
        ),
        (
            format!("Authorization:\r\nAuthorization: Bearer {TOKEN}"),
            401,
        ),
        (format!("Proxy-Authorization: Bearer {TOKEN}"), 401),
        (format!("Cookie: authorization=Bearer {TOKEN}"), 401),
        (format!("Authorization : Bearer {TOKEN}"), 400),
        (format!("Authorization: Bearer\r\n {TOKEN}"), 400),
        (format!("Authorization: Bearer {TOKEN}\0"), 400),
    ] {
        let said = raw(
            srv.addr,
            format!("GET /v1/engine HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n{fields}\r\n\r\n")
                .as_bytes(),
        )
        .await;
        assert_eq!(statuses(&said), [status], "{fields:?}: {said}");
        assert_no_token("the answer", said.as_bytes());
        asked += u64::from(status != 400);
        assert_eq!(frames(&dir, &gate), asked, "{fields:?}");
    }
    srv.shutdown().await.unwrap();
}

/// The body of a refused request is never read as the next request, whether
/// it came with the head, comes after the answer or is cut short.
#[tokio::test]
async fn auth_unread_body_is_never_a_request() {
    let dir = Dir::new("auth-body");
    let (gate, cfg) = gated(&dir, token_policy());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let inner = format!(
        "GET /v1/engine HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {TOKEN}\r\n\r\n"
    );
    let head = |n: usize| {
        format!("POST /v1/generate HTTP/1.1\r\nhost: localhost\r\ncontent-length: {n}\r\n\r\n")
    };
    // Whole, and longer than what was sent.
    for n in [inner.len(), inner.len() + 1, 1 << 20] {
        let before = gate.head().0;
        let said = raw(srv.addr, format!("{}{inner}", head(n)).as_bytes()).await;
        assert_eq!(statuses(&said), [401], "{n}: {said}");
        assert_eq!(gate.head().0, before + 1);
    }
    // After the answer, on the same connection.
    let before = gate.head().0;
    let mut s = TcpStream::connect(srv.addr).await.unwrap();
    s.write_all(head(inner.len()).as_bytes()).await.unwrap();
    let said = heard(&mut s, Duration::from_millis(200)).await;
    assert_eq!(statuses(&said), [401]);
    let _ = s.write_all(inner.as_bytes()).await;
    let late = heard(&mut s, Duration::from_millis(200)).await;
    assert_eq!(late, "", "the body was answered");
    assert_eq!(gate.head().0, before + 1);
    // Both framings at once: chunked decides, or the parser refuses. Either
    // way what follows the last chunk is a request of its own, asked its own
    // credential.
    let two = "POST /v1/generate HTTP/1.1\r\nhost: localhost\r\ncontent-length: 4\r\n\
               transfer-encoding: chunked\r\n\r\n0\r\n\r\nGET /v1/engine HTTP/1.1\r\nhost: localhost\r\n\r\n";
    let said = raw(srv.addr, two.as_bytes()).await;
    assert!(
        statuses(&said).iter().all(|s| *s == 401 || *s == 400),
        "{said}"
    );
    // Two requests in one write: each is asked.
    let bare = "GET /v1/engine HTTP/1.1\r\nhost: localhost\r\n\r\n";
    let said = raw(srv.addr, format!("{inner}{bare}{inner}").as_bytes()).await;
    assert_eq!(statuses(&said), [200, 401, 200], "{said}");
    frames(&dir, &gate);
    srv.shutdown().await.unwrap();
}

/// Refused bodies do not use up the connection they came on: 12 MiB of them
/// on one HTTP/2 connection, then a request that is served.
#[tokio::test]
async fn auth_refused_bodies_do_not_hold_the_connection() {
    let dir = Dir::new("auth-window");
    let (_, cfg) = gated(&dir, token_policy());
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let mut c = Conn::open(Version::HTTP_2, srv.addr).await;
    let body = vec![b'x'; 64 * 1024];
    for _ in 0..192 {
        let a = c.ask(Method::POST, "/v1/generate", &[], &body).await;
        assert_eq!(a.status, 401);
    }
    let long = format!(
        r#"{{"prompt_tokens":[1],"max_new_tokens":1,"stop_tokens":[{}]}}"#,
        vec!["7"; 40_000].join(",")
    );
    let a = c
        .ask(
            Method::POST,
            "/v1/generate",
            &[&bearer(TOKEN)],
            long.as_bytes(),
        )
        .await;
    assert_ne!(a.status, 401);
    assert_eq!(a.json()["error"]["code"], "hole", "{:?}", a.body);
    srv.shutdown().await.unwrap();
}

/// What a backend whose engine ended reports of itself.
fn stopped(why: &'static str) -> BackendInfo {
    BackendInfo {
        kind: EngineKind::Reference,
        regulator: "off",
        identity: String::new(),
        activation: String::new(),
        run_dir: String::new(),
        pages: 1,
        page_tokens: 16,
        max_running: 1,
        max_waiting: 1,
        token_budget: 16,
        max_positions: None,
        prefix: "off",
        pipeline_depth: 1,
        pipeline_depth_asked: 1,
        no_step_ahead: None,
        sched_policy: "fcfs-lazy-lru",
        ingress: 1,
        record: None,
        faults: Arc::default(),
        liveness: Liveness::from_fn(move || Some(why.to_string())),
    }
}

/// A fault's words may name files. Behind a token the public route says that
/// the engine stopped; why is for who may ask.
#[tokio::test]
async fn auth_public_health_does_not_say_why_the_engine_stopped() {
    for (policy, says) in [
        (token_policy(), "engine stopped\n"),
        (
            EdgePolicy::open(),
            "engine stopped: /srv/run-7: disk full\n",
        ),
    ] {
        let dir = Dir::new("auth-why");
        let (_, cfg) = gated(&dir, policy);
        let (engine, _rx) = EngineHandle::driven_channel(1, stopped("/srv/run-7: disk full"));
        let srv = start(engine, cfg).await;
        let mut c = Conn::open(Version::HTTP_11, srv.addr).await;
        let a = c.ask(Method::GET, "/healthz", &[], b"").await;
        assert_eq!((a.status.as_u16(), &a.body[..]), (503, says.as_bytes()));
        let a = c
            .ask(Method::GET, "/v1/engine", &[&bearer(TOKEN)], b"")
            .await;
        assert_eq!(a.json()["engine"]["stopped_why"], "/srv/run-7: disk full");
        srv.shutdown().await.unwrap();
    }
}

fn lines_of(text: &str) -> Vec<&str> {
    text.lines().collect()
}

/// `GET path` on the binary, with a credential or without; status and body.
fn get(port: u16, path: &str, token: Option<&str>) -> (String, String) {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(WAIT)).unwrap();
    let auth = token.map_or(String::new(), |t| format!("authorization: Bearer {t}\r\n"));
    write!(
        s,
        "GET {path} HTTP/1.1\r\nhost: localhost\r\n{auth}connection: close\r\n\r\n"
    )
    .unwrap();
    let mut said = String::new();
    s.read_to_string(&mut said).unwrap();
    let (head, body) = said.split_once("\r\n\r\n").unwrap();
    (head[9..12].to_string(), body.to_string())
}

const VAR: &str = "OM_AUTH_TEST_TOKEN";

/// The binary with `token` in the variable, run to its end.
fn run_with_token(args: &[&str], token: &str) -> (i32, String, String) {
    let (code, out, err) = run_env(args, &[(VAR, token)]);
    (code.expect("ended by itself"), out, err)
}

fn as_str(p: &Path) -> &str {
    p.to_str().unwrap()
}

#[test]
fn auth_binary_is_shut_to_other_machines_unless_told() {
    let dir = Dir::new("auth-bin-shut");
    let run_dir = dir.file("record");
    let relay = [
        "relay",
        "--upstream-url",
        "http://127.0.0.1:1",
        "--upstream-model",
        "m",
        "--context-window",
        "8",
        "--run-dir",
        as_str(&run_dir),
        "--listen",
        "0.0.0.0:0",
    ];
    for args in [
        &["--listen", "0.0.0.0:0"][..],
        &["--listen", "[::]:0"],
        &relay,
    ] {
        let (code, _, err) = run_env(args, &[]);
        assert_eq!(code, Some(2), "{err}");
        for words in [
            "not a loopback address",
            "--auth-token-env NAME with --auth-log FILE",
            "--unauthenticated-listen",
            "the upstream key",
        ] {
            assert!(err.contains(words), "{words}: {err}");
        }
        assert!(!err.contains("machine "), "refused before the probe: {err}");
    }
    assert!(!run_dir.exists(), "refused before the record was opened");

    let mut srv = Server::start(&[
        "--listen",
        "0.0.0.0:0",
        "--unauthenticated-listen",
        "--clear-text-listen",
    ]);
    let port = listen_addr(&srv.wait_for("listening on")).port();
    assert!(srv.seen.contains(&"om-server: auth: open".to_string()));
    assert_eq!(get(port, "/v1/engine", None).0, "200");
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
}

/// Whoever waits for the start line may stop the server the moment it is said,
/// and its log must still be closed. That cannot be raced for: the gap is
/// shorter than any signal sent after the line. So it is held open. The pipe
/// the server writes to has room for what it says before that line and not for
/// one byte of the line itself; while it waits there, SIGTERM must already be
/// caught.
#[cfg(target_os = "linux")]
#[test]
fn auth_binary_takes_sigterm_before_it_says_it_listens() {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    const PAGE: usize = 4096;
    const PIPE: usize = 16 * PAGE;
    let dir = Dir::new("auth-bin-early");
    let start = "om-server: listening on ";
    // Both logs' names are as long, so both servers say as much before it.
    let (one, two) = (dir.file("1.log"), dir.file("2.log"));
    let mut srv = Server::start(&["--listen", "127.0.0.1:0", "--auth-log", as_str(&one)]);
    srv.wait_for(start);
    let before: usize = srv.seen.iter().rev().skip(1).map(|l| l.len() + 1).sum();
    assert_eq!(srv.terminate().0, 0);
    assert!(before < PAGE, "it must fit the last page of the pipe");

    let (mut out, mut into) = std::io::pipe().unwrap();
    let (tx, filled) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        into.write_all(&vec![b'.'; PIPE - before]).unwrap();
        let _ = tx.send(into);
    });
    let into = filled.recv_timeout(WAIT).expect("a pipe of 64 KiB");
    let mut child = Command::new(BIN)
        .args(["--listen", "127.0.0.1:0", "--auth-log", as_str(&two)])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(into)
        .spawn()
        .unwrap();
    // Bit n - 1 of SigCgt is signal n: SIGTERM is 15.
    let caught = |pid: u32| {
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        let mask = status.split("SigCgt:").nth(1).unwrap();
        let mask = mask.split_whitespace().next().unwrap();
        u64::from_str_radix(mask, 16).unwrap() & (1 << 14) != 0
    };
    let since = std::time::Instant::now();
    while !caught(child.id()) && since.elapsed() < WAIT {
        std::thread::sleep(Duration::from_millis(10));
    }
    let in_time = caught(child.id());
    let pid = child.id().to_string();
    assert!(Command::new("kill")
        .args(["-TERM", &pid])
        .status()
        .unwrap()
        .success());
    let mut said = String::new();
    out.read_to_string(&mut said).unwrap();
    let status = child.wait().unwrap();
    let said = &said[PIPE - before..];
    assert!(
        in_time,
        "waiting to say it listens, it did not catch SIGTERM: {said}"
    );
    assert_eq!(
        said.find(start),
        Some(before),
        "the pipe was not full: {said}"
    );
    assert!(status.success(), "{status}: {said}");
    assert!(
        said.contains("om-server: auth: 0 decisions, head "),
        "{said}"
    );
    let head = std::fs::read_to_string(head_path(&two)).unwrap();
    assert_eq!(head, format!("{}\n", "0".repeat(64)));
}

/// Fourth review, finding S4-2. The folder a test of this crate works in is
/// closed to other accounts whatever the umask is (`Dir::new`). The rule for
/// private folders refuses what stands under a directory that every account
/// may write, and under umask 000 a folder made at the umask is one: the
/// relay arm of the test below failed there for its own folder, and only as
/// an ordinary user, because root returns before it. Under the usual umask
/// a folder made at the umask has mode 0755, so this fails on every run
/// when `Dir::new` leaves the mode to the umask.
#[cfg(unix)]
#[test]
fn auth_test_folders_are_closed_whatever_the_umask() {
    use std::os::unix::fs::PermissionsExt;
    let dir = Dir::new("auth-folder-mode");
    let mode = std::fs::metadata(&dir.0).unwrap().permissions().mode() & 0o7777;
    assert_eq!(mode, 0o700, "{}", dir.0.display());
}

/// Second review, finding SP-9. The server holds the sign-in token in its
/// environment and, as a relay, the upstream key. It closes itself to the
/// other processes of its user before anything else, so one of them cannot
/// read `/proc/PID/environ`. The control is a process of the same user that
/// does not close itself: its environment is read, token and all.
/// `/proc/PID/status`, which other tests read, stays open. Root reads every
/// process whatever it sets, so this is a test for an ordinary user.
#[cfg(target_os = "linux")]
#[test]
fn auth_binary_keeps_its_environment_from_the_other_processes_of_its_user() {
    use std::process::{Command, Stdio};
    if om_private::user() == Some(0) {
        eprintln!(
            "NOT CHECKED (root): om-server's environment cannot be read by another process \
             of its user. Root reads every process whatever it sets; run this test as an \
             ordinary user to check it."
        );
        return;
    }
    let holds_token = |bytes: &[u8]| bytes.windows(TOKEN.len()).any(|w| w == TOKEN.as_bytes());
    let plain = Command::new("sleep")
        .arg("60")
        .env(VAR, TOKEN)
        .stdin(Stdio::null())
        .spawn();
    let mut plain = match plain {
        Ok(child) => child,
        Err(e) => {
            eprintln!(
                "NOT CHECKED (tool): om-server's environment cannot be read by another \
                 process of its user. The control needs the program `sleep` ({e})."
            );
            return;
        }
    };
    // Fourth review, finding S4-3. Right after the spawn the child may not
    // have started `sleep` yet, and until it has, the kernel answers nothing
    // for its environment. One read there was taken for a machine that does
    // not allow the read, and the test returned with the server unchecked
    // (1 run in 30 on a loaded machine). The control is read again, every
    // 10 ms while the child lives, until it holds the token or the time is
    // up.
    const TRIED: Duration = Duration::from_secs(2);
    let environ = format!("/proc/{}/environ", plain.id());
    let since = std::time::Instant::now();
    let mut read = std::fs::read(&environ);
    while !read.as_ref().is_ok_and(|bytes| holds_token(bytes))
        && since.elapsed() < TRIED
        && plain.try_wait().is_ok_and(|ended| ended.is_none())
    {
        std::thread::sleep(Duration::from_millis(10));
        read = std::fs::read(&environ);
    }
    let tried = since.elapsed();
    let _ = plain.kill();
    let _ = plain.wait();
    if !read.as_ref().is_ok_and(|bytes| holds_token(bytes)) {
        let last = match &read {
            Ok(bytes) => format!("{} bytes without it", bytes.len()),
            Err(e) => e.to_string(),
        };
        eprintln!(
            "NOT CHECKED (machine): om-server's environment cannot be read by another \
             process of its user. On this machine not even a process that does not close \
             itself can be read: its environment was read every 10 ms for {} ms and never \
             held the token (the last read: {last}). So a refusal would show nothing. Check \
             it where /proc/PID/environ of one's own processes can be read.",
            tried.as_millis()
        );
        return;
    }
    let dir = Dir::new("auth-bin-environ");
    let (log, record) = (dir.file("auth.log"), dir.file("record"));
    let serve = [
        "--listen",
        "127.0.0.1:0",
        "--auth-token-env",
        VAR,
        "--auth-log",
        as_str(&log),
    ];
    let relay = [
        "relay",
        "--listen",
        "127.0.0.1:0",
        "--upstream-url",
        "http://127.0.0.1:1",
        "--upstream-model",
        "m",
        "--context-window",
        "4096",
        "--run-dir",
        as_str(&record),
        "--api-key-env",
        VAR,
        "--unauthenticated-listen",
    ];
    for args in [&serve[..], &relay[..]] {
        let mut srv = Server::start_env(args, &[(VAR, TOKEN)]);
        srv.wait_for("listening on");
        let pid = srv.child.id();
        match std::fs::read(format!("/proc/{pid}/environ")) {
            Err(e) => assert_eq!(
                e.kind(),
                std::io::ErrorKind::PermissionDenied,
                "{args:?}: {e}"
            ),
            Ok(bytes) => panic!(
                "{args:?}: another process of the same user read the server's environment \
                 ({} bytes; they hold the token: {})",
                bytes.len(),
                holds_token(&bytes)
            ),
        }
        let status = std::fs::read_to_string(format!("/proc/{pid}/status")).unwrap();
        assert!(status.contains("SigCgt:"), "{status}");
        let (code, lines) = srv.terminate();
        assert_eq!(code, 0, "{lines:#?}");
    }
}

/// Fourth review, finding S4-5. For `--auth-log FILE/` the gate writes the
/// log `FILE` and its head `FILE.head`. The start line was built from the
/// flag and said `log -> FILE/`, and `auth-verify FILE/` looked for the head
/// at `FILE/.head` and failed with "Not a directory". The start line names
/// the log the gate keeps, and `auth-verify` takes the name as the gate
/// does: the log a server wrote under that name passes, named either way.
/// Control: the same check with the plain name.
#[test]
fn auth_binary_names_a_log_given_with_a_separator_after_it_as_the_gate_keeps_it() {
    let dir = Dir::new("auth-bin-separator");
    let log = dir.file("auth.log");
    let given = format!("{}/", log.display());
    let mut srv = Server::start(&["--listen", "127.0.0.1:0", "--auth-log", &given]);
    let port = listen_addr(&srv.wait_for("listening on")).port();
    let policy = EdgePolicy::open().digest().to_string();
    let says = format!(
        "om-server: auth: open policy {} log -> {}",
        &policy[..16],
        log.display()
    );
    let line: Vec<&String> = srv.seen.iter().filter(|l| l.contains(" log -> ")).collect();
    assert_eq!(line, [&says], "{:#?}", srv.seen);
    assert_eq!(get(port, "/healthz", None).0, "200");
    assert_eq!(get(port, "/v1/engine", None).0, "200");
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    let head = std::fs::read_to_string(head_path(&log)).unwrap();
    let head = head.trim_end();
    for name in [given.as_str(), as_str(&log)] {
        let (code, out, err) = run_env(&["auth-verify", name], &[]);
        assert_eq!(code, Some(0), "auth-verify {name}: {err}");
        assert_eq!(
            lines_of(&out),
            [
                format!("auth log {}", log.display()),
                format!("policy: open {policy}"),
                "decisions: 2".into(),
                format!("head: {head} (from {})", head_path(&log).display()),
                "PASS".into(),
            ],
            "auth-verify {name}"
        );
    }
}

#[test]
fn auth_binary_serves_records_and_the_record_can_be_checked() {
    let dir = Dir::new("auth-bin");
    let log = dir.file("auth.log");
    let serve = [
        "--listen",
        "0.0.0.0:0",
        "--clear-text-listen",
        "--auth-token-env",
        VAR,
        "--auth-log",
        as_str(&log),
    ];
    let mut srv = Server::start_env(&serve, &[(VAR, TOKEN)]);
    let port = listen_addr(&srv.wait_for("listening on")).port();
    let policy = token_policy().digest().to_string();
    let says = format!(
        "om-server: auth: token policy {} log -> {}",
        &policy[..16],
        log.display()
    );
    assert!(srv.seen.contains(&says), "{:#?}", srv.seen);
    assert_eq!(get(port, "/healthz", None).0, "200");
    assert_eq!(get(port, "/v1/engine", None).0, "401");
    assert_eq!(get(port, "/v1/engine", Some("no")).0, "401");
    let (status, body) = get(port, "/v1/engine", Some(TOKEN));
    assert_eq!(status, "200");
    let info: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(info["auth"]["open"], false);
    assert_eq!(info["auth"]["policy"], policy);
    let (code, lines) = srv.terminate();
    assert_eq!(code, 0, "{lines:#?}");
    assert_no_token("standard error", lines.join("\n").as_bytes());
    let head = std::fs::read_to_string(head_path(&log)).unwrap();
    let head = head.trim_end();
    let end = format!("om-server: auth: 4 decisions, head {head}");
    assert!(lines.contains(&end), "{lines:#?}");

    // Whoever holds the token can check the record: against FILE.head, or
    // against the head the server printed.
    let check = ["auth-verify", as_str(&log), "--auth-token-env", VAR];
    let given = [&check[..], &["--head", head]].concat();
    for (args, from) in [(&check[..], as_str(&head_path(&log))), (&given, "--head")] {
        let (code, out, err) = run_with_token(args, TOKEN);
        assert_eq!(code, 0, "{err}");
        assert_eq!(
            lines_of(&out),
            [
                format!("auth log {}", log.display()),
                format!("policy: token {policy}"),
                "decisions: 4".into(),
                format!("head: {head} (from {from})"),
                "PASS".into(),
            ]
        );
    }
    // Another token, no token, another head.
    let zero = "0".repeat(64);
    for (args, token) in [
        (&check[..], "an-other-token-an-other-token-an-other"),
        (&check[..2], TOKEN),
        (&[&check[..], &["--head", &zero]].concat(), TOKEN),
    ] {
        let (code, out, err) = run_with_token(args, token);
        assert_eq!((code, out.as_str()), (1, ""), "{args:?}: {err}");
        assert!(err.ends_with("FAIL\n"), "{err}");
        assert_no_token("the refusal", err.as_bytes());
    }
    // One byte changed; one frame cut off; no head to check against.
    let whole = std::fs::read(&log).unwrap();
    let mut changed = whole.clone();
    changed[60] ^= 1;
    for (bytes, words) in [
        (&changed[..], "frame 0: its digest is not its body's"),
        (&whole[..whole.len() - 194], "not at the head given"),
    ] {
        std::fs::write(&log, bytes).unwrap();
        let (code, _, err) = run_with_token(&check, TOKEN);
        assert_eq!(code, 1);
        assert!(err.contains(words) && err.ends_with("FAIL\n"), "{err}");
    }
    std::fs::write(&log, &whole).unwrap();
    std::fs::remove_file(head_path(&log)).unwrap();
    let (code, _, err) = run_with_token(&check, TOKEN);
    assert!(code == 1 && err.contains("give --head HEX"), "{err}");

    // A head that cannot be written is said, and the exit status says it too.
    let log_2 = dir.file("auth-2.log");
    let mut srv = Server::start(&["--listen", "127.0.0.1:0", "--auth-log", as_str(&log_2)]);
    let port = listen_addr(&srv.wait_for("listening on")).port();
    assert_eq!(get(port, "/v1/engine", None).0, "200");
    std::fs::write(head_path(&log_2), "another's\n").unwrap();
    let (code, lines) = srv.terminate();
    assert_eq!(code, 1, "{lines:#?}");
    for words in [
        "auth: open policy ",
        "auth: 1 decisions, head ",
        ".head: File exists",
    ] {
        assert!(lines.iter().any(|l| l.contains(words)), "{lines:#?}");
    }

    // The log is written once, and a token that will not do is not repeated.
    let (code, _, err) = run_with_token(&serve, TOKEN);
    assert_eq!(code, 1);
    assert!(err.contains("a log is written once"), "{err}");
    let short = "short-secret-value";
    let (code, out, err) = run_with_token(&serve, short);
    assert_eq!(code, 1);
    assert!(err.contains(&format!("{VAR}: need 32 to 512")), "{err}");
    assert!(!err.contains(short) && !out.contains(short), "{err}");
    #[cfg(target_os = "linux")]
    {
        let full = [&serve[..serve.len() - 1], &["/dev/full"]].concat();
        let (code, _, err) = run_with_token(&full, TOKEN);
        assert_eq!(code, 1);
        assert!(err.contains("/dev/full: not a regular file"), "{err}");
        assert_no_token("the refusal", err.as_bytes());
    }
}
