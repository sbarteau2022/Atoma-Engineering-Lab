//! What the edge holds every message to, on HTTP/1.1 and cleartext HTTP/2
//! (the conformance pass of packet HARDEN-1): an answer to `HEAD`, the
//! framing of a request, what a body may say it is, and the headers every
//! answer carries. Each test sends ordinary single requests over real
//! loopback sockets.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1). No
//! code from other repositories.

mod common;

use bytes::Bytes;
use common::serve::start;
use common::{send, Answer, Dir, BOTH};
use http_body_util::Full;
use hyper::{Method, Request};
use om_ir::OmError;
use om_server::auth::{CredentialDigest, EdgePolicy, Gate};
use om_server::{EngineHandle, GenerateRequest, ServerConfig};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const WAIT: Duration = Duration::from_secs(10);
const TOKEN: &str = "qT7~vK2>mX9?dR4wLz8+Hy3/Bn6_Js1-Gf5cPu0eWa.ViNoE";
const ASK: &str = r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#;
/// Every route that reads a JSON body.
const JSON_ROUTES: [&str; 3] = ["/v1/generate", "/v1/completions", "/v1/chat/completions"];

fn request(
    addr: SocketAddr,
    method: Method,
    path: &str,
    fields: &[(&str, &str)],
    body: &str,
) -> Request<Full<Bytes>> {
    let mut req = Request::builder()
        .method(method)
        .uri(format!("http://{addr}{path}"));
    for (name, value) in fields {
        req = req.header(*name, *value);
    }
    req.body(Full::new(Bytes::from(body.to_owned()))).unwrap()
}

fn code(a: &Answer) -> String {
    a.json()["error"]["code"].as_str().unwrap().to_string()
}

/// A server whose gate wants [`TOKEN`]; its log is in `dir`.
fn gated(dir: &Dir) -> ServerConfig {
    let policy = EdgePolicy::token(CredentialDigest::of(TOKEN.as_bytes()));
    ServerConfig {
        auth: Some(Arc::new(Gate::open(policy, &dir.file("auth.log")).unwrap())),
        ..ServerConfig::default()
    }
}

/// Sends these bytes on a new connection and returns all the server sends
/// until it closes. The wait ends the test if it does not close.
async fn raw(addr: SocketAddr, bytes: &str) -> String {
    let mut s = TcpStream::connect(addr).await.unwrap();
    s.write_all(bytes.as_bytes()).await.unwrap();
    let mut out = String::new();
    tokio::time::timeout(WAIT, s.read_to_string(&mut out))
        .await
        .expect("the server answers and closes")
        .unwrap();
    out
}

/// RFC 9110, 9.3.2. With no gate, and before the gate (a refusal by the
/// origin rule), an HTTP/2 answer to HEAD had a body, and clients broke the
/// stream off.
#[tokio::test]
async fn contract_an_answer_to_head_is_the_head_of_get_and_no_body() {
    let bearer = format!("Bearer {TOKEN}");
    let shown = [("authorization", bearer.as_str())];
    let page = [("origin", "http://a.example")];
    for v in BOTH {
        for with_gate in [false, true] {
            let dir = Dir::new("contract-head");
            let cfg = match with_gate {
                true => gated(&dir),
                false => ServerConfig::default(),
            };
            let srv = start(EngineHandle::unlinked(), cfg).await;
            for (path, fields, status) in [
                ("/healthz", &shown[..], 200),
                ("/v1/engine", &shown[..], 200),
                ("/v1/models", &shown[..], 200),
                ("/v1/generate", &shown[..], 405),
                ("/no-such-route", &shown[..], 404),
                ("/healthz", &page[..], 403),
            ] {
                let what = format!("{v:?} gate {with_gate} {path} {status}");
                let get = send(v, request(srv.addr, Method::GET, path, fields, "")).await;
                let head = send(v, request(srv.addr, Method::HEAD, path, fields, "")).await;
                assert_eq!(
                    (get.status.as_u16(), head.status),
                    (status, get.status),
                    "{what}"
                );
                assert!(!get.body.is_empty() && head.body.is_empty(), "{what}");
                for name in ["content-length", "content-type", "cache-control"] {
                    assert_eq!(
                        head.headers.get(name),
                        get.headers.get(name),
                        "{what} {name}"
                    );
                }
                assert_eq!(head.header("content-length"), get.body.len().to_string());
                assert_eq!(
                    head.headers.get("allow"),
                    get.headers.get("allow"),
                    "{what}"
                );
            }
            srv.shutdown().await.unwrap();
        }
    }
}

#[tokio::test]
async fn contract_every_answer_says_that_it_is_not_kept_and_not_to_be_guessed_at() {
    let bearer = format!("Bearer {TOKEN}");
    let json = ("content-type", "application/json");
    let dir = Dir::new("contract-every");
    for v in BOTH {
        let sub = Dir::new("contract-every-log");
        let srv = start(EngineHandle::unlinked(), gated(&sub)).await;
        let shown = ("authorization", bearer.as_str());
        for (method, path, fields, body, status) in [
            (Method::GET, "/healthz", vec![], "", 200),
            (Method::GET, "/v1/engine", vec![shown], "", 200),
            (Method::GET, "/v1/engine", vec![], "", 401),
            (Method::GET, "/healthz", vec![("origin", "null")], "", 403),
            (Method::GET, "/no-such-route", vec![shown], "", 404),
            (Method::GET, "/v1/generate", vec![shown], "", 405),
            (Method::POST, "/v1/generate", vec![shown, json], "{", 400),
            (Method::POST, "/v1/generate", vec![shown], ASK, 501),
            (
                Method::POST,
                "/v1/generate",
                vec![shown, ("content-type", "text/plain")],
                ASK,
                415,
            ),
        ] {
            let a = send(v, request(srv.addr, method, path, &fields, body)).await;
            assert_eq!(a.status, status, "{v:?} {path}: {:?}", a.body);
            assert_eq!(
                a.header("cache-control"),
                "no-store",
                "{v:?} {path} {status}"
            );
            assert_eq!(a.header("x-content-type-options"), "nosniff");
        }
        srv.shutdown().await.unwrap();
    }
    drop(dir);
    // A stream, which sets its own headers.
    let srv = common::start("contract-stream", common::Options::default()).await;
    for v in BOTH {
        let ask = r#"{"prompt_tokens":[1,2],"max_new_tokens":2,"stream":true}"#;
        let a = send(
            v,
            request(srv.addr, Method::POST, "/v1/generate", &[json], ask),
        )
        .await;
        assert_eq!(a.status, 200, "{:?}", a.body);
        assert_eq!(a.header("content-type"), "text/event-stream");
        assert_eq!(a.header("cache-control"), "no-store, no-transform");
        assert_eq!(a.header("x-content-type-options"), "nosniff");
    }
    srv.shutdown().await;
}

/// Each of the five limits outside [`om_server::limits::EdgeLimits`] is
/// reported under its own name: here no two are alike.
#[tokio::test]
async fn contract_the_engine_route_gives_each_limit_its_own_value() {
    let cfg = ServerConfig {
        max_body_bytes: 40_001,
        max_prompt_tokens: 402,
        max_new_tokens: 43,
        event_buffer: 44,
        drain_timeout: Duration::from_millis(4005),
        ..ServerConfig::default()
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let ask = request(srv.addr, Method::GET, "/v1/engine", &[], "");
    let limits = send(BOTH[0], ask).await.json()["limits"].clone();
    for (name, value) in [
        ("max_body_bytes", 40_001),
        ("max_prompt_tokens", 402),
        ("max_new_tokens", 43),
        ("event_buffer", 44),
        ("drain_timeout_ms", 4005),
    ] {
        assert_eq!(limits[name], value, "{name}: {limits}");
    }
}

/// RFC 9110, 15.5.16. Before, any body was read as JSON whatever it said it
/// was.
#[tokio::test]
async fn contract_a_body_that_says_it_is_not_json_is_refused_before_it_is_read() {
    for v in BOTH {
        let (engine, mut rx) = EngineHandle::channel(64);
        let srv = start(engine, ServerConfig::default()).await;
        for path in JSON_ROUTES {
            for fields in [
                vec![("content-type", "text/plain")],
                vec![("content-type", "application/x-www-form-urlencoded")],
                vec![("content-type", "application/jsonp")],
                vec![("content-type", "")],
                vec![
                    ("content-type", "application/json"),
                    ("content-type", "text/plain"),
                ],
            ] {
                let a = send(v, request(srv.addr, Method::POST, path, &fields, ASK)).await;
                assert_eq!(a.status, 415, "{v:?} {path} {fields:?}");
                assert_eq!(code(&a), "media_type");
                assert_eq!(a.header("accept"), "application/json");
            }
        }
        let form = [("content-type", "application/x-www-form-urlencoded")];
        let a = send(
            v,
            request(srv.addr, Method::POST, "/v1/generate", &form, ASK),
        )
        .await;
        let said = a.json()["error"]["message"].to_string();
        assert!(said.contains("application/x-www-form-urlencoded"), "{said}");
        assert!(
            rx.try_recv().is_err(),
            "{v:?}: a refused body was submitted"
        );
        // The control: what is JSON by its type, or says nothing, is taken.
        for fields in [
            vec![],
            vec![("content-type", "application/json")],
            vec![("content-type", "Application/JSON; charset=utf-8")],
        ] {
            let req = request(srv.addr, Method::POST, "/v1/generate", &fields, ASK);
            let asked = tokio::spawn(send(v, req));
            let got = tokio::time::timeout(WAIT, rx.recv()).await;
            assert!(matches!(got, Ok(Some(_))), "{v:?} {fields:?}");
            asked.abort();
        }
    }
    // A coding is not undone, and is refused as what it is.
    for v in BOTH {
        let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
        for (coding, status) in [
            ("gzip", 415),
            ("identity, br", 415),
            ("Identity", 501),
            ("", 501),
        ] {
            let fields = [("content-encoding", coding)];
            let ask = request(srv.addr, Method::POST, "/v1/generate", &fields, ASK);
            let a = send(v, ask).await;
            assert_eq!(a.status, status, "{v:?} {coding:?}");
            if status == 415 {
                assert_eq!(code(&a), "content_coding");
                assert_eq!(a.header("accept-encoding"), "identity");
            }
        }
    }
    // Before it is read: none of the body is sent, and the answer comes.
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    let head = "POST /v1/generate HTTP/1.1\r\nhost: localhost\r\ncontent-type: text/plain\r\n\
                content-length: 9\r\n\r\n";
    let out = raw(srv.addr, head).await;
    assert!(out.starts_with("HTTP/1.1 415 "), "{out}");
}

fn says_close(answer: &str) -> bool {
    answer
        .to_ascii_lowercase()
        .contains("\r\nconnection: close\r\n")
}

/// RFC 9112, 9.6. An answer made before the request's body was read to its
/// end is the connection's last, whatever made it, and says so; before, a
/// client that kept the connection sent its next request into a closed one.
#[tokio::test]
async fn contract_an_answer_before_the_body_was_read_ends_the_connection_and_says_so() {
    let dir = Dir::new("contract-unread");
    let mut cfg = gated(&dir);
    cfg.max_body_bytes = 1000;
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let bearer = format!("authorization: Bearer {TOKEN}\r\n");
    let post = |path: &str, fields: &str, length: usize| {
        format!(
            "POST {path} HTTP/1.1\r\nhost: localhost\r\n{fields}content-length: {length}\r\n\r\n"
        )
    };
    let text = format!("{bearer}content-type: text/plain\r\n");
    let page = format!("{bearer}origin: http://a.example\r\n");
    let gzip = format!("{bearer}transfer-encoding: gzip, chunked\r\n");
    for (status, head) in [
        (401, post("/v1/generate", "", 9)),
        (403, post("/v1/generate", &page, 9)),
        (404, post("/no-such-route", &bearer, 9)),
        (405, post("/healthz", &bearer, 9)),
        (413, post("/v1/generate", &bearer, 1001)),
        (415, post("/v1/generate", &text, 9)),
        (
            501,
            format!("POST /v1/generate HTTP/1.1\r\nhost: localhost\r\n{gzip}\r\n"),
        ),
    ] {
        // `raw` sends the head alone and returns when the server has closed.
        let out = raw(srv.addr, &head).await;
        assert!(out.starts_with(&format!("HTTP/1.1 {status} ")), "{out}");
        assert!(says_close(&out), "{status}: {out}");
    }
    // The controls: a body read to its end, whatever then became of the
    // request, and a request with no body leave the connection open.
    let mut s = TcpStream::connect(srv.addr).await.unwrap();
    for (status, whole) in [
        (501, post("/v1/generate", &bearer, ASK.len()) + ASK),
        (400, post("/v1/generate", &bearer, 2) + "[]"),
        (404, post("/no-such-route", &bearer, 0)),
        (
            401,
            "GET /v1/engine HTTP/1.1\r\nhost: localhost\r\n\r\n".to_string(),
        ),
        (
            200,
            "GET /healthz HTTP/1.1\r\nhost: localhost\r\n\r\n".into(),
        ),
    ] {
        s.write_all(whole.as_bytes()).await.unwrap();
        let out = one_answer(&mut s).await;
        assert!(out.starts_with(&format!("HTTP/1.1 {status} ")), "{out}");
        assert!(!says_close(&out), "{status}: {out}");
    }
}

/// One answer with a `Content-Length` off a connection that stays open.
async fn one_answer(s: &mut TcpStream) -> String {
    let mut got = Vec::new();
    loop {
        let text = String::from_utf8(got.clone()).unwrap();
        if let Some((head, body)) = text.split_once("\r\n\r\n") {
            let head = head.to_ascii_lowercase();
            let length = head.split("\r\ncontent-length: ").nth(1).unwrap();
            let length: usize = length.lines().next().unwrap().parse().unwrap();
            if body.len() == length {
                return text;
            }
        }
        let n = tokio::time::timeout(WAIT, s.read_buf(&mut got)).await;
        assert!(n.expect("an answer").unwrap() > 0, "closed after {got:?}");
    }
}

/// A reader made from a struct also takes an array, member by position:
/// `[[1,2],4]` was a request nobody had described.
#[tokio::test]
async fn contract_a_body_that_is_no_object_is_refused_on_every_json_route() {
    for v in BOTH {
        let srv = common::start("contract-object", common::Options::default()).await;
        for path in JSON_ROUTES {
            for body in ["[[1,2],4]", "", " \r\n\t", "7", "null", "\"a\""] {
                let a = send(v, request(srv.addr, Method::POST, path, &[], body)).await;
                assert_eq!(a.status, 400, "{v:?} {path} {body:?}");
                assert!(
                    a.json()["error"]["message"]
                        .as_str()
                        .unwrap()
                        .contains("the body is not a JSON object"),
                    "{path} {body:?}: {:?}",
                    a.body
                );
            }
        }
        let a = send(
            v,
            request(
                srv.addr,
                Method::POST,
                "/v1/generate",
                &[],
                &format!("\r\n {ASK}"),
            ),
        )
        .await;
        assert_eq!(
            a.status, 200,
            "{v:?}: blanks before an object are JSON's own"
        );
        srv.shutdown().await;
    }
}

/// RFC 9112, 6.1: 501 for a transfer coding the server does not undo. Such a
/// body was read as if only the chunks had to be.
#[tokio::test]
async fn contract_a_transfer_coding_other_than_chunked_is_refused_and_ends_the_connection() {
    let (engine, mut rx) = EngineHandle::channel(64);
    let srv = start(engine, ServerConfig::default()).await;
    let post = |coding: &str| {
        format!(
            "POST /v1/generate HTTP/1.1\r\nhost: localhost\r\n{coding}\r\n{:x}\r\n{ASK}\r\n0\r\n\r\n",
            ASK.len()
        )
    };
    for coding in [
        "transfer-encoding: gzip, chunked\r\n",
        "transfer-encoding: gzip\r\ntransfer-encoding: chunked\r\n",
        "transfer-encoding: chunked, chunked\r\n",
    ] {
        // `raw` returns only when the server has closed.
        let out = raw(srv.addr, &post(coding)).await;
        assert!(out.starts_with("HTTP/1.1 501 "), "{coding:?}: {out}");
        assert!(out.contains("\"transfer_coding\""), "{out}");
        assert!(says_close(&out), "{out}");
        assert_eq!(out.matches("HTTP/1.1 ").count(), 1, "{coding:?}: {out}");
    }
    assert!(rx.try_recv().is_err(), "a refused body was submitted");
    // One that does not end in chunked is the parser's to refuse. An upgrade
    // that hands it on is then seen here.
    let out = raw(srv.addr, &post("transfer-encoding: gzip\r\n")).await;
    assert!(out.starts_with("HTTP/1.1 400 "), "{out}");
    // Whoever sent it: a server with a gate says so too, and before it asks
    // who sent it, so the gate writes nothing.
    {
        let dir = Dir::new("contract-coding");
        let cfg = gated(&dir);
        let gate = cfg.auth.clone().unwrap();
        let srv = start(EngineHandle::unlinked(), cfg).await;
        let before = std::fs::metadata(dir.file("auth.log")).unwrap().len();
        let out = raw(srv.addr, &post("transfer-encoding: gzip, chunked\r\n")).await;
        assert!(out.starts_with("HTTP/1.1 501 "), "{out}");
        assert!(!out.to_ascii_lowercase().contains("x-om-auth-seq"), "{out}");
        let after = std::fs::metadata(dir.file("auth.log")).unwrap().len();
        assert_eq!((before, gate.unrecorded()), (after, 0));
    }
    // The control.
    let mut s = TcpStream::connect(srv.addr).await.unwrap();
    s.write_all(post("Transfer-Encoding: Chunked\r\n").as_bytes())
        .await
        .unwrap();
    let got = tokio::time::timeout(WAIT, rx.recv()).await;
    assert!(matches!(got, Ok(Some(_))), "a chunked body is taken");
}

/// The server closes after a body it could not read; RFC 9112, 9.6 has it say
/// so, or a client sends its next request into a closed connection.
#[tokio::test]
async fn contract_a_body_that_cannot_be_read_ends_the_connection_and_says_so() {
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    let out = raw(
        srv.addr,
        "POST /v1/generate HTTP/1.1\r\nhost: localhost\r\ntransfer-encoding: chunked\r\n\r\nzz\r\n",
    )
    .await;
    assert!(out.starts_with("HTTP/1.1 400 "), "{out}");
    assert!(out.contains("could not read the request body"), "{out}");
    assert!(says_close(&out), "{out}");
}

/// RFC 9110, 7.4: this listener speaks clear text, so a target that asks for
/// TLS was sent to the wrong place. Over HTTP/2 a front that ends TLS passes the
/// scheme on, so `https` is taken there.
#[tokio::test]
async fn contract_an_https_target_is_misdirected_on_http1_and_taken_on_http2() {
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    let out = raw(
        srv.addr,
        "GET https://localhost/healthz HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n",
    )
    .await;
    assert!(out.starts_with("HTTP/1.1 421 "), "{out}");
    assert!(out.contains("\"scheme_not_served\""), "{out}");

    let ask = |scheme: &'static str| async move {
        let io = hyper_util::rt::TokioIo::new(TcpStream::connect(srv.addr).await.unwrap());
        let (mut to, conn) =
            hyper::client::conn::http2::handshake(hyper_util::rt::TokioExecutor::new(), io)
                .await
                .unwrap();
        tokio::spawn(conn);
        let req = Request::builder()
            .uri(format!("{scheme}://{}/healthz", srv.addr))
            .body(Full::<Bytes>::default())
            .unwrap();
        tokio::time::timeout(WAIT, to.send_request(req))
            .await
            .expect("an answer")
            .unwrap()
            .status()
            .as_u16()
    };
    assert_eq!(ask("https").await, 200);
    assert_eq!(ask("ftp").await, 421);
}

/// RFC 6750, 3: a challenge names its realm, and says that the token is not
/// right only when one was shown.
#[tokio::test]
async fn contract_a_challenge_says_whether_a_token_was_shown() {
    for v in BOTH {
        let dir = Dir::new("contract-challenge");
        let srv = start(EngineHandle::unlinked(), gated(&dir)).await;
        let (bare, wrong) = (
            r#"Bearer realm="om-server""#,
            r#"Bearer realm="om-server", error="invalid_token""#,
        );
        let long = format!("Bearer {}", "a".repeat(600));
        for (fields, want) in [
            (vec![], bare),
            (vec![("authorization", "Bearer nobody")], wrong),
            (vec![("authorization", long.as_str())], wrong),
            // Another scheme shows no token of this one.
            (vec![("authorization", "Basic YTpi")], bare),
        ] {
            let a = send(v, request(srv.addr, Method::GET, "/v1/engine", &fields, "")).await;
            assert_eq!(a.status, 401, "{v:?} {fields:?}");
            assert_eq!(a.header("www-authenticate"), want, "{v:?} {fields:?}");
        }
        srv.shutdown().await.unwrap();
    }
}

/// The id of a request is its number among those the engine was given. One
/// refused for want of a place took a number too, and the record then had a
/// gap where nothing had been lost.
#[tokio::test]
async fn contract_a_request_refused_for_a_full_queue_takes_no_id() {
    let ask = || GenerateRequest {
        prompt_tokens: vec![1, 2],
        max_new_tokens: 4,
        stop_tokens: Vec::new(),
        spans: None,
        lane: om_ir::lane::Lane::interactive(),
        forced: None,
    };
    let (engine, mut rx) = EngineHandle::channel(1);
    let (first, _events) = engine.try_submit(ask(), 1).unwrap();
    for _ in 0..3 {
        assert_eq!(engine.try_submit(ask(), 1).unwrap_err(), OmError::Busy);
    }
    assert_eq!(rx.recv().await.unwrap().id, first);
    let (second, _events) = engine.try_submit(ask(), 1).unwrap();
    assert_eq!((second, rx.recv().await.unwrap().id), (first + 1, second));
}
