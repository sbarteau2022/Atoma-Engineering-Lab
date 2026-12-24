//! Where a request says it is going and what sent it (packet HARDEN-1), over
//! real loopback sockets, on HTTP/1.1 and cleartext HTTP/2, with a gate and
//! without one, and once through the binary's flags.
//!
//! "Reached nothing" is read off two things that would have changed: the
//! engine's queue, whose far side the test holds, and the gate's log, which
//! gains a frame for every request the gate is asked about. The control, the
//! same request sent to `localhost` with no `Origin`, changes both.
//!
//! Provenance: written in this repository (2026-12-24, packet HARDEN-1). No
//! code from other repositories.

mod common;

use bytes::Bytes;
use common::process::run;
use common::serve::start;
use common::{Answer, Dir, BOTH};
use http_body_util::{BodyExt, Full};
use hyper::client::conn::{http1, http2};
use hyper::{Method, Request, Version};
use hyper_util::rt::{TokioExecutor, TokioIo};
use om_server::auth::{CredentialDigest, EdgePolicy, Gate};
use om_server::origin::HostPolicy;
use om_server::{EngineHandle, ServerConfig};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpStream;

const WAIT: Duration = Duration::from_secs(10);
const TOKEN: &str = "qT7~vK2>mX9?dR4wLz8+Hy3/Bn6_Js1-Gf5cPu0eWa.ViNoE";
const ASK: &str = r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#;

/// One request on a new connection to `addr`, sent to the host `to` (the
/// `Host` field on HTTP/1.1, `:authority` on HTTP/2), with these other fields.
async fn ask(
    v: Version,
    addr: SocketAddr,
    to: &str,
    method: Method,
    path: &str,
    fields: &[(&str, &str)],
) -> Answer {
    let io = TokioIo::new(TcpStream::connect(addr).await.unwrap());
    let body = if method == Method::POST { ASK } else { "" };
    let build = |uri: String| {
        let mut req = Request::builder().method(method.clone()).uri(uri);
        for (name, value) in fields {
            req = req.header(*name, *value);
        }
        req
    };
    let answer = async {
        let resp = if v == Version::HTTP_2 {
            let (mut send, conn) = http2::handshake(TokioExecutor::new(), io).await.unwrap();
            tokio::spawn(conn);
            let req = build(format!("http://{to}{path}"))
                .body(Full::new(Bytes::from(body)))
                .unwrap();
            send.send_request(req).await.unwrap()
        } else {
            let (mut send, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(conn);
            let req = build(path.to_string())
                .header("host", to)
                .body(Full::new(Bytes::from(body)))
                .unwrap();
            send.send_request(req).await.unwrap()
        };
        let (head, body) = resp.into_parts();
        Answer {
            status: head.status,
            headers: head.headers,
            body: body.collect().await.unwrap().to_bytes(),
        }
    };
    tokio::time::timeout(WAIT, answer).await.expect("an answer")
}

fn code(a: &Answer) -> String {
    a.json()["error"]["code"].as_str().unwrap().to_string()
}

/// One request as a page elsewhere would make it: the `Host` it names, the
/// fields a browser adds, and the status and code the server answers.
type Elsewhere = (String, Vec<(&'static str, &'static str)>, u16, &'static str);

/// Every shape a page's request can take, with the status and code it gets.
fn from_elsewhere(port: u16) -> Vec<Elsewhere> {
    let here = format!("127.0.0.1:{port}");
    vec![
        // A name pointed at this machine (DNS rebinding).
        (
            format!("evil.example:{port}"),
            vec![],
            421,
            "host_not_served",
        ),
        (
            "127.0.0.1.evil.example".into(),
            vec![],
            421,
            "host_not_served",
        ),
        ("0127.0.0.1".into(), vec![], 421, "host_not_served"),
        // A page elsewhere that posts to the address itself.
        (
            here.clone(),
            vec![("origin", "http://evil.example")],
            403,
            "cross_origin",
        ),
        (here.clone(), vec![("origin", "null")], 403, "cross_origin"),
        (
            here.clone(),
            vec![("sec-fetch-site", "cross-site")],
            403,
            "cross_origin",
        ),
        (
            here,
            vec![("sec-fetch-site", "same-site")],
            403,
            "cross_origin",
        ),
    ]
}

#[tokio::test]
async fn origin_a_page_reaches_no_route_no_engine_and_no_frame_even_with_the_token() {
    for v in BOTH {
        let dir = Dir::new("origin-gated");
        let policy = EdgePolicy::token(CredentialDigest::of(TOKEN.as_bytes()));
        let gate = Arc::new(Gate::open(policy, &dir.file("auth.log")).unwrap());
        let cfg = ServerConfig {
            auth: Some(gate.clone()),
            ..ServerConfig::default()
        };
        let (engine, mut rx) = EngineHandle::channel(64);
        let srv = start(engine, cfg).await;
        let bearer = format!("Bearer {TOKEN}");
        for (to, fields, status, want) in from_elsewhere(srv.addr.port()) {
            let mut fields: Vec<(&str, &str)> = fields;
            fields.push(("authorization", bearer.as_str()));
            for (method, path) in [
                (Method::POST, "/v1/generate"),
                (Method::GET, "/v1/engine"),
                (Method::GET, "/healthz"),
            ] {
                let a = ask(v, srv.addr, &to, method, path, &fields).await;
                assert_eq!(a.status, status, "{v:?} {to} {fields:?} {path}");
                assert_eq!(code(&a), want, "{v:?} {to} {path}");
                assert!(a.headers.get("x-om-auth-seq").is_none(), "{to} {path}");
            }
        }
        assert!(rx.try_recv().is_err(), "{v:?}: a page reached the engine");
        assert_eq!(gate.head().0, 0, "{v:?}: a page's request made a frame");

        // The control: the same routes, sent to this machine by a client that
        // is no page, are decided and served.
        for to in [
            format!("localhost:{}", srv.addr.port()),
            srv.addr.to_string(),
        ] {
            let fields = [("authorization", bearer.as_str())];
            let a = ask(v, srv.addr, &to, Method::GET, "/v1/engine", &fields).await;
            assert_eq!(a.status, 200, "{v:?} {to}");
            assert_eq!(a.json()["origin"]["from_a_web_page"], "refused");
            assert_eq!(a.json()["origin"]["hosts"], serde_json::json!([]));
        }
        assert_eq!(gate.head().0, 2);
        let wait = tokio::spawn(async move {
            let fields = [("authorization", bearer.as_str())];
            ask(
                v,
                srv.addr,
                "localhost",
                Method::POST,
                "/v1/generate",
                &fields,
            )
            .await
        });
        let reached = tokio::time::timeout(WAIT, rx.recv()).await;
        assert!(
            matches!(reached, Ok(Some(_))),
            "{v:?}: the control reached no engine"
        );
        wait.abort();
    }
}

#[tokio::test]
async fn origin_an_open_server_on_loopback_is_shut_to_pages_too() {
    for v in BOTH {
        let (engine, mut rx) = EngineHandle::channel(64);
        let srv = start(engine, ServerConfig::default()).await;
        for (to, fields, status, want) in from_elsewhere(srv.addr.port()) {
            let a = ask(v, srv.addr, &to, Method::POST, "/v1/generate", &fields).await;
            assert_eq!(a.status, status, "{v:?} {to} {fields:?}");
            assert_eq!(code(&a), want);
        }
        assert!(rx.try_recv().is_err(), "{v:?}: a page reached the engine");
        // A browser that was sent here by its user, not by a page, says so.
        let typed = [("sec-fetch-site", "none")];
        let a = ask(v, srv.addr, "localhost", Method::GET, "/healthz", &typed).await;
        assert_eq!(a.status, 200);
    }
}

#[tokio::test]
async fn origin_a_name_the_operator_gave_is_answered_to() {
    let mut hosts = HostPolicy::local();
    hosts.allow("host.docker.internal").unwrap();
    let cfg = ServerConfig {
        origin: hosts,
        ..ServerConfig::default()
    };
    for v in BOTH {
        let (engine, _rx) = EngineHandle::channel(64);
        let srv = start(engine, cfg.clone()).await;
        let a = ask(
            v,
            srv.addr,
            "Host.Docker.Internal:4800",
            Method::GET,
            "/v1/engine",
            &[],
        )
        .await;
        assert_eq!(a.status, 200, "{v:?}");
        assert_eq!(
            a.json()["origin"]["hosts"],
            serde_json::json!(["host.docker.internal"])
        );
        let a = ask(
            v,
            srv.addr,
            "docker.internal",
            Method::GET,
            "/v1/engine",
            &[],
        )
        .await;
        assert_eq!(a.status, 421, "{v:?}");
        let said = a.json()["error"]["message"].as_str().unwrap().to_string();
        assert!(said.contains("--allow-host docker.internal"), "{said}");
    }
}

/// HTTP/1.1 lets a request carry a target with a host of its own beside the
/// `Host` field; the two must name one place.
#[tokio::test]
async fn origin_a_target_and_a_host_field_that_differ_are_refused() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let (engine, _rx) = EngineHandle::channel(64);
    let srv = start(engine, ServerConfig::default()).await;
    for (head, status) in [
        (
            "GET http://evil.example/healthz HTTP/1.1\r\nhost: localhost\r\n",
            "400",
        ),
        (
            "GET /healthz HTTP/1.1\r\nhost: localhost\r\nhost: localhost\r\n",
            "400",
        ),
        ("GET /healthz HTTP/1.0\r\n", "400"),
        // RFC 9112, 3.2: the field is asked for whatever the target names.
        ("GET http://localhost/healthz HTTP/1.1\r\n", "400"),
        (
            "GET http://localhost/healthz HTTP/1.1\r\nhost: localhost\r\n",
            "200",
        ),
    ] {
        let mut s = TcpStream::connect(srv.addr).await.unwrap();
        s.write_all(format!("{head}connection: close\r\n\r\n").as_bytes())
            .await
            .unwrap();
        let mut out = String::new();
        tokio::time::timeout(WAIT, s.read_to_string(&mut out))
            .await
            .expect("an answer")
            .unwrap();
        assert!(
            out.starts_with(&format!("HTTP/1.1 {status}"))
                || out.starts_with(&format!("HTTP/1.0 {status}")),
            "{head:?}: {out}"
        );
    }
}

#[test]
fn origin_binary_refuses_an_allow_host_that_is_no_bare_name() {
    for (bad, why) in [
        ("a.example:4800", "need a bare host name"),
        ("http://a.example", "need a bare host name"),
        ("10.0.0.7", "always answered to"),
    ] {
        let (code, _, err) = run(&["--allow-host", bad]);
        assert_ne!(code, 0, "{bad}");
        assert!(err.contains(&format!("--allow-host {bad}: ")), "{err}");
        assert!(err.contains(why), "{err}");
    }
    let (code, _, err) = run(&["--allow-host"]);
    assert_ne!(code, 0);
    assert!(err.contains("--allow-host needs a host name"), "{err}");
}
