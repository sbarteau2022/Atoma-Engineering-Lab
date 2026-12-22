//! End-to-end tests of the listener over real loopback sockets, on both
//! HTTP/1.1 and cleartext HTTP/2.
//!
//! No engine exists in this repository yet. Where a test needs the far side
//! of the engine channel, the test itself reads the `Submission`s and writes
//! the `Event`s, so what is checked is the transport: framing, status codes,
//! ordering, backpressure, cancellation and shutdown. Token values here are
//! test inputs, not model output.
//!
//! Provenance: written in this repository (first added in commit 9f4ecd6,
//! 2026-12-12, "Add om-server: HTTP/1.1 and HTTP/2 edge with streamed
//! tokens").

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode, Version};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use om_ir::OmError;
use om_server::{serve, EngineHandle, Event, FinishReason, ServerConfig, Submission};
use std::net::SocketAddr;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

type HttpClient = Client<HttpConnector, Full<Bytes>>;

const WAIT: Duration = Duration::from_secs(10);

struct Running {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<std::io::Result<()>>,
}

impl Running {
    async fn shutdown(mut self) -> std::io::Result<()> {
        let _ = self.stop.take().expect("shutdown once").send(());
        tokio::time::timeout(WAIT, self.task)
            .await
            .expect("serve returns after shutdown")
            .expect("serve task")
    }
}

async fn start(engine: EngineHandle, cfg: ServerConfig) -> Running {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let task = tokio::spawn(serve(listener, engine, cfg, async move {
        let _ = stopped.await;
    }));
    Running {
        addr,
        stop: Some(stop),
        task,
    }
}

fn client(version: Version) -> HttpClient {
    let mut b = Client::builder(TokioExecutor::new());
    if version == Version::HTTP_2 {
        b.http2_only(true);
    }
    b.build_http()
}

fn get(addr: SocketAddr, path: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method(Method::GET)
        .uri(format!("http://{addr}{path}"))
        .body(Full::default())
        .unwrap()
}

fn post(addr: SocketAddr, path: &str, body: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method(Method::POST)
        .uri(format!("http://{addr}{path}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap()
}

async fn body_json(resp: hyper::Response<hyper::body::Incoming>) -> serde_json::Value {
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("not JSON ({e}): {bytes:?}"))
}

async fn next_submission(rx: &mut mpsc::Receiver<Submission>) -> Submission {
    tokio::time::timeout(WAIT, rx.recv())
        .await
        .expect("a submission arrives")
        .expect("handle alive")
}

/// Parse a complete SSE body into (event name, data JSON) pairs.
fn parse_sse(body: &[u8]) -> Vec<(String, serde_json::Value)> {
    let text = std::str::from_utf8(body).unwrap();
    text.split("\n\n")
        .filter(|chunk| !chunk.is_empty())
        .map(|chunk| {
            let mut name = None;
            let mut data = None;
            for line in chunk.lines() {
                if let Some(v) = line.strip_prefix("event: ") {
                    name = Some(v.to_owned());
                } else if let Some(v) = line.strip_prefix("data: ") {
                    data = Some(serde_json::from_str(v).unwrap());
                }
            }
            (name.expect("event line"), data.expect("data line"))
        })
        .collect()
}

fn streamed_tokens(events: &[(String, serde_json::Value)]) -> Vec<u64> {
    events
        .iter()
        .filter(|(n, _)| n == "token")
        .flat_map(|(_, d)| {
            d["t"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_u64().unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

const BOTH: [Version; 2] = [Version::HTTP_11, Version::HTTP_2];

#[tokio::test]
async fn health_answers_on_http1_and_http2() {
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    for v in BOTH {
        let resp = client(v).request(get(srv.addr, "/healthz")).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.version(), v, "the connection must really speak {v:?}");
        assert_eq!(
            &resp.into_body().collect().await.unwrap().to_bytes()[..],
            b"ok\n"
        );
    }
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn no_engine_is_a_named_hole_not_an_invented_answer() {
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    for v in BOTH {
        let c = client(v);
        let resp = c
            .request(post(
                srv.addr,
                "/v1/generate",
                r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#,
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        let j = body_json(resp).await;
        assert_eq!(j["error"]["code"], "hole");
        assert_eq!(j["error"]["hole"], "H-ENGINE-01");
        assert_eq!(j["error"]["section"], "3.4");

        let info = body_json(c.request(get(srv.addr, "/v1/engine")).await.unwrap()).await;
        assert_eq!(info["linked"], false);
    }
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn engine_info_reports_the_machine_and_its_kernel_sets() {
    // Without a probe the server says so instead of inventing a machine.
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    let info = body_json(
        client(Version::HTTP_11)
            .request(get(srv.addr, "/v1/engine"))
            .await
            .unwrap(),
    )
    .await;
    assert!(info["machine"].is_null() && info["kernel_sets"].is_null());
    assert!(info["accelerator"].is_null());
    srv.shutdown().await.unwrap();

    // With the record of the machine this test runs on.
    let machine = om_engine_sys::describe().expect("the probe runs on Linux and macOS");
    let accelerator =
        om_server::intel::AcceleratorAnswer::from(om_engine_sys::describe_accelerator());
    let cfg = ServerConfig {
        machine: Some(machine.clone()),
        accelerator: Some(accelerator.clone()),
        ..ServerConfig::default()
    };
    let srv = start(EngineHandle::unlinked(), cfg).await;
    let info = body_json(
        client(Version::HTTP_2)
            .request(get(srv.addr, "/v1/engine"))
            .await
            .unwrap(),
    )
    .await;
    assert_eq!(info["machine"]["os"], machine.os.name());
    assert_eq!(info["machine"]["arch"], machine.arch.name());
    assert_eq!(info["machine"]["logical_cores"], machine.logical_cores);
    assert_eq!(info["machine"]["memory_bytes"], machine.memory_bytes);
    assert_eq!(info["machine"]["backends"][0], "reference");
    assert_eq!(
        info["accelerator"],
        om_server::intel::accelerator_json(&accelerator)
    );
    // macOS probes Metal; elsewhere a build with the MLX executor probes
    // the device MLX was built for (PORT-1). Others have no probe.
    assert_eq!(
        info["accelerator"]["probed"],
        cfg!(any(target_os = "macos", feature = "mlx"))
    );
    assert_eq!(info["kernel_sets"][0]["name"], "reference-oracle");
    assert_eq!(info["kernel_sets"][0]["class"], "oracle");
    let usable = om_intel::REGISTRY[0].usable_on(&machine).is_ok();
    assert_eq!(info["kernel_sets"][0]["usable"], usable);
    assert!(info["holes"]
        .as_array()
        .unwrap()
        .iter()
        .any(|h| h == "H-KERNEL-01"));
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn text_routes_with_no_tokenizer_loaded_are_the_tokenizer_hole() {
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    for path in ["/v1/completions", "/v1/chat/completions"] {
        let resp = client(Version::HTTP_2)
            .request(post(srv.addr, path, "{}"))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
        assert_eq!(body_json(resp).await["error"]["hole"], "H-TOKENIZER-01");
    }
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn bad_requests_get_specific_statuses() {
    let cfg = ServerConfig {
        max_body_bytes: 256,
        max_prompt_tokens: 4,
        max_new_tokens: 8,
        ..ServerConfig::default()
    };
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg).await;
    let c = client(Version::HTTP_11);
    let cases: [(&str, StatusCode); 7] = [
        ("not json", StatusCode::BAD_REQUEST),
        (
            r#"{"prompt_tokens":[],"max_new_tokens":1}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            r#"{"prompt_tokens":[1],"max_new_tokens":0}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            r#"{"prompt_tokens":[1],"max_new_tokens":9}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            r#"{"prompt_tokens":[1,2,3,4,5],"max_new_tokens":1}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            r#"{"prompt_tokens":[1],"max_new_tokens":1,"temprature":0.2}"#,
            StatusCode::BAD_REQUEST,
        ),
        (
            r#"{"prompt_tokens":[1],"max_new_tokens":1,"stop_tokens":[-1]}"#,
            StatusCode::BAD_REQUEST,
        ),
    ];
    for (body, want) in cases {
        let resp = c
            .request(post(srv.addr, "/v1/generate", body))
            .await
            .unwrap();
        assert_eq!(resp.status(), want, "body: {body}");
        assert_eq!(
            body_json(resp).await["error"]["code"],
            "invalid",
            "body: {body}"
        );
    }
    let big = format!(
        r#"{{"prompt_tokens":[1],"max_new_tokens":1,"stop_tokens":[{}]}}"#,
        vec!["7"; 400].join(",")
    );
    assert_eq!(
        c.request(post(srv.addr, "/v1/generate", &big))
            .await
            .unwrap()
            .status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
    assert_eq!(
        c.request(get(srv.addr, "/v1/generate"))
            .await
            .unwrap()
            .status(),
        StatusCode::METHOD_NOT_ALLOWED
    );
    assert_eq!(
        c.request(get(srv.addr, "/nope")).await.unwrap().status(),
        StatusCode::NOT_FOUND
    );
    assert!(
        rx.try_recv().is_err(),
        "no rejected request may reach the engine"
    );
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn tokens_stream_in_order_as_sse() {
    for v in BOTH {
        let (engine, mut rx) = EngineHandle::channel(4);
        let srv = start(engine, ServerConfig::default()).await;
        let call = tokio::spawn(client(v).request(post(
            srv.addr,
            "/v1/generate",
            r#"{"prompt_tokens":[5,6,7],"max_new_tokens":300,"stop_tokens":[9],"stream":true}"#,
        )));
        let sub = next_submission(&mut rx).await;
        assert_eq!(sub.request.prompt_tokens, vec![5, 6, 7]);
        assert_eq!(sub.request.max_new_tokens, 300);
        assert_eq!(sub.request.stop_tokens, vec![9]);
        let sent: Vec<u32> = (1000..1300).collect();
        for &t in &sent {
            sub.events.send(Event::Token(t)).await.unwrap();
        }
        sub.events
            .send(Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: 2,
            })
            .await
            .unwrap();

        let resp = tokio::time::timeout(WAIT, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(resp.version(), v);
        assert_eq!(resp.headers()["content-type"], "text/event-stream");
        assert_eq!(
            resp.headers()["x-om-request-id"],
            sub.id.to_string().as_str()
        );
        let events = parse_sse(&resp.into_body().collect().await.unwrap().to_bytes());
        assert_eq!(
            streamed_tokens(&events),
            sent.iter().map(|&t| u64::from(t)).collect::<Vec<_>>()
        );
        let (last_name, last) = events.last().unwrap();
        assert_eq!(last_name, "done");
        assert_eq!(last["reason"], "length");
        assert_eq!(last["tokens"], 300);
        assert_eq!(last["prefix_hit_tokens"], 2);
        assert_eq!(
            events.iter().filter(|(n, _)| n != "token").count(),
            1,
            "exactly one terminal event"
        );
        srv.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn first_token_reaches_the_client_before_the_engine_finishes() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let call = tokio::spawn(client(Version::HTTP_2).request(post(
        srv.addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":2,"stream":true}"#,
    )));
    let sub = next_submission(&mut rx).await;
    sub.events.send(Event::Token(41)).await.unwrap();
    // The engine has NOT finished. The client must already hold the token.
    let resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let mut body = resp.into_body();
    let frame = tokio::time::timeout(WAIT, body.frame())
        .await
        .expect("first frame without waiting for Done");
    let data = frame.unwrap().unwrap().into_data().unwrap();
    assert_eq!(streamed_tokens(&parse_sse(&data)), vec![41]);
    sub.events.send(Event::Token(42)).await.unwrap();
    sub.events
        .send(Event::Done {
            reason: FinishReason::Stop,
            prefix_hit_tokens: 0,
        })
        .await
        .unwrap();
    let rest = parse_sse(&body.collect().await.unwrap().to_bytes());
    assert_eq!(streamed_tokens(&rest), vec![42]);
    assert_eq!(rest.last().unwrap().1["reason"], "stop");
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn non_streaming_returns_one_json_document() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let call = tokio::spawn(client(Version::HTTP_11).request(post(
        srv.addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":3}"#,
    )));
    let sub = next_submission(&mut rx).await;
    for t in [7, 8, 9] {
        sub.events.send(Event::Token(t)).await.unwrap();
    }
    sub.events
        .send(Event::Done {
            reason: FinishReason::Stop,
            prefix_hit_tokens: 1,
        })
        .await
        .unwrap();
    let resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let j = body_json(resp).await;
    assert_eq!(j["tokens"], serde_json::json!([7, 8, 9]));
    assert_eq!(j["reason"], "stop");
    assert_eq!(j["id"], sub.id);
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_engine_refusal_becomes_a_status_not_a_broken_stream() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let call = tokio::spawn(client(Version::HTTP_2).request(post(
        srv.addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":3,"stream":true}"#,
    )));
    let sub = next_submission(&mut rx).await;
    sub.events
        .send(Event::Error(OmError::Invalid(
            "prompt is larger than the page pool".into(),
        )))
        .await
        .unwrap();
    let resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    assert!(body_json(resp).await["error"]["message"]
        .as_str()
        .unwrap()
        .contains("page pool"));
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn an_engine_that_dies_mid_stream_ends_with_an_error_event() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let call = tokio::spawn(client(Version::HTTP_11).request(post(
        srv.addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":3,"stream":true}"#,
    )));
    let sub = next_submission(&mut rx).await;
    sub.events.send(Event::Token(1)).await.unwrap();
    drop(sub); // no Done, no Error
    let resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let events = parse_sse(&resp.into_body().collect().await.unwrap().to_bytes());
    let (name, data) = events.last().unwrap();
    assert_eq!(name, "error");
    assert_eq!(data["error"]["code"], "engine_gone");
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_full_engine_queue_is_429_and_a_stopped_engine_is_503() {
    let (engine, mut rx) = EngineHandle::channel(1);
    let srv = start(engine, ServerConfig::default()).await;
    let c = client(Version::HTTP_2);
    let body = r#"{"prompt_tokens":[1],"max_new_tokens":1}"#;
    // Two requests race for the one queue slot while nobody reads it. Exactly
    // one is queued and waits; the other must be refused at once.
    let mut a = tokio::spawn(c.request(post(srv.addr, "/v1/generate", body)));
    let mut b = tokio::spawn(c.request(post(srv.addr, "/v1/generate", body)));
    let (refused, queued) = tokio::time::timeout(WAIT, async {
        tokio::select! {
            r = &mut a => (r, b),
            r = &mut b => (r, a),
        }
    })
    .await
    .expect("one of the two is refused without waiting");
    let resp = refused.unwrap().unwrap();
    assert_eq!(resp.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(resp.headers()["retry-after"], "1");
    assert_eq!(body_json(resp).await["error"]["code"], "busy");

    let sub = next_submission(&mut rx).await;
    sub.events.send(Event::Token(3)).await.unwrap();
    sub.events
        .send(Event::Done {
            reason: FinishReason::Length,
            prefix_hit_tokens: 0,
        })
        .await
        .unwrap();
    assert_eq!(
        tokio::time::timeout(WAIT, queued)
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .status(),
        StatusCode::OK
    );
    assert!(
        rx.try_recv().is_err(),
        "the refused request never reached the engine"
    );

    drop(rx); // the engine side stops
    let resp = c
        .request(post(srv.addr, "/v1/generate", body))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body_json(resp).await["error"]["code"], "engine_gone");
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_client_that_leaves_cancels_its_request() {
    for v in BOTH {
        let (engine, mut rx) = EngineHandle::channel(4);
        let srv = start(engine, ServerConfig::default()).await;
        let c = client(v);
        let call = tokio::spawn(c.request(post(
            srv.addr,
            "/v1/generate",
            r#"{"prompt_tokens":[1],"max_new_tokens":1000,"stream":true}"#,
        )));
        let sub = next_submission(&mut rx).await;
        sub.events.send(Event::Token(1)).await.unwrap();
        let resp = tokio::time::timeout(WAIT, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let mut body = resp.into_body();
        body.frame().await.unwrap().unwrap();
        assert!(
            !sub.events.is_closed(),
            "still wanted while the client is reading"
        );
        drop(body);
        drop(c);
        tokio::time::timeout(WAIT, sub.events.closed())
            .await
            .unwrap_or_else(|_| panic!("{v:?}: the engine was never told the client left"));
        srv.shutdown().await.unwrap();
    }
}

#[tokio::test]
async fn http2_multiplexes_many_streams_on_one_connection() {
    const N: usize = 32;
    let (engine, mut rx) = EngineHandle::channel(N);
    let srv = start(engine, ServerConfig::default()).await;
    let c = client(Version::HTTP_2);
    let mut calls = Vec::new();
    for i in 0..N {
        let body = format!(r#"{{"prompt_tokens":[{i}],"max_new_tokens":4,"stream":true}}"#);
        calls.push(tokio::spawn(c.request(post(
            srv.addr,
            "/v1/generate",
            &body,
        ))));
    }
    // All N are open at once before any is answered.
    let mut subs = Vec::new();
    for _ in 0..N {
        subs.push(next_submission(&mut rx).await);
    }
    let mut ids: Vec<u64> = subs.iter().map(|s| s.id).collect();
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), N, "sequence numbers are unique");
    // Answer in reverse arrival order, interleaved, each echoing its own prompt token.
    for round in 0..3u32 {
        for s in subs.iter().rev() {
            s.events
                .send(Event::Token(s.request.prompt_tokens[0] * 10 + round))
                .await
                .unwrap();
        }
    }
    for s in subs.iter().rev() {
        s.events
            .send(Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: 0,
            })
            .await
            .unwrap();
    }
    for (i, call) in calls.into_iter().enumerate() {
        let resp = tokio::time::timeout(WAIT, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(resp.version(), Version::HTTP_2);
        let events = parse_sse(&resp.into_body().collect().await.unwrap().to_bytes());
        let i = i as u64;
        assert_eq!(
            streamed_tokens(&events),
            vec![i * 10, i * 10 + 1, i * 10 + 2],
            "stream {i} got another stream's tokens"
        );
    }
    srv.shutdown().await.unwrap();
}

#[tokio::test]
async fn shutdown_lets_an_open_stream_finish_and_refuses_new_connections() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let addr = srv.addr;
    let call = tokio::spawn(client(Version::HTTP_2).request(post(
        addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":2,"stream":true}"#,
    )));
    let sub = next_submission(&mut rx).await;
    sub.events.send(Event::Token(1)).await.unwrap();
    let resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let stopping = tokio::spawn(srv.shutdown());
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !stopping.is_finished(),
        "shutdown must wait for the open stream"
    );
    sub.events.send(Event::Token(2)).await.unwrap();
    sub.events
        .send(Event::Done {
            reason: FinishReason::Length,
            prefix_hit_tokens: 0,
        })
        .await
        .unwrap();
    let events = parse_sse(&resp.into_body().collect().await.unwrap().to_bytes());
    assert_eq!(streamed_tokens(&events), vec![1, 2]);
    assert_eq!(events.last().unwrap().0, "done");
    tokio::time::timeout(WAIT, stopping)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(
        client(Version::HTTP_11)
            .request(get(addr, "/healthz"))
            .await
            .is_err(),
        "the listener is closed"
    );
}

#[tokio::test]
async fn shutdown_reports_a_stream_that_outlives_the_drain_timeout() {
    let cfg = ServerConfig {
        drain_timeout: Duration::from_millis(200),
        ..ServerConfig::default()
    };
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg).await;
    let call = tokio::spawn(client(Version::HTTP_11).request(post(
        srv.addr,
        "/v1/generate",
        r#"{"prompt_tokens":[1],"max_new_tokens":2,"stream":true}"#,
    )));
    let sub = next_submission(&mut rx).await;
    sub.events.send(Event::Token(1)).await.unwrap();
    let _resp = tokio::time::timeout(WAIT, call)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let err = srv
        .shutdown()
        .await
        .expect_err("an unfinished stream past the drain timeout is an error");
    assert_eq!(err.kind(), std::io::ErrorKind::TimedOut);
    drop(sub);
}
