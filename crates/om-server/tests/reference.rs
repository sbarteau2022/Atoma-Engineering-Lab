//! The reference-executor backend, end to end over real loopback sockets:
//! the server is started as `om-server --engine reference` starts it (the
//! same attach, the same backend, the same listener), and requests go through
//! HTTP, the edge, the bridge, the scheduler driver and the CPU reference
//! executor and back.
//!
//! The reference executor loads no weights. Every token in these tests is the
//! reference executor's, checked against the scheduler driver run alone on the
//! same request (the oracle in `common`), and none is a model's output.
//!
//! Provenance: written in this repository (first added in commit b675f42,
//! 2026-12-13, "om-server: tests for the reference engine backend").

mod common;

use common::*;
use http_body_util::BodyExt;
use hyper::{StatusCode, Version};
use om_core::ir::StopReason;
use om_core::{CoreLog, Entry};
use om_regulator::ir::regulator::Mode;
use om_sched::{InputEvent, InputLog};
use om_server::backend::RegulatorChoice;
use om_server::reference::ReferenceConfig;
use om_server::{serve, EngineHandle, ServerConfig};
use std::time::Duration;
use tokio::net::TcpListener;

const LABEL: &str = "reference executor: the CPU stand-in of om-engine-sys; it loads no weights and its tokens are not a model's output";
const HEADER: &str = "reference-executor; loads-no-weights";

/// The tokens and finish reason a request must get on this model and pool.
fn expected(
    srv: &Running,
    cfg: &ReferenceConfig,
    prompt: &[u32],
    max_new: u32,
    stop: &[u32],
) -> Vec<u32> {
    oracle(&srv.spec, &srv.identity, cfg, prompt, max_new, stop).0
}

/// The logs of a written run, each read against the head the manifest binds.
fn read_logs(rec: &om_drive::RunRecord) -> (InputLog, CoreLog) {
    let rd = |f: &str| std::fs::read(rec.dir.join(f)).unwrap();
    (
        InputLog::decode_verified(&rd(om_drive::run::FILE_INPUTS), rec.manifest.heads.input)
            .unwrap(),
        CoreLog::decode_verified(&rd(om_drive::run::FILE_CORE), rec.manifest.heads.core).unwrap(),
    )
}

/// `(request id, stop reason, output tokens)` of every request the record closed.
fn closed(core: &CoreLog) -> Vec<(u64, StopReason, u32)> {
    core.entries()
        .iter()
        .filter_map(|e| match e {
            Entry::Request(r) => Some((r.body().request_id, r.body().stop, r.body().output_tokens)),
            Entry::Step(_) => None,
        })
        .collect()
}

fn count_cancels(inputs: &InputLog) -> usize {
    inputs
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().event, InputEvent::Cancel { .. }))
        .count()
}

/// The cache salt of every submit the input log holds.
fn submit_salts(inputs: &InputLog) -> Vec<Vec<u8>> {
    inputs
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            InputEvent::Submit(req) => Some(req.cache_salt.clone()),
            _ => None,
        })
        .collect()
}

fn count_submits(inputs: &InputLog) -> usize {
    inputs
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().event, InputEvent::Submit(_)))
        .count()
}

// ------------------------------------------------------------- the answers

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_generate_request_runs_through_the_driver_and_says_what_engine_it_is() {
    let cfg = ReferenceConfig::default();
    let srv = start("basic", Options::default()).await;
    let p = prompt(3, 40);
    let want = expected(&srv, &cfg, &p, 6, &[]);
    assert_eq!(want.len(), 6, "the oracle ran the whole budget");
    for v in BOTH {
        let a = post_json(v, srv.addr, "/v1/generate", &generate_body(&p, 6, false)).await;
        assert_eq!(a.status, StatusCode::OK, "{v:?}");
        assert_eq!(a.header("x-om-engine"), HEADER);
        assert!(a.headers.contains_key("x-om-request-id"));
        let j = a.json();
        assert_eq!(tokens_of(&j), want, "{v:?}");
        assert_eq!(j["reason"], "length");
        assert_eq!(j["engine"]["kind"], "reference-executor");
        assert_eq!(j["engine"]["loads_weights"], false);
        assert_eq!(j["engine"]["label"], LABEL);
        // The second request on the same prompt is served from the prefix
        // cache: the engine that answers is the scheduler's, not a canned one.
        if v == Version::HTTP_2 {
            assert!(j["prefix_hit_tokens"].as_u64().unwrap() >= 16, "{j}");
        }
    }
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_streamed_request_opens_with_the_label_and_ends_with_it() {
    let cfg = ReferenceConfig::default();
    let srv = start("stream", Options::default()).await;
    let p = prompt(5, 20);
    let want = expected(&srv, &cfg, &p, 40, &[]);
    for v in BOTH {
        let a = post_json(v, srv.addr, "/v1/generate", &generate_body(&p, 40, true)).await;
        assert_eq!(a.status, StatusCode::OK, "{v:?}");
        assert_eq!(a.header("content-type"), "text/event-stream");
        assert_eq!(a.header("x-om-engine"), HEADER);
        let ev = parse_sse(&a.body);
        assert_eq!(
            ev.first().unwrap().0,
            "engine",
            "{v:?}: the stream opens with the label"
        );
        assert_eq!(ev[0].1["label"], LABEL);
        assert_eq!(ev[0].1["loads_weights"], false);
        assert_eq!(streamed_tokens(&ev), want, "{v:?}");
        let (name, done) = ev.last().unwrap();
        assert_eq!(name, "done");
        assert_eq!(done["reason"], "length");
        assert_eq!(done["tokens"], 40);
        assert_eq!(done["engine"]["label"], LABEL);
        assert_eq!(ev.iter().filter(|(n, _)| n == "done").count(), 1);
    }
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_text_routes_answer_ids_only_and_never_a_reply_that_reads_like_a_model() {
    let cfg = ReferenceConfig::default();
    let srv = start("text", Options::default()).await;
    let edge = text_edge();
    for v in BOTH {
        for (path, body) in [
            (
                "/v1/completions",
                r#"{"prompt":"abc ab","temperature":0,"max_tokens":7}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":7}"#,
            ),
        ] {
            let route = if path == "/v1/completions" {
                om_server::TextRoute::Completions
            } else {
                om_server::TextRoute::ChatCompletions
            };
            let prepared = edge
                .prepare(route, body.as_bytes(), 1000, 100)
                .unwrap_or_else(|e| panic!("{e}"));
            let want = expected(
                &srv,
                &cfg,
                &prepared.request.prompt_tokens,
                7,
                &prepared.request.stop_tokens,
            );
            let a = post_json(v, srv.addr, path, body).await;
            assert_eq!(a.status, StatusCode::OK, "{path} {v:?}: {:?}", a.body);
            assert_eq!(a.header("x-om-engine"), HEADER);
            let j = a.json();
            assert_eq!(tokens_of(&j), want, "{path} {v:?}");
            assert_eq!(j["prompt_tokens"], prepared.request.prompt_tokens.len());
            assert_eq!(j["engine"]["label"], LABEL);
            assert_eq!(
                j["text_reply"],
                "not made: the reference executor's ids are not a model's output; the reply is ids only"
            );
            for key in ["text", "choices", "message", "usage", "object"] {
                assert!(
                    j.get(key).is_none(),
                    "{path}: a reference answer has no {key}"
                );
            }
        }
        // A streamed text request is answered as `/v1/generate` streams: ids,
        // under the label, and never a chunk that reads like a model's text.
        let a = post_json(
            v,
            srv.addr,
            "/v1/completions",
            r#"{"prompt":"ab","temperature":0,"max_tokens":3,"stream":true}"#,
        )
        .await;
        assert_eq!(a.status, StatusCode::OK);
        assert_eq!(a.header("content-type"), "text/event-stream");
        let ev = parse_sse(&a.body);
        assert_eq!(ev[0].0, "engine");
        assert_eq!(ev[0].1["label"], LABEL);
        assert_eq!(ev.last().unwrap().0, "done");
        let prepared = edge
            .prepare(
                om_server::TextRoute::Completions,
                br#"{"prompt":"ab","temperature":0,"max_tokens":3}"#,
                1000,
                100,
            )
            .unwrap();
        assert_eq!(
            streamed_tokens(&ev),
            expected(
                &srv,
                &cfg,
                &prepared.request.prompt_tokens,
                3,
                &prepared.request.stop_tokens
            )
        );
        assert!(
            ev.iter()
                .all(|(name, _)| name == "engine" || name == "token" || name == "done"),
            "{ev:?}"
        );
    }
    srv.shutdown().await;

    // With no tokenizer attached the text routes still answer the tokenizer
    // hole, the reference executor or not.
    let srv = start(
        "text-none",
        Options {
            tokenizer: false,
            ..Options::default()
        },
    )
    .await;
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/completions",
        r#"{"prompt":"ab","temperature":0,"max_tokens":3}"#,
    )
    .await;
    assert_eq!(a.status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(a.json()["error"]["hole"], "H-TOKENIZER-01");
    assert_eq!(a.json()["engine"]["label"], LABEL);
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_response_carries_the_label_and_the_engine_report_says_what_was_asked() {
    let srv = start("label", Options::default()).await;
    let (identity, _) = attached(&checkpoint("label-oracle", 260));
    for v in BOTH {
        for (name, req, status) in [
            ("healthz", get(srv.addr, "/healthz"), StatusCode::OK),
            ("engine", get(srv.addr, "/v1/engine"), StatusCode::OK),
            ("404", get(srv.addr, "/nope"), StatusCode::NOT_FOUND),
            (
                "405",
                post(srv.addr, "/healthz", ""),
                StatusCode::METHOD_NOT_ALLOWED,
            ),
            (
                "400",
                post(srv.addr, "/v1/generate", "{"),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let a = send(v, req).await;
            assert_eq!(a.status, status, "{name} {v:?}");
            assert_eq!(a.header("x-om-engine"), HEADER, "{name} {v:?}");
        }
    }
    let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
        .await
        .json();
    assert_eq!(info["linked"], true);
    assert_eq!(info["engine"]["kind"], "reference-executor");
    assert_eq!(info["engine"]["loads_weights"], false);
    assert_eq!(info["engine"]["label"], LABEL);
    assert_eq!(info["engine"]["regulator"], "shadow");
    assert_eq!(info["engine"]["identity"], identity.digest().to_string());
    assert_eq!(info["engine"]["pages"], 256);
    assert_eq!(info["engine"]["page_tokens"], 16);
    assert_eq!(info["engine"]["max_running"], 4);
    assert_eq!(info["engine"]["max_waiting"], 64);
    assert_eq!(info["engine"]["ingress"], 64);
    // Packet F3-CAPTURE: a dense model under the page index is served the
    // reference default, two steps in flight.
    assert_eq!(info["engine"]["pipeline_depth"], 2);
    assert_eq!(info["engine"]["pipeline_depth_asked"], 2);
    assert!(info["engine"]["no_step_ahead"].is_null());
    // Packet AIN-8: it does not allocate through MLX, so it claims no figure.
    assert_eq!(
        info["engine"].get("working_memory"),
        Some(&serde_json::Value::Null)
    );
    // The faults the backend could not pass on are reported, and a fresh
    // backend has none. A number, not an absent key: absence would hide them.
    for key in ["cancel_refusals", "pump_faults", "lost_faults"] {
        assert_eq!(info["engine"][key], 0, "{key}");
    }
    assert_eq!(
        info["engine"]["run_dir"],
        srv.run_dir.0.display().to_string()
    );
    // The error bodies of the generation routes carry the label too.
    for body in ["{", "[[1,2],2]", ""] {
        let a = post_json(Version::HTTP_11, srv.addr, "/v1/generate", body).await;
        assert_eq!(a.status, StatusCode::BAD_REQUEST);
        assert_eq!(a.json()["engine"]["label"], LABEL, "{body:?}");
    }
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_the_flag_every_generation_request_is_still_the_engine_hole() {
    // The server as it is started with no `--engine`: an unlinked handle.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
    let task = tokio::spawn(serve(
        listener,
        EngineHandle::unlinked(),
        ServerConfig {
            text: Some(text_edge()),
            ..ServerConfig::default()
        },
        async move {
            let _ = stopped.await;
        },
    ));
    for v in BOTH {
        for (path, body) in [
            (
                "/v1/generate",
                r#"{"prompt_tokens":[1,2],"max_new_tokens":4}"#,
            ),
            (
                "/v1/completions",
                r#"{"prompt":"ab","temperature":0,"max_tokens":3}"#,
            ),
            (
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":3}"#,
            ),
        ] {
            let a = post_json(v, addr, path, body).await;
            assert_eq!(a.status, StatusCode::NOT_IMPLEMENTED, "{path} {v:?}");
            assert!(!a.headers.contains_key("x-om-engine"), "{path} {v:?}");
            // The exact bytes (keys sorted), as before this backend existed.
            assert_eq!(
                std::str::from_utf8(&a.body).unwrap(),
                r#"{"error":{"code":"hole","hole":"H-ENGINE-01","message":"hole H-ENGINE-01: specified in ONE_MIND.md section 3.4, not built","section":"3.4"}}"#,
                "{path} {v:?}"
            );
        }
        let info = send(v, get(addr, "/v1/engine")).await;
        assert!(!info.headers.contains_key("x-om-engine"));
        let j = info.json();
        assert_eq!(j["linked"], false);
        assert!(
            j.get("engine").is_none(),
            "no engine object without the flag"
        );
    }
    let _ = stop.send(());
    task.await.unwrap().unwrap();
}

// ------------------------------------------------------ typed refusals

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn what_the_scheduler_refuses_for_its_content_is_a_typed_400_with_the_house_text() {
    let srv = start(
        "refuse",
        Options {
            reference: ReferenceConfig {
                pages: 8,
                ..ReferenceConfig::default()
            },
            ..Options::default()
        },
    )
    .await;
    // A prompt token outside the model's vocabulary (260 ids).
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&[1, 5000], 3, false),
    )
    .await;
    assert_eq!(a.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        a.json()["error"],
        serde_json::json!({
            "code": "invalid",
            "message": "invalid request: sched.submit: a prompt token is not below vocab_size (request=1, token=5000, vocab_size=260)"
        })
    );
    assert_eq!(a.json()["engine"]["label"], LABEL);
    assert!(a.headers.contains_key("x-om-request-id"));
    // Prompt plus budget cannot fit 8 pages of 16 tokens.
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&prompt(1, 100), 100, false),
    )
    .await;
    assert_eq!(a.status, StatusCode::BAD_REQUEST);
    assert_eq!(
        a.json()["error"]["message"],
        "invalid request: sched.submit: prompt plus max_new_tokens cannot fit the page pool (request=2, need_pages=13, pool_pages=8, page_tokens=16)"
    );
    // The server is whole afterwards.
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&prompt(1, 10), 4, false),
    )
    .await;
    assert_eq!(a.status, StatusCode::OK);
    let (end, _dir, _spec) = srv.shutdown().await;
    assert_eq!(end.stats.refused, 2);
    assert_eq!(end.stats.submitted, 1);
    assert_eq!(end.stats.ended, 1);
}

/// Opens a streamed request and returns it once the first frames are in, so
/// the request is known to be running. Dropping the result closes the
/// connection.
struct Open {
    _client: HttpClient,
    body: hyper::body::Incoming,
    /// What has been read of the stream so far.
    seen: String,
}

async fn open_stream(v: Version, addr: std::net::SocketAddr, prompt: &[u32], max_new: u32) -> Open {
    let client = client(v);
    let resp = tokio::time::timeout(
        WAIT,
        client.request(post(
            addr,
            "/v1/generate",
            &generate_body(prompt, max_new, true),
        )),
    )
    .await
    .expect("the status line arrives with the first token")
    .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let mut body = resp.into_body();
    // The label frame, then at least one frame of tokens.
    let mut text = String::new();
    while !text.contains("event: token") {
        let frame = tokio::time::timeout(WAIT, body.frame())
            .await
            .expect("a frame arrives")
            .expect("the stream is not over")
            .unwrap();
        if let Some(d) = frame.data_ref() {
            text.push_str(std::str::from_utf8(d).unwrap());
        }
    }
    assert!(text.starts_with("event: engine\n"), "{text}");
    Open {
        _client: client,
        body,
        seen: text,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_full_waiting_queue_is_a_typed_429_with_retry_after_and_no_request_is_lost() {
    let cfg = ReferenceConfig {
        max_running: 1,
        max_waiting: 1,
        pages: 4400,
        ..ReferenceConfig::default()
    };
    let srv = start(
        "queuefull",
        Options {
            reference: cfg.clone(),
            ..Options::default()
        },
    )
    .await;
    // One request holds the single running slot for a long time.
    let long = open_stream(Version::HTTP_11, srv.addr, &prompt(1, 8), 65_000).await;
    // Two more at once: one waits, the other finds the queue full.
    let (a, b) = (srv.addr, srv.addr);
    let p = prompt(2, 8);
    let (pa, pb) = (p.clone(), p.clone());
    let mut r1 = tokio::spawn(async move {
        post_json(
            Version::HTTP_11,
            a,
            "/v1/generate",
            &generate_body(&pa, 8, false),
        )
        .await
    });
    let mut r2 = tokio::spawn(async move {
        post_json(
            Version::HTTP_2,
            b,
            "/v1/generate",
            &generate_body(&pb, 8, false),
        )
        .await
    });
    // The refused one answers at once; the other is still waiting its turn.
    let (refused, mut waiting) = tokio::select! {
        r = &mut r1 => (r.unwrap(), r2),
        r = &mut r2 => (r.unwrap(), r1),
    };
    assert_eq!(refused.status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(refused.header("retry-after"), "1");
    assert_eq!(refused.header("x-om-engine"), HEADER);
    assert_eq!(
        refused.json()["error"],
        serde_json::json!({
            "code": "busy",
            "message": "sched.submit: the waiting queue is full (request=3, waiting=1, max_waiting=1)"
        })
    );
    assert_eq!(refused.json()["engine"]["label"], LABEL);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut waiting)
            .await
            .is_err(),
        "the other request is waiting behind the long one, not answered"
    );
    // The long client leaves: it is cancelled, the waiting one runs and ends.
    drop(long);
    let done = tokio::time::timeout(WAIT, waiting)
        .await
        .expect("the waiting request runs once the long one is cancelled")
        .unwrap();
    assert_eq!(done.status, StatusCode::OK);
    assert_eq!(done.json()["tokens"].as_array().unwrap().len(), 8);
    let (end, dir, spec) = srv.shutdown().await;
    assert_eq!(end.stats.refused, 1);
    assert_eq!(end.stats.submitted, 2);
    assert_eq!(end.stats.ended, 2);
    let rec = end.record.unwrap();
    let (inputs, core) = read_logs(&rec);
    // The refused submit is an input of the log like any other.
    assert_eq!(count_submits(&inputs), 3);
    let mut reasons: Vec<_> = closed(&core).iter().map(|c| c.1).collect();
    reasons.sort_by_key(|r| format!("{r:?}"));
    assert_eq!(reasons, [StopReason::Budget, StopReason::Cancelled]);
    verify(&dir.0, rec.digest, &spec).unwrap();
}

// ---------------------------------------------------- disconnect is cancel

async fn disconnect_cancels_running_and_waiting_requests(v: Version) {
    let cfg = ReferenceConfig {
        max_running: 1,
        max_waiting: 4,
        pages: 4400,
        ..ReferenceConfig::default()
    };
    let srv = start(
        "cancel",
        Options {
            reference: cfg,
            ..Options::default()
        },
    )
    .await;
    // R1 runs; R2 waits behind it, its response not yet begun.
    let running = open_stream(v, srv.addr, &prompt(1, 8), 65_000).await;
    let addr = srv.addr;
    let waiting = tokio::spawn(async move {
        post_json(
            v,
            addr,
            "/v1/generate",
            &generate_body(&prompt(2, 8), 65_000, false),
        )
        .await
    });
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert!(!waiting.is_finished(), "R2 is waiting behind R1");
    // Both clients go away, the waiting one first: R1's cancel frees the
    // slot R2 waits for, so if R1 left first R2 could take one step before
    // its own cancel arrived and the core log would close two requests (seen
    // once under a loaded full-workspace run, 2026-12-19).
    waiting.abort();
    let _ = waiting.await;
    tokio::time::sleep(Duration::from_millis(300)).await;
    drop(running);
    tokio::time::sleep(Duration::from_millis(300)).await;
    // Both cancels were taken by the driver: the expected path counts no fault.
    let info = send(v, get(srv.addr, "/v1/engine")).await.json();
    for key in ["cancel_refusals", "pump_faults", "lost_faults"] {
        assert_eq!(info["engine"][key], 0, "{v:?}: {key}");
    }
    let (end, dir, spec) = srv.shutdown().await;
    assert_eq!(end.stats.submitted, 2, "{v:?}");
    assert_eq!(end.stats.ended, 2, "{v:?}");
    let rec = end.record.unwrap();
    let (inputs, core) = read_logs(&rec);
    assert_eq!(
        count_cancels(&inputs),
        2,
        "{v:?}: one cancel per departed client, no more"
    );
    // R1 ran and was cancelled mid-flight. R2 never left the queue, so the
    // core log (which opens a request at its first step) holds no receipt for
    // it; the scheduler's own count of ended requests does (above).
    let c = closed(&core);
    assert_eq!(c.len(), 1, "{v:?}");
    assert_eq!((c[0].0, c[0].1), (1, StopReason::Cancelled), "{v:?}");
    assert!(c[0].2 < 65_000, "{v:?}: stopped early, not run out");
    verify(&dir.0, rec.digest, &spec).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_disconnects_cancels_its_request_on_http1() {
    disconnect_cancels_running_and_waiting_requests(Version::HTTP_11).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_client_that_disconnects_cancels_its_request_on_http2() {
    disconnect_cancels_running_and_waiting_requests(Version::HTTP_2).await;
}

// ------------------------------------------------------------ concurrency

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn many_clients_each_get_exactly_one_outcome_and_the_record_holds_them_all() {
    const CLIENTS: u32 = 40;
    let cfg = ReferenceConfig::default();
    let srv = start("many", Options::default()).await;
    let mut jobs = Vec::new();
    for i in 0..CLIENTS {
        let p = prompt(i + 1, 4 + (i * 7) % 40);
        let max_new = 1 + (i * 5) % 24;
        let want = expected(&srv, &cfg, &p, max_new, &[]);
        let addr = srv.addr;
        let v = if i % 2 == 0 {
            Version::HTTP_11
        } else {
            Version::HTTP_2
        };
        let stream = i % 3 == 0;
        jobs.push(tokio::spawn(async move {
            let a = post_json(v, addr, "/v1/generate", &generate_body(&p, max_new, stream)).await;
            (i, stream, want, a)
        }));
    }
    let mut ids = std::collections::BTreeSet::new();
    let mut outcomes = 0;
    for job in jobs {
        let (i, stream, want, a) = job.await.unwrap();
        assert_eq!(a.status, StatusCode::OK, "client {i}: {:?}", a.body);
        assert_eq!(a.header("x-om-engine"), HEADER);
        let got = if stream {
            let ev = parse_sse(&a.body);
            assert_eq!(
                ev.iter().filter(|(n, _)| n == "done").count(),
                1,
                "client {i}"
            );
            assert!(ev.iter().all(|(n, _)| n != "error"), "client {i}");
            streamed_tokens(&ev)
        } else {
            tokens_of(&a.json())
        };
        assert_eq!(got, want, "client {i}");
        assert!(
            ids.insert(a.header("x-om-request-id").to_string()),
            "client {i}: id reused"
        );
        outcomes += 1;
    }
    assert_eq!(outcomes, CLIENTS);
    let salt = srv.identity.digest().0.to_vec();
    let (end, dir, spec) = srv.shutdown().await;
    assert_eq!(end.stats.submitted, u64::from(CLIENTS));
    assert_eq!(end.stats.ended, u64::from(CLIENTS));
    assert_eq!(end.stats.refused, 0);
    let rec = end.record.unwrap();
    let (inputs, core) = read_logs(&rec);
    assert_eq!(count_submits(&inputs), CLIENTS as usize);
    assert_eq!(count_cancels(&inputs), 0);
    // Every request is isolated in the prefix cache by the identity digest.
    assert_eq!(submit_salts(&inputs), vec![salt; CLIENTS as usize]);
    // One close per request, each by its budget or its end token, none twice.
    let c = closed(&core);
    let distinct: std::collections::BTreeSet<_> = c.iter().map(|x| x.0).collect();
    assert_eq!(c.len(), CLIENTS as usize);
    assert_eq!(distinct.len(), CLIENTS as usize);
    assert!(c
        .iter()
        .all(|x| matches!(x.1, StopReason::Budget | StopReason::EndToken)));
    let v = verify(&dir.0, rec.digest, &spec).unwrap();
    assert!(v.plans_rerun > 0);
}

// ------------------------------------------------------- shutdown and record

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shutdown_drains_live_requests_and_writes_a_record_that_verifies_and_detects_edits() {
    let cfg = ReferenceConfig::default();
    let mut srv = start(
        "drain",
        Options {
            reference: cfg.clone(),
            ..Options::default()
        },
    )
    .await;
    let p = prompt(7, 12);
    let want = expected(&srv, &cfg, &p, 800, &[]);
    // A long request is running (its first tokens are in) when the backend is
    // shut down; hundreds of steps remain.
    let mut open = open_stream(Version::HTTP_11, srv.addr, &p, 800).await;
    let end = srv.backend.take().unwrap().shutdown().await.unwrap();
    // Drain: the request ran to its end and the client got every token.
    let mut text = std::mem::take(&mut open.seen);
    while !text.contains("event: done") {
        let frame = tokio::time::timeout(WAIT, open.body.frame())
            .await
            .expect("a frame arrives")
            .expect("the stream ends with its done event")
            .unwrap();
        if let Some(d) = frame.data_ref() {
            text.push_str(std::str::from_utf8(d).unwrap());
        }
    }
    let ev = parse_sse(text.as_bytes());
    assert_eq!(ev.last().unwrap().0, "done", "drained, not cut off");
    assert_eq!(streamed_tokens(&ev), want);
    assert_eq!(end.stats.submitted, 1);
    assert_eq!(end.stats.ended, 1);
    // A request after the shutdown never reaches the driver: a typed 503.
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&p, 3, false),
    )
    .await;
    assert_eq!(a.status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(a.json()["error"]["code"], "engine_gone");
    assert_eq!(a.json()["engine"]["label"], LABEL);

    let rec = end
        .record
        .expect("a run directory was given, a record was written");
    assert_eq!(rec.dir, srv.run_dir.0);
    for f in [
        om_drive::run::FILE_INPUTS,
        om_drive::run::FILE_DECISIONS,
        om_drive::run::FILE_CORE,
        om_drive::run::FILE_REGULATOR,
        om_drive::run::FILE_FORWARD,
        om_drive::run::FILE_MANIFEST,
        om_drive::run::FILE_ACTIVATION,
        // Packet SEAL: the record's id and the edge's admission log.
        om_server::edge_log::FILE_RECORD_ID,
        om_server::edge_log::FILE_EDGE_LOG,
        // Packet TAP: when it happened, beside the record.
        "times.log",
    ] {
        assert!(rec.dir.join(f).is_file(), "{f}");
    }
    // Packet WAL-1: the server journals its record as it goes; a closed run
    // keeps the logs and no journal (revision 2).
    assert!(!rec.dir.join(om_drive::journal::FILE_CHECKPOINTS).exists());
    assert_eq!(std::fs::read_dir(&rec.dir).unwrap().count(), 10);
    assert_eq!(rec.manifest.regulator_mode, Mode::Shadow);
    assert!(rec.manifest.counts.regulator_receipts > 0);
    let (_, core) = read_logs(&rec);
    let c = closed(&core);
    assert_eq!(c.len(), 1);
    assert_eq!((c[0].1, c[0].2), (StopReason::Budget, 800));
    let v = verify(&srv.run_dir.0, rec.digest, &srv.spec).unwrap();
    assert_eq!(v.manifest, rec.manifest);
    assert!(v.plans_rerun > 0);

    // The digest the caller holds is checked: the wrong one is refused.
    let wrong = om_ir::digest::Digest32([9; 32]);
    let e = verify(&srv.run_dir.0, wrong, &srv.spec).unwrap_err();
    assert!(
        e.to_string()
            .contains("the manifest is not the one the caller holds"),
        "{e}"
    );
    // An edited log is refused.
    let path = rec.dir.join(om_drive::run::FILE_INPUTS);
    let mut bytes = std::fs::read(&path).unwrap();
    let at = bytes.len() / 2;
    bytes[at] ^= 1;
    std::fs::write(&path, bytes).unwrap();
    assert!(verify(&srv.run_dir.0, rec.digest, &srv.spec).is_err());
    // Stop the listener (its backend is already gone).
    srv.stop_listener().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_regulator_is_shadow_by_default_and_can_be_off() {
    for (choice, mode, name) in [
        (RegulatorChoice::Shadow, Mode::Shadow, "shadow"),
        (RegulatorChoice::Off, Mode::Off, "off"),
    ] {
        let srv = start(
            "regulator",
            Options {
                reference: ReferenceConfig {
                    regulator: choice,
                    ..ReferenceConfig::default()
                },
                ..Options::default()
            },
        )
        .await;
        let a = post_json(
            Version::HTTP_11,
            srv.addr,
            "/v1/generate",
            &generate_body(&prompt(1, 10), 5, false),
        )
        .await;
        assert_eq!(a.status, StatusCode::OK);
        let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
            .await
            .json();
        assert_eq!(info["engine"]["regulator"], name);
        let (end, dir, spec) = srv.shutdown().await;
        let rec = end.record.unwrap();
        assert_eq!(rec.manifest.regulator_mode, mode);
        // Off writes its (empty-handed) receipts too; what differs is the mode
        // the manifest binds, and it verifies either way.
        verify(&dir.0, rec.digest, &spec).unwrap();
    }
    assert_eq!(
        ReferenceConfig::default().regulator,
        RegulatorChoice::Shadow
    );
}

// ------------------------------------------------------------ activation

/// The digest `GET /v1/engine` shows, after one served request, and the run
/// record the server wrote.
async fn served_activation(cfg: ReferenceConfig) -> (String, om_drive::Activation) {
    let srv = start(
        "activation",
        Options {
            reference: cfg,
            ..Options::default()
        },
    )
    .await;
    let a = post_json(
        Version::HTTP_11,
        srv.addr,
        "/v1/generate",
        &generate_body(&prompt(1, 10), 5, false),
    )
    .await;
    assert_eq!(a.status, StatusCode::OK);
    let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
        .await
        .json();
    let shown = info["engine"]["activation_digest"]
        .as_str()
        .expect("GET /v1/engine shows the digest")
        .to_string();
    let (end, dir, spec) = srv.shutdown().await;
    let rec = end.record.unwrap();
    let bound = rec.manifest.activation.expect("a served run records one");
    assert_eq!(shown, bound.to_string());
    verify(&dir.0, rec.digest, &spec).unwrap();
    let bytes = std::fs::read(dir.0.join(om_drive::run::FILE_ACTIVATION)).unwrap();
    (shown, om_drive::Activation::decode(&bytes).unwrap())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_served_run_names_its_activation_and_two_starts_name_the_same_one() {
    // Two starts, in two run directories, at two times.
    let (first, a) = served_activation(ReferenceConfig::default()).await;
    let (again, _) = served_activation(ReferenceConfig::default()).await;
    assert_eq!(first, again);
    let value = |name: &str| a.get(name).map(|e| e.value.as_str());
    assert_eq!(value("engine"), Some("reference-executor"));
    assert!(value("machine").is_some_and(|m| m.contains("memory_bytes=")));
    assert_eq!(value("engine_build").map(str::len), Some(64));
    for (name, want) in [
        ("page_count", "256"),
        ("max_running", "4"),
        ("regulator", "shadow"),
        ("sched_policy", "fcfs-lazy-lru"),
        ("pipeline_depth", "2"),
    ] {
        assert_eq!(value(name), Some(want), "{name}");
    }
    // What does not apply to the reference engine is not listed.
    for name in [
        "kernel_registry",
        "accelerator",
        "width_seeds",
        "draft",
        "max_positions",
    ] {
        assert_eq!(value(name), None, "{name}");
    }
    let (other, b) = served_activation(ReferenceConfig {
        pages: 128,
        prefix: om_server::backend::PrefixChoice::Dag,
        ..ReferenceConfig::default()
    })
    .await;
    assert_ne!(first, other);
    // The typed index can never have a step planned ahead, so the depth
    // asked (2) is served as 1.
    for (name, want) in [
        ("page_count", "128"),
        ("prefix", "dag"),
        ("pipeline_depth", "1"),
    ] {
        assert_eq!(b.get(name).map(|e| e.value.as_str()), Some(want), "{name}");
    }
}

// ----------------------------------------------------------------- start

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_backend_refuses_to_start_naming_the_cause() {
    use om_server::reference::{attach, start};
    let ck = checkpoint("start-refusals", 260);
    let (identity, spec) = attached(&ck);

    // A run directory that already holds something is never written over.
    let busy = Dir::new("start-busy");
    std::fs::write(busy.file("old.log"), b"x").unwrap();
    let e = start(
        identity.clone(),
        spec.clone(),
        ReferenceConfig::default(),
        &busy.0,
    )
    .err()
    .expect("refused");
    assert_eq!(
        e.to_string(),
        format!(
            "server.run_dir: the run directory is not empty; a run record is written once (path={})",
            busy.0.display()
        )
    );

    // There is no live-request cap below the scheduler's own (packet PUMP-1):
    // a scheduler that holds far more than the old 256 starts.
    let wide = Dir::new("start-wide");
    let (backend, _engine) = start(
        identity.clone(),
        spec.clone(),
        ReferenceConfig {
            max_waiting: 8192,
            max_running: 4,
            ..ReferenceConfig::default()
        },
        &wide.0,
    )
    .expect("a scheduler wider than the old 256-request cap starts");
    backend
        .shutdown()
        .await
        .expect("an idle backend shuts down");

    // A model the reference executor refuses: its vocabulary is above 4096.
    // The refusal is the engine's own, passed through.
    let big = checkpoint("start-big", 5000);
    let e = attach(
        om_discover::discover(&big.0).unwrap(),
        &vocabulary(),
        &template(),
    )
    .unwrap();
    let fresh = Dir::new("start-big-run");
    let e = start(e.0, e.1, ReferenceConfig::default(), &fresh.0)
        .err()
        .expect("refused");
    assert!(
        e.to_string()
            .contains("vocab_size above the CPU oracle limit (got=5000, max=4096)"),
        "{e}"
    );
}

// ------------------------------------------------- typed DAG (packet DAG-2b)

/// The chat body for one system turn and one user turn.
fn chat(system: &str, user: &str, max_tokens: u32) -> String {
    serde_json::json!({
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    })
    .to_string()
}

/// Packet DAG-2b. Under `--prefix dag` the chat route submits the template's
/// spans: the record holds typed submits whose spans are the edge's, the
/// second request reuses the system turn the first one's prefill wrote (to
/// its last page edge, and no further), its reply is the one it gets on a
/// fresh server alone, and the record replays.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn under_the_dag_the_chat_route_submits_its_spans_and_reuse_gives_the_reply_alone() {
    let dag = || {
        let mut o = Options::default();
        o.reference.prefix = om_server::backend::PrefixChoice::Dag;
        o
    };
    let system = "the same system turn, long enough to fill two pages of ids and some";
    let (first, second) = (chat(system, "one", 6), chat(system, "another one", 6));
    let edge = text_edge();
    let prepared = edge
        .prepare(
            om_server::TextRoute::ChatCompletions,
            second.as_bytes(),
            1000,
            100,
        )
        .unwrap();
    let spans = prepared
        .request
        .spans
        .clone()
        .expect("the chat route gives spans");
    let kinds: Vec<_> = spans.iter().map(|s| s.kind).collect();
    use om_ir::text::SpanKind;
    assert_eq!(
        kinds,
        [
            SpanKind::System,
            SpanKind::UserTurn,
            SpanKind::AssistantTurn
        ],
        "the generation prompt is a span of its own"
    );
    let system_end = spans[0].end;
    assert!(
        system_end > 32,
        "the system turn spans two pages (end={system_end})"
    );

    let srv = start("dag-chat", dag()).await;
    let v = Version::HTTP_11;
    let info = send(v, get(srv.addr, "/v1/engine")).await.json();
    assert_eq!(
        info["engine"]["prefix"], "dag",
        "GET /v1/engine names the index"
    );
    // Packet F3-CAPTURE: the typed index never plans a step ahead, so the
    // reference default of two steps is served as one, and the report says
    // why.
    assert_eq!(info["engine"]["pipeline_depth"], 1);
    assert_eq!(info["engine"]["pipeline_depth_asked"], 2);
    assert_eq!(info["engine"]["no_step_ahead"], "typed_index");
    let a = post_json(v, srv.addr, "/v1/chat/completions", &first).await;
    assert_eq!(a.status, StatusCode::OK, "{:?}", a.body);
    assert_eq!(a.json()["prefix_hit_tokens"], 0);
    let b = post_json(v, srv.addr, "/v1/chat/completions", &second).await;
    assert_eq!(b.status, StatusCode::OK, "{:?}", b.body);
    let page = om_server::reference::PAGE_TOKENS;
    assert_eq!(b.json()["prefix_hit_tokens"], system_end / page * page);
    let with_reuse = tokens_of(&b.json());
    // A plain completion is one span; it too goes in typed, so the record
    // holds no untyped submit under the DAG.
    let plain = r#"{"prompt":"a plain prompt","temperature":0,"max_tokens":2}"#;
    let p = post_json(v, srv.addr, "/v1/completions", plain).await;
    assert_eq!(p.status, StatusCode::OK, "{:?}", p.body);
    let (end, dir, spec) = srv.shutdown().await;
    let rec = end.record.unwrap();
    let (inputs, _) = read_logs(&rec);
    let typed: Vec<_> = inputs
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().event {
            InputEvent::SubmitTyped { request, spans } => {
                Some((request.prompt.clone(), spans.clone()))
            }
            InputEvent::Submit(_) => panic!("an untyped submit under the DAG"),
            _ => None,
        })
        .collect();
    assert_eq!(typed.len(), 3);
    assert_eq!(typed[1], (prepared.request.prompt_tokens.clone(), spans));
    assert_eq!(typed[2].1.len(), 1, "a plain completion is one span");
    assert_eq!(typed[2].1[0].kind, SpanKind::Span);
    let v_run = verify(&dir.0, rec.digest, &spec).unwrap();
    assert_eq!(v_run.served.depth, 1);

    let alone = start("dag-chat-alone", dag()).await;
    let c = post_json(v, alone.addr, "/v1/chat/completions", &second).await;
    assert_eq!(c.status, StatusCode::OK, "{:?}", c.body);
    assert_eq!(c.json()["prefix_hit_tokens"], 0);
    assert_eq!(tokens_of(&c.json()), with_reuse);
    alone.shutdown().await;
}

// ------------------------------------------------- live requests, no threads

/// Packet PUMP-1. Many more live requests than the blocking pool has threads,
/// every one parked on a full event channel at once, and every one still
/// gets the oracle's tokens and exactly one end.
///
/// The blocking pool is 2 threads. Each client's event channel holds one
/// event and is not read until every request has delivered its first token,
/// so every follower is parked on a full channel at the same moment. With the
/// pump that held a blocking thread per request (until 2026-12-18), the
/// third request could not even be submitted and this test would hang to its
/// timeout; with async followers no thread is held while a request waits.
#[test]
fn far_more_live_requests_than_blocking_threads_each_get_the_oracle_and_one_end() {
    const LIVE: usize = 1024;
    const SHAPES: u32 = 8;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let ck = checkpoint("pump-live", 260);
    let (identity, spec) = attached(&ck);
    let cfg = ReferenceConfig {
        max_waiting: LIVE as u32,
        max_running: 4,
        queue: LIVE,
        ..ReferenceConfig::default()
    };
    // A few request shapes, so the oracle runs once per shape.
    let shapes: Vec<(Vec<u32>, u32, Vec<u32>)> = (0..SHAPES)
        .map(|k| {
            let p = prompt(k + 1, 4 + k * 5);
            let max_new = 3 + k % 4;
            let want = oracle(&spec, &identity, &cfg, &p, max_new, &[]).0;
            (p, max_new, want)
        })
        .collect();
    let dir = Dir::new("pump-live-run");
    rt.block_on(async {
        let (backend, engine) =
            om_server::reference::start(identity.clone(), spec.clone(), cfg.clone(), &dir.0)
                .unwrap();
        let mut live = Vec::with_capacity(LIVE);
        for i in 0..LIVE {
            let (p, max_new, _) = &shapes[i % SHAPES as usize];
            let (_, rx) = submit(
                &engine,
                om_server::GenerateRequest {
                    prompt_tokens: p.clone(),
                    max_new_tokens: *max_new,
                    stop_tokens: Vec::new(),
                    spans: None,
                    lane: om_ir::lane::Lane::interactive(),
                    forced: None,
                },
                1,
            )
            .expect("the edge queue holds every submission");
            live.push(rx);
        }
        // Every request delivers its first token while no client has read
        // past it: all LIVE followers are live at once.
        let mut first = Vec::with_capacity(LIVE);
        tokio::time::timeout(Duration::from_secs(120), async {
            for rx in &mut live {
                // That the driver took it comes first, and is no token.
                assert_eq!(rx.recv().await, Some(om_server::Event::Admitted));
                first.push(rx.recv().await);
            }
        })
        .await
        .expect("every live request delivers its first token with 2 blocking threads");
        let mut ends = 0;
        for (i, (rx, first)) in live.iter_mut().zip(first).enumerate() {
            let want = &shapes[i % SHAPES as usize].2;
            let mut got = Vec::new();
            let mut event = first;
            loop {
                match event {
                    Some(om_server::Event::Token(t)) => got.push(t),
                    Some(om_server::Event::Done { .. }) => {
                        ends += 1;
                        break;
                    }
                    other => panic!("request {i}: {other:?}"),
                }
                event = rx.recv().await;
            }
            assert!(rx.recv().await.is_none(), "request {i}: one end only");
            assert_eq!(&got, want, "request {i}");
        }
        assert_eq!(ends, LIVE);
        let end = backend.shutdown().await.unwrap();
        assert_eq!(end.stats.submitted, LIVE as u64);
        assert_eq!(end.stats.ended, LIVE as u64);
        assert_eq!(end.stats.refused, 0);
        let rec = end.record.unwrap();
        verify(&dir.0, rec.digest, &spec).unwrap();
    });
}

/// Packet PUMP-1, load measure (ledger R-041). Not a gate: run by
/// `scripts/bench/pump_live.sh`, one process per arm, because the peak
/// resident set (`VmHWM`) is per process.
///
/// `PUMP_LIVE` requests are submitted at once to the reference backend on a
/// tokio runtime with default limits (4 workers, blocking pool 512), each
/// client reading its events as they come. Prints one line: live requests,
/// wall time from first submit to last end, peak OS threads of the process
/// (sampled every millisecond from `/proc/self/status`), and `VmHWM`.
/// Linux only. Every request's tokens are checked against the oracle.
#[test]
#[ignore = "load measure, run by scripts/bench/pump_live.sh"]
fn pump_live_load_measure() {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    let live: usize = std::env::var("PUMP_LIVE")
        .expect("PUMP_LIVE: the number of live requests")
        .parse()
        .expect("PUMP_LIVE is a number");
    fn status(key: &str) -> u64 {
        let s = std::fs::read_to_string("/proc/self/status").expect("Linux /proc");
        let line = s
            .lines()
            .find(|l| l.starts_with(key))
            .unwrap_or_else(|| panic!("{key} in /proc/self/status"));
        line.split_whitespace().nth(1).unwrap().parse().unwrap()
    }
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let ck = checkpoint("pump-load", 260);
    let (identity, spec) = attached(&ck);
    // Exactly `live` requests fit: 4 running, the rest waiting (so the arm
    // at 252 also starts on the pre-PUMP-1 backend, whose cap was 256).
    let cfg = ReferenceConfig {
        max_waiting: (live as u32).saturating_sub(4).max(1),
        max_running: 4,
        queue: live,
        ..ReferenceConfig::default()
    };
    let shapes: Vec<(Vec<u32>, u32, Vec<u32>)> = (0..8u32)
        .map(|k| {
            let p = prompt(k + 1, 4 + k * 5);
            let max_new = 8;
            let want = oracle(&spec, &identity, &cfg, &p, max_new, &[]).0;
            (p, max_new, want)
        })
        .collect();
    let dir = Dir::new("pump-load-run");
    let peak = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let sampler = std::thread::spawn({
        let peak = Arc::clone(&peak);
        let stop = Arc::clone(&stop);
        move || {
            while !stop.load(Ordering::SeqCst) {
                peak.fetch_max(status("Threads:"), Ordering::SeqCst);
                std::thread::sleep(Duration::from_millis(1));
            }
        }
    });
    let threads_before = status("Threads:");
    let wall = rt.block_on(async {
        let (backend, engine) =
            om_server::reference::start(identity.clone(), spec.clone(), cfg.clone(), &dir.0)
                .unwrap();
        let t0 = std::time::Instant::now();
        let mut jobs = Vec::with_capacity(live);
        for i in 0..live {
            let (p, max_new, want) = shapes[i % shapes.len()].clone();
            let (_, mut rx) = submit(
                &engine,
                om_server::GenerateRequest {
                    prompt_tokens: p,
                    max_new_tokens: max_new,
                    stop_tokens: Vec::new(),
                    spans: None,
                    lane: om_ir::lane::Lane::interactive(),
                    forced: None,
                },
                256,
            )
            .expect("the edge queue holds every submission");
            jobs.push(tokio::spawn(async move {
                let mut got = Vec::new();
                loop {
                    match rx.recv().await {
                        Some(om_server::Event::Admitted) => {}
                        Some(om_server::Event::Token(t)) => got.push(t),
                        Some(om_server::Event::Done { .. }) => break,
                        other => panic!("request {i}: {other:?}"),
                    }
                }
                assert_eq!(got, want, "request {i}");
            }));
        }
        for j in jobs {
            j.await.unwrap();
        }
        let wall = t0.elapsed();
        backend.shutdown().await.unwrap();
        wall
    });
    stop.store(true, Ordering::SeqCst);
    sampler.join().unwrap();
    println!(
        "PUMP_LIVE_RESULT live={live} wall_ms={:.1} threads_before={threads_before} threads_peak={} vm_hwm_kb={}",
        wall.as_secs_f64() * 1e3,
        peak.load(Ordering::SeqCst),
        status("VmHWM:")
    );
}

/// `--restore-points` reaches the scheduler: on a model with no recurrent
/// layer there is no checkpoint to spill, and the start is refused by name.
///
/// Second review, finding SP-7, held here in the start path (third review,
/// finding R3-2). The engine refuses before it opens the store, so nothing
/// but the start's own call makes the folder of restore points: it is there
/// after the refusal, and closed to other accounts. With that call gone the
/// folder is not made and this test fails; the unit test of the folders
/// calls the helpers itself and cannot see that.
#[test]
fn restore_points_on_a_model_without_recurrent_layers_are_refused_at_start() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let checkpoint = checkpoint("restore-dense", 260);
        let (identity, spec) = attached(&checkpoint);
        let run_dir = Dir::new("restore-dense-run");
        std::fs::remove_dir_all(&run_dir.0).unwrap();
        let points = Dir::new("restore-dense-points");
        let folder = points.file("points");
        let cfg = ReferenceConfig {
            restore_points: Some(folder.clone()),
            ..ReferenceConfig::default()
        };
        let Err(e) = om_server::reference::start(identity, spec, cfg, &run_dir.0) else {
            panic!("a dense model took restore points");
        };
        let e = e.to_string();
        assert!(
            e.contains("spilling checkpoints needs a recurrent model"),
            "{e}"
        );
        let made = std::fs::symlink_metadata(&folder).unwrap_or_else(|e| {
            panic!(
                "{}: the start did not make the folder of restore points: {e}",
                folder.display()
            )
        });
        assert!(made.is_dir(), "{}", folder.display());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(made.permissions().mode() & 0o7777, 0o700);
        }
    });
}

/// Packets AIN-8 and AIN-11: a memory plan given to the backend reaches the
/// driver, which reads the engine at open and refuses one whose pools are not
/// the planned size, and the handle the HTTP edge reports from follows it.
#[test]
fn a_backend_given_a_memory_plan_follows_it_and_refuses_another_engine() {
    use om_server::backend::{Backend, BackendConfig};
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let (identity, spec) = attached(&checkpoint("planned-memory", 260));
        let cfg = ReferenceConfig::default();
        let sched = om_server::reference::scheduler_config(&spec, &cfg);
        assert!(!sched.prompt_end_states); // packet MEM-6
                                           // A reference page holds one token count with om-intel's.
        assert_eq!(sched.page_tokens, om_intel::PAGE_TOKENS);
        let page = om_intel::page_bytes(&spec.model.facts(), spec.kv_dtype);
        let planned = om_drive::PlannedMemory {
            weights_bytes: 0,
            page_pool_bytes: page * u64::from(sched.page_count),
            snapshot_store_bytes: 0,
            states_outside_pool_bytes: 0,
            working_reserve_bytes: 0,
        };
        let start = |memory, run_dir: &Dir| {
            let backend = BackendConfig {
                sched: sched.clone(),
                ingress: cfg.ingress,
                queue: cfg.queue,
                regulator: cfg.regulator,
                max_positions: None,
                pipeline_depth: cfg.pipeline_depth,
                sched_policy: cfg.sched_policy,
                width_costs: None,
                attached: om_server::reference::attached_entries().unwrap(),
                planned: Vec::new(),
                restore_points: None,
                restore_points_by_default: false,
                checkpoint_every: cfg.checkpoint_every,
                memory: Some(memory),
            };
            let kind = om_server::EngineKind::Reference;
            Backend::start(kind, identity.clone(), spec.clone(), backend, &run_dir.0)
        };
        let run_dir = Dir::new("planned-memory-run");
        let (backend, engine) = start(planned, &run_dir).unwrap();
        let watch = engine.memory().expect("the handle has the watch");
        assert_eq!(watch.report().planned, planned);
        assert_eq!(watch.readings(), 1, "read at open");
        backend.shutdown().await.unwrap();

        let wrong = om_drive::PlannedMemory {
            page_pool_bytes: planned.page_pool_bytes - 1,
            ..planned
        };
        let Err(e) = start(wrong, &Dir::new("planned-memory-wrong")) else {
            panic!("served with pools of another size than planned");
        };
        let e = e.to_string();
        let both = format!(
            "planned_bytes={}, engine_bytes={}",
            wrong.page_pool_bytes, planned.page_pool_bytes
        );
        assert!(e.contains(&both), "{e}");
    });
}

/// Third review, finding R3-3, in the start path. A folder of restore points
/// that holds a link refuses the start by the flag and the entry's name,
/// before the engine is asked anything, and what the link points at is left
/// as it was. Control: with the link gone the same start reaches the
/// engine's own refusal, the one a dense model gets.
#[cfg(unix)]
#[test]
fn restore_points_folder_that_holds_a_link_refuses_the_start() {
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let checkpoint = checkpoint("restore-link", 260);
        let top = Dir::new("restore-link-points");
        let (folder, outside) = (top.file("points"), top.file("outside"));
        std::fs::create_dir(&folder).unwrap();
        std::fs::write(&outside, b"not a restore point").unwrap();
        let entry = folder.join("0707.snap");
        std::os::unix::fs::symlink(&outside, &entry).unwrap();
        let refusal = |run: &str| {
            let (identity, spec) = attached(&checkpoint);
            let run_dir = Dir::new(run);
            let cfg = ReferenceConfig {
                restore_points: Some(folder.clone()),
                ..ReferenceConfig::default()
            };
            match om_server::reference::start(identity, spec, cfg, &run_dir.0) {
                Err(e) => e.to_string(),
                Ok(_) => panic!("a dense model took restore points"),
            }
        };
        let e = refusal("restore-link-run");
        assert!(
            e.contains(&format!(
                "--restore-points {}: the folder holds an entry",
                folder.display()
            )) && e.contains(&format!("{}: the name is a link", entry.display()))
                && e.contains("remove the entry, or name a folder that holds only"),
            "{e}"
        );
        assert_eq!(std::fs::read(&outside).unwrap(), b"not a restore point");
        std::fs::remove_file(&entry).unwrap();
        let e = refusal("restore-link-run-control");
        assert!(
            e.contains("spilling checkpoints needs a recurrent model"),
            "{e}"
        );
    });
}

// ------------------------------------------------------------ the run seal

/// Packet SEAL (task SEAL-3): every reply of an admitted request names the
/// record and the driver ticket that served it, and the edge's admission log
/// in the run directory joins the edge's number to that ticket, the body the
/// edge read and the tokens it submitted. The ticket is the record's own
/// request id: its core requests are `(attempt << 48) | ticket`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_admitted_reply_names_its_record_and_ticket_and_the_edge_log_joins_them() {
    use om_server::edge_log::{body_digest, prompt_digest, read_edge_log, RecordId};
    let srv = start("seal", Options::default()).await;
    let mut seen = Vec::new();
    for (k, v) in BOTH.iter().enumerate() {
        let p = prompt(5 + k as u32, 24);
        let body = generate_body(&p, 4, false);
        let a = post_json(*v, srv.addr, "/v1/generate", &body).await;
        assert_eq!(a.status, StatusCode::OK, "{v:?}");
        let edge: u64 = a.header("x-om-request-id").parse().unwrap();
        let ticket: u64 = a.header("x-om-ticket").parse().unwrap();
        let record = a.header("x-om-record").to_string();
        seen.push((
            edge,
            ticket,
            record,
            body_digest(body.as_bytes()),
            prompt_digest(&p),
        ));
    }
    let info = send(Version::HTTP_11, get(srv.addr, "/v1/engine"))
        .await
        .json();
    let (end, dir, spec) = srv.shutdown().await;
    let rec = end.record.unwrap();
    verify(&dir.0, rec.digest, &spec).unwrap();
    let id = RecordId::read(&dir.0).unwrap();
    assert_eq!(info["engine"]["record"], id.record.to_string());
    let log = read_edge_log(&dir.0).unwrap();
    assert_eq!(log.record, id.record);
    assert_eq!(log.torn, 0);
    assert_eq!(log.frames.len(), seen.len());
    let (_, core) = read_logs(&rec);
    let closed_ids: Vec<u64> = closed(&core)
        .iter()
        .map(|c| c.0 & ((1 << 48) - 1))
        .collect();
    for (edge, ticket, record, body, prompt) in seen {
        assert_eq!(record, id.record.to_string());
        let f = log
            .frames
            .iter()
            .find(|f| f.edge_id == edge)
            .expect("an admitted request has a frame");
        assert_eq!(f.ticket, ticket);
        assert_eq!(f.body, body);
        assert_eq!(f.prompt, prompt);
        assert_eq!(f.gated, om_server::edge_log::Gated::NoGate);
        assert!(
            closed_ids.contains(&ticket),
            "ticket {ticket} closed in the core log"
        );
    }
}

/// What the backend was given is named in the activation by the flag it came
/// from; a request of the most positions a sequence may take is served and one
/// more is refused; and the handle sees the driver's end.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_started_backend_names_its_flags_holds_its_share_and_is_seen_to_end() {
    use om_drive::SchedPolicy;
    use om_server::backend::{Backend, BackendConfig};
    let (identity, spec) = attached(&checkpoint("named-flags", 260));
    let cfg = ReferenceConfig {
        sched_policy: SchedPolicy::FcfsLaneWidth,
        ..ReferenceConfig::default()
    };
    let widths = Dir::new("named-flags-widths");
    let substrate = om_engine_sys::describe().unwrap();
    let path = widths.file("widths");
    let file = om_server::width_store::WidthFile::new(
        &path,
        cfg.sched_policy,
        &substrate,
        None,
        identity.record().parts().weights.0,
    )
    .unwrap();
    let start_with = |run: &Dir| {
        let backend = BackendConfig {
            sched: om_server::reference::scheduler_config(&spec, &cfg),
            ingress: cfg.ingress,
            queue: cfg.queue,
            regulator: cfg.regulator,
            max_positions: Some(10),
            pipeline_depth: cfg.pipeline_depth,
            sched_policy: cfg.sched_policy,
            width_costs: Some(path.clone()),
            attached: om_server::reference::attached_entries().unwrap(),
            planned: Vec::new(),
            restore_points: None,
            restore_points_by_default: false,
            checkpoint_every: cfg.checkpoint_every,
            memory: None,
        };
        let kind = om_server::EngineKind::Reference;
        Backend::start(kind, identity.clone(), spec.clone(), backend, &run.0).unwrap()
    };
    let serve_one = |engine: EngineHandle| async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (stop, stopped) = tokio::sync::oneshot::channel::<()>();
        let served = tokio::spawn(serve(listener, engine, ServerConfig::default(), async {
            let _ = stopped.await;
        }));
        // Eight and three, less the last token that is never fed back: ten.
        for (new, fits) in [(3, true), (4, false)] {
            let body = generate_body(&prompt(1, 8), new, false);
            let a = post_json(Version::HTTP_11, addr, "/v1/generate", &body).await;
            let text = String::from_utf8_lossy(&a.body);
            assert_eq!(a.status == StatusCode::OK, fits, "{new}: {text}");
            assert_eq!(text.contains("max_positions=10"), !fits, "{new}: {text}");
        }
        stop.send(()).unwrap();
        served.await.unwrap().unwrap();
    };
    // A first run measures, and its record is merged into the file.
    let first = Dir::new("named-flags-first");
    let (backend, engine) = start_with(&first);
    let watch = engine.backend_info().unwrap().liveness.clone();
    assert_eq!(format!("{watch:?}"), "Liveness(alive)");
    serve_one(engine).await;
    let end = backend.shutdown().await.unwrap();
    assert!(
        format!("{watch:?}").starts_with("Liveness(stopped: "),
        "{watch:?}"
    );
    assert!(file.merge_run(&end.record.unwrap()).unwrap() > 0);

    let second = Dir::new("named-flags-second");
    let (backend, engine) = start_with(&second);
    serve_one(engine).await;
    backend.shutdown().await.unwrap();
    let bytes = std::fs::read(second.0.join(om_drive::run::FILE_ACTIVATION)).unwrap();
    let a = om_drive::Activation::decode(&bytes).unwrap();
    for (name, source) in [
        ("regulator", "--regulator"),
        ("sched_policy", "--sched-policy"),
        ("spill_snapshots", "--restore-points"),
        ("width_seeds", "--width-costs: the file as read at start"),
    ] {
        assert_eq!(
            a.get(name).map(|e| e.source.as_str()),
            Some(source),
            "{name}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hypercore_observes_decode_without_changing_tokens_or_replay() {
    let srv = start("hypercore", Options::default()).await;
    let v = Version::HTTP_11;
    let before = send(v, get(srv.addr, "/v1/engine")).await.json();
    assert!(before["engine"].get("hypercore").is_none());
    let p = prompt(3, 40);
    let want = expected(&srv, &ReferenceConfig::default(), &p, 20, &[]);
    let response = post_json(v, srv.addr, "/v1/generate", &generate_body(&p, 20, false))
        .await
        .json();
    assert_eq!(tokens_of(&response), want);
    let after = send(v, get(srv.addr, "/v1/engine")).await.json();
    let observed = &after["engine"]["hypercore"];
    assert_eq!(observed["mode"], "observe", "{after}");
    assert_eq!(observed["width"], 1);
    assert_eq!(observed["advice"], "collect");
    assert_eq!(observed["probe_qmv_twins"], false);
    assert!(observed["p99_gap_ns"].is_null());
    assert_eq!(
        before["engine"]["activation_digest"],
        after["engine"]["activation_digest"]
    );
    let (end, dir, spec) = srv.shutdown().await;
    verify(&dir.0, end.record.unwrap().digest, &spec).unwrap();
}

/// Loopback HTTP, including connection setup and JSON. Keep oracle and replay outside timing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "manual CPU reference baseline"]
async fn hypercore_http_baseline() {
    // Cross the five-second checkpoint during traffic. The ablation runner
    // gives each worker a fresh directory so an old file cannot satisfy it.
    let sustained = std::env::var_os("OM_TEST_HC_SUSTAINED").is_some();
    let fanout: &[usize] = if sustained { &[4] } else { &[1, 4, 8] };
    for &live in fanout {
        let srv = start("graph-bench", Options::default()).await;
        let mut cases = Vec::new();
        for k in 1..=8 {
            let p = prompt(k, 4 + k * 4);
            let want = expected(&srv, &ReferenceConfig::default(), &p, 8, &[]);
            cases.push((generate_body(&p, 8, false), want));
        }
        let mut times = Vec::new();
        let mut total = std::time::Duration::ZERO;
        for wave in 0.. {
            let mut jobs = Vec::new();
            let addr = srv.addr;
            let begin = std::time::Instant::now();
            for i in 0..live {
                let (body, want) = cases[(wave * live + i) % cases.len()].clone();
                jobs.push(tokio::spawn(async move {
                    let response = post_json(Version::HTTP_11, addr, "/v1/generate", &body)
                        .await
                        .json();
                    let elapsed = begin.elapsed();
                    assert_eq!(tokens_of(&response), want);
                    elapsed.as_micros()
                }));
            }
            for job in jobs {
                let us = job.await.unwrap();
                if wave > 0 {
                    times.push(us);
                }
            }
            if wave > 0 {
                total += begin.elapsed();
                let enough = if sustained {
                    total >= Duration::from_secs(7)
                } else {
                    times.len() == 128
                };
                if enough {
                    break;
                }
            }
        }
        if sustained {
            if let Some(path) = std::env::var_os("OM_HYPERCORE_DIR") {
                assert!(
                    std::fs::read_dir(path).unwrap().flatten().any(|e| e
                        .path()
                        .extension()
                        .is_some_and(|x| x == "hc")
                        && e.metadata().unwrap().len() > 32),
                    "no active checkpoint"
                );
            }
            println!("HTTP_REQUESTS count={}", times.len());
        }
        let (end, dir, spec) = srv.shutdown().await;
        verify(&dir.0, end.record.unwrap().digest, &spec).unwrap();
        times.sort_unstable();
        let n = times.len();
        if sustained {
            assert!(n >= live);
        } else {
            assert_eq!(n, 128);
        }
        println!(
            "HTTP_BASELINE live={live} seconds={:.4} tokens_s={:.2} p50_us={} p99_us={} max_us={}",
            total.as_secs_f64(),
            (8 * n) as f64 / total.as_secs_f64(),
            times[(n - 1) / 2],
            times[(n - 1) * 99 / 100],
            times[n - 1]
        );
    }
}

#[tokio::test]
async fn hypercore_cold_restart() {
    // Isolate the environment switch from parallel tests.
    if std::env::var_os("OM_TEST_HC_CHILD").is_none() {
        let dir = Dir::new("hypercore-owner");
        om_private::keep(&dir.0).unwrap();
        for pass in ["first", "second"] {
            assert!(std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "hypercore_cold_restart", "--nocapture"])
                .env("OM_HYPERCORE_DIR", &dir.0)
                .env("OM_TEST_HC_CHILD", pass)
                .status()
                .unwrap()
                .success());
        }
        return;
    }
    let srv = start("history-process", Options::default()).await;
    let v = Version::HTTP_11;
    let answer = post_json(
        v,
        srv.addr,
        "/v1/generate",
        &generate_body(&prompt(1, 9), 40, false),
    )
    .await;
    assert_eq!(answer.status, StatusCode::OK);
    let info = send(v, get(srv.addr, "/v1/engine")).await.json();
    let graph = &info["engine"]["hypercore"];
    assert_eq!(graph["width"], 1, "{info}");
    assert_eq!(
        graph["prior_run"].is_object(),
        std::env::var("OM_TEST_HC_CHILD").unwrap() == "second",
        "{graph}"
    );
    assert_eq!(graph["advice"], "collect");
    if std::env::var("OM_TEST_HC_CHILD").unwrap() == "first" {
        // Prove the first durable checkpoint exists while the engine is still
        // serving. A flush implemented only at shutdown would fail this test.
        let path = std::env::var_os("OM_HYPERCORE_DIR").unwrap();
        tokio::time::timeout(Duration::from_secs(20), async {
            loop {
                if std::fs::read_dir(&path).unwrap().flatten().any(|e| {
                    e.path().extension().is_some_and(|x| x == "hc")
                        && e.metadata().unwrap().len() > 32
                }) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
        })
        .await
        .unwrap();
    }
    let _ = srv.shutdown().await;
}
