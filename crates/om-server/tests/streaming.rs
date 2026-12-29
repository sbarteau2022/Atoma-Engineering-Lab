//! Streamed replies on every way in: HTTP/1.1 and HTTP/2, in clear text and
//! over TLS 1.3 (packet XPORT-3, ONE_MIND.md §8.4.56). What a client holds
//! at each moment of a reply, and how it knows a whole reply from a cut one.
//!
//! The engine's side of the channel is played by the test, so that each event
//! is sent when the client has what came before it. When tokens reach a
//! client by the clock is measured in `evidence/xport/tls/`, not here.
//!
//! Provenance: written in this repository (2026-12-25, packet XPORT-3).

mod common;

use common::serve::{start, Running, WAIT};
use common::tls::{ask, client, connect, edge, named, request};
use common::{parse_sse, text_edge, tool_template, vocabulary, Dir};
use http_body_util::BodyExt;
use hyper::body::{Body, Incoming};
use hyper::{Response, StatusCode, Version};
use om_ir::OmError;
use om_server::{EngineHandle, Event, FinishReason, ServerConfig, Submission, TextEdge};
use serde_json::{json, Value};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio::sync::mpsc::Receiver;
use tokio::task::JoinHandle;

const GENERATE: &str = r#"{"prompt_tokens":[1],"max_new_tokens":64,"stream":true}"#;
const COMPLETION: &str = r#"{"prompt":"ab","temperature":0,"max_tokens":64,"stream":true}"#;
const CHAT: &str = r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":64,"stream":true}"#;

/// The three routes that stream, each with a body that asks for it.
const ROUTES: [(&str, &str); 3] = [
    ("/v1/generate", GENERATE),
    ("/v1/completions", COMPLETION),
    ("/v1/chat/completions", CHAT),
];

/// A way in to the server.
#[derive(Clone, Copy, Debug)]
struct Way {
    tls: bool,
    v: Version,
}

const WAYS: [Way; 4] = [
    Way {
        tls: false,
        v: Version::HTTP_11,
    },
    Way {
        tls: false,
        v: Version::HTTP_2,
    },
    Way {
        tls: true,
        v: Version::HTTP_11,
    },
    Way {
        tls: true,
        v: Version::HTTP_2,
    },
];

struct Rig {
    way: Way,
    srv: Running,
    submissions: Receiver<Submission>,
    _dir: Dir,
}

impl Rig {
    async fn new(way: Way, mut cfg: ServerConfig) -> Rig {
        let (dir, tls) = edge("one");
        cfg.tls = way.tls.then_some(tls);
        let (engine, submissions) = EngineHandle::channel(4);
        let srv = start(engine, cfg).await;
        Rig {
            way,
            srv,
            submissions,
            _dir: dir,
        }
    }

    /// Sends one request on a connection of its own. The answer's head is what
    /// the task ends with.
    fn call(&self, path: &str, body: &str) -> JoinHandle<Response<Incoming>> {
        let (Way { tls, v }, addr) = (self.way, self.srv.addr);
        let req = request(v, if tls { "https" } else { "http" }, path, body);
        tokio::spawn(async move {
            let resp = if tls {
                let config = client(None, &[named(v)]);
                ask(connect(addr, config).await.unwrap(), v, req).await
            } else {
                ask(TcpStream::connect(addr).await.unwrap(), v, req).await
            };
            resp.unwrap()
        })
    }

    async fn taken(&mut self) -> Submission {
        within(self.submissions.recv())
            .await
            .expect("the seam is open")
    }
}

async fn within<T>(f: impl std::future::Future<Output = T>) -> T {
    tokio::time::timeout(WAIT, f)
        .await
        .expect("it comes in time")
}

fn text_config() -> ServerConfig {
    ServerConfig {
        text: Some(text_edge()),
        ..ServerConfig::default()
    }
}

fn done(reason: FinishReason) -> Event {
    Event::Done {
        reason,
        prefix_hit_tokens: 0,
    }
}

/// The next piece of a body as text.
async fn piece(body: &mut Incoming) -> String {
    let frame = within(body.frame()).await.expect("not the end").unwrap();
    String::from_utf8(frame.into_data().unwrap().to_vec()).unwrap()
}

/// The `data:` payloads of a text route's stream, comments left out.
fn payloads(text: &str) -> Vec<String> {
    text.split("\n\n")
        .filter(|e| !e.is_empty() && !e.starts_with(':'))
        .map(|e| e.strip_prefix("data: ").expect(e).to_string())
        .collect()
}

/// The answer opens when the engine has taken the request, with the numbers
/// that place it in the record, and then each token comes before the engine
/// makes the next.
#[tokio::test]
async fn stream_opens_when_the_request_is_taken_and_each_token_comes_alone() {
    for way in WAYS {
        let mut rig = Rig::new(way, text_config()).await;
        for (path, body) in ROUTES {
            let case = format!("{way:?} {path}");
            let call = rig.call(path, body);
            let sub = rig.taken().await;
            sub.ticket.set(77).unwrap();
            sub.events.send(Event::Admitted).await.unwrap();
            // No token exists yet.
            let resp = within(call).await.unwrap();
            assert_eq!(
                (resp.status(), resp.version()),
                (StatusCode::OK, way.v),
                "{case}"
            );
            let head = |name: &str| resp.headers()[name].to_str().unwrap().to_string();
            assert_eq!(head("content-type"), "text/event-stream", "{case}");
            assert_eq!(head("cache-control"), "no-store, no-transform", "{case}");
            assert_eq!(head("x-accel-buffering"), "no", "{case}");
            assert_eq!(head("x-om-ticket"), "77", "{case}");
            assert_eq!(head("x-om-request-id"), sub.id.to_string(), "{case}");
            let mut body = resp.into_body();
            if path == "/v1/chat/completions" {
                let role = piece(&mut body).await;
                assert!(role.contains(r#""role":"assistant""#), "{case}: {role}");
            }
            for id in [97u32, 98, 99] {
                sub.events.send(Event::Token(id)).await.unwrap();
                let got = piece(&mut body).await;
                let want = match path {
                    "/v1/generate" => format!("\"t\":[{id}]"),
                    _ => format!("\"{}\"", char::from(id as u8)),
                };
                assert!(got.contains(&want), "{case}: {got}");
                assert_eq!(got.matches("data: ").count(), 1, "{case}: {got}");
            }
            sub.events.send(Event::Token(259)).await.unwrap();
            sub.events.send(done(FinishReason::Stop)).await.unwrap();
            // To the last event, and over HTTP/2 the frame that carries it
            // also ends the stream.
            let last = if path == "/v1/generate" {
                "event: done"
            } else {
                "data: [DONE]"
            };
            loop {
                let got = piece(&mut body).await;
                if got.contains(last) {
                    break;
                }
            }
            if way.v == Version::HTTP_2 {
                assert!(body.is_end_stream(), "{case}");
            }
            assert!(within(body.frame()).await.is_none(), "{case}");
        }
        rig.srv.shutdown().await.unwrap();
    }
}

/// What the engine refuses before it takes a request keeps its status; what
/// fails after that is an event, and the stream has no last word of a whole
/// reply.
#[tokio::test]
async fn stream_a_refusal_is_a_status_and_a_later_failure_is_an_event() {
    for way in WAYS {
        let mut rig = Rig::new(way, text_config()).await;
        for (path, body) in ROUTES {
            let case = format!("{way:?} {path}");
            let refused = Event::Error(OmError::Invalid("too long for the pool".into()));
            for (event, status) in [
                (refused, StatusCode::BAD_REQUEST),
                (
                    Event::Backpressure("full".into()),
                    StatusCode::TOO_MANY_REQUESTS,
                ),
                (
                    Event::EngineFault("gone".into()),
                    StatusCode::SERVICE_UNAVAILABLE,
                ),
            ] {
                let call = rig.call(path, body);
                rig.taken().await.events.send(event).await.unwrap();
                let resp = within(call).await.unwrap();
                assert_eq!(resp.status(), status, "{case}");
                assert_eq!(resp.headers()["cache-control"], "no-store", "{case}");
            }
            // `None`: the engine's side is dropped without a word.
            let fault = Event::EngineFault("a step failed".into());
            for (tokens, event, code) in [
                (0, Some(fault.clone()), "engine_fault"),
                (2, Some(fault), "engine_fault"),
                (2, None, "engine_gone"),
            ] {
                let call = rig.call(path, body);
                let sub = rig.taken().await;
                sub.events.send(Event::Admitted).await.unwrap();
                let resp = within(call).await.unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "{case}");
                for id in [97, 98].into_iter().take(tokens) {
                    sub.events.send(Event::Token(id)).await.unwrap();
                }
                if let Some(event) = event {
                    sub.events.send(event).await.unwrap();
                }
                drop(sub);
                // The body ends in order: the events say that it failed.
                let all = within(resp.into_body().collect()).await.unwrap().to_bytes();
                let all = String::from_utf8(all.to_vec()).unwrap();
                let last = all.trim_end().rsplit("data: ").next().unwrap();
                let last: Value = serde_json::from_str(last).unwrap();
                assert_eq!(last["error"]["code"], code, "{case}: {all}");
                assert!(
                    !all.contains("[DONE]") && !all.contains("event: done"),
                    "{case}"
                );
            }
        }
        rig.srv.shutdown().await.unwrap();
    }
}

/// While the engine reads a long prompt the client hears a comment, which is
/// no event; and a stream silent for longer than HTTP/2's PING and its reply
/// may take is not ended for it.
#[tokio::test]
async fn stream_says_a_comment_while_it_has_nothing_to_send() {
    for way in WAYS {
        let mut cfg = text_config();
        cfg.limits.sse_keep_alive = Duration::from_millis(40);
        cfg.limits.h2_keep_alive_interval = Duration::from_millis(50);
        cfg.limits.h2_keep_alive_timeout = Duration::from_millis(400);
        let mut rig = Rig::new(way, cfg).await;
        for (path, body) in ROUTES {
            let case = format!("{way:?} {path}");
            let call = rig.call(path, body);
            let sub = rig.taken().await;
            sub.events.send(Event::Admitted).await.unwrap();
            let mut body = within(call).await.unwrap().into_body();
            if path == "/v1/chat/completions" {
                assert!(piece(&mut body).await.contains("role"), "{case}");
            }
            let since = Instant::now();
            while since.elapsed() < Duration::from_millis(600) {
                assert_eq!(piece(&mut body).await, ": keep-alive\n\n", "{case}");
            }
            sub.events.send(Event::Token(97)).await.unwrap();
            sub.events.send(Event::Token(259)).await.unwrap();
            sub.events.send(done(FinishReason::Stop)).await.unwrap();
            let rest = within(body.collect()).await.unwrap().to_bytes();
            let rest = String::from_utf8(rest.to_vec()).unwrap();
            if path == "/v1/generate" {
                assert_eq!(
                    parse_sse(rest.as_bytes()).last().unwrap().0,
                    "done",
                    "{case}"
                );
            } else {
                assert_eq!(payloads(&rest).last().unwrap(), "[DONE]", "{case}");
            }
        }
        rig.srv.shutdown().await.unwrap();
    }
}

/// A stream that speaks has no comment in it, however long it lasts: the time
/// runs from the last thing that was sent.
#[tokio::test]
async fn stream_that_keeps_speaking_has_no_comment_in_it() {
    let mut cfg = text_config();
    cfg.limits.sse_keep_alive = Duration::from_millis(1000);
    let mut rig = Rig::new(WAYS[0], cfg).await;
    let mut open = Vec::new();
    for (path, body) in ROUTES {
        let call = rig.call(path, body);
        let sub = rig.taken().await;
        sub.events.send(Event::Admitted).await.unwrap();
        open.push((path, within(call).await.unwrap().into_body(), sub));
    }
    for _ in 0..4 {
        tokio::time::sleep(Duration::from_millis(400)).await;
        for (_, _, sub) in &open {
            sub.events.send(Event::Token(97)).await.unwrap();
        }
    }
    for (path, body, sub) in open {
        sub.events.send(Event::Token(259)).await.unwrap();
        sub.events.send(done(FinishReason::Stop)).await.unwrap();
        let all = within(body.collect()).await.unwrap().to_bytes();
        let all = String::from_utf8(all.to_vec()).unwrap();
        assert!(!all.contains(": keep-alive"), "{path}: {all}");
    }
    rig.srv.shutdown().await.unwrap();
}

/// A client that leaves one stream of an HTTP/2 connection cancels that
/// request, and the reply beside it goes on.
#[tokio::test]
async fn stream_one_left_of_two_on_a_connection_leaves_the_other_whole() {
    for tls in [false, true] {
        let way = Way {
            tls,
            v: Version::HTTP_2,
        };
        let mut rig = Rig::new(way, text_config()).await;
        let scheme = if tls { "https" } else { "http" };
        let exec = hyper_util::rt::TokioExecutor::new();
        let tcp = TcpStream::connect(rig.srv.addr).await.unwrap();
        let mut to = if tls {
            let io = connect(rig.srv.addr, client(None, &[b"h2"])).await.unwrap();
            let io = hyper_util::rt::TokioIo::new(io);
            let (to, conn) = hyper::client::conn::http2::handshake(exec, io)
                .await
                .unwrap();
            tokio::spawn(async move { conn.await.unwrap() });
            to
        } else {
            let io = hyper_util::rt::TokioIo::new(tcp);
            let (to, conn) = hyper::client::conn::http2::handshake(exec, io)
                .await
                .unwrap();
            tokio::spawn(async move { conn.await.unwrap() });
            to
        };
        for (path, body) in ROUTES {
            let case = format!("{way:?} {path}");
            let mut open = Vec::new();
            for _ in 0..2 {
                let call = to.send_request(request(way.v, scheme, path, body));
                let call = tokio::spawn(call);
                let sub = rig.taken().await;
                sub.events.send(Event::Admitted).await.unwrap();
                open.push((within(call).await.unwrap().unwrap().into_body(), sub));
            }
            let (stays, left) = (open.remove(0), open.remove(0));
            drop(left.0);
            within(left.1.events.closed()).await;
            let (body, sub) = stays;
            sub.events.send(Event::Token(97)).await.unwrap();
            sub.events.send(Event::Token(259)).await.unwrap();
            sub.events.send(done(FinishReason::Stop)).await.unwrap();
            let all = within(body.collect()).await.unwrap().to_bytes();
            let all = String::from_utf8(all.to_vec()).unwrap();
            assert!(
                all.contains("event: done") || all.contains("[DONE]"),
                "{case}: {all}"
            );
        }
        drop(to);
        rig.srv.shutdown().await.unwrap();
    }
}

/// A client that leaves cancels its request on every route and way in.
#[tokio::test]
async fn stream_a_client_that_leaves_cancels_its_request() {
    for way in WAYS {
        let mut rig = Rig::new(way, text_config()).await;
        for (path, body) in ROUTES {
            let call = rig.call(path, body);
            let sub = rig.taken().await;
            sub.events.send(Event::Admitted).await.unwrap();
            let mut body = within(call).await.unwrap().into_body();
            sub.events.send(Event::Token(97)).await.unwrap();
            piece(&mut body).await;
            drop(body);
            within(sub.events.closed()).await;
        }
        rig.srv.shutdown().await.unwrap();
    }
}

/// A reply still running when the drain time is over and the program ends is
/// cut: the server says so to who runs it, and what the client has is no whole
/// reply.
#[tokio::test]
async fn stream_cut_by_the_drain_time_does_not_pass_for_a_whole_one() {
    for way in WAYS {
        let mut cfg = text_config();
        cfg.drain_timeout = Duration::from_millis(150);
        // The server has a runtime of its own, which ends when `serve` has
        // returned. (The program om-server lets its engine finish first.)
        let program = tokio::runtime::Runtime::new().unwrap();
        let mut rig = program.spawn(Rig::new(way, cfg)).await.unwrap();
        let call = rig.call("/v1/completions", COMPLETION);
        let sub = rig.taken().await;
        sub.events.send(Event::Admitted).await.unwrap();
        sub.events.send(Event::Token(97)).await.unwrap();
        let mut body = within(call).await.unwrap().into_body();
        assert!(piece(&mut body).await.contains("\"a\""), "{way:?}");
        let e = rig.srv.shutdown().await.unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::TimedOut, "{way:?}");
        program.shutdown_background();
        let end = within(body.frame()).await;
        assert!(matches!(end, Some(Err(_))), "{way:?}: {end:?}");
        drop(sub);
    }
}

/// A server whose template carries tools.
fn tool_config() -> ServerConfig {
    let program = om_transduce::compile(&vocabulary()).unwrap();
    ServerConfig {
        text: Some(Arc::new(TextEdge::new(program, tool_template(), vec![259]))),
        ..ServerConfig::default()
    }
}

/// Plays `text` byte by byte as the reply of the next request, ended by the
/// stop id, or by length when `cut`. `alone`: each only when the one before it
/// was taken.
async fn play(sub: Submission, text: &str, cut: bool, alone: bool) {
    let ids = text.bytes().map(u32::from).chain((!cut).then_some(259));
    let end = if cut {
        FinishReason::Length
    } else {
        FinishReason::Stop
    };
    let events = ids.map(Event::Token).chain([done(end)]);
    for ev in std::iter::once(Event::Admitted).chain(events) {
        sub.events.send(ev).await.expect("the client reads on");
        while alone && sub.events.capacity() != sub.events.max_capacity() {
            tokio::task::yield_now().await;
        }
    }
}

/// Puts a stream's chunks together as a client does: content, calls, how it
/// ended, the counts and this server's account.
fn joined(all: &str) -> Value {
    let mut said = payloads(all);
    assert_eq!(said.pop().unwrap(), "[DONE]");
    let (mut content, mut calls) = (String::new(), Vec::new());
    let (mut finish, mut usage, mut om) = (Value::Null, Value::Null, Value::Null);
    for chunk in said {
        let chunk: Value = serde_json::from_str(&chunk).unwrap();
        for (kept, name) in [(&mut usage, "usage"), (&mut om, "om")] {
            if let Some(v) = chunk.get(name).filter(|v| !v.is_null()) {
                assert!(kept.is_null(), "{name} is given once");
                *kept = v.clone();
            }
        }
        let Some(choice) = chunk["choices"].get(0) else {
            continue;
        };
        assert!(finish.is_null(), "a choice after the last");
        content += choice["delta"]["content"].as_str().unwrap_or("");
        for call in choice["delta"]["tool_calls"]
            .as_array()
            .into_iter()
            .flatten()
        {
            let mut call = call.clone();
            assert_eq!(
                call.as_object_mut().unwrap().remove("index"),
                Some(json!(calls.len()))
            );
            calls.push(call);
        }
        finish = choice["finish_reason"].clone();
    }
    json!({"content": content, "calls": calls, "finish": finish, "usage": usage, "om": om})
}

/// The same of a whole reply.
fn whole(reply: &Value) -> Value {
    let message = &reply["choices"][0]["message"];
    json!({
        "content": message["content"].as_str().unwrap_or(""),
        "calls": message.get("tool_calls").cloned().unwrap_or(json!([])),
        "finish": reply["choices"][0]["finish_reason"],
        "usage": reply["usage"],
        "om": reply["om"],
    })
}

/// The ids of a reply hold its request's number, which differs between two.
fn unnumbered(v: &Value, id: u64) -> String {
    v.to_string().replace(&format!("call-{id}-"), "call-N-")
}

/// With tools offered, a stream put together is the whole reply: the same
/// words, calls, end, counts and account, whatever the reply came to.
#[tokio::test]
async fn stream_with_tools_put_together_is_the_whole_reply() {
    const CALL: &str = "<tool_call>\n<function=read>\n<parameter=path>\na.rs\n</parameter>\n</function>\n</tool_call>";
    let two = format!("I will look.\n\n{CALL}\n{CALL}");
    let broken = format!("Now {}", CALL.replace("</function>\n", ""));
    let after = format!("{CALL} and more words");
    let cases: [(&str, bool, &str); 11] = [
        ("no call at all, 1 < 2", false, "stop"),
        (CALL, false, "tool_calls"),
        (&two, false, "tool_calls"),
        (&broken, false, "stop"),
        (&after, false, "stop"),
        ("write `<tool_call>` to call", false, "stop"),
        ("it ends in <tool_ca", false, "stop"),
        ("a line\n<function=read>", false, "stop"),
        ("", false, "stop"),
        // Ended by `max_tokens`: inside a call, and inside what may be one.
        (&CALL[..40], true, "length"),
        ("cut at <tool", true, "length"),
    ];
    for way in WAYS {
        let mut rig = Rig::new(way, tool_config()).await;
        for (text, cut, finish) in cases {
            let case = format!("{way:?} {text:?}");
            let limit = if cut { text.len() } else { 512 };
            let mut said = Vec::new();
            for (stream, alone) in [(false, false), (true, false), (true, true)] {
                let body = json!({
                    "messages": [{"role": "user", "content": "ab"}],
                    "tools": [{"type": "function", "function": {"name": "read", "parameters":
                        {"type": "object", "properties": {"path": {"type": "string"}}}}}],
                    "temperature": 0, "max_tokens": limit, "stream": stream,
                });
                let call = rig.call("/v1/chat/completions", &body.to_string());
                let sub = rig.taken().await;
                let id = sub.id;
                let answer = async {
                    let resp = call.await.unwrap();
                    assert_eq!(resp.status(), StatusCode::OK, "{case}");
                    resp.into_body().collect().await.unwrap().to_bytes()
                };
                let (all, ()) =
                    within(async { tokio::join!(answer, play(sub, text, cut, alone)) }).await;
                let all = String::from_utf8(all.to_vec()).unwrap();
                let came_to = if stream {
                    joined(&all)
                } else {
                    whole(&serde_json::from_str(&all).unwrap())
                };
                assert_eq!(came_to["finish"], finish, "{case}");
                said.push(unnumbered(&came_to, id));
            }
            assert_eq!(said[1], said[0], "{case}");
            assert_eq!(said[2], said[0], "{case}, one at a time");
        }
        rig.srv.shutdown().await.unwrap();
    }
}

/// Words come as they are made even with tools offered, and nothing of a call
/// comes as words.
#[tokio::test]
async fn stream_with_tools_says_the_words_before_a_call_at_once() {
    let mut rig = Rig::new(WAYS[3], tool_config()).await;
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "temperature": 0, "max_tokens": 512, "stream": true,
    });
    let call = rig.call("/v1/chat/completions", &body.to_string());
    let sub = rig.taken().await;
    sub.events.send(Event::Admitted).await.unwrap();
    let mut body = within(call).await.unwrap().into_body();
    piece(&mut body).await;
    for c in "Hi. ".bytes() {
        sub.events.send(Event::Token(c.into())).await.unwrap();
        let got = piece(&mut body).await;
        assert!(
            got.contains(&json!({"content": char::from(c).to_string()}).to_string()),
            "{got}"
        );
    }
    for c in "<tool_call>\n<function=f>\n</function>\n</tool_call>".bytes() {
        sub.events.send(Event::Token(c.into())).await.unwrap();
    }
    let nothing = tokio::time::timeout(Duration::from_millis(100), body.frame()).await;
    assert!(
        nothing.is_err(),
        "a call is not said before the reply has ended"
    );
    sub.events.send(Event::Token(259)).await.unwrap();
    sub.events.send(done(FinishReason::Stop)).await.unwrap();
    let rest = within(body.collect()).await.unwrap().to_bytes();
    let came_to = joined(std::str::from_utf8(&rest).unwrap());
    assert_eq!(came_to["content"], "");
    assert_eq!(
        came_to["calls"][0]["function"],
        json!({"name": "f", "arguments": "{}"})
    );
    rig.srv.shutdown().await.unwrap();
}

/// A mark that opens a call at the start of a line, or without quotes, is a
/// word elsewhere, and what comes before it was already sent.
#[tokio::test]
async fn stream_with_tools_says_a_mark_that_opens_no_call_at_once() {
    let mut rig = Rig::new(WAYS[3], tool_config()).await;
    let body = json!({
        "messages": [{"role": "user", "content": "ab"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "temperature": 0, "max_tokens": 512, "stream": true,
    });
    let call = rig.call("/v1/chat/completions", &body.to_string());
    let sub = rig.taken().await;
    sub.events.send(Event::Admitted).await.unwrap();
    let mut body = within(call).await.unwrap().into_body();
    piece(&mut body).await;
    let (mut said, mut came) = (String::new(), String::new());
    for part in ["A ", "<function=f> or a `", "<tool_call>` is said, then"] {
        for c in part.bytes() {
            sub.events.send(Event::Token(c.into())).await.unwrap();
        }
        said += part;
        while came.len() < said.len() {
            for one in payloads(&piece(&mut body).await) {
                let chunk: Value = serde_json::from_str(&one).unwrap();
                came += chunk["choices"][0]["delta"]["content"].as_str().unwrap();
            }
        }
        assert_eq!(came, said);
    }
    drop(body);
    rig.srv.shutdown().await.unwrap();
}

/// `stream_options.include_usage` as the interface has it: null on every
/// chunk, then one with no choice and the counts.
#[tokio::test]
async fn stream_usage_comes_on_a_chunk_of_its_own_when_asked_for() {
    let mut rig = Rig::new(WAYS[1], text_config()).await;
    for (path, plain) in &ROUTES[1..] {
        for (asked, own) in [("true", true), ("false", false)] {
            let option = format!(r#","stream_options":{{"include_usage":{asked}}}}}"#);
            let body = format!("{}{option}", plain.strip_suffix('}').unwrap());
            let call = rig.call(path, &body);
            let sub = rig.taken().await;
            let prompt = sub.request.prompt_tokens.len();
            let answer = async { call.await.unwrap().into_body().collect().await.unwrap() };
            let (all, ()) =
                within(async { tokio::join!(answer, play(sub, "ab", false, true)) }).await;
            let mut said = payloads(std::str::from_utf8(&all.to_bytes()).unwrap());
            assert_eq!(said.pop().unwrap(), "[DONE]");
            let mut said: Vec<Value> = said
                .iter()
                .map(|c| serde_json::from_str(c).unwrap())
                .collect();
            let counts = json!({"prompt_tokens": prompt, "completion_tokens": 3, "total_tokens": prompt + 3});
            let last = said.pop().unwrap();
            assert_eq!(last["usage"], counts, "{path} {asked}");
            if own {
                assert_eq!(last["choices"], json!([]), "{path}");
                assert!(last.get("om").is_none(), "{path}");
                let closing = said.last().unwrap();
                assert_eq!(closing["choices"][0]["finish_reason"], "stop", "{path}");
                assert!(closing["om"].is_object(), "{path}");
                assert!(
                    said.iter().all(|c| c.get("usage") == Some(&Value::Null)),
                    "{path}"
                );
            } else {
                assert_eq!(last["choices"][0]["finish_reason"], "stop", "{path}");
                assert!(said.iter().all(|c| c.get("usage").is_none()), "{path}");
            }
        }
        // Beside a request for a whole reply it means nothing, and what this
        // server does not read in it is refused.
        for (body, why) in [
            (
                plain.replace("true", r#"false,"stream_options":{"include_usage":true}"#),
                "stream is not true",
            ),
            (
                plain.replace(
                    "true",
                    r#"true,"stream_options":{"include_obfuscation":false}"#,
                ),
                "include_obfuscation",
            ),
        ] {
            let resp = within(rig.call(path, &body)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{path}");
            let text = resp.into_body().collect().await.unwrap().to_bytes();
            assert!(
                String::from_utf8_lossy(&text).contains(why),
                "{path}: {text:?}"
            );
        }
    }
    rig.srv.shutdown().await.unwrap();
}

/// Tokens that wait together go out together, at most 64 to a frame.
#[tokio::test]
async fn stream_puts_together_what_waits_and_at_most_sixty_four() {
    let mut rig = Rig::new(WAYS[0], text_config()).await;
    for (path, body) in [ROUTES[0], ROUTES[2]] {
        let body = body.replace(r#""max_tokens":64"#, r#""max_tokens":200"#);
        let body = body.replace(r#""max_new_tokens":64"#, r#""max_new_tokens":200"#);
        let call = rig.call(path, &body);
        let sub = rig.taken().await;
        // Sent without yielding, so that all of them wait for the reader.
        sub.events.try_send(Event::Admitted).unwrap();
        for _ in 0..150 {
            sub.events.try_send(Event::Token(97)).unwrap();
        }
        sub.events.try_send(done(FinishReason::Length)).unwrap();
        let resp = within(call).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let all = within(resp.into_body().collect()).await.unwrap();
        let all = String::from_utf8(all.to_bytes().to_vec()).unwrap();
        let sizes: Vec<usize> = all
            .split("\n\n")
            .filter_map(|e| e.split_once("data: "))
            .filter_map(|(_, d)| serde_json::from_str::<Value>(d).ok())
            .filter_map(|v| {
                let tokens = v["t"].as_array().map(Vec::len);
                let words = v["choices"][0]["delta"]["content"].as_str().map(str::len);
                tokens.or(words).filter(|&n| n > 0)
            })
            .collect();
        assert_eq!(sizes, [64, 64, 22], "{path}: {all}");
    }
    rig.srv.shutdown().await.unwrap();
}
