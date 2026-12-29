//! The text routes (ONE_MIND.md section 3.4.6; packet P2-31): the request
//! half up to the engine hole, and the reply half with the test in the
//! engine's place (it reads the submission off the seam and sends the events,
//! so the ids are chosen here and the text can be checked by hand).
//!
//! The tests that use a small hand-checkable tokenizer and template always run
//! (every byte is a piece, "ab" is 256, "abc" is 257, "<x>" is the added token
//! 259; each turn opens with `<x>`). The tests that use the real Qwen3.5-0.8B
//! files are marked ignored: set `OM_TOKENIZER_DIR` to a folder holding
//! `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` (branch
//! `fixtures/qwen35-tokenizer`) and run
//! `cargo test -p om-server --test text_routes -- --include-ignored`. With the
//! variable unset they fail with that instruction.
//!
//! Provenance: written in this repository (first added in commit f6e0691,
//! 2026-12-13, "P2-31: typed spans, typed chat template, chat rendering, and
//! the text routes up to the engine hole").

mod common;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode, Version};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};
use om_ir::OmError;
use om_server::engine::{AttachFact, BackendInfo, EngineKind};
use om_server::{
    EngineHandle, Event, FinishReason, GenerateRequest, ServerConfig, Submission, TextEdge,
    TextRoute,
};
use std::sync::Arc;
use std::time::Duration;

type HttpClient = Client<HttpConnector, Full<Bytes>>;

use common::post;

const WAIT: Duration = Duration::from_secs(10);

// `Running` and `start` are shared with `transport.rs` via `tests/common`.
type Running = common::serve::Running;
use common::serve::start;

fn client(version: Version) -> HttpClient {
    let mut b = Client::builder(TokioExecutor::new());
    if version == Version::HTTP_2 {
        b.http2_only(true);
    }
    b.build_http()
}

/// Status and parsed JSON body of the answer to one POST.
async fn answer(
    v: Version,
    srv: &Running,
    path: &str,
    body: &str,
) -> (StatusCode, serde_json::Value) {
    let resp = client(v).request(post(srv.addr, path, body)).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or_else(|e| panic!("not JSON ({e}): {bytes:?}")),
    )
}

const BOTH: [Version; 2] = [Version::HTTP_11, Version::HTTP_2];

// ---- a tokenizer and a template small enough to check by hand ------------------------------------

fn small_edge() -> TextEdge {
    let mut piece_bytes: Vec<u8> = (0..=255u8).collect();
    let mut piece_ends: Vec<u32> = (1..=256).collect();
    for piece in [&b"ab"[..], b"abc", b"aa"] {
        piece_bytes.extend_from_slice(piece);
        piece_ends.push(piece_bytes.len() as u32);
    }
    let (a, b, c) = (u32::from(b'a'), u32::from(b'b'), u32::from(b'c'));
    let merge = |first, second, merged| Merge {
        first,
        second,
        merged,
    };
    let parts = VocabularyParts {
        piece_bytes,
        piece_ends,
        merges: vec![merge(a, b, 256), merge(256, c, 257), merge(a, a, 258)],
        normalizer: vec![NormalizerStep::Nfc],
        pre_tokenizer: vec![
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel,
        ],
        model: ModelKind::BytePairOverBytes,
        added: vec![AddedToken {
            id: 259,
            content: b"<x>".to_vec(),
            special: true,
        }],
        bos: None,
        eos: Some(259),
        pad: None,
    };
    let vocabulary = Vocabulary::new(parts, [9; 32]).unwrap();
    let lit = |s: &str| TurnPiece::Literal(s.into());
    let turn = |kind, head: &str| TurnLayout {
        kind,
        pieces: vec![lit(head), TurnPiece::Content, lit(";")],
    };
    let template = Template::new(TemplateParts {
        source_digest: [1; 32],
        system: turn(SpanKind::System, "<x>s:"),
        user: turn(SpanKind::UserTurn, "<x>u:"),
        assistant: turn(SpanKind::AssistantTurn, "<x>a:"),
        assistant_after_query: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![
                lit("<x>A:"),
                TurnPiece::Reasoning,
                lit("|"),
                TurnPiece::Content,
                lit(";"),
            ],
        },
        generation_prompt: TurnLayout {
            kind: SpanKind::AssistantTurn,
            pieces: vec![lit("<x>a:")],
        },
        reasoning_open: "(".into(),
        reasoning_close: ")".into(),
        response_open: "{".into(),
        response_close: "}".into(),
        tools: None,
    })
    .unwrap();
    TextEdge::new(
        om_transduce::compile(&vocabulary).unwrap(),
        template,
        vocabulary.eos().into_iter().collect(),
    )
}

fn cfg_with(edge: TextEdge) -> ServerConfig {
    ServerConfig {
        text: Some(Arc::new(edge)),
        ..ServerConfig::default()
    }
}

const CHAT: &str = r#"{"messages":[{"role":"system","content":" ab "},{"role":"user","content":"abc"}],"temperature":0,"max_tokens":4}"#;
const COMPLETION: &str = r#"{"prompt":"abab","temperature":0,"max_tokens":4}"#;

#[test]
fn a_chat_body_becomes_these_ids_the_stop_set_and_the_token_limit() {
    let got = small_edge()
        .prepare(TextRoute::ChatCompletions, CHAT.as_bytes(), 100, 100)
        .unwrap();
    // "<x>s:ab;" "<x>u:abc;" and the generation prompt "<x>a:".
    assert_eq!(
        got.request.prompt_tokens,
        [259, 115, 58, 256, 59, 259, 117, 58, 257, 59, 259, 97, 58]
    );
    assert_eq!(got.request.max_new_tokens, 4);
    assert_eq!(got.request.stop_tokens, [259]);
    assert_eq!(got.route, TextRoute::ChatCompletions);
    assert!(!got.stream);
    assert_eq!(got.model, None);
}

/// Packet HAR-LIVE: an assistant message of the history may carry a
/// `reasoning_content` field (a harness sends back what a provider
/// returned). The edge reads it and the template renders it as the turn's
/// reasoning, exactly as it renders reasoning written between the marks in
/// the content; a null field is no field. Before this packet the request
/// was refused, naming `feature=reasoning_content`.
#[test]
fn a_reasoning_content_field_in_the_history_is_rendered_as_the_turns_reasoning() {
    let ids = |body: &str| {
        small_edge()
            .prepare(TextRoute::ChatCompletions, body.as_bytes(), 100, 100)
            .unwrap_or_else(|e| panic!("{body}: {e}"))
            .request
            .prompt_tokens
    };
    let field = ids(
        r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"c","reasoning_content":"b"}],"temperature":0,"max_tokens":4}"#,
    );
    // "<x>u:abc;" "<x>A:b|c;" and the generation prompt "<x>a:".
    assert_eq!(
        field,
        [259, 117, 58, 257, 59, 259, 65, 58, 98, 124, 99, 59, 259, 97, 58]
    );
    // The same turn with its reasoning between the marks in the content.
    let marks = ids(
        r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"(b)c"}],"temperature":0,"max_tokens":4}"#,
    );
    assert_eq!(field, marks);
    // A null field is no field: the content is split as before.
    let null = ids(
        r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"(b)c","reasoning_content":null}],"temperature":0,"max_tokens":4}"#,
    );
    assert_eq!(null, marks);
    // Before the last user query the field is dropped, as the template
    // drops it: "<x>u:abc;" "<x>a:c;" "<x>u:ab;" "<x>a:".
    let before = ids(
        r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"c","reasoning_content":"b"},{"role":"user","content":"ab"}],"temperature":0,"max_tokens":4}"#,
    );
    assert_eq!(
        before,
        [259, 117, 58, 257, 59, 259, 97, 58, 99, 59, 259, 117, 58, 256, 59, 259, 97, 58]
    );
    // A field that is not a string is a body the edge does not read, and a
    // field on a message that is not the assistant's is invalid.
    let e = refusal(
        TextRoute::ChatCompletions,
        r#"{"messages":[{"role":"user","content":"abc"},{"role":"assistant","content":"c","reasoning_content":7}],"temperature":0,"max_tokens":4}"#,
        100,
        100,
    );
    assert!(matches!(e, OmError::Invalid(_)), "{e}");
    let e = refusal(
        TextRoute::ChatCompletions,
        r#"{"messages":[{"role":"user","content":"abc","reasoning_content":"b"}],"temperature":0,"max_tokens":4}"#,
        100,
        100,
    );
    assert_eq!(
        e,
        OmError::Invalid(
            "a message that is not the assistant's carries a reasoning_content field (message=0, role=user)"
                .into()
        )
    );
}

#[test]
fn a_completion_body_becomes_the_ids_of_its_prompt_with_no_template() {
    let got = small_edge()
        .prepare(TextRoute::Completions, COMPLETION.as_bytes(), 100, 100)
        .unwrap();
    assert_eq!(got.request.prompt_tokens, [256, 256]);
    assert_eq!(got.request.max_new_tokens, 4);
}

fn refusal(route: TextRoute, body: &str, max_prompt: usize, max_new: u32) -> OmError {
    small_edge()
        .prepare(route, body.as_bytes(), max_prompt, max_new)
        .unwrap_err()
}

#[test]
fn what_the_edge_cannot_carry_is_refused_by_name_and_what_is_wrong_is_invalid() {
    use TextRoute::{ChatCompletions as Chat, Completions as Comp};
    let unbuilt = |what: &str, detail: &str| {
        OmError::Refused(format!(
            "transduce.chat: the chat template build does not implement {what} (hole=H-TOKENIZER-01, {detail})"
        ))
    };
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":1,"tools":[{"type":"function","function":{"name":"f"}}]}"#,
            100,
            100
        ),
        unbuilt("a tool list", "feature=tools, tools=1")
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":1,"enable_thinking":false}"#,
            100,
            100
        ),
        unbuilt(
            "the enable_thinking switch",
            "feature=thinking, enable_thinking=false"
        )
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u"}}]}],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        unbuilt(
            "images in message content",
            "feature=image, message=0, part=1"
        )
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"},{"role":"assistant","content":null,"tool_calls":[{"id":"c","function":{"name":"f","arguments":"{}"}}]}],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        unbuilt(
            "tool calls on a message",
            "feature=tool_calls, message=1, tool_calls=1"
        )
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"},{"role":"tool","content":"r"}],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        unbuilt("tool result messages", "feature=tool_role, message=1")
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"developer","content":"ab"}],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        OmError::Invalid(
            "message role is not one the chat template knows (role=developer, known=system|user|assistant|tool)"
                .into()
        )
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":[{"type":"audio"}]}],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        OmError::Invalid("a content part is not text, image or video (message=0, part=0)".into())
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[],"temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        OmError::Invalid("chat has no messages (messages=0)".into())
    );
    assert_eq!(
        refusal(
            Comp,
            r#"{"prompt":"","temperature":0,"max_tokens":1}"#,
            100,
            100
        ),
        OmError::Invalid("the prompt has no tokens".into())
    );
    assert_eq!(
        refusal(Comp, COMPLETION, 1, 100),
        OmError::Invalid("the prompt has 2 tokens; the limit is 1".into())
    );
    assert_eq!(
        refusal(Comp, COMPLETION, 100, 3),
        OmError::Invalid("max_tokens is 4; it must be between 1 and 3".into())
    );
    assert_eq!(
        refusal(
            Comp,
            r#"{"prompt":"ab","temperature":0,"max_tokens":0}"#,
            100,
            100
        ),
        OmError::Invalid("max_tokens is 0; it must be between 1 and 100".into())
    );
    assert_eq!(
        refusal(
            Comp,
            r#"{"prompt":"ab","temperature":0,"max_tokens":1,"frequency_penalty":0.5}"#,
            100,
            100,
        ),
        OmError::Invalid(
            "body is not a valid text request: unknown field `frequency_penalty`, expected one of `prompt`, `max_tokens`, `stream`, `stream_options`, `model`, `temperature`, `top_p`, `seed`, `n`, `lane` at line 1 column 65"
                .into()
        )
    );
}

#[test]
fn decoding_is_greedy_and_an_option_that_asks_for_anything_else_is_refused_by_name() {
    use TextRoute::{ChatCompletions as Chat, Completions as Comp};
    let chat = |extra: &str| {
        format!(r#"{{"messages":[{{"role":"user","content":"ab"}}],"max_tokens":1{extra}}}"#)
    };
    let comp = |extra: &str| format!(r#"{{"prompt":"ab","max_tokens":1{extra}}}"#);
    // What a greedy reply can honour is accepted, on both routes.
    for extra in [
        r#","temperature":0"#,
        r#","temperature":0.0,"top_p":0.9,"seed":7,"n":1"#,
        r#","temperature":0,"top_p":1,"stream":true"#,
        r#","temperature":-0.0"#,
    ] {
        for (route, body) in [(Chat, chat(extra)), (Comp, comp(extra))] {
            let got = small_edge()
                .prepare(route, body.as_bytes(), 100, 100)
                .unwrap_or_else(|e| panic!("{extra}: {e}"));
            assert_eq!(got.stream, extra.contains("stream"), "{extra}");
        }
    }
    // Every temperature above 0 is a sampled reply, however small.
    for t in ["0.7", "0.5", "0.000000001", "2"] {
        for (route, body) in [
            (Chat, chat(&format!(r#","temperature":{t}"#))),
            (Comp, comp(&format!(r#","temperature":{t}"#))),
        ] {
            assert_eq!(
                refusal(route, &body, 100, 100),
                OmError::Refused(format!(
                    "text routes: a sampled reply is not built, decoding is greedy (feature=temperature, temperature={t})"
                )),
                "{t}"
            );
        }
    }
    // No temperature is the interface's default of 1, a sampled reply: it is
    // refused, not answered greedily without a word.
    for (route, body) in [
        (Chat, chat("")),
        (Comp, comp("")),
        (Comp, comp(r#","top_p":1,"n":1"#)),
    ] {
        assert_eq!(
            refusal(route, &body, 100, 100),
            OmError::Refused(
                "text routes: no temperature was given, and the interface's default of 1 is a sampled reply, which is not built; state temperature 0 (feature=temperature, temperature=absent)"
                    .into()
            )
        );
    }
    let greedy = |extra: &str| comp(&format!(r#","temperature":0{extra}"#));
    for n in [2, 3] {
        assert_eq!(
            refusal(Comp, &greedy(&format!(r#","n":{n}"#)), 100, 100),
            OmError::Refused(format!(
                "text routes: more than one choice is not built (feature=n, n={n})"
            ))
        );
    }
    assert_eq!(
        refusal(Comp, &greedy(r#","n":0"#), 100, 100),
        OmError::Invalid("n is 0; it must be 1".into())
    );
    assert_eq!(
        refusal(Chat, &chat(r#","temperature":-1"#), 100, 100),
        OmError::Invalid("temperature is -1; it must be a number that is not negative".into())
    );
    for bad in ["0", "1.5", "-0.1"] {
        assert_eq!(
            refusal(
                Chat,
                &chat(&format!(r#","temperature":0,"top_p":{bad}"#)),
                100,
                100
            ),
            OmError::Invalid(format!("top_p is {bad}; it must be above 0 and at most 1")),
            "{bad}"
        );
    }
}

#[test]
fn a_model_name_in_the_body_must_be_the_one_served() {
    let edge = small_edge().named("tiny");
    assert_eq!(edge.model_name(), Some("tiny"));
    let body = |model: &str| {
        format!(r#"{{"prompt":"ab","temperature":0,"max_tokens":1,"model":"{model}"}}"#)
    };
    let got = edge
        .prepare(TextRoute::Completions, body("tiny").as_bytes(), 100, 100)
        .unwrap();
    assert_eq!(got.model.as_deref(), Some("tiny"));
    assert_eq!(
        edge.prepare(TextRoute::Completions, body("other").as_bytes(), 100, 100)
            .unwrap_err(),
        OmError::Invalid(
            "the model asked for is not the one served (model=other, served=tiny)".into()
        )
    );
    // An edge with no name of its own has nothing to check a name against.
    let got = small_edge()
        .prepare(TextRoute::Completions, body("any").as_bytes(), 100, 100)
        .unwrap();
    assert_eq!(got.model.as_deref(), Some("any"));
}

#[tokio::test]
async fn both_text_routes_answer_the_engine_hole_with_no_engine_linked_over_both_protocols() {
    let srv = start(EngineHandle::unlinked(), cfg_with(small_edge())).await;
    for v in BOTH {
        for (path, body) in [
            ("/v1/completions", COMPLETION),
            ("/v1/chat/completions", CHAT),
        ] {
            let (status, json) = answer(v, &srv, path, body).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path} {v:?}");
            assert_eq!(
                json,
                serde_json::json!({"error": {
                    "code": "hole",
                    "hole": "H-ENGINE-01",
                    "section": "3.4",
                    "message": "hole H-ENGINE-01: specified in ONE_MIND.md section 3.4, not built"
                }}),
                "{path} {v:?}"
            );
        }
    }
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn a_request_refused_by_the_renderer_gets_422_with_the_feature_and_never_reaches_the_engine_hole(
) {
    let srv = start(EngineHandle::unlinked(), cfg_with(small_edge())).await;
    let body = r#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":1,"tools":[{"type":"function","function":{"name":"f"}}]}"#;
    let (status, json) = answer(Version::HTTP_11, &srv, "/v1/chat/completions", body).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        json,
        serde_json::json!({"error": {
            "code": "refused",
            "message": "transduce.chat: the chat template build does not implement a tool list (hole=H-TOKENIZER-01, feature=tools, tools=1)"
        }})
    );
    let (status, json) = answer(
        Version::HTTP_11,
        &srv,
        "/v1/chat/completions",
        r#"{"messages":[{"role":"developer","content":"ab"}],"temperature":0,"max_tokens":1}"#,
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        json,
        serde_json::json!({"error": {
            "code": "invalid",
            "message": "invalid request: message role is not one the chat template knows (role=developer, known=system|user|assistant|tool)"
        }})
    );
    srv.shutdown().await.expect("serve result");
}

// ---- the reply half: the test sits in the engine's place ------------------------------------------

/// Takes one submission off the seam, sends `script` as the engine's events,
/// and returns the request the edge submitted.
async fn play(
    rx: &mut tokio::sync::mpsc::Receiver<Submission>,
    script: Vec<Event>,
) -> GenerateRequest {
    let sub = tokio::time::timeout(WAIT, rx.recv())
        .await
        .expect("a submission arrives")
        .expect("the seam is open");
    for ev in script {
        // A client that left closes the channel; the script just stops.
        if sub.events.send(ev).await.is_err() {
            break;
        }
    }
    sub.request
}

fn done(reason: FinishReason) -> Event {
    Event::Done {
        reason,
        prefix_hit_tokens: 0,
    }
}

fn tokens(ids: &[u32]) -> Vec<Event> {
    ids.iter().map(|&t| Event::Token(t)).collect()
}

/// One POST answered while `script` plays on the engine's side.
async fn exchange(
    v: Version,
    srv: &Running,
    rx: &mut tokio::sync::mpsc::Receiver<Submission>,
    path: &str,
    body: &str,
    script: Vec<Event>,
) -> (StatusCode, hyper::HeaderMap, Bytes, GenerateRequest) {
    let http = client(v);
    let call = async {
        let resp = http.request(post(srv.addr, path, body)).await.unwrap();
        let (head, body) = resp.into_parts();
        (
            head.status,
            head.headers,
            body.collect().await.unwrap().to_bytes(),
        )
    };
    let ((status, headers, bytes), request) = tokio::join!(call, play(rx, script));
    (status, headers, bytes, request)
}

fn parse(bytes: &Bytes) -> serde_json::Value {
    serde_json::from_slice(bytes).unwrap_or_else(|e| panic!("not JSON ({e}): {bytes:?}"))
}

/// The `data:` payloads of an event stream, in order. Every event must be an
/// unnamed `data:` event of one line.
fn data_events(bytes: &Bytes) -> Vec<String> {
    let text = std::str::from_utf8(bytes).unwrap();
    assert!(text.ends_with("\n\n"), "{text:?}");
    text.split("\n\n")
        .filter(|e| !e.is_empty())
        .map(|e| {
            e.strip_prefix("data: ")
                .filter(|d| !d.contains('\n'))
                .unwrap_or_else(|| panic!("not one data line: {e:?}"))
                .to_string()
        })
        .collect()
}

const E_ACUTE: [u32; 2] = [0xC3, 0xA9];

#[tokio::test]
async fn a_completion_reply_is_the_text_of_the_ids_without_the_stop_id_and_counts_every_id() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge().named("tiny"))).await;
    for v in BOTH {
        // "abc", "é" over two ids, "ab", then the stop id 259 ("<x>").
        let mut script = tokens(&[257, E_ACUTE[0], E_ACUTE[1], 256, 259]);
        script.push(Event::Done {
            reason: FinishReason::Stop,
            prefix_hit_tokens: 2,
        });
        let body = r#"{"prompt":"abab","temperature":0,"max_tokens":5}"#;
        let (status, headers, bytes, request) =
            exchange(v, &srv, &mut rx, "/v1/completions", body, script).await;
        assert_eq!(status, StatusCode::OK, "{v:?}: {bytes:?}");
        assert_eq!(request.prompt_tokens, [256, 256]);
        assert_eq!(request.stop_tokens, [259]);
        let id: u64 = headers["x-om-request-id"]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        let mut j = parse(&bytes);
        let created = j["created"].take();
        assert!(created.as_u64().unwrap() > 1_700_000_000, "{created}");
        assert_eq!(
            j,
            serde_json::json!({
                "id": format!("cmpl-{id}"),
                "object": "text_completion",
                "created": null,
                "model": "tiny",
                "choices": [{"index": 0, "text": "abcéab", "finish_reason": "stop", "logprobs": null}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 5, "total_tokens": 7},
                "om": {
                    "decoding": "greedy",
                    "egress": {"ids": 4, "bytes": 7, "special_ids": 0, "bytes_held": 0},
                    "prefix_hit_tokens": 2,
                },
            }),
            "{v:?}"
        );
    }
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn a_chat_reply_is_an_assistant_message_and_a_length_end_inside_a_character_says_so() {
    let (engine, mut rx) = EngineHandle::channel(4);
    // No served name: the reply carries the name the request gave.
    let srv = start(engine, cfg_with(small_edge())).await;
    let body = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":3,"model":"asked"}"#;
    // "a", "b", then the first byte of "é": the reply ends by length inside it.
    let mut script = tokens(&[97, 98, E_ACUTE[0]]);
    script.push(done(FinishReason::Length));
    let (status, headers, bytes, request) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/chat/completions",
        body,
        script,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    assert_eq!(request.max_new_tokens, 3);
    let id: u64 = headers["x-om-request-id"]
        .to_str()
        .unwrap()
        .parse()
        .unwrap();
    let mut j = parse(&bytes);
    j["created"].take();
    assert_eq!(
        j,
        serde_json::json!({
            "id": format!("chatcmpl-{id}"),
            "object": "chat.completion",
            "created": null,
            "model": "asked",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "ab"},
                "finish_reason": "length",
                "logprobs": null,
            }],
            "usage": {
                "prompt_tokens": request.prompt_tokens.len(),
                "completion_tokens": 3,
                "total_tokens": request.prompt_tokens.len() + 3,
            },
            "om": {
                "decoding": "greedy",
                "egress": {"ids": 3, "bytes": 2, "special_ids": 0, "bytes_held": 1},
                "prefix_hit_tokens": 0,
            },
        })
    );
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn ids_that_cannot_be_written_or_an_end_that_contradicts_them_fail_with_a_typed_status() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge())).await;
    let cases: [(Vec<Event>, StatusCode, serde_json::Value); 9] = [
        (
            // 0xFF begins no character.
            tokens(&[97, 255, 98]),
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"code": "egress_refused", "message":
                "transduce.egress: the ids do not spell UTF-8 (offset=1, id=255, index=1)"}),
        ),
        (
            tokens(&[97, 4000]),
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"code": "egress_refused", "message":
                "transduce.egress: an id is outside the vocabulary (id=4000, index=1, ids=260)"}),
        ),
        (
            vec![Event::Token(97), done(FinishReason::Stop)],
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine ended by stop without a stop id (tokens=1)"}),
        ),
        (
            vec![
                Event::Token(97),
                Event::Token(259),
                done(FinishReason::Length),
            ],
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine ended by length after a stop id (stop=259, tokens=2)"}),
        ),
        (
            tokens(&[259, 97]),
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine sent a token after a stop id (stop=259, token=97, index=1)"}),
        ),
        (
            // The model stopped with the first byte of "é" still open. A
            // stop is the model saying it is finished, and this is not text.
            vec![
                Event::Token(97),
                Event::Token(E_ACUTE[0]),
                Event::Token(259),
                done(FinishReason::Stop),
            ],
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"code": "egress_refused", "message":
                "transduce.egress: the ids end inside a character (offset=1, bytes_held=1)"}),
        ),
        (
            // COMPLETION allows four ids. The fifth is refused when it
            // arrives, whatever would have followed it.
            tokens(&[97, 97, 97, 97, 98, 98, 98]),
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine sent more tokens than the request allowed (max_tokens=4, token=98, index=4)"}),
        ),
        (
            vec![
                Event::Token(97),
                Event::Token(98),
                Event::Token(99),
                done(FinishReason::Length),
            ],
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine ended by length before the request's limit (tokens=3, max_tokens=4)"}),
        ),
        (
            // No id at all and a length end: the same contradiction.
            vec![done(FinishReason::Length)],
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine ended by length before the request's limit (tokens=0, max_tokens=4)"}),
        ),
    ];
    for (script, want_status, want_error) in cases {
        let (status, _h, bytes, _r) = exchange(
            Version::HTTP_11,
            &srv,
            &mut rx,
            "/v1/completions",
            COMPLETION,
            script,
        )
        .await;
        assert_eq!(status, want_status, "{bytes:?}");
        assert_eq!(parse(&bytes), serde_json::json!({"error": want_error}));
    }
    // What the engine refuses or cannot take keeps the status it has on
    // `/v1/generate`.
    let (status, _h, bytes, _r) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/chat/completions",
        CHAT,
        vec![Event::Backpressure(
            "sched.submit: the waiting queue is full (waiting=1)".into(),
        )],
    )
    .await;
    assert_eq!(status, StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(
        parse(&bytes)["error"]["message"],
        "sched.submit: the waiting queue is full (waiting=1)"
    );
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn a_streamed_chat_reply_is_role_then_text_then_the_end_with_usage_then_done() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge().named("tiny"))).await;
    let body = r#"{"messages":[{"role":"user","content":"abc"}],"temperature":0,"max_tokens":9,"stream":true}"#;
    for v in BOTH {
        let mut script = tokens(&[97, E_ACUTE[0], E_ACUTE[1], 257, 259]);
        script.push(done(FinishReason::Stop));
        let (status, headers, bytes, request) =
            exchange(v, &srv, &mut rx, "/v1/chat/completions", body, script).await;
        assert_eq!(status, StatusCode::OK, "{v:?}");
        assert_eq!(headers["content-type"], "text/event-stream");
        let id: u64 = headers["x-om-request-id"]
            .to_str()
            .unwrap()
            .parse()
            .unwrap();
        let events = data_events(&bytes);
        assert_eq!(events.last().unwrap(), "[DONE]", "{v:?}");
        let chunks: Vec<serde_json::Value> = events[..events.len() - 1]
            .iter()
            .map(|e| serde_json::from_str(e).unwrap())
            .collect();
        for c in &chunks {
            assert_eq!(c["id"], format!("chatcmpl-{id}"));
            assert_eq!(c["object"], "chat.completion.chunk");
            assert_eq!(c["model"], "tiny");
            assert!(c["created"].as_u64().unwrap() > 1_700_000_000);
            assert_eq!(c["choices"].as_array().unwrap().len(), 1);
            assert_eq!(c["choices"][0]["index"], 0);
        }
        assert_eq!(
            chunks[0]["choices"][0],
            serde_json::json!({"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": null})
        );
        let last = chunks.last().unwrap();
        assert_eq!(
            last["choices"][0],
            serde_json::json!({"index": 0, "delta": {}, "finish_reason": "stop"})
        );
        let prompt = request.prompt_tokens.len();
        assert_eq!(
            last["usage"],
            serde_json::json!({"prompt_tokens": prompt, "completion_tokens": 5, "total_tokens": prompt + 5})
        );
        assert_eq!(
            last["om"]["egress"],
            serde_json::json!({"ids": 4, "bytes": 6, "special_ids": 0, "bytes_held": 0})
        );
        // Between the two: text only, never an empty piece, and together the
        // reply. How the ids fall into chunks depends on timing here; the
        // test after this one sends the ids one at a time.
        let middle = &chunks[1..chunks.len() - 1];
        let mut text = String::new();
        for c in middle {
            assert!(c.get("usage").is_none() && c["choices"][0]["finish_reason"].is_null());
            let piece = c["choices"][0]["delta"]["content"].as_str().unwrap();
            assert!(!piece.is_empty());
            text.push_str(piece);
        }
        assert_eq!(text, "aéabc", "{v:?}");
    }
    srv.shutdown().await.expect("serve result");
}

/// As [`play`], with every event sent only after the edge has taken the one
/// before it off the channel and had time to act on it, so each event is
/// handled on its own and never gathered with the next.
async fn play_one_at_a_time(rx: &mut tokio::sync::mpsc::Receiver<Submission>, script: Vec<Event>) {
    let sub = tokio::time::timeout(WAIT, rx.recv())
        .await
        .expect("a submission arrives")
        .expect("the seam is open");
    for ev in script {
        sub.events.send(ev).await.expect("the client is reading");
        tokio::time::timeout(WAIT, async {
            while sub.events.capacity() != sub.events.max_capacity() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the edge takes the event");
        tokio::time::sleep(Duration::from_millis(30)).await;
    }
}

#[tokio::test]
async fn a_character_sent_one_byte_at_a_time_is_one_chunk_and_an_id_with_no_text_is_no_chunk() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge())).await;
    let body = r#"{"prompt":"abab","temperature":0,"max_tokens":9,"stream":true}"#;
    // "a"; the two bytes of "é" as two events; the stop id as its own event.
    // The first byte of "é" and the stop id each make no text: neither may
    // put a chunk on the wire, and no chunk may hold half a character.
    let mut script = tokens(&[97, E_ACUTE[0], E_ACUTE[1], 259]);
    script.push(done(FinishReason::Stop));
    let http = client(Version::HTTP_11);
    let call = async {
        let resp = http
            .request(post(srv.addr, "/v1/completions", body))
            .await
            .unwrap();
        resp.into_body().collect().await.unwrap().to_bytes()
    };
    let (bytes, ()) = tokio::join!(call, play_one_at_a_time(&mut rx, script));
    let events = data_events(&bytes);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<serde_json::Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    let pieces: Vec<(&str, Option<&str>)> = chunks
        .iter()
        .map(|c| {
            (
                c["choices"][0]["text"].as_str().unwrap(),
                c["choices"][0]["finish_reason"].as_str(),
            )
        })
        .collect();
    assert_eq!(pieces, [("a", None), ("é", None), ("", Some("stop"))]);
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn a_streamed_completion_has_no_role_chunk_and_a_failure_ends_it_without_done() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge())).await;
    let body = r#"{"prompt":"abab","temperature":0,"max_tokens":9,"stream":true}"#;
    let mut script = tokens(&[256, 97]);
    script.push(done(FinishReason::Length));
    let (status, _h, bytes, _r) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/completions",
        r#"{"prompt":"abab","temperature":0,"max_tokens":2,"stream":true}"#,
        script,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = data_events(&bytes);
    assert_eq!(events.last().unwrap(), "[DONE]");
    let chunks: Vec<serde_json::Value> = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str(e).unwrap())
        .collect();
    assert!(chunks.iter().all(|c| c["object"] == "text_completion"));
    let text: String = chunks[..chunks.len() - 1]
        .iter()
        .map(|c| c["choices"][0]["text"].as_str().unwrap())
        .collect();
    assert_eq!(text, "aba");
    assert_eq!(
        chunks.last().unwrap()["choices"][0],
        serde_json::json!({"index": 0, "text": "", "finish_reason": "length"})
    );

    // Ids that stop spelling UTF-8 part way: what was written stays written,
    // then one error object, and no `[DONE]`.
    let (status, _h, bytes, _r) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/completions",
        body,
        tokens(&[97, 98, 255, 99]),
    )
    .await;
    assert_eq!(
        status,
        StatusCode::OK,
        "the stream had begun before the fault"
    );
    let events = data_events(&bytes);
    let last: serde_json::Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(
        last,
        serde_json::json!({"error": {"code": "egress_refused", "message":
            "transduce.egress: the ids do not spell UTF-8 (offset=2, id=255, index=2)"}})
    );
    let text: String = events[..events.len() - 1]
        .iter()
        .map(|e| serde_json::from_str::<serde_json::Value>(e).unwrap())
        .map(|c| c["choices"][0]["text"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(text, "ab");

    // A stop inside a character, and an engine that sends past the limit or
    // ends by length short of it: the same shape, each with its own words.
    let short = r#"{"prompt":"abab","temperature":0,"max_tokens":2,"stream":true}"#;
    let stop_inside = vec![
        Event::Token(97),
        Event::Token(E_ACUTE[0]),
        Event::Token(259),
        done(FinishReason::Stop),
    ];
    let early = vec![Event::Token(97), done(FinishReason::Length)];
    for (body, script, written, error) in [
        (
            body,
            stop_inside,
            "a",
            serde_json::json!({"code": "egress_refused", "message":
                "transduce.egress: the ids end inside a character (offset=1, bytes_held=1)"}),
        ),
        (
            short,
            tokens(&[97, 98, 99]),
            "ab",
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine sent more tokens than the request allowed (max_tokens=2, token=99, index=2)"}),
        ),
        (
            short,
            early,
            "a",
            serde_json::json!({"code": "engine_fault", "message":
                "text.reply: the engine ended by length before the request's limit (tokens=1, max_tokens=2)"}),
        ),
    ] {
        let (status, _h, bytes, _r) = exchange(
            Version::HTTP_11,
            &srv,
            &mut rx,
            "/v1/completions",
            body,
            script,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let events = data_events(&bytes);
        let last: serde_json::Value = serde_json::from_str(events.last().unwrap()).unwrap();
        assert_eq!(last, serde_json::json!({"error": error}));
        let text: String = events[..events.len() - 1]
            .iter()
            .map(|e| serde_json::from_str::<serde_json::Value>(e).unwrap())
            .map(|c| c["choices"][0]["text"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(text, written);
    }

    // An engine that goes away mid-stream is an error object too.
    let (status, _h, bytes, _r) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/completions",
        body,
        tokens(&[97]),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let events = data_events(&bytes);
    let last: serde_json::Value = serde_json::from_str(events.last().unwrap()).unwrap();
    assert_eq!(last["error"]["code"], "engine_gone");
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn a_client_that_leaves_a_text_stream_closes_the_engines_event_channel() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge())).await;
    let body = r#"{"prompt":"abab","temperature":0,"max_tokens":9,"stream":true}"#;
    let http = client(Version::HTTP_11);
    let call = tokio::spawn({
        let req = post(srv.addr, "/v1/completions", body);
        async move {
            let resp = http.request(req).await.unwrap();
            let mut body = resp.into_body();
            // Read the first chunk, then leave.
            let frame = body.frame().await.unwrap().unwrap();
            assert!(frame.data_ref().unwrap().starts_with(b"data: "));
        }
    });
    let sub = tokio::time::timeout(WAIT, rx.recv())
        .await
        .unwrap()
        .unwrap();
    sub.events.send(Event::Token(97)).await.unwrap();
    call.await.unwrap();
    tokio::time::timeout(WAIT, sub.events.closed())
        .await
        .expect("the edge dropped the receiver when the client left");
    srv.shutdown().await.expect("serve result");
}

#[tokio::test]
async fn the_models_route_lists_the_served_name_or_nothing() {
    async fn models(srv: &Running) -> (StatusCode, serde_json::Value) {
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("http://{}/v1/models", srv.addr))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = client(Version::HTTP_11).request(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, parse(&bytes))
    }
    let srv = start(
        EngineHandle::unlinked(),
        cfg_with(small_edge().named("tiny")),
    )
    .await;
    assert_eq!(
        models(&srv).await,
        (
            StatusCode::OK,
            serde_json::json!({"object": "list", "data": [
                {"id": "tiny", "object": "model", "owned_by": "om-server"}
            ]})
        )
    );
    // The route reads; it takes no body and answers no other method.
    let resp = client(Version::HTTP_11)
        .request(post(srv.addr, "/v1/models", "{}"))
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_eq!(resp.headers()["allow"], "GET, HEAD");
    srv.shutdown().await.expect("serve result");
    // An engine that states the most positions a request may take: the entry
    // carries it, under the name the harness reads. One that states none
    // adds nothing.
    for (max_positions, want) in [
        (Some(1280), serde_json::json!(1280)),
        (None, serde_json::Value::Null),
    ] {
        let (engine, _submissions) = EngineHandle::driven_channel(
            1,
            BackendInfo {
                kind: EngineKind::Mlx {
                    weights_digest: String::new(),
                    row: "none",
                    mlx_version: "none",
                    facts: vec![AttachFact {
                        name: "page_tokens".into(),
                        value: "64".to_string(),
                        source: "a source".to_string(),
                    }],
                },
                regulator: "off",
                identity: String::new(),
                draft: None,
                activation: "ef".into(),
                run_dir: String::new(),
                pages: 1,
                page_tokens: 64,
                max_running: 2,
                max_waiting: 1,
                token_budget: 128,
                max_positions,
                prefix: "off",
                pipeline_depth: 1,
                pipeline_depth_asked: 1,
                no_step_ahead: None,
                sched_policy: "fcfs-lazy-lru",
                ingress: 1,
                faults: Arc::default(),
                liveness: Default::default(),
                record: None,
            },
        );
        let srv = start(engine, cfg_with(small_edge().named("tiny"))).await;
        let (status, body) = models(&srv).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["data"][0]["context_length"], want);
        // Packet B1-FACTS: each attach fact is returned with its source.
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("http://{}/v1/engine", srv.addr))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = client(Version::HTTP_11).request(req).await.unwrap();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            parse(&bytes)["engine"]["facts"],
            serde_json::json!([{"name": "page_tokens", "value": "64", "source": "a source"}])
        );
        srv.shutdown().await.expect("serve result");
    }
    for cfg in [cfg_with(small_edge()), ServerConfig::default()] {
        let srv = start(EngineHandle::unlinked(), cfg).await;
        assert_eq!(
            models(&srv).await,
            (
                StatusCode::OK,
                serde_json::json!({"object": "list", "data": []})
            )
        );
        srv.shutdown().await.expect("serve result");
    }
}

/// Packet WAL-1 (audit B1 item 5): `/healthz` answered `ok` after the
/// engine thread had died. It answers 503 with the stop reason once the
/// engine has ended, and `/v1/engine` carries `alive` and `stopped_why`.
/// The engine's end is read through the backend's `Liveness`; that a real
/// fault sets it is om-drive's test
/// (`a_service_that_faults_says_why_and_leaves_a_record_that_verifies`).
#[tokio::test]
async fn the_health_check_reports_an_engine_that_has_stopped() {
    async fn get(srv: &Running, path: &str) -> (StatusCode, Bytes) {
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("http://{}{path}", srv.addr))
            .body(Full::new(Bytes::new()))
            .unwrap();
        let resp = client(Version::HTTP_11).request(req).await.unwrap();
        let status = resp.status();
        (status, resp.into_body().collect().await.unwrap().to_bytes())
    }
    let state: Arc<std::sync::Mutex<Option<String>>> = Arc::default();
    let read = Arc::clone(&state);
    let (engine, _submissions) = EngineHandle::driven_channel(
        1,
        BackendInfo {
            kind: EngineKind::Reference,
            regulator: "off",
            identity: String::new(),
            draft: None,
            activation: "ef".into(),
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
            faults: Arc::default(),
            liveness: om_server::engine::Liveness::from_fn(move || read.lock().unwrap().clone()),
            record: None,
        },
    );
    let srv = start(engine, cfg_with(small_edge())).await;
    let (status, body) = get(&srv, "/healthz").await;
    assert_eq!((status, &body[..]), (StatusCode::OK, &b"ok\n"[..]));
    let (_, body) = get(&srv, "/v1/engine").await;
    let j = parse(&body);
    assert_eq!(j["engine"]["alive"], true);
    assert!(j["engine"]["stopped_why"].is_null());

    *state.lock().unwrap() = Some("drive.fault: the driver stopped on a fault (why=\"x\")".into());
    let (status, body) = get(&srv, "/healthz").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        std::str::from_utf8(&body).unwrap(),
        "engine stopped: drive.fault: the driver stopped on a fault (why=\"x\")\n"
    );
    let (_, body) = get(&srv, "/v1/engine").await;
    let j = parse(&body);
    assert_eq!(j["engine"]["alive"], false);
    assert_eq!(
        j["engine"]["stopped_why"],
        "drive.fault: the driver stopped on a fault (why=\"x\")"
    );
    srv.shutdown().await.expect("serve result");
    // A server with no engine is as healthy as its edge: its routes fail
    // with the hole, not the health check.
    let srv = start(EngineHandle::unlinked(), ServerConfig::default()).await;
    assert_eq!(get(&srv, "/healthz").await.0, StatusCode::OK);
    srv.shutdown().await.expect("serve result");
}

// ---- the real files ------------------------------------------------------------------------------

fn dir() -> std::path::PathBuf {
    std::env::var_os("OM_TOKENIZER_DIR")
        .map(std::path::PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json, \
         tokenizer_config.json and chat_template.jinja of Qwen3.5-0.8B",
        )
}

/// The reference's ids for a case of the template-parity set.
fn reference_ids(case: &str) -> Vec<u32> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../evidence/intake/tokenizer/template-parity/darwin-arm64/reference.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines().skip_while(|l| *l != format!("case {case}"));
    lines.next().unwrap();
    let ids = lines.find(|l| l.starts_with("ids ")).unwrap();
    ids.split(' ').skip(2).map(|x| x.parse().unwrap()).collect()
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn a_chat_body_on_the_real_files_gives_the_references_ids_and_the_stop_token() {
    let edge = TextEdge::load(&dir()).unwrap();
    // Conversation b04 of the parity set: a system message, a user message, the generation prompt.
    let body = r#"{"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":8}"#;
    let got = edge
        .prepare(TextRoute::ChatCompletions, body.as_bytes(), 1000, 100)
        .unwrap();
    assert_eq!(
        got.request.prompt_tokens,
        reference_ids("b04-system-and-user-generation-prompt")
    );
    assert_eq!(
        got.request.stop_tokens,
        [248_046],
        "<|im_end|>, the eos of the checkpoint"
    );
    // Conversation t19: reasoning on one side of the last user query and not the other.
    let body = r#"{"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"<think>\nr1\n</think>\n\na1"},{"role":"user","content":"q2"},{"role":"assistant","content":"<think>\nr2\n</think>\n\na2"}],"temperature":0,"max_tokens":8}"#;
    let got = edge
        .prepare(TextRoute::ChatCompletions, body.as_bytes(), 1000, 100)
        .unwrap();
    assert_eq!(
        got.request.prompt_tokens,
        reference_ids("t19-two-assistants-one-each-side-of-the-last-query")
    );
}

#[tokio::test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
async fn the_real_files_served_answer_the_engine_hole_on_both_text_routes() {
    let edge = TextEdge::load(&dir()).unwrap();
    let srv = start(EngineHandle::unlinked(), cfg_with(edge)).await;
    for (path, body) in [
        (
            "/v1/completions",
            r#"{"prompt":"Hello, world!","temperature":0,"max_tokens":4}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":4}"#,
        ),
    ] {
        let (status, json) = answer(Version::HTTP_11, &srv, path, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}");
        assert_eq!(json["error"]["hole"], "H-ENGINE-01", "{path}");
    }
    srv.shutdown().await.expect("serve result");
}

/// mlx-lm's own greedy continuation of conversation b02 (user "Hello") on
/// Qwen3.5-0.8B-8bit, up to and with the stop id: EXTERNAL, recorded on the M1
/// by mlx-lm 0.32.2 as `greedy32` of case `chat-b02` in
/// `evidence/intake/mlx-executor/parity/darwin-arm64/8bit-reference.txt`
/// (branch `submit/mlx-executor`, commit `6b8bc1f`). The test plays these ids
/// in the engine's place; no engine of ours produced them.
const MLX_LM_B02_GREEDY: [u32; 10] = [9419, 0, 2500, 628, 353, 1438, 488, 3242, 30, 248_046];

#[tokio::test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
async fn the_real_files_write_mlx_lms_recorded_ids_as_the_reply_a_person_would_read() {
    let edge = TextEdge::load(&dir()).unwrap();
    let name = edge.model_name().unwrap().to_string();
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(edge)).await;
    let body = format!(
        r#"{{"model":"{name}","messages":[{{"role":"user","content":"Hello"}}],"max_tokens":32,"temperature":0}}"#
    );
    let mut script = tokens(&MLX_LM_B02_GREEDY);
    script.push(done(FinishReason::Stop));
    let (status, _h, bytes, request) = exchange(
        Version::HTTP_11,
        &srv,
        &mut rx,
        "/v1/chat/completions",
        &body,
        script,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{bytes:?}");
    // The prompt the engine was given is the 13 ids of case chat-b02.
    assert_eq!(
        request.prompt_tokens,
        [248_045, 846, 198, 9419, 248_046, 198, 248_045, 74_455, 198, 248_068, 271, 248_069, 271]
    );
    assert_eq!(request.stop_tokens, [248_046]);
    let j = parse(&bytes);
    assert_eq!(j["model"], name);
    assert_eq!(
        j["choices"][0],
        serde_json::json!({
            "index": 0,
            "message": {"role": "assistant", "content": "Hello! How can I help you today?"},
            "finish_reason": "stop",
            "logprobs": null,
        })
    );
    assert_eq!(
        j["usage"],
        serde_json::json!({"prompt_tokens": 13, "completion_tokens": 10, "total_tokens": 23})
    );
    assert_eq!(
        j["om"]["egress"],
        serde_json::json!({"ids": 9, "bytes": 32, "special_ids": 0, "bytes_held": 0})
    );
    srv.shutdown().await.expect("serve result");
}

// ---- packet SC-3: the request's lane --------------------------------------------------------------

fn lane(class: u8, agent: Option<u64>, workflow: Option<u64>) -> om_ir::lane::Lane {
    om_ir::lane::Lane {
        class: om_ir::lane::LaneClass::from_rank(class).unwrap(),
        agent: agent.and_then(std::num::NonZeroU64::new),
        workflow: workflow.and_then(std::num::NonZeroU64::new),
    }
}

/// `body` with `member` added at the end.
fn with(body: &str, member: &str) -> String {
    format!("{},{member}}}", body.strip_suffix('}').unwrap())
}

#[test]
fn a_text_body_with_no_lane_is_interactive_and_a_lane_is_read_as_given() {
    for (route, body) in [
        (TextRoute::ChatCompletions, CHAT),
        (TextRoute::Completions, COMPLETION),
    ] {
        let got = |b: &str| small_edge().prepare(route, b.as_bytes(), 100, 100);
        assert_eq!(got(body).unwrap().request.lane, lane(0, None, None));
        assert_eq!(
            got(&with(body, r#""lane":null"#)).unwrap().request.lane,
            lane(0, None, None)
        );
        assert_eq!(
            got(&with(
                body,
                r#""lane":{"class":1,"agent":3,"workflow":18446744073709551615}"#
            ))
            .unwrap()
            .request
            .lane,
            lane(1, Some(3), Some(u64::MAX))
        );
        assert_eq!(
            got(&with(body, r#""lane":{"workflow":9}"#))
                .unwrap()
                .request
                .lane,
            lane(0, None, Some(9))
        );
        assert_eq!(
            got(&with(body, r#""lane":{"class":7,"agent":null}"#))
                .unwrap()
                .request
                .lane,
            lane(7, None, None)
        );
        for (member, want) in [
            (r#""lane":{"class":8}"#, "class=8, max=7"),
            (r#""lane":{"class":300}"#, "class=300, max=7"),
            (r#""lane":{"agent":0}"#, "agent 0 is not an id"),
            (r#""lane":{"workflow":0}"#, "workflow 0 is not an id"),
            (r#""lane":{"priority":1}"#, "unknown field `priority`"),
            (r#""lane":{"class":-1}"#, "integer `-1`"),
        ] {
            let e = got(&with(body, member)).unwrap_err();
            assert!(
                matches!(e, OmError::Invalid(_)) && e.to_string().contains(want),
                "{route:?} {member}: {e:?}"
            );
        }
    }
}

#[tokio::test]
async fn the_generate_route_submits_the_lane_defaults_to_interactive_and_refuses_a_class_by_name() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, ServerConfig::default()).await;
    let plain = r#"{"prompt_tokens":[1,2,3],"max_new_tokens":1}"#;
    for v in BOTH {
        for (body, want) in [
            (plain.to_string(), lane(0, None, None)),
            (
                with(plain, r#""lane":{"class":1,"agent":5,"workflow":6}"#),
                lane(1, Some(5), Some(6)),
            ),
            (with(plain, r#""lane":{"class":4}"#), lane(4, None, None)),
        ] {
            let mut script = tokens(&[7]);
            script.push(done(FinishReason::Length));
            let (status, _, bytes, request) =
                exchange(v, &srv, &mut rx, "/v1/generate", &body, script).await;
            assert_eq!(status, StatusCode::OK, "{v:?} {body}: {bytes:?}");
            assert_eq!(request.lane, want, "{v:?} {body}");
        }
        // Refused at the edge, by name, and never submitted.
        for (member, want) in [
            (r#""lane":{"class":8}"#, "class=8"),
            (r#""lane":{"agent":0}"#, "agent 0 is not an id"),
        ] {
            let (status, j) = answer(v, &srv, "/v1/generate", &with(plain, member)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{v:?} {member}: {j}");
            assert!(j.to_string().contains(want), "{v:?} {member}: {j}");
        }
        assert!(rx.try_recv().is_err(), "a refused lane is never submitted");
    }
    srv.shutdown().await.expect("serve result");
}

/// What is a picture, what a film and what neither; which tool message stands
/// for which call; and the limits, which what is exactly at them passes.
#[test]
fn parts_call_ids_and_exact_limits_are_read_as_stated() {
    use TextRoute::ChatCompletions as Chat;
    let said = |messages: &str| {
        let body = format!(r#"{{"messages":[{messages}],"temperature":0,"max_tokens":1}}"#);
        refusal(Chat, &body, 100, 100).to_string()
    };
    let part = |p: &str| said(&format!(r#"{{"role":"user","content":[{p}]}}"#));
    for (parts, kind) in [
        (r#"{"type":"image_url"}"#, "image"),
        (r#"{"image":"x"}"#, "image"),
        (r#"{"image_url":"x"}"#, "image"),
        (r#"{"type":"video"}"#, "video"),
        (r#"{"video":"x"}"#, "video"),
    ] {
        let e = part(parts);
        assert!(e.contains(&format!("feature={kind},")), "{parts}: {e}");
    }
    let neither = part(r#"{"text":"x"}"#);
    assert!(neither.contains("is not text, image or video"), "{neither}");
    let calls = r#"{"role":"assistant","content":null,"tool_calls":[
        {"id":"a","function":{"name":"f","arguments":"{}"}},
        {"id":"b","function":{"name":"f","arguments":"{}"}}]}"#;
    let answers = |one: &str, two: &str| {
        said(&format!(
            r#"{calls},{{"role":"tool","content":"r","tool_call_id":"{one}"}},{{"role":"tool","content":"r","tool_call_id":"{two}"}}"#
        ))
    };
    let in_order = answers("a", "b");
    assert!(!in_order.contains("tool_call_id"), "{in_order}");
    for swapped in [answers("b", "a"), answers("a", "a")] {
        assert!(swapped.contains("tool_call_id"), "{swapped}");
    }
    let stray = said(r#"{"role":"user","content":"x","tool_call_id":"a"}"#);
    assert!(stray.contains("not a tool's"), "{stray}");

    let ask = br#"{"messages":[{"role":"user","content":"ab"}],"temperature":0,"max_tokens":3}"#;
    let edge = small_edge();
    let n = edge
        .prepare(Chat, ask, 100, 100)
        .unwrap()
        .request
        .prompt_tokens
        .len();
    let taken = edge.prepare(Chat, ask, n, 3).unwrap();
    assert_eq!(taken.request.stop_tokens, edge.stop_tokens());
    assert!(!edge.stop_tokens().is_empty());
    assert!(edge.prepare(Chat, ask, n - 1, 3).is_err());
    assert!(edge.prepare(Chat, ask, n, 2).is_err());
}
