//! The text routes up to the engine hole (ONE_MIND.md section 3.4.6; packet
//! P2-31).
//!
//! The tests that use a small hand-checkable tokenizer and template always run
//! (every byte is a piece, "ab" is 256, "abc" is 257, "<x>" is the added token
//! 259; each turn opens with `<x>`). The tests that use the real Qwen3.5-0.8B
//! files are marked ignored: set `OM_TOKENIZER_DIR` to a folder holding
//! `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` (branch
//! `fixtures/qwen35-tokenizer`) and run
//! `cargo test -p om-server --test text_routes -- --include-ignored`. With the
//! variable unset they fail with that instruction.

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
use om_server::{serve, EngineHandle, ServerConfig, TextEdge, TextRoute};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

type HttpClient = Client<HttpConnector, Full<Bytes>>;

const WAIT: Duration = Duration::from_secs(10);

struct Running {
    addr: SocketAddr,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<std::io::Result<()>>,
}

impl Running {
    async fn shutdown(mut self) {
        let _ = self.stop.take().expect("shutdown once").send(());
        tokio::time::timeout(WAIT, self.task)
            .await
            .expect("serve returns after shutdown")
            .expect("serve task")
            .expect("serve result");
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

fn post(addr: SocketAddr, path: &str, body: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method(Method::POST)
        .uri(format!("http://{addr}{path}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap()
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

const CHAT: &str = r#"{"messages":[{"role":"system","content":" ab "},{"role":"user","content":"abc"}],"max_tokens":4}"#;
const COMPLETION: &str = r#"{"prompt":"abab","max_tokens":4}"#;

#[test]
fn a_chat_body_becomes_these_ids_the_stop_set_and_the_token_limit() {
    let got = small_edge()
        .prepare(TextRoute::ChatCompletions, CHAT.as_bytes(), 100, 100)
        .unwrap();
    // "<x>s:ab;" "<x>u:abc;" and the generation prompt "<x>a:".
    assert_eq!(
        got.prompt_tokens,
        [259, 115, 58, 256, 59, 259, 117, 58, 257, 59, 259, 97, 58]
    );
    assert_eq!(got.max_new_tokens, 4);
    assert_eq!(got.stop_tokens, [259]);
}

#[test]
fn a_completion_body_becomes_the_ids_of_its_prompt_with_no_template() {
    let got = small_edge()
        .prepare(TextRoute::Completions, COMPLETION.as_bytes(), 100, 100)
        .unwrap();
    assert_eq!(got.prompt_tokens, [256, 256]);
    assert_eq!(got.max_new_tokens, 4);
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
            r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":1,"tools":[{"type":"function"}]}"#,
            100,
            100
        ),
        unbuilt("a tool list", "feature=tools, tools=1")
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":1,"enable_thinking":false}"#,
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
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"u"}}]}],"max_tokens":1}"#,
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
            r#"{"messages":[{"role":"user","content":"ab"},{"role":"assistant","content":null,"tool_calls":[{"id":"c"}]}],"max_tokens":1}"#,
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
            r#"{"messages":[{"role":"user","content":"ab"},{"role":"tool","content":"r"}],"max_tokens":1}"#,
            100,
            100
        ),
        unbuilt("tool result messages", "feature=tool_role, message=1")
    );
    let stream = OmError::Refused(
        "text routes: streamed replies are not built (hole=H-TOKENIZER-01, feature=stream)".into(),
    );
    assert_eq!(
        refusal(
            Comp,
            r#"{"prompt":"ab","max_tokens":1,"stream":true}"#,
            100,
            100
        ),
        stream
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":1,"stream":true}"#,
            100,
            100
        ),
        stream
    );
    assert_eq!(
        refusal(
            Chat,
            r#"{"messages":[{"role":"developer","content":"ab"}],"max_tokens":1}"#,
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
            r#"{"messages":[{"role":"user","content":[{"type":"audio"}]}],"max_tokens":1}"#,
            100,
            100
        ),
        OmError::Invalid("a content part is not text, image or video (message=0, part=0)".into())
    );
    assert_eq!(
        refusal(Chat, r#"{"messages":[],"max_tokens":1}"#, 100, 100),
        OmError::Invalid("chat has no messages (messages=0)".into())
    );
    assert_eq!(
        refusal(Comp, r#"{"prompt":"","max_tokens":1}"#, 100, 100),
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
        refusal(Comp, r#"{"prompt":"ab","max_tokens":0}"#, 100, 100),
        OmError::Invalid("max_tokens is 0; it must be between 1 and 100".into())
    );
    let unknown = refusal(
        Comp,
        r#"{"prompt":"ab","max_tokens":1,"temperature":0.5}"#,
        100,
        100,
    );
    assert_eq!(
        unknown,
        OmError::Invalid(
            "body is not a valid text request: unknown field `temperature`, expected one of `prompt`, `max_tokens`, `stream` at line 1 column 43"
                .into()
        )
    );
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
    srv.shutdown().await;
}

#[tokio::test]
async fn a_request_refused_by_the_renderer_gets_422_with_the_feature_and_never_reaches_the_engine_hole(
) {
    let srv = start(EngineHandle::unlinked(), cfg_with(small_edge())).await;
    let body = r#"{"messages":[{"role":"user","content":"ab"}],"max_tokens":1,"tools":[{"type":"function"}]}"#;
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
        r#"{"messages":[{"role":"developer","content":"ab"}],"max_tokens":1}"#,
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
    srv.shutdown().await;
}

#[tokio::test]
async fn with_an_engine_linked_the_reply_is_refused_by_name_and_nothing_is_submitted() {
    let (engine, mut rx) = EngineHandle::channel(4);
    let srv = start(engine, cfg_with(small_edge())).await;
    let (status, json) = answer(Version::HTTP_11, &srv, "/v1/completions", COMPLETION).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(
        json,
        serde_json::json!({"error": {
            "code": "refused",
            "message": "text routes: the reply from a linked engine is not built (hole=H-TOKENIZER-01, feature=text_reply)"
        }})
    );
    assert_eq!(
        rx.try_recv().unwrap_err(),
        tokio::sync::mpsc::error::TryRecvError::Empty,
        "no submission reached the engine"
    );
    srv.shutdown().await;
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
    let body = r#"{"messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Hello"}],"max_tokens":8}"#;
    let got = edge
        .prepare(TextRoute::ChatCompletions, body.as_bytes(), 1000, 100)
        .unwrap();
    assert_eq!(
        got.prompt_tokens,
        reference_ids("b04-system-and-user-generation-prompt")
    );
    assert_eq!(
        got.stop_tokens,
        [248_046],
        "<|im_end|>, the eos of the checkpoint"
    );
    // Conversation t19: reasoning on one side of the last user query and not the other.
    let body = r#"{"messages":[{"role":"user","content":"q1"},{"role":"assistant","content":"<think>\nr1\n</think>\n\na1"},{"role":"user","content":"q2"},{"role":"assistant","content":"<think>\nr2\n</think>\n\na2"}],"max_tokens":8}"#;
    let got = edge
        .prepare(TextRoute::ChatCompletions, body.as_bytes(), 1000, 100)
        .unwrap();
    assert_eq!(
        got.prompt_tokens,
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
            r#"{"prompt":"Hello, world!","max_tokens":4}"#,
        ),
        (
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"Hello"}],"max_tokens":4}"#,
        ),
    ] {
        let (status, json) = answer(Version::HTTP_11, &srv, path, body).await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{path}");
        assert_eq!(json["error"]["hole"], "H-ENGINE-01", "{path}");
    }
    srv.shutdown().await;
}
