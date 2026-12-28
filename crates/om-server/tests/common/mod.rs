//! Fixtures shared by the reference-backend tests: a tiny checkpoint folder on
//! disk (a real `config.json` and a real safetensors file, read back by
//! `om_discover`), a small byte-level vocabulary, the chat template the build
//! knows, and the running pieces (the reference backend and the listener on a
//! loopback port).
//!
//! What is real here: the folder is read by the same code a real checkpoint is,
//! the identity is attached by the same function, the engine is the CPU
//! reference executor. What is not: the weight file holds a few bytes, because
//! the reference executor loads no weights, and the vocabulary has 260 ids,
//! because the reference executor refuses more than 4,096. Nothing here is a
//! trained model, and no test says it is.
//!
//! Provenance: written in this repository (first added in commit b675f42,
//! 2026-12-13, "om-server: tests for the reference engine backend").
#![allow(dead_code)]

pub mod h2raw;
pub mod process;
pub mod serve;
pub mod tls;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode, Version};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use om_discover::discover;
use om_drive::EngineSpec;
use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SpanKind, SplitPattern,
    Template, TemplateParts, TurnLayout, TurnPiece, Vocabulary, VocabularyParts,
};
use om_server::backend::Backend;
use om_server::engine::Asked;
use om_server::reference::{attach, start as start_reference, ReferenceConfig};
use om_server::{serve, EngineHandle, Event, GenerateRequest, ServerConfig, TextEdge};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

pub type HttpClient = Client<HttpConnector, Full<Bytes>>;

pub const WAIT: Duration = Duration::from_secs(20);

/// A directory under cargo's scratch space, removed when dropped.
pub struct Dir(pub PathBuf);

impl Dir {
    /// Makes the folder and, on Unix, sets it to mode 0700 whatever the
    /// umask is (fourth review, finding S4-2). Tests put a record folder, a
    /// folder of restore points or a log inside it, and the rule for
    /// private folders refuses what stands under a directory that every
    /// account may write. Under umask 000 a folder made at the umask is
    /// such a directory, and those tests failed for their own folder, not
    /// for what they test. Set here once, for every test program.
    pub fn new(name: &str) -> Dir {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-server-{name}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
        Dir(path)
    }

    pub fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The file of a gate's principals: a role, a name and a token each.
pub fn principals_text(all: &[(&str, &str, &str)]) -> String {
    let mut text = format!("{}\n", om_gate::FILE_HEADER);
    for (role, name, token) in all {
        let digest = om_gate::CredentialDigest::of(token.as_bytes()).digest();
        text += &format!("{role} {name} {digest}\n");
    }
    text
}

/// One operator, called `ci`, who holds `token`.
pub fn one_principal(token: &str) -> om_gate::Principals {
    let text = principals_text(&[("operator", "ci", token)]);
    om_gate::Principals::parse(text.as_bytes()).unwrap()
}

/// That file at `path`, this account's own.
pub fn principals_file(path: &Path, all: &[(&str, &str, &str)]) -> PathBuf {
    use std::io::Write;
    let mut out = om_private::new_own(path).unwrap();
    out.write_all(principals_text(all).as_bytes()).unwrap();
    path.to_path_buf()
}

/// `config.json` of a small dense model: three full-attention layers, hidden
/// size 32, `vocab` ids. The reference executor takes its shape from this.
pub fn config_json(vocab: u32, layers: u32) -> String {
    serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 32,
        "num_hidden_layers": layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "vocab_size": vocab,
        "intermediate_size": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": true,
        "torch_dtype": "float32",
        "max_position_embeddings": 4096
    })
    .to_string()
}

/// A weight file in the safetensors layout holding one F32 matrix of 16 bytes.
/// It is a case of the format, not a checkpoint.
pub fn weight_file() -> Vec<u8> {
    let header =
        r#"{"model.embed_tokens.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend((0..16u8).map(|i| i.wrapping_mul(7).wrapping_add(1)));
    out
}

/// A checkpoint folder: `config.json` and one weight file.
pub fn checkpoint(name: &str, vocab: u32) -> Dir {
    let dir = Dir::new(name);
    std::fs::write(dir.file("config.json"), config_json(vocab, 3)).unwrap();
    std::fs::write(dir.file("model.safetensors"), weight_file()).unwrap();
    dir
}

/// Byte-level vocabulary: every byte is a piece, "ab" 256, "abc" 257, "aa"
/// 258, and "<x>" is the special token 259, the end of sequence.
pub fn vocabulary() -> Vocabulary {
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
    let digest = om_discover::vocab_digest(&parts);
    Vocabulary::new(parts, digest).unwrap()
}

/// A chat template small enough to check by hand: every turn opens with the
/// added token `<x>`. (The real template's typed form needs the real
/// tokenizer's added tokens; the ignored tests use that one.)
pub fn template() -> Template {
    Template::new(template_parts()).unwrap()
}

/// The parts of [`template`].
pub fn template_parts() -> TemplateParts {
    let lit = |s: &str| TurnPiece::Literal(s.into());
    let turn = |kind, head: &str| TurnLayout {
        kind,
        pieces: vec![lit(head), TurnPiece::Content, lit(";")],
    };
    TemplateParts {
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
    }
}

/// [`template`] with a tool layout of short marks, so a request that offers
/// tools renders (packet SYS-1: the recorded sessions are agentic). Every
/// turn still starts at the added token `<x>`.
pub fn tool_template() -> Template {
    let mut parts = template_parts();
    parts.source_digest = [2; 32];
    // As the real template does, the reply after the last query opens with
    // the generation prompt's own marks, so a conversation with its reply
    // extends the prompt that asked for it.
    parts.assistant_after_query.pieces[0] = TurnPiece::Literal("<x>a:".into());
    parts.tools = Some(om_ir::text::ToolLayout {
        schema_open: "<x>[t".into(),
        schema_item: "|".into(),
        schema_close: "t]".into(),
        schema_system: "s".into(),
        schema_end: ";".into(),
        call_open: "<x>[c".into(),
        call_name_end: ":".into(),
        argument_open: "(".into(),
        argument_name_end: "=".into(),
        argument_close: ")".into(),
        call_close: "c]".into(),
        call_after_text: " ".into(),
        call_between: ",".into(),
        result_header: "<x>r".into(),
        result_lead: ":".into(),
        result_open: "<x>[r".into(),
        result_close: "r]".into(),
        result_end: ";".into(),
    });
    Template::new(parts).unwrap()
}

/// The text edge over the small vocabulary: ids of the prompt, the stop token.
pub fn text_edge() -> Arc<TextEdge> {
    let vocab = vocabulary();
    Arc::new(TextEdge::new(
        om_transduce::compile(&vocab).unwrap(),
        template(),
        vec![259],
    ))
}

/// The identity and engine spec of a checkpoint folder under the small
/// vocabulary and the known template.
pub fn attached(dir: &Dir) -> (om_core::Identity, EngineSpec) {
    attach(discover(&dir.0).unwrap(), &vocabulary(), &template())
        .unwrap_or_else(|e| panic!("attach: {e}"))
}

/// `verify_run` as `verify-run --engine reference` makes it of a run the
/// server wrote: under the attached part of the activation computed now.
pub fn verify(
    dir: &Path,
    digest: om_ir::digest::Digest32,
    spec: &EngineSpec,
) -> Result<om_drive::Verified, om_ir::OmError> {
    om_drive::verify_run(
        dir,
        digest,
        spec,
        Some(&om_server::reference::attached_entries()?),
    )
}

/// A running reference-backed server on a loopback port.
pub struct Running {
    pub addr: SocketAddr,
    pub backend: Option<Backend>,
    pub identity: om_core::Identity,
    pub spec: EngineSpec,
    pub run_dir: Dir,
    stop: Option<oneshot::Sender<()>>,
    task: JoinHandle<std::io::Result<()>>,
    pub checkpoint: Dir,
}

pub struct Options {
    pub reference: ReferenceConfig,
    pub server: ServerConfig,
    pub tokenizer: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            reference: ReferenceConfig::default(),
            server: ServerConfig {
                drain_timeout: WAIT,
                ..ServerConfig::default()
            },
            tokenizer: true,
        }
    }
}

pub async fn start(name: &str, opts: Options) -> Running {
    start_on(name, checkpoint(name, 260), opts).await
}

/// A checkpoint folder of a model with recurrent layers, small enough for the
/// reference executor: three gated-delta layers and one of attention, in the
/// `qwen3_5` layout `om-discover` reads. A case of the format, not a model.
pub fn hybrid_checkpoint(name: &str) -> Dir {
    let dir = Dir::new(name);
    let config = serde_json::json!({
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "torch_dtype": "float32",
        "text_config": {
            "model_type": "qwen3_5_text",
            "num_hidden_layers": 4,
            "hidden_size": 32,
            "intermediate_size": 64,
            "vocab_size": 260,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "partial_rotary_factor": 0.25,
            "layer_types": [
                "linear_attention", "linear_attention", "linear_attention", "full_attention"
            ],
            "full_attention_interval": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "torch_dtype": "float32",
            "rope_parameters": {
                "mrope_interleaved": true,
                "mrope_section": [1, 0, 0],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
                "type": "default"
            },
            "max_position_embeddings": 4096
        }
    });
    std::fs::write(dir.file("config.json"), config.to_string()).unwrap();
    std::fs::write(dir.file("model.safetensors"), weight_file()).unwrap();
    dir
}

/// [`start`] on a checkpoint folder of the caller's.
pub async fn start_on(name: &str, checkpoint: Dir, mut opts: Options) -> Running {
    let (identity, spec) = attached(&checkpoint);
    let run_dir = Dir::new(&format!("{name}-run"));
    // The record is written once into a directory that is new.
    std::fs::remove_dir_all(&run_dir.0).unwrap();
    let (backend, engine) =
        start_reference(identity.clone(), spec.clone(), opts.reference, &run_dir.0)
            .unwrap_or_else(|e| panic!("start: {e}"));
    if opts.tokenizer {
        opts.server.text = Some(text_edge());
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (stop, stopped) = oneshot::channel::<()>();
    let task = tokio::spawn(serve(listener, engine, opts.server, async move {
        let _ = stopped.await;
    }));
    Running {
        addr,
        backend: Some(backend),
        identity,
        spec,
        run_dir,
        stop: Some(stop),
        task,
        checkpoint,
    }
}

impl Running {
    /// Stops the listener (open responses finish), then the backend in drain
    /// mode, and returns what the backend wrote.
    pub async fn shutdown(self) -> (om_drive::ShutdownEnd, Dir, EngineSpec) {
        let (end, run_dir, spec, _checkpoint) = self.shutdown_keeping_the_checkpoint().await;
        (end, run_dir, spec)
    }

    /// As [`Running::shutdown`], also handing back the checkpoint folder the
    /// run stands for (it is removed when the returned value is dropped).
    pub async fn shutdown_keeping_the_checkpoint(
        mut self,
    ) -> (om_drive::ShutdownEnd, Dir, EngineSpec, Dir) {
        self.stop_listener().await;
        let end = self
            .backend
            .take()
            .expect("the backend is still running")
            .shutdown()
            .await
            .expect("backend shutdown");
        (end, self.run_dir, self.spec, self.checkpoint)
    }

    /// Stops the listener and waits for open responses to finish.
    pub async fn stop_listener(&mut self) {
        let _ = self.stop.take().expect("stop once").send(());
        let task = std::mem::replace(&mut self.task, tokio::spawn(async { Ok(()) }));
        tokio::time::timeout(WAIT, task)
            .await
            .expect("serve returns after shutdown")
            .expect("serve task")
            .expect("serve result");
    }
}

pub fn client(version: Version) -> HttpClient {
    let mut b = Client::builder(TokioExecutor::new());
    if version == Version::HTTP_2 {
        b.http2_only(true);
    }
    b.pool_max_idle_per_host(0).build_http()
}

pub fn get(addr: SocketAddr, path: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method(Method::GET)
        .uri(format!("http://{addr}{path}"))
        .body(Full::default())
        .unwrap()
}

pub fn post(addr: SocketAddr, path: &str, body: &str) -> Request<Full<Bytes>> {
    Request::builder()
        .method(Method::POST)
        .uri(format!("http://{addr}{path}"))
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap()
}

/// What one answer looked like: status, headers and the body bytes.
pub struct Answer {
    pub status: StatusCode,
    pub headers: hyper::HeaderMap,
    pub body: Bytes,
}

impl Answer {
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_slice(&self.body)
            .unwrap_or_else(|e| panic!("not JSON ({e}): {:?}", self.body))
    }

    pub fn header(&self, name: &str) -> &str {
        self.headers
            .get(name)
            .unwrap_or_else(|| panic!("no header {name}"))
            .to_str()
            .unwrap()
    }
}

pub async fn send(v: Version, req: Request<Full<Bytes>>) -> Answer {
    let resp = tokio::time::timeout(WAIT, client(v).request(req))
        .await
        .expect("an answer arrives")
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = tokio::time::timeout(WAIT, resp.into_body().collect())
        .await
        .expect("the body arrives")
        .unwrap()
        .to_bytes();
    Answer {
        status,
        headers,
        body,
    }
}

pub async fn post_json(v: Version, addr: SocketAddr, path: &str, body: &str) -> Answer {
    send(v, post(addr, path, body)).await
}

pub const BOTH: [Version; 2] = [Version::HTTP_11, Version::HTTP_2];

/// Parse a complete SSE body into (event name, data JSON) pairs.
pub fn parse_sse(body: &[u8]) -> Vec<(String, serde_json::Value)> {
    let text = std::str::from_utf8(body).unwrap();
    text.split("\n\n")
        // A line that starts with a colon is a comment: a stream that has
        // nothing to send says one now and then.
        .filter(|chunk| !chunk.is_empty() && !chunk.starts_with(':'))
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

pub fn streamed_tokens(events: &[(String, serde_json::Value)]) -> Vec<u32> {
    events
        .iter()
        .filter(|(n, _)| n == "token")
        .flat_map(|(_, d)| {
            d["t"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| t.as_u64().unwrap() as u32)
                .collect::<Vec<_>>()
        })
        .collect()
}

pub fn tokens_of(j: &serde_json::Value) -> Vec<u32> {
    j["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_u64().unwrap() as u32)
        .collect()
}

// ---------------------------------------------------------------- the oracle

use om_drive::{DriveConfig, Driver, Outcome};
use om_sched::types::{Request as SchedRequest, RequestSampling};

/// What the scheduler driver, run by itself with no server and no threads,
/// makes of one request on this model and pool: the tokens and why it ended.
/// The reference executor is deterministic, so a request through the server
/// must give these tokens; this is the check that the server added nothing and
/// dropped nothing.
pub fn oracle(
    spec: &EngineSpec,
    identity: &om_core::Identity,
    cfg: &ReferenceConfig,
    prompt: &[u32],
    max_new: u32,
    stop: &[u32],
) -> (Vec<u32>, om_sched::FinishReason) {
    let drive = DriveConfig {
        sched: om_server::reference::scheduler_config(spec, cfg),
        regulator: om_drive::regulator_policy(
            om_regulator::ir::regulator::Mode::Shadow,
            cfg.max_running,
            om_drive::unit_weights().unwrap(),
        )
        .unwrap(),
        ms_per_tick: 1,
        pipeline_depth: 1,
        length_history: om_drive::LengthHistory::Withheld,
        sched_policy: om_drive::SchedPolicy::FcfsLazyLru,
        step_cost: om_drive::StepCost::Reported,
        width_seeds: None,
        activation: None,
    };
    let mut d = Driver::open(drive, spec, identity.clone()).unwrap();
    d.submit(SchedRequest {
        id: 1,
        prompt: prompt.to_vec(),
        max_new_tokens: max_new,
        sampling: RequestSampling::Greedy,
        stop_tokens: stop.to_vec(),
        cache_salt: identity.digest().0.to_vec(),
        deadline: None,
        lane: om_sched::types::Lane::interactive(),
    })
    .unwrap();
    d.run_until_idle().unwrap();
    let ended = d.take_ended();
    assert_eq!(ended.len(), 1);
    match &ended[0].outcome {
        Outcome::Completed(c) => (c.tokens.clone(), c.reason),
        other => panic!("the oracle's request did not complete: {other:?}"),
    }
}

/// Deterministic prompt tokens (inputs to the engine, not results).
pub fn prompt(seed: u32, len: u32) -> Vec<u32> {
    (0..len).map(|i| (i * 37 + seed * 11 + 5) % 256).collect()
}

pub fn generate_body(prompt: &[u32], max_new: u32, stream: bool) -> String {
    serde_json::json!({"prompt_tokens": prompt, "max_new_tokens": max_new, "stream": stream})
        .to_string()
}

// ------------------------------------------- a tiny tokenizer folder (ignored tests)

/// GPT-2's byte-to-character table: the characters a byte-level vocabulary
/// spells its 256 single-byte pieces with.
fn byte_alphabet() -> Vec<char> {
    let keep: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut next = 0;
    (0..=255u32)
        .map(|b| {
            if keep.contains(&b) {
                char::from_u32(b).unwrap()
            } else {
                next += 1;
                char::from_u32(255 + next).unwrap()
            }
        })
        .collect()
}

/// A checkpoint folder whose tokenizer is the real Qwen3.5 files cut down to
/// the 256 byte pieces and the real added tokens (renumbered after them), so
/// that the whole folder is read by the same code a real one is while its
/// vocabulary stays under the reference executor's limit. `real` is the folder
/// `OM_TOKENIZER_DIR` names; its chat template and normalizer, pre-tokenizer
/// and added tokens are used as they are. Returns the folder and the number of
/// ids the cut vocabulary has.
pub fn tiny_qwen_folder(name: &str, real: &Path) -> (Dir, u32) {
    let dir = Dir::new(name);
    let mut t: serde_json::Value =
        serde_json::from_slice(&std::fs::read(real.join("tokenizer.json")).unwrap()).unwrap();
    let vocab: serde_json::Map<String, serde_json::Value> = byte_alphabet()
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c.to_string(), serde_json::json!(i)))
        .collect();
    t["model"]["vocab"] = serde_json::Value::Object(vocab);
    t["model"]["merges"] = serde_json::json!([]);
    let added = t["added_tokens"].as_array_mut().unwrap();
    for (i, a) in added.iter_mut().enumerate() {
        a["id"] = serde_json::json!(256 + i);
    }
    let ids = 256 + added.len() as u32;
    std::fs::write(dir.file("tokenizer.json"), t.to_string()).unwrap();
    for f in ["tokenizer_config.json", "chat_template.jinja"] {
        std::fs::copy(real.join(f), dir.file(f)).unwrap();
    }
    std::fs::write(dir.file("config.json"), config_json(ids, 3)).unwrap();
    std::fs::write(dir.file("model.safetensors"), weight_file()).unwrap();
    (dir, ids)
}

/// `n` tokens of the committed PR-MLX-3 text `held-c.u32`.
pub fn passage(at: usize, n: usize) -> Vec<u32> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../evidence/m1/mlx3/held-out/held-c.u32");
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    raw.as_chunks::<4>().0[at..at + n]
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

/// Hands `engine` a request as a server with no gate does, with no HTTP body
/// behind it: for a test of the engine side alone.
pub fn submit(
    engine: &EngineHandle,
    request: GenerateRequest,
    event_buffer: usize,
) -> Result<(u64, tokio::sync::mpsc::Receiver<Event>), om_ir::OmError> {
    let asked = Asked {
        body: om_ir::digest::Digest32::ZERO,
        gated: om_server::edge_log::Gated::NoGate,
    };
    engine
        .try_submit_body(request, event_buffer, asked)
        .map(|(id, events, _)| (id, events))
}
