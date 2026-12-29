//! The text routes: `POST /v1/completions` and `POST /v1/chat/completions`,
//! the request half (ONE_MIND.md section 3.4.6; packet P2-31). The reply half
//! is the private module `reply`.
//!
//! Provenance: written in this repository (packet P2-31, ONE_MIND.md §3.4.6).
//! No source file is carried.
//!
//! JSON is read here, once, into typed values (one private body type per route and
//! [`om_ir::text::ChatRequest`]); the compiled transducer program and the
//! typed template then make ids and spans, and what reaches the engine is a
//! [`GenerateRequest`] of ids. Nothing past this module sees the JSON.
//!
//! What is not built is refused, never made up:
//!
//! - a server started without `--tokenizer-dir` has no tokenizer, and the text
//!   routes answer `H-TOKENIZER-01`;
//! - every body field this module does not read is refused by serde (400), and
//!   what the chat template does not carry is refused by name by the renderer
//!   (422, `feature=` in the message). The fields read are `prompt` (one
//!   string) or `messages`, `max_tokens`, `stream`, `stream_options` (with
//!   `include_usage` and nothing else, and only beside `"stream": true`),
//!   `model`, `temperature`, `top_p`, `seed` and `n`, plus what the chat
//!   renderer reads. Fields that ordinary OpenAI clients send and this server
//!   refuses include `max_completion_tokens`, `stop`, `user`,
//!   `frequency_penalty`, `presence_penalty`, `logprobs` and
//!   `response_format`; so is a `prompt` given as an array and a `stream` of
//!   `null`;
//! - an engine that is not linked answers `H-ENGINE-01`;
//! - decoding is greedy. `temperature` must be given and must be 0. Any other
//!   value is refused by name (422, `feature=temperature`), because a sampled
//!   reply is not built; so is a body without it, because the interface's
//!   default is 1, a sampled reply, and answering that with a greedy one
//!   would be a silent change of what the client asked for. `n` must be 1.
//!   `top_p` is checked to be above 0 and at most 1, and `seed` to be an
//!   unsigned 64-bit number; neither changes anything: a greedy choice has no
//!   random part and no tail to cut;
//! - tools are read since packet A-1: `tools`, an assistant message's
//!   `tool_calls` and a tool message's `tool_call_id` (`tools.rs` states the
//!   rules), in a stream too (the module `reply` says when a call is sent).
//!   `tool_choice` is not read, so it is refused like every other unread
//!   field;
//! - `model`, when given, must be the name the server serves (the final
//!   component of `--tokenizer-dir`), or the request is invalid (400).
//!
//! `max_tokens` has no default: a request without it is invalid.
//!
//! # The lane (packet SC-3)
//!
//! Every generation body (`/v1/generate` and both text routes) may carry a
//! `lane` object, which is not an OpenAI member:
//!
//! ```text
//! "lane": {"class": 1, "agent": 7, "workflow": 42}
//! ```
//!
//! `class` is a priority rank from 0 to 7, lower more urgent: 0 is
//! interactive (a person waits on the reply), 1 background (a sub-agent);
//! 2 to 7 are accepted and unnamed. A class above 7 is refused by name (400).
//! `agent` and `workflow` are unsigned 64-bit ids; an absent or `null` member
//! means none, and 0 is refused, because it is not an id. Every member is
//! optional, and a body with no `lane` (or `"lane": null`) is interactive
//! with no agent and no workflow: an ordinary client is a person waiting.
//! Other members inside `lane` are refused. The lane is recorded with the
//! submit in the scheduler's input log. Of the scheduler policies, `fcfs-lane`
//! and `fcfs-lane+width` (`--sched-policy`) schedule by its class; the default
//! `fcfs-lazy-lru` does not. A relay (`om-server relay`) reads it by the same
//! rules and does not forward it.

use std::path::Path;

use om_ir::lane::{Lane, LaneClass};
use om_ir::text::{
    ChatMessage, ChatRequest, Content, ContentPart, Role, Template, TemplateParts, TokenId,
    TurnLayout, TurnPiece,
};
use om_ir::OmError;
use om_transduce::{compile, TransducerProgram};
use serde::Deserialize;
use serde_json::Value;

use crate::engine::GenerateRequest;
use crate::tools::{earlier_call, offered, Json, Offered};

/// A text request after its body is read: the ids for the engine, and how the
/// reply is to be written.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Prepared {
    pub route: TextRoute,
    pub request: GenerateRequest,
    /// Whether the reply is an event stream.
    pub stream: bool,
    /// The `model` of the body, when it gave one (already checked against the
    /// served name when the server has one).
    pub model: Option<String>,
    /// The tools the body offered: the reply is read for calls when there are
    /// any.
    pub(crate) tools: Vec<Offered>,
    /// `stream_options.include_usage`: the counts ride on a chunk of their
    /// own.
    pub(crate) usage_chunk: bool,
}

/// `stream_options`, which only a body that asks for a stream may carry.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}

fn usage_chunk(stream: bool, options: Option<StreamOptions>) -> Result<bool, OmError> {
    match options {
        Some(_) if !stream => Err(OmError::Invalid(
            "stream_options is given and stream is not true".into(),
        )),
        Some(o) => Ok(o.include_usage),
        None => Ok(false),
    }
}

/// Packet SYS-1. A recorded exchange in token space ([`TextEdge::forced_reply`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForcedReply {
    pub prompt: Vec<TokenId>,
    pub spans: Vec<om_ir::text::Span>,
    pub reply: Vec<TokenId>,
}

/// The assistant message of a recorded reply as a request carries it: its
/// role, content, reasoning and calls, and nothing else the upstream added.
fn assistant_turn(m: &Value) -> Result<Value, OmError> {
    let o = m
        .as_object()
        .ok_or_else(|| OmError::Invalid("the recorded reply message is not an object".into()))?;
    let mut out = serde_json::Map::new();
    out.insert("role".into(), Value::String("assistant".into()));
    out.insert(
        "content".into(),
        o.get("content").cloned().unwrap_or(Value::Null),
    );
    if let Some(r) = o.get("reasoning_content").filter(|r| r.is_string()) {
        out.insert("reasoning_content".into(), r.clone());
    }
    if let Some(calls) = o.get("tool_calls").and_then(Value::as_array) {
        let mut kept = Vec::with_capacity(calls.len());
        for c in calls {
            let mut call = serde_json::Map::new();
            for k in ["id", "type", "function"] {
                if let Some(v) = c.get(k) {
                    call.insert(k.into(), v.clone());
                }
            }
            if let Some(Value::Object(f)) = call.get_mut("function") {
                f.retain(|k, _| k == "name" || k == "arguments");
            }
            kept.push(Value::Object(call));
        }
        out.insert("tool_calls".into(), Value::Array(kept));
    }
    Ok(Value::Object(out))
}

/// Which of the two routes a body came in on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextRoute {
    Completions,
    ChatCompletions,
}

/// A tokenizer and a chat template loaded for the process, once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextEdge {
    program: TransducerProgram,
    template: Template,
    /// What stops generation: the checkpoint's stated end-of-sequence id.
    stop_tokens: Vec<TokenId>,
    /// The name this checkpoint is served under, when it has one.
    name: Option<String>,
}

impl TextEdge {
    /// Reads the checkpoint's tokenizer files and chat template. Every
    /// refusal of `om-discover` and of the compiler passes through unchanged.
    pub fn load(dir: &Path) -> Result<Self, OmError> {
        let vocabulary = om_discover::vocabulary(dir)?;
        let template = om_discover::template(dir)?;
        Ok(Self {
            stop_tokens: vocabulary.eos().into_iter().collect(),
            program: compile(&vocabulary)?,
            template,
            name: dir.file_name().and_then(|n| n.to_str()).map(str::to_string),
        })
    }

    /// An edge from parts already built.
    pub fn new(program: TransducerProgram, template: Template, stop_tokens: Vec<TokenId>) -> Self {
        Self {
            program,
            template,
            stop_tokens,
            name: None,
        }
    }

    /// The same edge, served under `name`.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// The name requests may ask for in `model`, and the one replies carry.
    /// [`TextEdge::load`] takes it from the final component of the folder.
    pub fn model_name(&self) -> Option<&str> {
        self.name.as_deref()
    }

    pub fn program(&self) -> &TransducerProgram {
        &self.program
    }

    /// Turns a request body into the request the engine takes, or the
    /// refusal. `max_prompt_tokens` and `max_new_tokens` are the limits of the
    /// listener, as for `/v1/generate`.
    pub fn prepare(
        &self,
        route: TextRoute,
        body: &[u8],
        max_prompt_tokens: usize,
        max_new_tokens: u32,
    ) -> Result<Prepared, OmError> {
        let (ids, spans, max_tokens, stream, usage_chunk, model, tools, lane) = match route {
            TextRoute::Completions => {
                let b: CompletionBody = parse(body)?;
                self.check_options(b.model.as_deref(), b.temperature, b.top_p, b.n)?;
                let lane = lane_of(b.lane)?;
                let usage = usage_chunk(b.stream, b.stream_options)?;
                let run = self.program.render_plain(b.prompt.as_bytes(), b"")?;
                (
                    run.ids,
                    run.spans,
                    b.max_tokens,
                    b.stream,
                    usage,
                    b.model,
                    Vec::new(),
                    lane,
                )
            }
            TextRoute::ChatCompletions => {
                let mut b: ChatBody = parse(body)?;
                self.check_options(b.model.as_deref(), b.temperature, b.top_p, b.n)?;
                let lane = lane_of(b.lane.take())?;
                let usage = usage_chunk(b.stream, b.stream_options.take())?;
                let (request, tools) = b.to_request()?;
                let run = self.program.render_chat(&self.template, &request, b"")?;
                (
                    run.ids,
                    run.spans,
                    b.max_tokens,
                    b.stream,
                    usage,
                    b.model,
                    tools,
                    lane,
                )
            }
        };
        if ids.is_empty() {
            return Err(OmError::Invalid("the prompt has no tokens".into()));
        }
        if ids.len() > max_prompt_tokens {
            return Err(OmError::Invalid(format!(
                "the prompt has {} tokens; the limit is {max_prompt_tokens}",
                ids.len()
            )));
        }
        if max_tokens == 0 || max_tokens > max_new_tokens {
            return Err(OmError::Invalid(format!(
                "max_tokens is {max_tokens}; it must be between 1 and {max_new_tokens}"
            )));
        }
        Ok(Prepared {
            route,
            request: GenerateRequest {
                prompt_tokens: ids,
                max_new_tokens: max_tokens,
                stop_tokens: self.stop_tokens.clone(),
                spans: Some(spans),
                lane,
                forced: None,
            },
            stream,
            model,
            tools,
            usage_chunk,
        })
    }

    /// Refuses a scope store's byte `table` that is not this tokenizer's, read
    /// from `dir`, naming the first id that differs: the scope key reads a
    /// context's text through the table, so another tokenizer's table would
    /// type the wrong text.
    pub fn check_table(
        &self,
        table: Option<&om_torus::recall_store::Pieces>,
        dir: &Path,
    ) -> Result<(), String> {
        let program = self.program();
        let table = table.ok_or("--recall-rule scope: the store has no byte table")?;
        if table.len() != program.id_count() {
            return Err(format!(
                "--recall-rule scope: the store's byte table has {} ids, the tokenizer in {} has {}",
                table.len(),
                dir.display(),
                program.id_count()
            ));
        }
        for id in 0..table.len() as u32 {
            if table.get(id) != program.bytes_of(id) {
                return Err(format!(
                    "--recall-rule scope: id {id} has other bytes in the store's table than in the tokenizer in {}",
                    dir.display()
                ));
            }
        }
        Ok(())
    }

    /// The ids that end a reply.
    pub fn stop_tokens(&self) -> &[TokenId] {
        &self.stop_tokens
    }

    /// Packet SYS-1 (RELAY-2): a recorded chat exchange in this server's
    /// token space. `request` is the body the client sent; `reply` is the
    /// assistant message the upstream answered (`choices[0].message`). The
    /// prompt is the request rendered as [`TextEdge::prepare`] renders it
    /// (with the generation prompt); the reply is what the conversation
    /// rendered with the reply as its last assistant turn holds after that
    /// prompt, so it is what a later request that keeps the conversation
    /// holds there, and committing it token by token leaves the K/V a later
    /// turn's prefix can reuse. A template that renders the conversation
    /// with the reply other than as the prompt followed by more tokens (it
    /// rewrites the turn the generation prompt opened) is refused with the
    /// first token that differs: such an exchange cannot be forced.
    ///
    /// A reply that holds reasoning was written by a model that thinks, so
    /// its prompt ends where the template's own answered turn has the
    /// reasoning begin ([`opened_to_think`]), not after an empty one.
    pub fn forced_reply(&self, request: &[u8], reply: &Value) -> Result<ForcedReply, OmError> {
        let body: ChatBody = parse(request)?;
        let (asked, _) = body.to_request()?;
        let thought = (reply.get("reasoning_content").and_then(Value::as_str))
            .is_some_and(|r| !r.trim().is_empty());
        let open = thought
            .then(|| opened_to_think(&self.template))
            .transpose()?;
        let template = open.as_ref().unwrap_or(&self.template);
        let prompt = self.program.render_chat(template, &asked, b"")?;
        // The request's own bytes are read again, not re-serialized: the tool
        // list renders as the client wrote it, key order included.
        let mut body: ChatBody = parse(request)?;
        let turn: WireMessage = serde_json::from_value(assistant_turn(reply)?).map_err(|e| {
            OmError::Invalid(format!("the recorded reply is not a chat message: {e}"))
        })?;
        body.messages.push(turn);
        let (mut answered, _) = body.to_request()?;
        answered.add_generation_prompt = false;
        let full = self.program.render_chat(&self.template, &answered, b"")?;
        let n = prompt.ids.len();
        if full.ids.len() <= n || full.ids[..n] != prompt.ids[..] {
            let at = full
                .ids
                .iter()
                .zip(&prompt.ids)
                .position(|(a, b)| a != b)
                .unwrap_or(n.min(full.ids.len()));
            return Err(OmError::Refused(format!(
                "server.relay_load: the template does not render the reply after the prompt; this exchange cannot be forced (prompt_tokens={n}, rendered_tokens={}, first_difference={at})",
                full.ids.len()
            )));
        }
        Ok(ForcedReply {
            prompt: prompt.ids,
            spans: prompt.spans,
            reply: full.ids[n..].to_vec(),
        })
    }

    /// The options both routes share. Decoding is greedy, so the only
    /// temperature that can be honoured is 0 and the only count is 1.
    fn check_options(
        &self,
        model: Option<&str>,
        temperature: Option<f64>,
        top_p: Option<f64>,
        n: Option<u32>,
    ) -> Result<(), OmError> {
        if let (Some(asked), Some(served)) = (model, self.name.as_deref()) {
            if asked != served {
                return Err(OmError::Invalid(format!(
                    "the model asked for is not the one served (model={asked}, served={served})"
                )));
            }
        }
        let Some(t) = temperature else {
            return Err(OmError::Refused(
                "text routes: no temperature was given, and the interface's default of 1 is a sampled reply, which is not built; state temperature 0 (feature=temperature, temperature=absent)"
                    .into(),
            ));
        };
        if !(t >= 0.0 && t.is_finite()) {
            return Err(OmError::Invalid(format!(
                "temperature is {t}; it must be a number that is not negative"
            )));
        }
        if t != 0.0 {
            return Err(OmError::Refused(format!(
                "text routes: a sampled reply is not built, decoding is greedy (feature=temperature, temperature={t})"
            )));
        }
        if let Some(p) = top_p {
            if !(p > 0.0 && p <= 1.0) {
                return Err(OmError::Invalid(format!(
                    "top_p is {p}; it must be above 0 and at most 1"
                )));
            }
        }
        match n {
            None | Some(1) => Ok(()),
            Some(0) => Err(OmError::Invalid("n is 0; it must be 1".into())),
            Some(n) => Err(OmError::Refused(format!(
                "text routes: more than one choice is not built (feature=n, n={n})"
            ))),
        }
    }
}

/// `t` with a generation prompt that leaves the reasoning open: the literal
/// text `t` writes before the reasoning of an answered turn. The renderer has
/// no `enable_thinking` switch (`H-TOKENIZER-01`), so no served request gets
/// this; it is for a recorded reply that holds reasoning.
fn opened_to_think(t: &Template) -> Result<Template, OmError> {
    let answered = t.assistant_after_query();
    let before = |p: &&TurnPiece| **p != TurnPiece::Reasoning;
    Template::new(TemplateParts {
        source_digest: *t.source_digest(),
        system: t.system().clone(),
        user: t.user().clone(),
        assistant: t.assistant().clone(),
        assistant_after_query: answered.clone(),
        generation_prompt: TurnLayout {
            kind: answered.kind,
            pieces: answered.pieces.iter().take_while(before).cloned().collect(),
        },
        reasoning_open: t.reasoning_open().into(),
        reasoning_close: t.reasoning_close().into(),
        response_open: t.response_open().into(),
        response_close: t.response_close().into(),
        tools: t.tools().cloned(),
    })
}

/// Wire form of the `lane` member (see the module docs). Wider integers than
/// the type's are read so that an out-of-range value is refused by this
/// module's words, not serde's.
#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub(crate) struct WireLane {
    #[serde(default)]
    class: Option<u64>,
    #[serde(default)]
    agent: Option<u64>,
    #[serde(default)]
    workflow: Option<u64>,
}

/// The lane a body asked for, or the refusal that names what is wrong. No
/// lane is interactive, with no agent and no workflow.
pub(crate) fn lane_of(wire: Option<WireLane>) -> Result<Lane, OmError> {
    let Some(w) = wire else {
        return Ok(Lane::interactive());
    };
    let class = match w.class {
        None => LaneClass::INTERACTIVE,
        Some(c) => match u8::try_from(c) {
            Ok(rank) => LaneClass::from_rank(rank)?,
            Err(_) => {
                return Err(OmError::Invalid(format!(
                    "lane: the class rank is above the most a lane may have (class={c}, max={})",
                    LaneClass::MAX.rank()
                )))
            }
        },
    };
    let id = |field: &str, v: Option<u64>| match v {
        None => Ok(None),
        Some(0) => Err(OmError::Invalid(format!(
            "lane: {field} 0 is not an id; leave the member out (or null) for none"
        ))),
        Some(n) => Ok(std::num::NonZeroU64::new(n)),
    };
    Ok(Lane {
        class,
        agent: id("agent", w.agent)?,
        workflow: id("workflow", w.workflow)?,
    })
}

/// The chat history of a `POST /v1/chat/completions` body as the text edge
/// reads it before any template is applied: every message, the offered
/// tools, each earlier call's arguments (which must be a JSON object) and
/// each tool result's place among the calls before it, refused as
/// [`TextEdge::prepare`] refuses them. Needs no tokenizer and no template,
/// so it is the check a client's request bytes can be held to (packet
/// HAR-ARGS: the harness's requests are tested against it). What the template
/// then refuses and the options (`temperature`, `n`, `model`) are
/// [`TextEdge::prepare`]'s and are not checked here.
pub fn chat_history(body: &[u8]) -> Result<ChatRequest, OmError> {
    let b: ChatBody = parse(body)?;
    Ok(b.to_request()?.0)
}

fn parse<'a, T: Deserialize<'a>>(body: &'a [u8]) -> Result<T, OmError> {
    serde_json::from_slice(body)
        .map_err(|e| OmError::Invalid(format!("body is not a valid text request: {e}")))
}

/// Wire form of `POST /v1/completions`. Unknown fields are rejected so a typo
/// cannot silently change a request.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CompletionBody {
    prompt: String,
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    /// Read so that a client that always sends one is not refused; greedy
    /// decoding has no random choice for it to fix.
    #[serde(default)]
    #[allow(dead_code)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<u32>,
    /// Packet SC-3 (see the module docs).
    #[serde(default)]
    lane: Option<WireLane>,
}

/// Wire form of `POST /v1/chat/completions`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatBody {
    messages: Vec<WireMessage>,
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    temperature: Option<f64>,
    #[serde(default)]
    top_p: Option<f64>,
    /// As for the completion body: read, and without effect on a greedy reply.
    #[serde(default)]
    #[allow(dead_code)]
    seed: Option<u64>,
    #[serde(default)]
    n: Option<u32>,
    #[serde(default)]
    tools: Vec<Json>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    /// Packet SC-3 (see the module docs).
    #[serde(default)]
    lane: Option<WireLane>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMessage {
    role: String,
    #[serde(default)]
    content: Option<WireContent>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<WireCall>,
    /// The call a tool message answers. The template shows none, so it is only
    /// checked.
    #[serde(default)]
    tool_call_id: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireCall {
    #[serde(default)]
    id: Option<String>,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    function: WireFunction,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireFunction {
    name: String,
    #[serde(default)]
    arguments: Option<Json>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireContent {
    Text(String),
    Parts(Vec<Value>),
}

fn part(message: usize, at: usize, v: &Value) -> Result<ContentPart, OmError> {
    let kind = v.get("type").and_then(Value::as_str);
    let has = |k: &str| v.get(k).is_some();
    match kind {
        Some("text") => match v.get("text").and_then(Value::as_str) {
            Some(t) => Ok(ContentPart::Text(t.to_string())),
            None => Err(OmError::Invalid(format!(
                "a text part has no text (message={message}, part={at})"
            ))),
        },
        Some("image" | "image_url") => Ok(ContentPart::Image),
        Some("video" | "video_url") => Ok(ContentPart::Video),
        None if has("image") || has("image_url") => Ok(ContentPart::Image),
        None if has("video") => Ok(ContentPart::Video),
        _ => Err(OmError::Invalid(format!(
            "a content part is not text, image or video (message={message}, part={at})"
        ))),
    }
}

impl ChatBody {
    /// Each tool message that names its call must stand where that call stood
    /// among the calls before it: the template shows order and no id.
    fn check_call_ids(&self) -> Result<(), OmError> {
        let mut calls: &[WireCall] = &[];
        let mut at = 0;
        for (i, m) in self.messages.iter().enumerate() {
            if m.role != "tool" {
                if m.tool_call_id.is_some() {
                    return Err(OmError::Invalid(format!(
                        "a message that is not a tool's has a tool_call_id (message={i})"
                    )));
                }
                (calls, at) = (&m.tool_calls, 0);
                continue;
            }
            if let Some(id) = &m.tool_call_id {
                let want = calls.get(at).and_then(|c| c.id.as_deref());
                if want != Some(id) {
                    return Err(OmError::Invalid(format!(
                        "a tool result does not stand where its call does, and the template shows the model only the order (message={i}, tool_call_id={id}, call_there={})",
                        want.unwrap_or("none")
                    )));
                }
            }
            at += 1;
        }
        Ok(())
    }

    fn to_request(&self) -> Result<(ChatRequest, Vec<Offered>), OmError> {
        self.check_call_ids()?;
        let (tools, kept) = offered(&self.tools)?;
        let mut messages = Vec::with_capacity(self.messages.len());
        for (i, m) in self.messages.iter().enumerate() {
            let content = match &m.content {
                None => Content::Absent,
                Some(WireContent::Text(s)) => Content::Text(s.clone()),
                Some(WireContent::Parts(parts)) => Content::Parts(
                    parts
                        .iter()
                        .enumerate()
                        .map(|(j, p)| part(i, j, p))
                        .collect::<Result<_, _>>()?,
                ),
            };
            messages.push(ChatMessage {
                role: Role::from_name(&m.role)?,
                content,
                reasoning_content: m.reasoning_content.clone(),
                tool_calls: m
                    .tool_calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| {
                        let at = format!("message={i}, call={k}");
                        if c.kind.as_deref().is_some_and(|t| t != "function") {
                            return Err(OmError::Invalid(format!(
                                "a tool call is not of type function ({at})"
                            )));
                        }
                        earlier_call(&at, c.function.name.clone(), c.function.arguments.clone())
                    })
                    .collect::<Result<_, _>>()?,
            });
        }
        let request = ChatRequest {
            messages,
            add_generation_prompt: true,
            tools,
            enable_thinking: self.enable_thinking,
        };
        Ok((request, kept))
    }
}
