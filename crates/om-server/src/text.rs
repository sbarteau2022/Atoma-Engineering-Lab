//! The text routes: `POST /v1/completions` and `POST /v1/chat/completions`
//! up to the engine hole (ONE_MIND.md section 3.4.6; packet P2-31).
//!
//! JSON is read here, once, into typed values ([`CompletionRequest`] and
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
//!   (422, `feature=` in the message);
//! - an engine that is not linked answers `H-ENGINE-01`;
//! - turning an engine's events into an OpenAI reply (text, finish reason,
//!   usage) is not built, and neither is streaming one: `"stream": true` is
//!   refused by name, and with an engine linked the route says so under
//!   `H-TOKENIZER-01` and submits nothing.

use std::path::Path;

use om_ir::text::{ChatMessage, ChatRequest, Content, ContentPart, Role, Template, TokenId};
use om_ir::{HoleId, OmError};
use om_transduce::{compile, TransducerProgram};
use serde::Deserialize;
use serde_json::Value;

use crate::engine::GenerateRequest;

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
        })
    }

    /// An edge from parts already built.
    pub fn new(program: TransducerProgram, template: Template, stop_tokens: Vec<TokenId>) -> Self {
        Self {
            program,
            template,
            stop_tokens,
        }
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
    ) -> Result<GenerateRequest, OmError> {
        let (ids, max_tokens) = match route {
            TextRoute::Completions => {
                let b: CompletionBody = parse(body)?;
                refuse_stream(b.stream)?;
                let run = self.program.render_plain(b.prompt.as_bytes(), b"")?;
                (run.ids, b.max_tokens)
            }
            TextRoute::ChatCompletions => {
                let b: ChatBody = parse(body)?;
                refuse_stream(b.stream)?;
                let request = b.to_request()?;
                let run = self.program.render_chat(&self.template, &request, b"")?;
                (run.ids, b.max_tokens)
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
        Ok(GenerateRequest {
            prompt_tokens: ids,
            max_new_tokens: max_tokens,
            stop_tokens: self.stop_tokens.clone(),
        })
    }
}

/// A streamed reply is not built.
fn refuse_stream(stream: bool) -> Result<(), OmError> {
    if stream {
        return Err(OmError::Refused(format!(
            "text routes: streamed replies are not built (hole={}, feature=stream)",
            HoleId::Tokenizer01.code()
        )));
    }
    Ok(())
}

/// What a linked engine would need that is not built: the reply as text.
pub fn reply_not_built() -> OmError {
    OmError::Refused(format!(
        "text routes: the reply from a linked engine is not built (hole={}, feature=text_reply)",
        HoleId::Tokenizer01.code()
    ))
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
}

/// Wire form of `POST /v1/chat/completions`.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatBody {
    messages: Vec<WireMessage>,
    max_tokens: u32,
    #[serde(default)]
    stream: bool,
    /// Only how many are read: a tool list is refused by name.
    #[serde(default)]
    tools: Vec<Value>,
    #[serde(default)]
    enable_thinking: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireMessage {
    role: String,
    #[serde(default)]
    content: Option<WireContent>,
    #[serde(default)]
    reasoning_content: Option<String>,
    /// Only how many are read: tool calls are refused by name.
    #[serde(default)]
    tool_calls: Vec<Value>,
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
    fn to_request(&self) -> Result<ChatRequest, OmError> {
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
                tool_calls: u32::try_from(m.tool_calls.len()).unwrap_or(u32::MAX),
            });
        }
        Ok(ChatRequest {
            messages,
            add_generation_prompt: true,
            tools: u32::try_from(self.tools.len()).unwrap_or(u32::MAX),
            enable_thinking: self.enable_thinking,
        })
    }
}
