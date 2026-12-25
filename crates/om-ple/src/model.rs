//! The model edge: a [`ModelPort`] that writes a streamed chat-completions
//! request, reads the reply through [`crate::stream`], and gives back to the
//! endpoint what it sent beside its text and calls.
//!
//! Provenance: written in this repository (packet PLE-1, 2026-12-22). No
//! source file is carried. Offers are written by
//! `om_harness_model::wire::render_tools` and replies are read by its
//! `parse_reply` with a typed `Reading`, so the two edges cannot come to differ on either.
//!
//! What a request says that om-harness-model's does not:
//!
//! - It streams, because a gateway drops a connection that stays silent.
//! - It has no temperature and no top_p: some of the models refuse them.
//! - Each call carries the id and the extra members the endpoint gave it.
//!   The loop sees this port's own ids, because an endpoint may put a
//!   signature of any length in one of its own.
//! - The turn after the time is up offers the same tools with
//!   `tool_choice: none`: an endpoint refuses a history of calls beside no
//!   tools.
//! - A picture a tool result names goes after the results as a user message.
//! - For Claude, the first and the newest message are marked for its cache.

use crate::delegate::MAX_PACKETS;
use crate::egress::{Egress, Proxies};
use crate::session::Session;
use crate::stream::{assemble, Fields, Held, Kept};
use crate::tools::{image_keys, Image, ImageShelf};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{
    CallRef, Message, ModelFailureKind, ModelReply, ModelRequest, ToolOffer,
};
use om_harness::{sha256, ModelError, ModelPort};
use om_harness_model::wire;
use om_hosted::http1::HttpError;
use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Hashed first in the port's identity.
pub const MODEL_SCHEME: &str = "om-ple-model-v1";
/// The most pictures a request carries. Past it the oldest leave in tens, so
/// that the request keeps its prefix, and the endpoint its cache, between.
const MAX_IMAGES: usize = 20;
const IMAGE_STEP: usize = 10;

/// What a model takes, by its name or as the environment states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub model: String,
    /// `<base>/chat/completions`.
    pub endpoint: String,
    /// The window the loop plans for, in tokens. It may be under the model's
    /// own: every turn pays for the whole history again.
    pub window: u32,
    /// `OM_PLE_MAX_OUTPUT_TOKENS`, or else the lesser of 32,000 and a quarter
    /// of the window.
    pub max_output: u32,
    pub images: bool,
    /// Sent as `reasoning_effort` when stated.
    pub effort: Option<String>,
    /// Whether to mark messages for Claude's cache.
    pub cache_marks: bool,
    /// The most subagents at once; 0 offers no `delegate` tool.
    pub subagents: u32,
}

impl Settings {
    /// The settings of an environment. A model this build does not know is
    /// refused until its window is stated: a guessed window ends runs early
    /// or late.
    pub fn read(env: impl Fn(&str) -> Option<String>) -> Result<Settings, String> {
        let get = |key: &str| env(key).filter(|v| !v.trim().is_empty());
        let need = |key: &str| get(key).ok_or_else(|| format!("{key} is not set"));
        let model = need("MODEL_NAME")?;
        let base = need("MODEL_BASE_URL")?;
        let name = model.to_ascii_lowercase();
        // (part of the name, window planned for, takes images)
        const KNOWN: [(&str, u32, bool); 7] = [
            ("claude", 200_000, true),
            ("gemini", 262_144, true),
            ("beam", 262_144, false),
            ("nemotron-3.5-super-vl", 262_144, true),
            ("gpt-oss", 131_072, false),
            ("glm", 131_072, false),
            ("kimi", 262_144, false),
        ];
        let known = KNOWN.iter().find(|(part, _, _)| name.contains(part));
        let number = |key: &str| {
            get(key)
                .map(|v| {
                    v.trim()
                        .parse::<u32>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or_else(|| format!("{key} is not a positive whole number"))
                })
                .transpose()
        };
        let window = match (number("OM_PLE_CONTEXT_WINDOW")?, known) {
            (Some(stated), _) => stated,
            (None, Some((_, window, _))) => *window,
            (None, None) => {
                return Err(format!(
                    "the context window of {model:?} is not known here; state OM_PLE_CONTEXT_WINDOW"
                ))
            }
        };
        let images = match get("OM_PLE_IMAGES").as_deref().map(str::trim) {
            Some("true") => true,
            Some("false") => false,
            Some(_) => return Err("OM_PLE_IMAGES is neither true nor false".to_string()),
            None => known.is_some_and(|(_, _, images)| *images),
        };
        let subagents = match get("OM_PLE_SUBAGENTS") {
            None => 0,
            Some(v) => v
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|n| *n <= MAX_PACKETS)
                .ok_or_else(|| {
                    format!("OM_PLE_SUBAGENTS is not a whole number from 0 to {MAX_PACKETS}")
                })?,
        };
        Ok(Settings {
            endpoint: format!("{}/chat/completions", base.trim().trim_end_matches('/')),
            window,
            max_output: number("OM_PLE_MAX_OUTPUT_TOKENS")?.unwrap_or(32_000.min(window / 4)),
            images,
            effort: get("OM_PLE_REASONING_EFFORT").map(|v| v.trim().to_string()),
            cache_marks: name.contains("claude"),
            subagents,
            model,
        })
    }
}

/// The streaming model port of one run.
pub struct StreamPort {
    settings: Settings,
    egress: Egress,
    session: Session,
    shelf: ImageShelf,
    /// No call is made or goes on past this.
    cutoff: Option<Instant>,
    /// By the port's id of a reply's first call, or the digest of its text.
    kept: HashMap<Vec<u8>, Kept>,
    /// The port's call ids given so far.
    named: u64,
    /// The offers of the last request that had any.
    offered: Vec<ToolOffer>,
}

/// The key a reply's extras are held under.
fn kept_key(text: &[u8], first_call: Option<&[u8]>) -> Vec<u8> {
    match first_call {
        Some(id) => id.to_vec(),
        None => sha256(text).to_string().into_bytes(),
    }
}

impl StreamPort {
    pub fn new(
        settings: Settings,
        key: &str,
        proxies: &Proxies,
        session: Session,
        shelf: ImageShelf,
        cutoff: Option<Instant>,
    ) -> Result<StreamPort, String> {
        Ok(StreamPort {
            egress: Egress::new(&settings.endpoint, key, proxies)?,
            settings,
            session,
            shelf,
            cutoff,
            kept: HashMap::new(),
            named: 0,
            offered: Vec::new(),
        })
    }

    fn render(&self, request: &ModelRequest) -> Result<Vec<u8>, ModelError> {
        let mut messages = Vec::new();
        for (i, message) in request.messages.iter().enumerate() {
            messages.push(self.message(message, i)?);
        }
        let mut messages = self.with_images(&request.messages, messages);
        if self.settings.cache_marks {
            let last = messages.len() - 1;
            for at in [0, last] {
                if at == 0 || last > 0 {
                    mark(&mut messages[at]);
                }
            }
        }
        let mut out = b"{\"model\":".to_vec();
        om_json::write_string(&mut out, &self.settings.model);
        out.extend_from_slice(b",\"messages\":");
        Held::List(messages.into_iter().map(Held::Map).collect()).write(&mut out);
        if !self.offered.is_empty() {
            out.extend_from_slice(b",\"tools\":");
            wire::render_tools(&mut out, &self.offered)?;
            if request.tools.is_empty() {
                out.extend_from_slice(b",\"tool_choice\":\"none\"");
            }
        }
        out.extend_from_slice(
            format!(",\"max_tokens\":{}", request.sampling.max_output_tokens).as_bytes(),
        );
        if let Some(effort) = &self.settings.effort {
            out.extend_from_slice(b",\"reasoning_effort\":");
            om_json::write_string(&mut out, effort);
        }
        out.extend_from_slice(b",\"stream\":true,\"stream_options\":{\"include_usage\":true}}");
        Ok(out)
    }

    fn message(&self, message: &Message, at: usize) -> Result<Fields, ModelError> {
        let text = |bytes: &[u8]| {
            std::str::from_utf8(bytes)
                .map(|t| Held::Text(t.to_string()))
                .map_err(|_| {
                    ModelError::new(
                        ModelFailureKind::Unrenderable,
                        format!("message {at} is not UTF-8 text"),
                    )
                })
        };
        let plain = |role: &str, bytes: &[u8]| {
            Ok(vec![
                ("role".to_string(), Held::Text(role.to_string())),
                ("content".to_string(), text(bytes)?),
            ])
        };
        match message {
            Message::System(t) => plain("system", t),
            Message::User(t) | Message::Notice { text: t, .. } => plain("user", t),
            Message::ToolResult { call_id, text: t } => {
                let mut fields = plain("tool", t)?;
                let id = self.wire_id(call_id);
                fields.insert(1, ("tool_call_id".to_string(), text(id.as_bytes())?));
                Ok(fields)
            }
            Message::Assistant { text: t, calls, .. } => {
                let key = kept_key(t, calls.first().map(|c| c.id.as_slice()));
                let kept = self.kept.get(&key);
                let content = match (t.is_empty(), calls.is_empty()) {
                    (true, false) => Held::Raw(b"null".to_vec()),
                    // An endpoint may refuse a message with nothing in it.
                    (true, true) => Held::Text("(cut off)".to_string()),
                    _ => text(t)?,
                };
                let mut fields = vec![
                    ("role".to_string(), Held::Text("assistant".to_string())),
                    ("content".to_string(), content),
                ];
                fields.extend(kept.iter().flat_map(|k| k.extra.iter().cloned()));
                if !calls.is_empty() {
                    let calls = calls
                        .iter()
                        .enumerate()
                        .map(|(n, c)| {
                            let kept = kept.and_then(|k| k.calls.get(n));
                            let mut function = vec![
                                ("name".to_string(), text(&c.name)?),
                                ("arguments".to_string(), text(&c.raw_arguments)?),
                            ];
                            function
                                .extend(kept.iter().flat_map(|k| k.function_extra.iter().cloned()));
                            let mut call = vec![
                                ("id".to_string(), Held::Text(self.wire_id(&c.id))),
                                ("type".to_string(), Held::Text("function".to_string())),
                                ("function".to_string(), Held::Map(function)),
                            ];
                            call.extend(kept.iter().flat_map(|k| k.extra.iter().cloned()));
                            Ok(Held::Map(call))
                        })
                        .collect::<Result<Vec<Held>, ModelError>>()?;
                    fields.push(("tool_calls".to_string(), Held::List(calls)));
                }
                Ok(fields)
            }
        }
    }

    /// The endpoint's id for the call this port named `id`: `<first>.<n>`
    /// names call `n` of the reply whose first call is `<first>.0`.
    fn wire_id(&self, id: &[u8]) -> String {
        let own = String::from_utf8_lossy(id).into_owned();
        own.rsplit_once('.')
            .and_then(|(reply, n)| {
                let kept = self.kept.get(format!("{reply}.0").as_bytes())?;
                Some(kept.calls.get(n.parse::<usize>().ok()?)?.id.clone())
            })
            .unwrap_or(own)
    }

    /// The messages with, after each run of tool results, a user message of
    /// the pictures the run names.
    fn with_images(&self, messages: &[Message], rendered: Vec<Fields>) -> Vec<Fields> {
        let mut runs: Vec<Vec<(String, Image)>> = vec![Vec::new(); messages.len()];
        let mut end = 0;
        if self.settings.images {
            for (i, message) in messages.iter().enumerate().rev() {
                let Message::ToolResult { text, .. } = message else {
                    continue;
                };
                if !matches!(messages.get(i + 1), Some(Message::ToolResult { .. })) {
                    end = i;
                }
                let text = String::from_utf8_lossy(text);
                let found = image_keys(&text)
                    .into_iter()
                    .filter_map(|key| Some((key.to_string(), self.shelf.get(key)?)));
                runs[end].splice(0..0, found);
            }
        }
        let total: usize = runs.iter().map(Vec::len).sum();
        let mut skip = total.saturating_sub(MAX_IMAGES).div_ceil(IMAGE_STEP) * IMAGE_STEP;
        let mut out = Vec::new();
        for (message, run) in rendered.into_iter().zip(runs) {
            out.push(message);
            let left = run.len().min(skip);
            skip -= left;
            let shown: Vec<_> = run.into_iter().skip(left).collect();
            if shown.is_empty() {
                continue;
            }
            let part = |kind: &str, value: Held| {
                Held::Map(vec![
                    ("type".to_string(), Held::Text(kind.to_string())),
                    (kind.to_string(), value),
                ])
            };
            let mut parts = Vec::new();
            let mut names = Vec::new();
            for (key, image) in shown {
                names.push(key[..12.min(key.len())].to_string());
                let url = format!("data:{};base64,{}", image.media, image.base64);
                parts.push(part(
                    "image_url",
                    Held::Map(vec![("url".to_string(), Held::Text(url))]),
                ));
            }
            parts.push(part(
                "text",
                Held::Text(format!(
                    "The pictures of the tool results above, in order (sha256 {}).",
                    names.join(", ")
                )),
            ));
            out.push(vec![
                ("role".to_string(), Held::Text("user".to_string())),
                ("content".to_string(), Held::List(parts)),
            ]);
        }
        out
    }
}

/// Marks a message as the end of a prefix Claude keeps.
fn mark(message: &mut Fields) {
    let stamp = (
        "cache_control".to_string(),
        Held::Map(vec![(
            "type".to_string(),
            Held::Text("ephemeral".to_string()),
        )]),
    );
    let Some((_, content)) = message.iter_mut().find(|(k, _)| k == "content") else {
        return;
    };
    match content {
        Held::Text(text) if !text.is_empty() => {
            *content = Held::List(vec![Held::Map(vec![
                ("type".to_string(), Held::Text("text".to_string())),
                ("text".to_string(), Held::Text(std::mem::take(text))),
                stamp,
            ])]);
        }
        Held::List(parts) => {
            if let Some(Held::Map(part)) = parts.last_mut() {
                part.push(stamp);
            }
        }
        _ => message.push(stamp),
    }
}

fn http_failure(e: HttpError) -> ModelError {
    let kind = match &e {
        HttpError::TimedOut => ModelFailureKind::TimedOut,
        HttpError::Connect(_) | HttpError::Io(_) | HttpError::Cut(_) => {
            ModelFailureKind::Connection
        }
        HttpError::Protocol(_) | HttpError::TooLarge(_) => ModelFailureKind::ServerError,
        HttpError::Url(_) => ModelFailureKind::Unsupported,
    };
    ModelError::new(kind, e.to_string())
}

impl ModelPort for StreamPort {
    fn identity(&self) -> Digest32 {
        sha256(format!("{MODEL_SCHEME}\n{:?}", self.settings).as_bytes())
    }

    fn context_window(&self) -> Option<u32> {
        Some(self.settings.window)
    }

    fn complete(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
    ) -> Result<ModelReply, ModelError> {
        if !request.tools.is_empty() {
            self.offered.clone_from(&request.tools);
        }
        let mut wall = Duration::from_millis(wall_millis);
        if let Some(cutoff) = self.cutoff {
            wall = wall.min(cutoff.saturating_duration_since(Instant::now()));
        }
        if wall.is_zero() || self.session.over() {
            return Err(http_failure(HttpError::TimedOut));
        }
        let body = self.render(request)?;
        let failed = |e: ModelError| {
            self.session.log(&format!("om-ple: {e}"));
            e
        };
        let answer = self
            .egress
            .post(&body, wall)
            .map_err(|e| failed(http_failure(e)))?;
        if !(200..300).contains(&answer.status) {
            // The failure's own words hold only the head of this.
            let said = String::from_utf8_lossy(&answer.body);
            let said: String = said.chars().take(2000).collect();
            self.session
                .log(&format!("om-ple: the model endpoint said {said}"));
            return Err(failed(wire::status_failure(answer.status, &answer.body)));
        }
        let streamed = answer
            .header("content-type")
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
        self.named += 1;
        let (reply_number, mut n) = (self.named, 0);
        let mut got = assemble(&answer.body, streamed, || {
            n += 1;
            format!("r{reply_number}.{}", n - 1)
        })
        .map_err(failed)?;
        let reply = wire::parse_reply(
            &got.body,
            wire::Reading {
                reasoned: false,
                typed: true,
                left_form: false,
            },
        )
        .map_err(failed)?;
        self.session.usage(
            &self.settings.model,
            u64::from(reply.usage.prompt_tokens),
            u64::from(reply.usage.completion_tokens),
            got.cached,
        );
        self.session.log(&format!(
            "om-ple: a model call took {} tokens in and {} out",
            reply.usage.prompt_tokens, reply.usage.completion_tokens
        ));
        if got.dropped_calls > 0 {
            self.session.log(&format!(
                "om-ple: {} calls past the most one reply may make were not made",
                got.dropped_calls
            ));
        }
        if !got.text.trim().is_empty() {
            self.session.last_words(&got.text);
        }
        let ids: Vec<&CallRef> = reply.calls.iter().map(|c| &c.call).collect();
        // An id the endpoint left out or gave twice is this port's own.
        for (at, given) in ids.iter().enumerate().take(got.kept.calls.len()) {
            let id = got.kept.calls[at].id.clone();
            if id.is_empty() || got.kept.calls[..at].iter().any(|c| c.id == id) {
                got.kept.calls[at].id = String::from_utf8_lossy(&given.id).replace('.', "_");
            }
        }
        let key = kept_key(&reply.text, ids.first().map(|c| c.id.as_slice()));
        self.kept.insert(key, got.kept);
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(pairs: &[(&str, &str)]) -> Result<Settings, String> {
        Settings::read(|key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn a_known_model_needs_no_settings_and_an_unknown_one_needs_its_window() {
        let base = ("MODEL_BASE_URL", "https://h/v1/");
        let beam = read(&[("MODEL_NAME", "Beam-1.0-501B-A23B"), base]).unwrap();
        assert_eq!(beam.endpoint, "https://h/v1/chat/completions");
        assert!(!beam.images && !beam.cache_marks);
        assert!(
            read(&[("MODEL_NAME", "claude-x"), base])
                .unwrap()
                .cache_marks
        );
        let unknown = read(&[("MODEL_NAME", "new"), base]).unwrap_err();
        assert!(unknown.contains("OM_PLE_CONTEXT_WINDOW"));
        let stated = read(&[
            ("MODEL_NAME", "new"),
            base,
            ("OM_PLE_CONTEXT_WINDOW", "64000"),
        ]);
        assert_eq!(stated.unwrap().max_output, 16_000);
    }

    #[test]
    fn a_mark_goes_on_the_last_part_of_a_message() {
        let mut m = vec![("content".to_string(), Held::Text("hi".to_string()))];
        mark(&mut m);
        let mut out = Vec::new();
        Held::Map(m).write(&mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            r#"{"content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}"#
        );
    }
}
