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
//! - It has no top_p, and a temperature only for a subagent, which is asked at
//!   0: some of the models refuse them, and one that does is asked without.
//! - Each call carries the id and the extra members the endpoint gave it.
//!   The loop sees this port's own ids, because an endpoint may put a
//!   signature of any length in one of its own.
//! - The turn after the time is up offers the same tools with
//!   `tool_choice: none`: an endpoint refuses a history of calls beside no
//!   tools.
//! - A picture a tool result names goes after the results as a user message.
//! - A request that failed in a way asking the same again cannot mend is
//!   asked again changed, inside the one call the loop made
//!   ([`StreamPort::change`]): without a picture the endpoint refuses, with
//!   a word about the empty reply it gave, or whole where its stream counts
//!   no tokens.
//! - For Claude, the first and the newest message are marked for its cache.

use crate::delegate::MAX_PACKETS;
use crate::documents::Readers;
use crate::egress::{Egress, Proxies};
use crate::fit::fit;
use crate::meter::Meter;
use crate::session::Session;
use crate::stream::{assemble, events, Fields, Held, Kept, NO_USAGE};
use crate::tools::{image_keys, Image, ImageShelf};
use om_harness::ir::harness::Digest32;
use om_harness::ir::harness_loop::{
    CallArgs, CallRef, Message, ModelFailureKind, ModelReply, ModelRequest, NoticeRole, ToolOffer,
};
use om_harness::{sha256, ModelError, ModelPort};
use om_harness_model::stream::{piece_ends, Details};
use om_harness_model::wire;
use om_hosted::http1::Arrivals;
use om_hosted::http1::HttpError;
use om_times::{Call, How, What, Writer};
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};

/// Hashed first in the port's identity.
pub const MODEL_SCHEME: &str = "om-ple-model-v2";
/// The most pictures a request carries. Past it the oldest leave in tens, so
/// that the request keeps its prefix, and the endpoint its cache, between.
const MAX_IMAGES: usize = 20;
const IMAGE_STEP: usize = 10;
/// The wait before a refused request is asked once more as it was.
const REFUSED_WAIT: Duration = Duration::from_secs(1);

/// What a model takes, by its name or as the environment states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Settings {
    pub model: String,
    /// `<base>/chat/completions`.
    pub endpoint: String,
    /// The window the loop plans for, in tokens. It may be under the model's
    /// own: every turn pays for the whole history again.
    pub window: u32,
    /// `OM_PLE_MAX_OUTPUT_TOKENS`, or else the lesser of 32,000 (64,000 for
    /// Claude and Gemini, whose thinking counts against it) and a quarter of
    /// the window, or what the model gives at most where that is less.
    pub max_output: u32,
    pub images: bool,
    /// Sent as `reasoning_effort` when stated.
    pub effort: Option<String>,
    /// Whether to mark messages for Claude's cache.
    pub cache_marks: bool,
    /// The most subagents at once; 0 offers no `delegate` tool.
    pub subagents: u32,
    /// Enable context-based delegation. The entry selects this explicitly.
    pub adaptive: bool,
    pub verified_reset: bool,
    /// Stop launching calls after this many reported task tokens.
    pub token_limit: Option<u32>,
    /// `OM_PLE_BLIND_CHECK`: whether each answer is worked a second time by an
    /// agent that sees nothing of the first ([`crate::second`]). Off when not
    /// stated: its gain is not measured yet, and it costs time and tokens.
    pub blind_check: bool,
    /// Offer, but do not require, a second route on high-risk solo work.
    pub risk_review: bool,
    /// The document readers, when they are installed.
    pub readers: Option<Readers>,
    /// `OM_PLE_LIBRARY`: the folder of the engineering library
    /// ([`crate::library`]), where this build can search one.
    pub library: Option<std::path::PathBuf>,
    /// `OM_PLE_FIRST_USER`: the first user number given to a workspace. What
    /// a workspace left running is ended by its user, so harnesses whose
    /// task containers share one machine's processes need numbers apart.
    pub first_user: u32,
}

/// No image gives numbers this high to its own users.
const FIRST_USER: u32 = 61_000;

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
        // (part of the name, window planned for, takes images). The last two from
        // Google Cloud's pages of the models, read 2026-12-30.
        const KNOWN: [(&str, u32, bool); 9] = [
            // Wider by what their replies may be longer, so that the history
            // keeps its room. Both take a million tokens.
            ("claude", 232_000, true),
            ("gemini", 302_144, true),
            ("beam", 262_144, false),
            ("nemotron-3.5-super-vl", 262_144, true),
            ("gpt-oss", 131_072, false),
            ("glm", 131_072, false),
            ("kimi", 262_144, false),
            ("gemma-4", 262_144, true),
            // It reads three pictures a request at most, under MAX_IMAGES.
            ("llama-4-maverick", 524_288, false),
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
        // The one known model that gives less in a reply than is asked for here.
        let most = if name.contains("llama-4-maverick") {
            8_192
        } else if name.contains("claude") || name.contains("gemini") {
            64_000.min(window / 4)
        } else {
            32_000.min(window / 4)
        };
        let flag = |key: &str| match get(key).as_deref().map(str::trim) {
            Some("true") => Ok(Some(true)),
            Some("false") => Ok(Some(false)),
            Some(_) => Err(format!("{key} is neither true nor false")),
            None => Ok(None),
        };
        let images =
            flag("OM_PLE_IMAGES")?.unwrap_or_else(|| known.is_some_and(|(_, _, images)| *images));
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
            max_output: number("OM_PLE_MAX_OUTPUT_TOKENS")?.unwrap_or(most),
            images,
            effort: get("OM_PLE_REASONING_EFFORT").map(|v| v.trim().to_string()),
            cache_marks: name.contains("claude"),
            subagents,
            verified_reset: flag("OM_PLE_VERIFIED_RESET")?.unwrap_or(false),
            adaptive: flag("OM_PLE_ADAPTIVE")?.unwrap_or(false),
            token_limit: number("OM_PLE_TASK_TOKENS")?,
            risk_review: flag("OM_PLE_RISK_REVIEW")?.unwrap_or(false),
            blind_check: flag("OM_PLE_BLIND_CHECK")?.unwrap_or(false),
            first_user: number("OM_PLE_FIRST_USER")?.unwrap_or(FIRST_USER),
            library: get("OM_PLE_LIBRARY")
                .filter(|_| crate::library::BUILT)
                .map(Into::into),
            readers: get("OM_PLE_PYTHON")
                .zip(get("OM_PLE_READERS"))
                .map(|(python, folder)| Readers {
                    python: python.into(),
                    folder: folder.into(),
                }),
            model,
        })
    }
}

/// The streaming model port of one run.
pub struct StreamPort {
    settings: Settings,
    egress: Egress,
    /// The endpoint's key: kept out of all that is said of what it answers.
    key: String,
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
    // Filter only the provider presentation. The immutable plan still
    // authorizes and records each call, including attempts at hidden tools.
    pub(crate) adaptive_lead: Option<(std::sync::Arc<crate::plan::Desk>, Instant)>,
    /// The lead's desk: what it filed as hard constraints is shown again
    /// with the newest pointer to archived messages ([`crate::constraints`]).
    pub(crate) pins: Option<std::sync::Arc<crate::plan::Desk>>,
    /// The number of that pointer and what was shown with it. It is made once
    /// for each, so that the requests up to the next one begin alike.
    pinned: Option<(u32, String)>,
    /// Pictures of a request the endpoint took.
    taken: HashSet<String>,
    /// Pictures it refused: said to be left out, and not sent again.
    refused: HashSet<String>,
    /// The last reply was empty, and the next request says so.
    silent: bool,
    /// Replies are asked for whole, because a streamed one had no usage.
    whole: bool,
    /// The endpoint refused a request with a temperature, so none is sent.
    no_temperature: bool,
    /// When each call of the loop was sent and each piece of its reply came:
    /// the run's `times.log` ([`crate::receipts`]). No agent is told of it.
    times: Option<Writer>,
    /// The loop's calls so far.
    calls: u32,
}

/// What the last ask of one call saw, for the times log. A call the port asked
/// again changed is one call of the loop, and its times are the last ask's.
struct Seen {
    request: Digest32,
    sent: Instant,
    when: Arrivals,
    how: How,
    /// Where each piece of the stream was whole.
    pieces: Vec<usize>,
    details: Details,
}

impl Seen {
    fn new(request: Digest32) -> Seen {
        Seen {
            request,
            sent: Instant::now(),
            when: Arrivals::default(),
            how: How::NoReply,
            pieces: Vec::new(),
            details: Details::default(),
        }
    }

    fn call(&self, n: u32, log: &Writer) -> Call {
        let at = |at| log.reading(at);
        let ends = self.pieces.iter();
        Call {
            n,
            request: self.request,
            sent: at(self.sent),
            answered: self.when.headers.map(at),
            how: self.how,
            cached: self.details.cached,
            thinking: self.details.thinking,
            pieces: ends.filter_map(|end| self.when.at(*end)).map(at).collect(),
        }
    }
}

/// Why an ask gave no reply.
enum Failed {
    /// The endpoint refused the request.
    Refused(ModelError),
    /// The reply holds neither text nor a call.
    Empty(ModelError),
    NoUsage(ModelError),
    Other(ModelError),
}

impl From<ModelError> for Failed {
    fn from(e: ModelError) -> Failed {
        match e.kind {
            ModelFailureKind::BadRequest | ModelFailureKind::Unsupported => Failed::Refused(e),
            _ if e.detail == NO_USAGE => Failed::NoUsage(e),
            _ => Failed::Other(e),
        }
    }
}

impl Failed {
    fn error(self) -> ModelError {
        match self {
            Failed::Refused(e) | Failed::Empty(e) | Failed::NoUsage(e) | Failed::Other(e) => e,
        }
    }
}

/// What one call has changed so far about a request the endpoint refuses.
#[derive(Default)]
struct Tried {
    context: u8,
    /// It was asked without the pictures not taken before.
    without_new: bool,
    /// It was asked once more as it was.
    again: bool,
    /// It was asked without any picture.
    without_all: bool,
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
            key: key.to_string(),
            session,
            shelf,
            cutoff,
            kept: HashMap::new(),
            named: 0,
            offered: Vec::new(),
            adaptive_lead: None,
            pins: None,
            pinned: None,
            taken: HashSet::new(),
            refused: HashSet::new(),
            silent: false,
            whole: false,
            no_temperature: false,
            times: None,
            calls: 0,
        })
    }

    /// Keeps in `log` when each call was sent and answered.
    pub fn timed(&mut self, log: Writer) {
        self.times = Some(log);
    }

    /// Closes the times log and gives its head: `None` where none was kept.
    pub fn close_times(&mut self) -> Option<Result<Digest32, String>> {
        let mut log = self.times.take()?;
        Some(log.close().map_err(|e| e.to_string()))
    }

    /// Changes what the next request says, by why this one failed. `false`
    /// when there is nothing left to change: the failure is the loop's.
    ///
    /// A refusal does not say what it is about, so the likeliest cause goes
    /// first: a picture the endpoint has not taken before, then an accident
    /// of the endpoint, then any picture. If the last of these fails too, it
    /// was not the pictures, and they are kept.
    fn change(
        &mut self,
        failed: &Failed,
        shown: &HashSet<String>,
        before: &HashSet<String>,
        tried: &mut Tried,
        cold: bool,
    ) -> bool {
        match failed {
            Failed::Empty(_) => !std::mem::replace(&mut self.silent, true),
            Failed::NoUsage(_) => !std::mem::replace(&mut self.whole, true),
            Failed::Other(_) => false,
            // Some models take no temperature. That goes first: it costs
            // nothing the model would have seen.
            Failed::Refused(_) if cold && !self.no_temperature => {
                self.no_temperature = true;
                self.session
                    .log("om-ple: a request at temperature 0 was refused; asking without one");
                true
            }
            Failed::Refused(e) => {
                let new: Vec<String> = shown.difference(&self.taken).cloned().collect();
                if !tried.without_new && !tried.again && !new.is_empty() {
                    tried.without_new = true;
                    self.refused.extend(new);
                    return true;
                }
                self.refused.clone_from(before);
                if !tried.again && e.kind == ModelFailureKind::BadRequest {
                    tried.again = true;
                    std::thread::sleep(REFUSED_WAIT);
                    return true;
                }
                // Without its new pictures there may be none to see here;
                // `shown` is of the last ask, so the shelf's are named.
                if !tried.without_all && (tried.without_new || !shown.is_empty()) {
                    tried.without_all = true;
                    self.refused.extend(self.shelf.keys());
                    return true;
                }
                false
            }
        }
    }

    /// The request's body, and the pictures it carries.
    fn render(
        &self,
        request: &ModelRequest,
        output: u32,
    ) -> Result<(Vec<u8>, HashSet<String>), ModelError> {
        let mut messages = Vec::new();
        for (i, message) in request.messages.iter().enumerate() {
            messages.push(self.message(message, i)?);
        }
        let (mut messages, shown) = self.with_images(&request.messages, messages);
        if self.silent {
            let ask = if request.tools.is_empty() {
                "Reply with the final answer, in plain text."
            } else {
                "Go on with the work by making the next tool call, or call finish if every deliverable is written and checked."
            };
            messages.push(vec![
                ("role".to_string(), Held::Text("user".to_string())),
                (
                    "content".to_string(),
                    Held::Text(format!(
                        "Your last reply was empty: it held neither text nor a tool call. {ask}"
                    )),
                ),
            ]);
        }
        if self.settings.cache_marks {
            // The first message and the last, each once.
            let last = messages.len() - 1;
            mark(&mut messages[0]);
            if last > 0 {
                mark(&mut messages[last]);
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
        out.extend_from_slice(format!(",\"max_tokens\":{}", output).as_bytes());
        if self.cold(request) {
            out.extend_from_slice(b",\"temperature\":0");
        }
        if let Some(effort) = &self.settings.effort {
            out.extend_from_slice(b",\"reasoning_effort\":");
            om_json::write_string(&mut out, effort);
        }
        out.extend_from_slice(if self.whole {
            b",\"stream\":false}"
        } else {
            b",\"stream\":true,\"stream_options\":{\"include_usage\":true}}"
        });
        Ok((out, shown))
    }

    /// Whether the request is sent at temperature 0: a subagent's is, by its
    /// plan; the lead's names none to the endpoint.
    fn cold(&self, request: &ModelRequest) -> bool {
        request.sampling.temperature_milli == 0 && !self.no_temperature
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
            Message::Notice {
                role: NoticeRole::Archived(n) | NoticeRole::Reset(n),
                text: t,
            } if self.pinned.as_ref().is_some_and(|(at, _)| at == n) => {
                let (_, kept) = self.pinned.as_ref().expect("just seen");
                plain("user", &[t.as_slice(), kept.as_bytes()].concat())
            }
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
    /// the pictures the run names. A refused one is named and left out.
    /// Gives the keys of those it shows too.
    fn with_images(
        &self,
        messages: &[Message],
        rendered: Vec<Fields>,
    ) -> (Vec<Fields>, HashSet<String>) {
        let mut sent = HashSet::new();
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
            let (mut names, mut left_out) = (Vec::new(), Vec::new());
            for (key, image) in shown {
                let name = key[..12.min(key.len())].to_string();
                if self.refused.contains(&key) {
                    left_out.push(name);
                    continue;
                }
                names.push(name);
                sent.insert(key);
                let url = format!("data:{};base64,{}", image.media, image.base64);
                parts.push(part(
                    "image_url",
                    Held::Map(vec![("url".to_string(), Held::Text(url))]),
                ));
            }
            let mut words = Vec::new();
            if !names.is_empty() {
                words.push(format!(
                    "The pictures of the tool results above, in order (sha256 {}).",
                    names.join(", ")
                ));
            }
            if !left_out.is_empty() {
                words.push(format!(
                    "Not shown, because refused by the model's endpoint: sha256 {}. You have not seen these. Look at a copy made by a program in another format or size, or read the file with a program.",
                    left_out.join(", ")
                ));
            }
            parts.push(part("text", Held::Text(words.join(" "))));
            out.push(vec![
                ("role".to_string(), Held::Text("user".to_string())),
                ("content".to_string(), Held::List(parts)),
            ]);
        }
        (out, sent)
    }

    /// Puts the arguments of a reply's calls into the shape their tools
    /// declare ([`crate::fit`]). What the model wrote stays in its history.
    fn fitted(&self, reply: &mut ModelReply, tools: &[ToolOffer]) {
        for call in &mut reply.calls {
            let CallArgs::Parsed { forward, .. } = &call.args else {
                continue;
            };
            let tool = tools.iter().find(|t| t.name == call.call.name);
            let Some(text) = tool.and_then(|t| fit(forward, &t.params)) else {
                continue;
            };
            self.session.log(&format!(
                "om-ple: the arguments of {} came in another shape than declared and were read in it",
                String::from_utf8_lossy(&call.call.name)
            ));
            call.args = wire::parse_arguments_typed(&text);
        }
    }

    /// Asks once, with the wall that is left.
    fn ask(&mut self, body: &[u8], ends: Instant, seen: &mut Seen) -> Result<ModelReply, Failed> {
        let wall = ends.saturating_duration_since(Instant::now());
        let may = self.session.meter().is_none_or(Meter::may_ask);
        if wall.is_zero() || !may || self.session.over() {
            return Err(http_failure(HttpError::TimedOut).into());
        }
        if self
            .settings
            .token_limit
            .is_some_and(|cap| self.session.reported() >= u64::from(cap))
        {
            self.session
                .log("om-ple: task token stop reached before model call");
            return Err(
                ModelError::new(ModelFailureKind::Unsupported, "task token stop reached").into(),
            );
        }
        // An endpoint may quote the key it was sent back in its refusal.
        let withheld = |text: &str| om_json::withhold(text, &self.key, "[key withheld]");
        let failed = |mut e: ModelError| {
            e.detail = withheld(&e.detail);
            self.session.log(&format!("om-ple: {e}"));
            Failed::from(e)
        };
        // An error of the reading below quotes a few bytes of the reply, and
        // the key cut short is not known by its spelling. So where the reply
        // holds the key, whole or over two events, nothing of it is quoted.
        let unread = |mut e: ModelError, reply: &[u8]| {
            let parts = events(reply).concat();
            let holds = |said: &[u8]| {
                let said = String::from_utf8_lossy(said);
                withheld(&said) != said
            };
            if holds(reply) || holds(&parts) {
                if let Some((head, _)) = e.detail.split_once("seen=") {
                    e.detail = format!("{head}its words are left out, for they hold the key)");
                }
            }
            failed(e)
        };
        let answer = self
            .egress
            .post(body, wall, &mut seen.when, &|| self.session.over())
            .map_err(|e| failed(http_failure(e)))?;
        if !(200..300).contains(&answer.status) {
            // The failure's own words hold only the head of this.
            // Withheld before it is cut short, so that no part of the key is
            // left at a cut.
            let said = withheld(&String::from_utf8_lossy(&answer.body));
            let head: String = said.chars().take(2000).collect();
            self.session
                .log(&format!("om-ple: the model endpoint said {head}"));
            // What kind of failure it is is read from the body as it came.
            let mut e = wire::status_failure(answer.status, &answer.body);
            e.detail = wire::status_failure(answer.status, said.as_bytes()).detail;
            return Err(failed(e));
        }
        let streamed = answer
            .header("content-type")
            .is_some_and(|ct| ct.to_ascii_lowercase().contains("text/event-stream"));
        (seen.how, seen.pieces) = match (streamed, self.whole) {
            (true, _) => (How::Streamed, piece_ends(&answer.body)),
            (false, false) => (How::AnsweredWhole, Vec::new()),
            (false, true) => (How::NotAsked, Vec::new()),
        };
        seen.details = details(&answer.body, streamed);
        self.named += 1;
        let (reply_number, mut n) = (self.named, 0);
        let mut got = assemble(&answer.body, streamed, || {
            n += 1;
            format!("r{reply_number}.{}", n - 1)
        })
        .map_err(|e| unread(e, &answer.body))?;
        let reply = wire::parse_reply(
            &got.body,
            wire::Reading {
                reasoned: false,
                typed: true,
                left_form: false,
            },
        )
        .map_err(|e| unread(e, &got.body))?;
        self.session.usage(
            &self.settings.model,
            u64::from(reply.usage.prompt_tokens),
            u64::from(reply.usage.completion_tokens),
            got.cached,
        );
        self.session.log(&format!(
            "om-ple: a model call took {} tokens in and {} out; cached={}, task_total={}",
            reply.usage.prompt_tokens,
            reply.usage.completion_tokens,
            got.cached,
            self.session.reported()
        ));
        if got.empty {
            let e = ModelError::new(
                ModelFailureKind::ServerError,
                "the reply holds neither text nor a call",
            );
            self.session.log(&format!("om-ple: {e}"));
            return Err(Failed::Empty(e));
        }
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

/// The counts an endpoint gives beside the two every reply has.
fn details(body: &[u8], streamed: bool) -> Details {
    if !streamed {
        return Details::of_reply(body);
    }
    let of = |e: &Vec<u8>| Some(Details::of_reply(e)).filter(|d| *d != Details::default());
    events(body).iter().rev().find_map(of).unwrap_or_default()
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
        self.calls = self.calls.saturating_add(1);
        let mut seen = Seen::new(Digest32::ZERO);
        let reply = self.asked(request, wall_millis, &mut seen);
        if let Some(log) = &mut self.times {
            let call = seen.call(self.calls, log);
            // The first failure ends the log and is kept by it: the close
            // says it. A record that breaks is not the work's end.
            let _ = log.append(&What::Call(call));
        }
        reply
    }
}

impl StreamPort {
    /// Takes down what is to be shown with the newest pointer to archived
    /// messages, when it is new.
    fn pin(&mut self, request: &ModelRequest) {
        let Some(desk) = &self.pins else { return };
        let newest = request.messages.iter().rev().find_map(|m| match m {
            Message::Notice {
                role: NoticeRole::Archived(n) | NoticeRole::Reset(n),
                ..
            } => Some(*n),
            _ => None,
        });
        let Some(n) = newest else { return };
        if self.pinned.as_ref().is_some_and(|(at, _)| *at == n) {
            return;
        }
        let kept = crate::constraints::pinned(desk).unwrap_or_default();
        self.session.log(&format!(
            "om-ple: history shortened ({n}), {} bytes of constraints and givens shown again",
            kept.len()
        ));
        // The loop's record holds the pointer without this, so the board does.
        if let Err(e) = desk
            .board
            .note("pinned", &[("with", &n.to_string()), ("text", &kept)])
        {
            self.session.log(&format!("om-ple: {e}"));
        }
        self.pinned = Some((n, kept));
    }

    /// Asks for one call of the loop, changed and asked again where that
    /// can mend it.
    fn asked(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
        seen: &mut Seen,
    ) -> Result<ModelReply, ModelError> {
        if !request.tools.is_empty() {
            self.offered.clone_from(&request.tools);
            if let Some((desk, ends)) = &self.adaptive_lead {
                if !crate::second::wanted(desk) {
                    self.offered.retain(|tool| {
                        tool.name != b"second_route"
                            || crate::second::risk_offer(
                                desk,
                                ends.saturating_duration_since(Instant::now()),
                            )
                    });
                }
                if !desk.brigade() {
                    let busy = crate::team::at_work(desk).is_some();
                    let left = ends.saturating_duration_since(Instant::now());
                    let expand = !busy && desk.can_expand(left);
                    let certify = expand
                        || (!busy
                            && left >= crate::delegate::LEAST_TO_SIGN
                            && desk.needs_limit_reader());
                    self.offered.retain(|tool| match tool.name.as_slice() {
                        b"delegate" => expand,
                        b"certify_givens" => certify,
                        b"team" => busy,
                        b"integrate" | b"sign_off" => false,
                        _ => true,
                    });
                }
            }
        }
        self.pin(request);
        let mut ends = Instant::now() + Duration::from_millis(wall_millis);
        if let Some(cutoff) = self.cutoff {
            ends = ends.min(cutoff);
        }
        let before = self.refused.clone();
        let mut tried = Tried::default();
        let mut output = request.sampling.max_output_tokens;
        loop {
            let (body, shown) = self.render(request, output)?;
            *seen = Seen::new(sha256(&body));
            let failed = match self.ask(&body, ends, seen) {
                Ok(mut reply) => {
                    self.fitted(&mut reply, &request.tools);
                    self.silent = false;
                    self.taken.extend(shown);
                    return Ok(reply);
                }
                Err(failed) => failed,
            };
            // Keep every observation and instruction. Reduce only the reply
            // allowance, at most twice, under the original call deadline.
            if let Failed::Other(e) = &failed {
                if e.kind == ModelFailureKind::ContextLength {
                    let smaller = (output / 2).max(512);
                    if smaller >= output || tried.context >= 2 {
                        return Err(failed.error());
                    }
                    output = smaller;
                    tried.context += 1;
                    self.session.log(&format!(
                        "om-ple: context full, retry with max_tokens={output}"
                    ));
                    continue;
                }
            }
            if !self.change(&failed, &shown, &before, &mut tried, self.cold(request)) {
                return Err(failed.error());
            }
            self.session
                .log("om-ple: the request is changed and asked again");
        }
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
        let gemma = read(&[("MODEL_NAME", "gemma-4-26b"), base]).unwrap();
        assert_eq!((gemma.window, gemma.max_output), (262_144, 32_000));
        let llama = read(&[("MODEL_NAME", "llama-4-maverick"), base]).unwrap();
        assert_eq!((llama.window, llama.max_output), (524_288, 8_192));
        let gemini = read(&[("MODEL_NAME", "gemini-4-hydrogen"), base]).unwrap();
        assert_eq!((gemini.window, gemini.max_output), (302_144, 64_000));
        assert!(gemma.images && !llama.images);
        let blind = |v| read(&[("MODEL_NAME", "claude-x"), base, ("OM_PLE_BLIND_CHECK", v)]);
        assert!(!beam.blind_check && blind("true").unwrap().blind_check);
        assert!(blind("yes").unwrap_err().contains("OM_PLE_BLIND_CHECK"));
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

    use crate::stand::{self, Stand};
    use om_harness::ir::harness_loop::Sampling;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};

    fn port(stand: &Stand) -> StreamPort {
        let settings = stand.desk.settings.clone();
        let session = stand.desk.session.clone();
        StreamPort::new(
            settings,
            "test-key",
            &Proxies::default(),
            session,
            ImageShelf::default(),
            None,
        )
        .unwrap()
    }

    fn request(messages: Vec<Message>) -> ModelRequest {
        ModelRequest {
            messages,
            tools: Vec::new(),
            sampling: Sampling {
                temperature_milli: 1000,
                top_p_milli: 1000,
                max_output_tokens: 4096,
                seed: None,
            },
        }
    }

    fn assistant(text: &str, calls: &[&str]) -> Message {
        Message::Assistant {
            text: text.into(),
            calls: calls
                .iter()
                .map(|id| CallRef {
                    id: (*id).into(),
                    name: b"f".to_vec(),
                    raw_arguments: b"{}".to_vec(),
                })
                .collect(),
            reasoning: None,
        }
    }

    fn body(port: &StreamPort, messages: Vec<Message>) -> String {
        let (body, _) = port.render(&request(messages), 16).unwrap();
        String::from_utf8(body).unwrap()
    }

    #[test]
    fn a_window_of_nothing_is_no_window() {
        let why = read(&[
            ("MODEL_NAME", "new"),
            ("MODEL_BASE_URL", "https://h"),
            ("OM_PLE_CONTEXT_WINDOW", "0"),
        ]);
        assert!(why.unwrap_err().contains("not a positive whole number"));
    }

    #[test]
    fn a_reply_in_the_history_says_what_it_held() {
        let stand = stand::desk("x");
        let port = port(&stand);
        for (message, content) in [
            (assistant("", &["a"]), r#""content":null"#),
            (assistant("", &[]), r#""content":"(cut off)""#),
            (assistant("t", &[]), r#""content":"t""#),
        ] {
            let said = body(&port, vec![message]);
            assert!(said.contains(content), "{said}");
        }
    }

    #[test]
    fn the_first_and_the_last_message_are_marked_once_each() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        port.settings.cache_marks = true;
        let user = |t: &str| Message::User(t.into());
        for (messages, marks) in [
            (vec![user("a")], 1),
            (vec![user("a"), user("b"), user("c")], 2),
        ] {
            let said = body(&port, messages);
            assert_eq!(said.matches("cache_control").count(), marks, "{said}");
        }
    }

    #[test]
    fn a_mark_is_put_beside_what_is_not_text() {
        for (content, marked) in [
            (
                Held::Text(String::new()),
                r#"{"content":"","cache_control":{"type":"ephemeral"}}"#,
            ),
            (
                Held::List(vec![Held::Map(Vec::new())]),
                r#"{"content":[{"cache_control":{"type":"ephemeral"}}]}"#,
            ),
        ] {
            let mut m = vec![("content".to_string(), content)];
            mark(&mut m);
            let mut out = Vec::new();
            Held::Map(m).write(&mut out);
            assert_eq!(String::from_utf8(out).unwrap(), marked);
        }
    }

    #[test]
    fn pictures_past_the_most_are_left_out_from_the_oldest() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        let keys: Vec<String> = (0..25u8)
            .map(|n| port.shelf.put("image/png", &[n]))
            .collect();
        port.refused.insert(keys[24].clone());
        let results = keys
            .iter()
            .map(|key| Message::ToolResult {
                call_id: b"c".to_vec(),
                text: crate::tools::image_line(key, "image/png", 1).into_bytes(),
            })
            .collect();
        let (said, shown) = port.render(&request(results), 16).unwrap();
        let said = String::from_utf8(said).unwrap();
        let sent: Vec<bool> = keys.iter().map(|k| shown.contains(k)).collect();
        let want: Vec<bool> = (0..25).map(|n| (10..24).contains(&n)).collect();
        assert_eq!(sent, want);
        assert_eq!(said.matches("data:image/png").count(), 14);
        assert_eq!(said.matches("The pictures of the tool results").count(), 1);
        assert_eq!(said.matches("Not shown, because refused").count(), 1);
        // With none refused, and with all refused.
        port.refused.clear();
        assert!(!body_of_one(&port, &keys[0]).contains("Not shown"));
        port.refused.insert(keys[0].clone());
        assert!(!body_of_one(&port, &keys[0]).contains("The pictures of"));
    }

    fn body_of_one(port: &StreamPort, key: &str) -> String {
        let text = crate::tools::image_line(key, "image/png", 1).into_bytes();
        body(
            port,
            vec![Message::ToolResult {
                call_id: b"c".to_vec(),
                text,
            }],
        )
    }

    #[test]
    fn what_a_failure_changes_in_the_next_request() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        let refused = |kind| Failed::Refused(ModelError::new(kind, "no"));
        let empty = || Failed::Empty(ModelError::new(ModelFailureKind::ServerError, "e"));
        let none = HashSet::new();
        let new: HashSet<String> = ["p".to_string()].into();
        let mut tried = Tried::default();
        assert!(port.change(&empty(), &none, &none, &mut tried, true));
        assert!(port.silent && !port.change(&empty(), &none, &none, &mut tried, true));
        // A reply without usage is asked for whole, once.
        let silent = || Failed::NoUsage(ModelError::new(ModelFailureKind::ServerError, "u"));
        assert!(port.change(&silent(), &none, &none, &mut tried, true));
        assert!(port.whole && !port.change(&silent(), &none, &none, &mut tried, true));
        // The temperature goes first, once.
        let bad = refused(ModelFailureKind::BadRequest);
        assert!(port.change(&bad, &new, &none, &mut tried, true));
        assert!(port.no_temperature && port.refused.is_empty());
        // Then the new pictures, then the same again, then all of them.
        assert!(port.change(&bad, &new, &none, &mut tried, true));
        assert_eq!(port.refused, new);
        assert!(port.change(&bad, &new, &none, &mut tried, true));
        assert!(tried.again && port.refused.is_empty());
        assert!(port.change(&bad, &none, &none, &mut tried, true));
        assert!(!port.change(&bad, &new, &none, &mut tried, true));
        // Pictures the endpoint has taken before are not the new ones.
        let mut tried = Tried::default();
        port.taken.clone_from(&new);
        let other = refused(ModelFailureKind::Unsupported);
        assert!(port.change(&other, &new, &none, &mut tried, false));
        assert!(!tried.without_new && !tried.again && tried.without_all);
    }

    #[test]
    fn no_call_is_made_when_it_may_not_be() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        let mut seen = Seen::new(Digest32::ZERO);
        let timed_out =
            |port: &mut StreamPort, ends, seen: &mut Seen| match port.ask(b"{}", ends, seen) {
                Err(e) => e.error().kind == ModelFailureKind::TimedOut,
                Ok(_) => false,
            };
        // Nothing listens on the port: a call that is made fails otherwise.
        let later = Instant::now() + Duration::from_secs(5);
        assert!(!timed_out(&mut port, later, &mut seen));
        assert!(timed_out(&mut port, Instant::now(), &mut seen));
        let packet = stand.packet("frame", crate::packet::Role::Engineer, &[], "true");
        let meter = stand.desk.meters.open(&packet, later);
        meter.halt("x", true);
        port.session = port.session.metered(meter);
        assert!(timed_out(&mut port, later, &mut seen));
    }

    /// An endpoint that answers its n-th request with `answer(n)` and counts
    /// them.
    fn endpoint(
        port: &mut StreamPort,
        answer: impl Fn(usize) -> (u16, &'static str) + Send + 'static,
    ) -> Arc<Mutex<usize>> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        port.egress = Egress::new(&url, "test-key", &Proxies::default()).unwrap();
        let count = Arc::new(Mutex::new(0));
        let counted = count.clone();
        std::thread::spawn(move || {
            for (n, stream) in listener.incoming().enumerate() {
                let mut reader = BufReader::new(stream.unwrap());
                let mut len = 0;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line.trim_end().is_empty() {
                        break;
                    }
                    if let Some(v) = line.strip_prefix("Content-Length: ") {
                        len = v.trim_end().parse().unwrap();
                    }
                }
                reader.read_exact(&mut vec![0; len]).unwrap();
                *counted.lock().unwrap() += 1;
                let (status, text) = answer(n);
                let _ = write!(
                    reader.get_mut(),
                    "HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{text}",
                    text.len()
                );
            }
        });
        count
    }

    #[test]
    fn a_full_context_is_asked_again_twice_with_less_to_write() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        let asked = endpoint(&mut port, |_| {
            (400, r#"{"error":{"code":"context_length_exceeded"}}"#)
        });
        let got = port.complete(&request(vec![Message::User(b"u".to_vec())]), 20_000);
        assert_eq!(got.unwrap_err().kind, ModelFailureKind::ContextLength);
        assert_eq!(*asked.lock().unwrap(), 3);
    }

    #[test]
    fn an_id_left_out_or_given_twice_is_the_ports_own() {
        let stand = stand::desk("x");
        let mut port = port(&stand);
        const REPLY: &str = r#"{"choices":[{"message":{"tool_calls":[
            {"index":0,"id":"x","function":{"name":"f","arguments":"{}"}},
            {"index":1,"function":{"name":"g","arguments":"{}"}},
            {"index":1,"id":"x","function":{}},
            {"index":2,"function":{"name":"h","arguments":"{}"}}]},"finish_reason":"tool_calls"}],
            "usage":{"prompt_tokens":1,"completion_tokens":1,"prompt_tokens_details":{"cached_tokens":1}}}"#;
        endpoint(&mut port, |_| (200, REPLY));
        let messages = vec![Message::User(b"u".to_vec())];
        let reply = port.complete(&request(messages), 20_000).unwrap();
        let first = &reply.calls[0].call.id;
        let ids: Vec<String> = port.kept[first]
            .calls
            .iter()
            .map(|c| c.id.clone())
            .collect();
        assert_eq!(ids, ["x", "r1_1", "r1_2"]);
        // The count of the cache is read from a whole reply too.
        assert_eq!(details(REPLY.as_bytes(), false).cached, Some(1));
        let streamed = format!(
            "data: {}\r\n\r\ndata: {{\"choices\":[]}}\r\n\r\n",
            REPLY.replace('\n', " ")
        );
        assert_eq!(details(streamed.as_bytes(), true).cached, Some(1));
    }

    /// What is done next follows from why a call failed.
    #[test]
    fn a_failure_is_known_by_its_kind_and_its_words() {
        let of = |kind, why: &str| Failed::from(ModelError::new(kind, why));
        let bad = of(ModelFailureKind::BadRequest, NO_USAGE);
        assert!(matches!(bad, Failed::Refused(_)));
        let silent = of(ModelFailureKind::ServerError, NO_USAGE);
        assert!(matches!(silent, Failed::NoUsage(_)));
        let other = of(ModelFailureKind::ServerError, "it broke");
        assert!(matches!(other, Failed::Other(_)));
    }
}
