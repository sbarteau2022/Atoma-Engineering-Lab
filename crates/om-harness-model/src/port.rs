//! [`HttpModelPort`]: the one real [`om_harness::ModelPort`].
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! One `complete` call is one HTTP exchange: the request is rendered by
//! [`crate::wire`], posted to `<base>/v1/chat/completions` within the call's
//! wall budget, and the answer is read by [`crate::wire`] or becomes a typed
//! [`ModelFailureKind`]. The port does not retry (C54: retries live in the
//! loop). Every exchange is kept, byte for byte, for the recorder
//! ([`HttpModelPort::take_exchanges`]).
//!
//! # The context window
//!
//! The loop does not open without one (C103 a), and it must be one the
//! endpoint reported. The port takes it from the operator
//! ([`HttpConfig::context_window`], stated and recorded as such) or asks
//! `GET <base>/v1/models` and reads, from the entry whose `id` is the model
//! and from no other entry, the first of `max_model_len` (vLLM),
//! `context_length`, `context_window`, `max_context_length`, `n_ctx`, looked
//! for in the entry and in its `meta` object. Finding none leaves the window
//! unreported and the run refuses to open, saying so.
//!
//! # The token (packet HARDEN-1)
//!
//! A bearer token is held in [`om_hosted::endpoint::Secret`], the one key
//! type of the harness: it has no `Display` and its `Debug` prints the name
//! of the variable it was read from, never the value, so no `{:?}` of a
//! [`HttpConfig`] or of a port can print it. This client has no TLS, so a
//! request that carries a token is in the clear. [`HttpModelPort::connect`]
//! therefore refuses a configuration with a token whose host is not written
//! as a loopback address (`127.0.0.0/8` or `[::1]`), before anything is
//! sent, the `/v1/models` probe included. A name is not taken, `localhost`
//! included: it is resolved again at every request, and a hosts file or a
//! resolver can point it at another machine (the rule `om-server relay`
//! holds its own upstream to, review N-135-1). To reach an endpoint on
//! another machine with a key, run `om-server relay` on this one: it holds
//! the key and forwards over https.
//!
//! # Identity
//!
//! SHA-256 over the scheme text `om-harness-model-http-v1`, the chat route's
//! URL, the model name, whether a bearer token is sent (not the token), the context
//! window and where it came from, and, when the port has a lane (packet
//! SC-3), the text `lane` and the lane's canonical bytes (`om_ir::lane`).
//! Two ports with the same identity send the same requests to the same place.
//! A port with no lane has the identity it had before lanes existed.
//!
//! A port that asks for streams adds the text `stream`, because its requests
//! are other bytes.
//!
//! # Streams and times (packet TAP)
//!
//! With [`HttpConfig::reply`] at `Streamed` every reply is asked for piece by
//! piece and put together by [`crate::stream`]; the loop's record gets the
//! whole reply, and the exchange keeps the stream as it came. An endpoint
//! that answers whole all the same is read as before. With
//! [`HttpModelPort::set_times`] each `complete` writes one entry to the run's
//! times log, the ones that failed included, so its n-th call is the run's
//! n-th model attempt. A log that can no longer be written ends the run at
//! its next call, by name: what is not recorded does not go on.
//!
//! # The lane
//!
//! [`HttpConfig::lane`] or [`HttpModelPort::set_lane`] gives every request
//! the port sends a `lane` member: the priority class and the agent and
//! workflow ids `om-server` records with the submit. The port sends none when
//! it has none, and the server then takes the request as interactive. An
//! endpoint other than `om-server` may refuse a member it does not know
//! (OpenAI's does); `om-server relay` checks it and drops it.

use crate::http::{self, Arrivals, HttpError, Url};
use crate::stream::{self, Details};
use crate::wire::{self, Asked};
use om_harness::ir::harness_loop::{
    ModelFailureKind, ModelReply, ModelRequest, MAX_RAW_REPLY_BYTES,
};
use om_harness::{sha256, ModelError, ModelPort};
use om_hosted::endpoint::{is_loopback_literal, Secret};
use om_ir::digest::{unhex, Digest32};
use om_ir::lane::Lane;
use om_json as json;
use om_times::{Call, How, What};
use std::time::{Duration, Instant};

/// Hashed first in a port's identity.
pub const HTTP_MODEL_SCHEME: &str = "om-harness-model-http-v1";

/// The response header om-server sets on every answer (`with_request_id`,
/// crates/om-server/src/http.rs): a decimal `u64`. A value that does not read
/// as one is treated as absent; the exchange still keeps the bytes.
pub const REQUEST_ID_HEADER: &str = "x-om-request-id";

/// Set by om-server beside [`REQUEST_ID_HEADER`] on a reply whose request the
/// driver admitted (packet SEAL, crates/om-server/src/edge_log.rs): the
/// driver's ticket, a decimal `u64`, which is the run record's request id.
pub const TICKET_HEADER: &str = "x-om-ticket";

/// The id of the server's run record that holds the ticket: 64 lowercase hex
/// digits. Read only together with [`TICKET_HEADER`].
pub const RECORD_HEADER: &str = "x-om-record";

/// The record and ticket a reply names, when it names both well-formed; one
/// without the other, or either malformed, is treated as absent (the
/// exchange keeps the bytes, and a sealed run records the absence).
pub fn served_at_of(record: Option<&str>, ticket: Option<&str>) -> Option<(Digest32, u64)> {
    let ticket = ticket?.trim().parse::<u64>().ok()?;
    let record = Digest32(unhex(record?.trim())?);
    (record != Digest32::ZERO).then_some((record, ticket))
}

/// The most bytes of an event stream read from the wire. A stream is mostly
/// framing: what it assembles to may be at most [`MAX_RAW_REPLY_BYTES`].
const MAX_STREAM_BYTES: usize = 48 << 20;

/// Where a context window came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSource {
    /// The operator stated it.
    Operator,
    /// The endpoint reported it in `/v1/models`.
    Endpoint,
}

/// How to reach the endpoint.
#[derive(Debug)]
pub struct HttpConfig {
    /// `http://host[:port]` of the server; the paths `/v1/chat/completions`
    /// and `/v1/models` are appended. A trailing slash is dropped.
    pub base: String,
    pub model: String,
    /// Sent as `Authorization: Bearer <token>` when set, and then only to a
    /// host written as a loopback address (the module docs say why).
    pub bearer: Option<Secret>,
    /// The window to use instead of asking the endpoint.
    pub context_window: Option<u32>,
    /// Wall budget of the `/v1/models` probe.
    pub probe_millis: u64,
    /// Packet SC-3. The lane every request is sent in; `None` sends no
    /// `lane` member.
    pub lane: Option<Lane>,
    /// Read a reply's `reasoning_content` as its reasoning text (packet
    /// HAR-LIVE): true exactly for a plan with a live policy, which sends
    /// the text back. False reads the reply as every plan of version 1 to
    /// 10 does, the member ignored.
    pub reasoning: bool,
    /// The plan's calls are typed (packet KIT-3): [`wire::Reading::left_form`].
    pub typed_calls: bool,
    /// How replies are asked for (packet TAP).
    pub reply: Asked,
}

impl HttpConfig {
    /// No token, no lane, whole replies, and the window asked of the endpoint
    /// with a probe of 10 s.
    pub fn new(base: &str, model: &str) -> HttpConfig {
        HttpConfig {
            base: base.trim_end_matches('/').to_string(),
            model: model.to_string(),
            bearer: None,
            context_window: None,
            probe_millis: 10_000,
            lane: None,
            reasoning: false,
            typed_calls: false,
            reply: Asked::Whole,
        }
    }
}

/// What one exchange was, for the transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    /// The request body as sent.
    pub request: Vec<u8>,
    pub outcome: ExchangeOutcome,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExchangeOutcome {
    /// A response arrived: its status, `content-type` and body bytes.
    Response {
        status: u16,
        content_type: Option<String>,
        body: Vec<u8>,
    },
    /// No whole response arrived.
    Failed(String),
}

pub struct HttpModelPort {
    chat: Url,
    model: String,
    bearer: Option<Secret>,
    window: Option<u32>,
    window_source: Option<WindowSource>,
    /// The identity's bytes without the lane, so that a lane set after
    /// [`HttpModelPort::connect`] is hashed in the same way.
    identity_base: Vec<u8>,
    lane: Option<Lane>,
    identity: Digest32,
    exchanges: Vec<Exchange>,
    /// The `x-om-request-id` of the last response, when it carried one that
    /// reads as a decimal `u64`.
    served: Option<u64>,
    /// [`RECORD_HEADER`] and [`TICKET_HEADER`] of the last response
    /// ([`served_at_of`]).
    served_at: Option<(Digest32, u64)>,
    /// [`HttpConfig::reasoning`].
    reasoning: bool,
    /// [`HttpConfig::typed_calls`].
    typed_calls: bool,
    /// [`HttpConfig::reply`].
    reply: Asked,
    /// Where each call's times go, when the run is timed.
    times: Option<om_times::Writer>,
    /// How many times [`ModelPort::complete`] was asked.
    calls: u32,
}

/// The lane of a harness run's own calls (packet SC-3): interactive, no
/// agent id, and the run's workflow id, the first eight bytes of the plan
/// digest read little-endian. No run sends a call as background or gives an
/// agent id, the child runs of `om-loop dispatch` included: each takes the
/// lane of its own plan. Two runs of the same plan share a
/// workflow id; a per-run instance id is not built either. A digest whose
/// first eight bytes are zero has no id to give, and is refused by name.
pub fn run_lane(plan_digest: &Digest32) -> Result<Lane, ModelError> {
    let mut head = [0u8; 8];
    head.copy_from_slice(&plan_digest.0[..8]);
    let workflow = std::num::NonZeroU64::new(u64::from_le_bytes(head)).ok_or_else(|| {
        ModelError::new(
            ModelFailureKind::Unrenderable,
            format!("the plan digest's first eight bytes are zero, so the run has no workflow id (plan={plan_digest})"),
        )
    })?;
    Ok(Lane {
        class: om_ir::lane::LaneClass::INTERACTIVE,
        agent: None,
        workflow: Some(workflow),
    })
}

/// The bytes a port's identity is the digest of, before its lane: the
/// scheme, the chat URL, the model, whether a token is sent, the window and
/// where it came from, and whether replies are streamed.
fn identity_base_bytes(
    chat: &Url,
    model: &str,
    keyed: bool,
    window: Option<u32>,
    window_source: Option<WindowSource>,
    reply: Asked,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    for field in [
        HTTP_MODEL_SCHEME.as_bytes(),
        b"\0",
        chat.to_string().as_bytes(),
        b"\0",
        model.as_bytes(),
        b"\0",
        &[u8::from(keyed)],
        &window.unwrap_or(0).to_le_bytes(),
        &[match window_source {
            None => 0,
            Some(WindowSource::Operator) => 1,
            Some(WindowSource::Endpoint) => 2,
        }],
    ] {
        bytes.extend_from_slice(field);
    }
    if reply == Asked::Streamed {
        bytes.extend_from_slice(b"\0stream\0");
    }
    bytes
}

/// The identity [`HttpModelPort::connect`] gives a port of this endpoint and
/// model with the window stated, no lane and whole replies, without the key
/// in hand: `keyed` says whether one will be sent. A dispatch's model
/// answerer (finding 1 of the outside review, ONE_MIND.md §8.4.74) names it
/// in its coordinator policy when the policy file is read, so that `verify`
/// computes it again with no key. Refuses what `connect` refuses: an empty
/// model, a base with a path, a window of 0, a key for a host that is not
/// written as this machine.
pub fn stated_identity(
    base: &str,
    model: &str,
    keyed: bool,
    window: u32,
) -> Result<Digest32, ModelError> {
    let config = HttpConfig::new(base, model);
    let url = config.checked_base()?;
    if keyed && !is_loopback_literal(&url.host) {
        return Err(ModelError::new(
            ModelFailureKind::Unrenderable,
            format!(
                "{}: a bearer token is not sent over plain http to a host that is not this \
                 machine; point the endpoint at an om-server relay on 127.0.0.1",
                config.base
            ),
        ));
    }
    if window == 0 {
        return Err(ModelError::new(
            ModelFailureKind::Unrenderable,
            "the stated context window is 0",
        ));
    }
    let chat = url.with_path("/v1/chat/completions");
    Ok(identity_of(
        &identity_base_bytes(
            &chat,
            model,
            keyed,
            Some(window),
            Some(WindowSource::Operator),
            Asked::Whole,
        ),
        None,
    ))
}

/// The identity of a port: its base bytes, then the lane when it has one.
fn identity_of(base: &[u8], lane: Option<&Lane>) -> Digest32 {
    match lane {
        None => sha256(base),
        Some(lane) => {
            let mut bytes = base.to_vec();
            bytes.extend_from_slice(b"\0lane\0");
            lane.encode_into(&mut bytes);
            sha256(&bytes)
        }
    }
}

fn map_http(e: HttpError) -> ModelError {
    let kind = match &e {
        HttpError::Url(_) => ModelFailureKind::Unrenderable,
        HttpError::Connect(_) | HttpError::Io(_) | HttpError::Cut(_) => {
            ModelFailureKind::Connection
        }
        HttpError::TimedOut => ModelFailureKind::TimedOut,
        HttpError::Protocol(_) | HttpError::TooLarge(_) => ModelFailureKind::Malformed,
    };
    ModelError::new(kind, e.to_string())
}

const WINDOW_KEYS: [&str; 5] = [
    "max_model_len",
    "context_length",
    "context_window",
    "max_context_length",
    "n_ctx",
];

/// Why an `/v1/models` body gives no context window for a model. Each case
/// is a different thing for the operator to do, so each has its own words.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoWindow {
    /// The body is not strict JSON; the parser's words and where.
    NotJson(String),
    /// The body has no `data` array.
    NoList,
    /// The model is not among the ids listed (at most the first eight ids,
    /// and how many there are).
    NotListed { listed: Vec<String>, count: usize },
    /// The model is listed and its entry carries none of the members a
    /// window is read from.
    NoMember,
    /// The model is listed, and the first window member its entry carries is
    /// not a whole number from 1 to 4294967295. No other member is tried.
    BadValue { key: &'static str, value: String },
}

impl std::fmt::Display for NoWindow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NoWindow::NotJson(why) => write!(f, "the answer is not JSON ({why})"),
            NoWindow::NoList => write!(f, "the answer has no `data` list"),
            NoWindow::NotListed { listed, count } => write!(
                f,
                "the model is not listed (listed={listed:?}, count={count}); ask for a listed id, or state the context window"
            ),
            NoWindow::NoMember => write!(
                f,
                "the model's entry names no context window (members read: {}, also under `meta`); state the context window",
                WINDOW_KEYS.join(", ")
            ),
            NoWindow::BadValue { key, value } => write!(
                f,
                "the model's entry gives a context window that is not a whole number from 1 to 4294967295 ({key}={value})"
            ),
        }
    }
}

/// The window an `/v1/models` body reports for `model`, or why it gives none.
///
/// Only the entry whose `id` is `model` is read. Its own members are tried in
/// the order of the known names, then those under `meta`; the first one
/// present decides, and a value that cannot be a window is an answer too
/// (`BadValue`), not a reason to try the next.
pub fn window_from_models(body: &[u8], model: &str) -> Result<u32, NoWindow> {
    let root = json::parse(body)
        .map_err(|e| NoWindow::NotJson(format!("{e}, seen={}", json::excerpt(body, e.offset))))?;
    let data = root
        .get("data")
        .and_then(|m| m.value.as_array())
        .ok_or(NoWindow::NoList)?;
    // Only the entry of this model: the window of another model the server
    // also lists (or lists alone) says nothing about this one.
    let id_of = |e: &json::Node| {
        e.get("id")
            .and_then(|m| m.value.as_str().map(str::to_string))
    };
    let Some(entry) = data.iter().find(|e| id_of(e).is_some_and(|id| id == model)) else {
        return Err(NoWindow::NotListed {
            listed: data
                .iter()
                .filter_map(id_of)
                .take(8)
                .map(|id| id.chars().take(120).collect())
                .collect(),
            count: data.len(),
        });
    };
    fn first(node: &json::Node) -> Option<(&'static str, &json::Node)> {
        WINDOW_KEYS
            .iter()
            .find_map(|key| node.get(key).map(|m| (*key, &m.value)))
    }
    let (key, value) = first(entry)
        .or_else(|| entry.get("meta").and_then(|m| first(&m.value)))
        .ok_or(NoWindow::NoMember)?;
    value
        .as_i64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n >= 1)
        .ok_or_else(|| NoWindow::BadValue {
            key,
            value: String::from_utf8_lossy(value.bytes(body))
                .chars()
                .take(40)
                .collect(),
        })
}

impl HttpConfig {
    /// The endpoint's base URL, when the configuration may be used: the
    /// model has a name, the URL is `http://host:port` with no path, and a
    /// token is given only for this machine. Nothing is sent, so a caller
    /// can refuse a configuration before it writes anything (second review,
    /// finding HV2-6: `om-loop` asks before it makes the run's folder);
    /// [`HttpModelPort::connect`] asks again.
    pub fn checked_base(&self) -> Result<Url, ModelError> {
        if self.model.is_empty() {
            return Err(ModelError::new(
                ModelFailureKind::Unrenderable,
                "the model name is empty",
            ));
        }
        let base = Url::parse(&self.base).map_err(map_http)?;
        if base.path != "/" {
            return Err(ModelError::new(
                ModelFailureKind::Unrenderable,
                format!(
                    "the base URL has a path, give only http://host:port (base={})",
                    self.base
                ),
            ));
        }
        // Packet HARDEN-1. A token is never sent in the clear to another
        // machine, and this client has no TLS. Checked before the probe.
        if self.bearer.is_some() && !is_loopback_literal(&base.host) {
            return Err(ModelError::new(
                ModelFailureKind::Unrenderable,
                format!(
                    "{}: a bearer token is not sent over plain http to a host that is not this \
                     machine, and this client has no TLS; point --endpoint at an om-server relay \
                     on 127.0.0.1 (it holds the key and forwards over https), or write this \
                     machine as 127.0.0.1 or [::1] (a name, localhost included, is resolved at \
                     every request and is not trusted)",
                    self.base
                ),
            ));
        }
        Ok(base)
    }
}

impl HttpModelPort {
    /// Checks the configuration, finds the context window (stated, or asked
    /// of the endpoint) and derives the identity. A probe that fails is not
    /// an error: the window is then unreported and the loop will refuse to
    /// open; the reason is in the returned note.
    pub fn connect(config: HttpConfig) -> Result<(HttpModelPort, String), ModelError> {
        let base = config.checked_base()?;
        let chat = base.with_path("/v1/chat/completions");
        let headers = bearer_headers(&config.bearer);
        let (window, window_source, note) = match config.context_window {
            Some(w) if w >= 1 => (
                Some(w),
                Some(WindowSource::Operator),
                format!("context window {w} stated by the operator"),
            ),
            Some(_) => {
                return Err(ModelError::new(
                    ModelFailureKind::Unrenderable,
                    "the stated context window is 0",
                ))
            }
            None => {
                let models = base.with_path("/v1/models");
                match http::get(
                    &models,
                    &headers,
                    Duration::from_millis(config.probe_millis),
                    1 << 20,
                ) {
                    Ok(r) if (200..300).contains(&r.status) => {
                        match window_from_models(&r.body, &config.model) {
                            Ok(w) => (
                                Some(w),
                                Some(WindowSource::Endpoint),
                                format!("context window {w} reported by {models}"),
                            ),
                            Err(why) => (
                                None,
                                None,
                                format!(
                                    "{models} answered but gives no context window for {}: {why}",
                                    config.model
                                ),
                            ),
                        }
                    }
                    Ok(r) => (None, None, format!("{models} answered status {}", r.status)),
                    Err(e) => (None, None, format!("{models} failed: {e}")),
                }
            }
        };
        let bytes = identity_base_bytes(
            &chat,
            &config.model,
            config.bearer.is_some(),
            window,
            window_source,
            config.reply,
        );
        let port = HttpModelPort {
            chat,
            model: config.model,
            bearer: config.bearer,
            window,
            window_source,
            identity: identity_of(&bytes, config.lane.as_ref()),
            identity_base: bytes,
            lane: config.lane,
            exchanges: Vec::new(),
            served: None,
            served_at: None,
            reasoning: config.reasoning,
            typed_calls: config.typed_calls,
            reply: config.reply,
            times: None,
            calls: 0,
        };
        Ok((port, note))
    }

    /// `None` when no window was found.
    pub fn window_source(&self) -> Option<WindowSource> {
        self.window_source
    }

    /// Sends every later request in `lane`, and changes the identity to say
    /// so. Set it before the loop opens: the loop records the identity once,
    /// when it opens.
    pub fn set_lane(&mut self, lane: Lane) {
        self.identity = identity_of(&self.identity_base, Some(&lane));
        self.lane = Some(lane);
    }

    /// The lane requests are sent in, if any.
    pub fn lane(&self) -> Option<Lane> {
        self.lane
    }

    /// Times every later call in `log`.
    pub fn set_times(&mut self, log: om_times::Writer) {
        self.times = Some(log);
    }

    /// Closes the times log; `None` when the run has none. The error is the
    /// one that ended it, if one did.
    pub fn close_times(&mut self) -> Option<Result<Digest32, om_ir::OmError>> {
        self.times.take().map(|mut log| log.close())
    }

    /// The exchanges made since the last call, oldest first.
    pub fn take_exchanges(&mut self) -> Vec<Exchange> {
        std::mem::take(&mut self.exchanges)
    }
}

fn bearer_headers(bearer: &Option<Secret>) -> Vec<(String, String)> {
    bearer
        .as_ref()
        .map(|t| vec![t.bearer_header()])
        .unwrap_or_default()
}

impl ModelPort for HttpModelPort {
    fn identity(&self) -> Digest32 {
        self.identity
    }

    fn context_window(&self) -> Option<u32> {
        self.window
    }

    fn served_id(&self) -> Option<u64> {
        self.served
    }

    fn served_at(&self) -> Option<(Digest32, u64)> {
        self.served_at
    }

    fn complete(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
    ) -> Result<ModelReply, ModelError> {
        if let Some(Err(e)) = self.times.as_ref().map(om_times::Writer::check) {
            return Err(ModelError::new(
                ModelFailureKind::Unrenderable,
                format!("the run can no longer be timed, so it asks no more: {e}"),
            ));
        }
        self.calls = self.calls.saturating_add(1);
        let mut seen = Seen::new();
        let reply = self.ask(request, wall_millis, &mut seen);
        if let Some(log) = &mut self.times {
            let call = seen.call(self.calls, self.reply, log);
            // A failure is kept by the log, and the next call asks it.
            let _ = log.append(&What::Call(call));
        }
        reply
    }
}

/// What one call saw, for the times log.
struct Seen {
    request: Digest32,
    sent: Instant,
    when: Arrivals,
    /// Whether a reply came: a response of status 200 in a form asked for.
    answered: bool,
    /// Where each piece of a stream was whole; `None` when none came.
    pieces: Option<Vec<usize>>,
    details: Details,
}

impl Seen {
    fn new() -> Seen {
        Seen {
            request: Digest32::ZERO,
            sent: Instant::now(),
            when: Arrivals::default(),
            answered: false,
            pieces: None,
            details: Details::default(),
        }
    }

    fn call(&self, n: u32, asked: Asked, log: &om_times::Writer) -> Call {
        let how = match (self.answered, &self.pieces, asked) {
            (false, _, _) => How::NoReply,
            (true, Some(_), _) => How::Streamed,
            (true, None, Asked::Streamed) => How::AnsweredWhole,
            (true, None, Asked::Whole) => How::NotAsked,
        };
        let ends = self.pieces.iter().flatten();
        Call {
            n,
            request: self.request,
            sent: log.reading(self.sent),
            answered: self.when.headers.map(|at| log.reading(at)),
            how,
            cached: self.details.cached,
            thinking: self.details.thinking,
            pieces: ends
                .filter_map(|end| self.when.at(*end))
                .map(|at| log.reading(at))
                .collect(),
        }
    }
}

impl HttpModelPort {
    fn ask(
        &mut self,
        request: &ModelRequest,
        wall_millis: u64,
        seen: &mut Seen,
    ) -> Result<ModelReply, ModelError> {
        self.served = None;
        self.served_at = None;
        let body = wire::render_request(&self.model, request, self.lane.as_ref(), self.reply)?;
        seen.request = sha256(&body);
        seen.sent = Instant::now();
        let headers = bearer_headers(&self.bearer);
        let answer = http::post(
            &self.chat,
            &headers,
            &body,
            Duration::from_millis(wall_millis),
            match self.reply {
                Asked::Streamed => MAX_STREAM_BYTES,
                Asked::Whole => MAX_RAW_REPLY_BYTES,
            },
            &mut seen.when,
        );
        let response = match answer {
            Ok(r) => r,
            Err(e) => {
                self.exchanges.push(Exchange {
                    request: body,
                    outcome: ExchangeOutcome::Failed(e.to_string()),
                });
                return Err(map_http(e));
            }
        };
        let content_type = response.header("content-type").map(str::to_string);
        self.served = response
            .header(REQUEST_ID_HEADER)
            .and_then(|v| v.trim().parse::<u64>().ok());
        self.served_at = served_at_of(
            response.header(RECORD_HEADER),
            response.header(TICKET_HEADER),
        );
        self.exchanges.push(Exchange {
            request: body,
            outcome: ExchangeOutcome::Response {
                status: response.status,
                content_type: content_type.clone(),
                body: response.body.clone(),
            },
        });
        if !(200..300).contains(&response.status) {
            return Err(wire::status_failure(response.status, &response.body));
        }
        let is = |name: &str| {
            content_type.as_deref().is_some_and(|ct| {
                let media = ct.split(';').next().unwrap_or("").trim();
                media.eq_ignore_ascii_case(name)
            })
        };
        let whole = if self.reply == Asked::Streamed && is("text/event-stream") {
            seen.answered = true;
            seen.pieces = Some(stream::piece_ends(&response.body));
            let joined = stream::assemble(&response.body)?;
            seen.details = joined.details;
            joined.body
        } else if is("application/json") {
            seen.answered = true;
            // A longer one is refused below, and is not parsed.
            if response.body.len() <= MAX_RAW_REPLY_BYTES {
                seen.details = Details::of_reply(&response.body);
            }
            response.body
        } else {
            return Err(ModelError::new(
                ModelFailureKind::Malformed,
                format!(
                    "the reply's content-type is not application/json (status={}, content_type={content_type:?})",
                    response.status
                ),
            ));
        };
        // A run records no longer a reply than this, assembled or whole.
        if whole.len() > MAX_RAW_REPLY_BYTES {
            return Err(ModelError::new(
                ModelFailureKind::Malformed,
                format!(
                    "the reply is longer than a run records (bytes={}, max={MAX_RAW_REPLY_BYTES})",
                    whole.len()
                ),
            ));
        }
        let how = wire::Reading {
            reasoned: self.reasoning,
            // Packet HAR-OFFER: a request that offers a typed parameter
            // reads every argument as a value.
            typed: wire::offers_typed(request),
            left_form: self.typed_calls,
        };
        wire::parse_reply(&whole, how)
    }
}
