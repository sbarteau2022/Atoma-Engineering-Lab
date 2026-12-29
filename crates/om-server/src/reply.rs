//! The reply half of the text routes: the engine's ids become text, and the
//! text goes out in the shape OpenAI clients read (ONE_MIND.md section 3.4.6).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.4.6,
//! after packet P2-31). No source file is carried.
//!
//! # What a reply is made of
//!
//! - **Text** is the egress of the generated ids through the checkpoint's
//!   compiled transducer program ([`om_transduce::EgressState`]), in order.
//!   An id of the request's stop set ends the reply and is not written out.
//!   Every other id is written with its bytes, special added tokens included:
//!   nothing is filtered, and the count of special ids is reported.
//! - **A character is never split.** Bytes of an unfinished character are held
//!   until the id that completes it. If the reply ends by length inside a
//!   character, the text stops before it and `om.egress.bytes_held` says how
//!   many bytes were left over. A reply that ends by a stop id inside a
//!   character is refused (see below): the model said it was finished, and
//!   what it wrote is not text.
//! - **`finish_reason`** is `stop` (a stop id was generated) or `length`
//!   (`max_tokens` ids were generated), as the engine reported it and as this
//!   module counted it.
//! - **`usage`** counts ids: the prompt's, and every id the engine generated,
//!   the stop id included.
//! - **`om`** is this server's own account, beside the standard fields:
//!   `decoding` (always `greedy`), the egress receipt, and the engine's
//!   `prefix_hit_tokens`.
//!
//! When the request offered tools and the model ended its reply itself, the
//! calls in the text become `tool_calls` (`tools.rs` states the form read),
//! `finish_reason` is `tool_calls`, and `content` is the text before the first
//! call or null. `om.tool_calls` is then `{"read": n}`. A reply that opened a
//! call and left the form, or that `max_tokens` ended after a call opened, has
//! none: its `content` is the whole text, and `om.tool_calls` is `{"refused":
//! why, "at": n, "id": id, "name": name}`, `at` the byte of the content where
//! the first call opens and `name` null when it was not read.
//!
//! A streamed reply (`"stream": true`) is a server-sent-event stream of
//! unnamed `data:` events, each one JSON object, closed by `data: [DONE]`.
//! It opens when the engine has taken the request, before a token exists; the
//! chat route opens with a chunk that carries the role. The last chunk with a
//! choice carries `finish_reason` and `om`. `usage` rides on it too, unless
//! the request asked for `stream_options.include_usage`: then every chunk
//! says `"usage": null` and one more follows, with empty `choices` and the
//! counts. While there is nothing to send, a comment line goes out every
//! `sse_keep_alive_ms`, which a reader of event streams ignores.
//!
//! **A stream that ends without `data: [DONE]` is not a whole reply**, however
//! cleanly its connection or its HTTP/2 stream closed: a failure ends the body
//! in order, after an event that holds the error, and a program that ends cuts
//! what it is still sending.
//!
//! A streamed reply to a request that offered tools says its words as they
//! come and holds back what may be the start of a call. A call is sent when
//! the reply has ended, whole, in one chunk of `tool_calls`: it is a call only
//! if the whole reply keeps to the form, so a part of one would be a guess.
//! What was held and is no call goes out as content then. Joined together, the
//! chunks say what the whole reply says, `om.tool_calls` included.
//!
//! # What ends a reply early
//!
//! Nothing is replaced or guessed. Ids that do not spell UTF-8, an id outside
//! the vocabulary, or a stop id met while a character is unfinished, end the
//! reply with a typed failure that names the id and its index or the bytes
//! held (HTTP 500 `egress_refused`; in a stream, one `data:` event holding the
//! same error object, and no `[DONE]`).
//!
//! An engine whose events contradict each other or the request ends the reply
//! the same way with HTTP 503 `engine_fault`. The cases checked are: `stop`
//! without a stop id; `length` after a stop id; a token after a stop id; more
//! ids than `max_tokens` (refused at the id that crosses it, so a faulty
//! engine cannot make this edge hold more text than the request allowed); and
//! `length` with fewer ids than `max_tokens`. The engine seam has two ends,
//! `stop` and `length`; an engine that can end for another cause, such as a
//! full context, has to bring a third end with it before it is linked.
//!
//! # Stated limits
//!
//! - Reasoning is not split from the answer. With a template that opens a
//!   thinking block, `content` holds the thinking, its closing marker and the
//!   answer, as generated.
//! - No `logprobs`, one choice.
//! - `created` is this machine's clock in seconds at the time of the reply. It
//!   is in no record and no digest.
//! - Differences from the OpenAI shape that a strict client would see: `usage`
//!   is on the closing chunk of a stream that did not ask for it; completion
//!   chunks carry no `logprobs` member; a `model` that is not the one served
//!   answers 400 `invalid`, not 404; `id` is the route's prefix and this
//!   process's request number, which starts again at 1 with every start; an
//!   entry of `GET /v1/models` has no `created`.
//! - No text is made of the reference executor's ids: they are not a model's
//!   output, and a byte-level vocabulary read at arbitrary ids rarely spells
//!   UTF-8. On that engine the text routes keep answering ids (see
//!   `text_route` in [`crate::http`]), so nothing here carries its label.

use crate::engine::{Event, FinishReason};
use crate::http::Failure;
use crate::sse::Beat;
use crate::text::{TextEdge, TextRoute};
use crate::tools::{opens, read_calls, words, LeftForm, Offered};
use bytes::Bytes;
use hyper::body::{Body, Frame};
use om_ir::OmError;
use om_transduce::{EgressReceipt, EgressState};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{ready, Context, Poll};
use std::time::Duration;
use tokio::sync::mpsc;

/// Most tokens written into one chunk when several are ready.
const MAX_TOKENS_PER_CHUNK: usize = 64;

/// What every part of one reply has in common.
#[derive(Clone, Debug)]
pub(crate) struct Shape {
    pub route: TextRoute,
    /// The edge's sequence number of the request.
    pub id: u64,
    /// Seconds since 1970 on this machine's clock.
    pub created: u64,
    /// The served name; the request's `model` when the server has none; empty
    /// when neither names one.
    pub model: String,
    pub prompt_tokens: usize,
    /// A streamed reply gives its counts on a chunk of their own
    /// (`stream_options.include_usage`).
    pub usage_chunk: bool,
}

/// What the text of a reply came to when tools were offered.
struct Read {
    /// How many bytes of the text are its `content`.
    words: usize,
    /// The calls as OpenAI clients read them; none when none were read.
    calls: Vec<Value>,
    /// `om.tool_calls`.
    account: Value,
}

impl Shape {
    fn base(&self, object: &str) -> Value {
        let prefix = match self.route {
            TextRoute::Completions => "cmpl",
            TextRoute::ChatCompletions => "chatcmpl",
        };
        json!({
            "id": format!("{prefix}-{}", self.id),
            "object": object,
            "created": self.created,
            "model": self.model,
        })
    }

    /// The whole reply of a request that did not ask for a stream and offered
    /// `tools`.
    pub(crate) fn collected(&self, text: &str, end: &End, tools: &[Offered]) -> Value {
        let (object, choice) = match self.route {
            TextRoute::Completions => (
                "text_completion",
                json!({"index": 0, "text": text, "finish_reason": end.reason.as_str(), "logprobs": null}),
            ),
            TextRoute::ChatCompletions => (
                "chat.completion",
                json!({
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": end.reason.as_str(),
                    "logprobs": null,
                }),
            ),
        };
        let mut v = self.base(object);
        v["choices"] = json!([choice]);
        v["usage"] = self.usage(end);
        v["om"] = self.account(end);
        if !tools.is_empty() {
            let read = self.read(text, end, tools);
            v["om"]["tool_calls"] = read.account;
            if !read.calls.is_empty() {
                let choice = &mut v["choices"][0];
                choice["finish_reason"] = json!("tool_calls");
                choice["message"]["content"] = match &text[..read.words] {
                    "" => Value::Null,
                    words => json!(words),
                };
                choice["message"]["tool_calls"] = read.calls.into();
            }
        }
        v
    }

    /// The calls in the whole text of a reply to a request that offered
    /// `tools`.
    fn read(&self, text: &str, end: &End, tools: &[Offered]) -> Read {
        let found = match (end.reason, opens(text)) {
            (FinishReason::Length, Some(at)) => Err(LeftForm {
                why: "max_tokens ended the reply".to_string(),
                at,
                call: 0,
                name: None,
            }),
            _ => read_calls(text, tools),
        };
        match found {
            Ok(None) => Read {
                words: text.len(),
                calls: Vec::new(),
                account: json!({"read": 0}),
            },
            Ok(Some(found)) => Read {
                words: found.before.len(),
                account: json!({"read": found.calls.len()}),
                calls: found
                    .calls
                    .iter()
                    .enumerate()
                    .map(|(k, c)| {
                        json!({
                            "id": format!("call-{}-{k}", self.id),
                            "type": "function",
                            "function": {"name": c.name, "arguments": c.arguments},
                        })
                    })
                    .collect(),
            },
            Err(e) => Read {
                words: text.len(),
                calls: Vec::new(),
                account: json!({
                    "refused": e.why,
                    "at": e.at,
                    "id": format!("call-{}-{}", self.id, e.call),
                    "name": e.name,
                }),
            },
        }
    }

    fn stream_object(&self) -> &'static str {
        match self.route {
            TextRoute::Completions => "text_completion",
            TextRoute::ChatCompletions => "chat.completion.chunk",
        }
    }

    /// What every chunk of a stream has. A client that asked for the counts
    /// on their own chunk is told on each of the others that they are not
    /// there, as the interface has it.
    fn part(&self) -> Value {
        let mut v = self.base(self.stream_object());
        if self.usage_chunk {
            v["usage"] = Value::Null;
        }
        v
    }

    /// The chunk a chat stream opens with. The completion route has none.
    fn opening(&self) -> Option<Value> {
        match self.route {
            TextRoute::Completions => None,
            TextRoute::ChatCompletions => {
                let mut v = self.part();
                v["choices"] = json!([{
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": null,
                }]);
                Some(v)
            }
        }
    }

    fn chunk(&self, text: &str) -> Value {
        let mut v = self.part();
        v["choices"] = match self.route {
            TextRoute::Completions => json!([{"index": 0, "text": text, "finish_reason": null}]),
            TextRoute::ChatCompletions => {
                json!([{"index": 0, "delta": {"content": text}, "finish_reason": null}])
            }
        };
        v
    }

    /// The chunk that carries a chat reply's calls, all of them and whole.
    fn call_chunk(&self, mut calls: Vec<Value>) -> Value {
        for (k, call) in calls.iter_mut().enumerate() {
            call["index"] = k.into();
        }
        let mut v = self.part();
        v["choices"] = json!([{"index": 0, "delta": {"tool_calls": calls}, "finish_reason": null}]);
        v
    }

    /// The last chunk with a choice, and after it the counts when they were
    /// asked for on their own. `calls`: what the reply came to when tools were
    /// offered, and whether any call was read.
    fn closing(&self, end: &End, calls: Option<(Value, bool)>) -> Vec<Value> {
        let mut v = self.part();
        let reason = match calls {
            Some((_, true)) => "tool_calls",
            _ => end.reason.as_str(),
        };
        v["choices"] = match self.route {
            TextRoute::Completions => {
                json!([{"index": 0, "text": "", "finish_reason": reason}])
            }
            TextRoute::ChatCompletions => {
                json!([{"index": 0, "delta": {}, "finish_reason": reason}])
            }
        };
        v["om"] = self.account(end);
        if let Some((account, _)) = calls {
            v["om"]["tool_calls"] = account;
        }
        if !self.usage_chunk {
            v["usage"] = self.usage(end);
            return vec![v];
        }
        let mut counts = self.base(self.stream_object());
        counts["choices"] = json!([]);
        counts["usage"] = self.usage(end);
        vec![v, counts]
    }

    fn usage(&self, end: &End) -> Value {
        let prompt = self.prompt_tokens as u64;
        json!({
            "prompt_tokens": prompt,
            "completion_tokens": end.completion_tokens,
            "total_tokens": prompt + end.completion_tokens,
        })
    }

    fn account(&self, end: &End) -> Value {
        json!({
            "decoding": "greedy",
            "egress": {
                "ids": end.egress.ids_in,
                "bytes": end.egress.bytes_out,
                "special_ids": end.egress.special_ids,
                "bytes_held": end.egress.bytes_held,
            },
            "prefix_hit_tokens": end.prefix_hit_tokens,
        })
    }
}

/// How a reply ended, with its counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct End {
    pub reason: FinishReason,
    /// Every id the engine generated, the stop id included.
    pub completion_tokens: u64,
    pub egress: EgressReceipt,
    pub prefix_hit_tokens: u32,
}

/// Why a reply could not be finished.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Fault {
    /// The transducer refused the ids.
    Egress(OmError),
    /// The engine's events contradict each other.
    Engine(String),
}

impl Fault {
    pub(crate) fn failure(&self) -> Failure {
        match self {
            Fault::Egress(e) => Failure::egress_refused(e),
            Fault::Engine(message) => Failure::of_event(&Event::EngineFault(message.clone()))
                .expect("an engine fault is a failure"),
        }
    }
}

/// Turns one request's ids into text as they arrive, and checks the engine's
/// end against what it sent.
pub(crate) struct Writer {
    edge: Arc<TextEdge>,
    stop: Vec<u32>,
    /// The request's `max_tokens`: the most ids the engine may send.
    max_tokens: u32,
    state: EgressState,
    completion_tokens: u64,
    stopped_on: Option<u32>,
}

impl Writer {
    pub(crate) fn new(edge: Arc<TextEdge>, stop: Vec<u32>, max_tokens: u32) -> Self {
        Self {
            edge,
            stop,
            max_tokens,
            state: EgressState::new(),
            completion_tokens: 0,
            stopped_on: None,
        }
    }

    /// One id from the engine. Returns the text that is now complete, which
    /// is empty for a stop id and while a character is unfinished.
    pub(crate) fn token(&mut self, id: u32) -> Result<String, Fault> {
        if let Some(stop) = self.stopped_on {
            return Err(Fault::Engine(format!(
                "text.reply: the engine sent a token after a stop id (stop={stop}, token={id}, index={})",
                self.completion_tokens
            )));
        }
        if self.completion_tokens >= u64::from(self.max_tokens) {
            return Err(Fault::Engine(format!(
                "text.reply: the engine sent more tokens than the request allowed (max_tokens={}, token={id}, index={})",
                self.max_tokens, self.completion_tokens
            )));
        }
        self.completion_tokens += 1;
        if self.stop.contains(&id) {
            self.stopped_on = Some(id);
            return Ok(String::new());
        }
        self.state
            .push(self.edge.program(), id)
            .map_err(Fault::Egress)
    }

    /// The end the engine reported, checked against the ids it sent.
    pub(crate) fn end(&self, reason: FinishReason, prefix_hit_tokens: u32) -> Result<End, Fault> {
        match (reason, self.stopped_on) {
            (FinishReason::Stop, None) => Err(Fault::Engine(format!(
                "text.reply: the engine ended by stop without a stop id (tokens={})",
                self.completion_tokens
            ))),
            (FinishReason::Length, Some(stop)) => Err(Fault::Engine(format!(
                "text.reply: the engine ended by length after a stop id (stop={stop}, tokens={})",
                self.completion_tokens
            ))),
            (FinishReason::Length, None)
                if self.completion_tokens < u64::from(self.max_tokens) =>
            {
                Err(Fault::Engine(format!(
                    "text.reply: the engine ended by length before the request's limit (tokens={}, max_tokens={})",
                    self.completion_tokens, self.max_tokens
                )))
            }
            // The model said it was finished and left a character open. A
            // length end may stop inside a character; a stop may not.
            (FinishReason::Stop, Some(_)) => {
                let egress = self.state.clone().finish().map_err(Fault::Egress)?;
                Ok(self.ended(reason, egress, prefix_hit_tokens))
            }
            (FinishReason::Length, None) => {
                Ok(self.ended(reason, self.state.receipt(), prefix_hit_tokens))
            }
        }
    }

    fn ended(&self, reason: FinishReason, egress: EgressReceipt, prefix_hit_tokens: u32) -> End {
        End {
            reason,
            completion_tokens: self.completion_tokens,
            egress,
            prefix_hit_tokens,
        }
    }
}

fn data(v: &Value) -> Bytes {
    Bytes::from(format!("data: {v}\n\n"))
}

/// The event stream of a streamed text reply. Dropping it closes the event
/// channel, which is the engine's cancellation signal.
pub(crate) struct TextSse {
    shape: Shape,
    writer: Writer,
    first: Option<Event>,
    rx: mpsc::Receiver<Event>,
    /// An event met while gathering tokens for one chunk; handled next.
    held: Option<Event>,
    /// Frames ready to go out, in order.
    out: VecDeque<Bytes>,
    /// True once the frame that ends the stream is in `out`.
    closing: bool,
    finished: bool,
    beat: Beat,
    /// The tools the request offered. With any, the reply's text is kept, and
    /// what may be the start of a call is not sent as words.
    tools: Vec<Offered>,
    text: String,
    /// How many bytes of `text` went out as content.
    sent: usize,
    /// A call has opened: nothing more is sent until the reply has ended.
    opened: bool,
}

impl TextSse {
    pub(crate) fn new(
        shape: Shape,
        writer: Writer,
        tools: Vec<Offered>,
        first: Event,
        rx: mpsc::Receiver<Event>,
        keep_alive: Duration,
    ) -> Self {
        let out = shape.opening().iter().map(data).collect();
        Self {
            shape,
            writer,
            first: Some(first),
            rx,
            held: None,
            out,
            closing: false,
            finished: false,
            beat: Beat::new(keep_alive),
            tools,
            text: String::new(),
            sent: 0,
            opened: false,
        }
    }

    /// Queues what of `text` can go out now. Returns whether anything did.
    fn say(&mut self, text: &str) -> bool {
        if text.is_empty() {
            return false;
        }
        if self.tools.is_empty() {
            self.out.push_back(data(&self.shape.chunk(text)));
            return true;
        }
        self.text.push_str(text);
        if self.opened {
            return false;
        }
        // Read again from the line the last sent byte is on, not from the
        // start: what is before it has been judged.
        let line = self.text[..self.sent].rfind('\n').unwrap_or(0);
        let (words, opened) = words(&self.text[line..]);
        self.opened = opened;
        self.say_to(line + words)
    }

    /// Queues the kept text up to byte `to` as content.
    fn say_to(&mut self, to: usize) -> bool {
        if to <= self.sent {
            return false;
        }
        let chunk = self.shape.chunk(&self.text[self.sent..to]);
        self.sent = to;
        self.out.push_back(data(&chunk));
        true
    }

    /// The reply ended as it should: its last words, its calls, its counts.
    fn end(&mut self, end: &End) {
        let calls = (!self.tools.is_empty()).then(|| {
            let read = self.shape.read(&self.text, end, &self.tools);
            self.say_to(read.words);
            let any = !read.calls.is_empty();
            if any {
                let chunk = self.shape.call_chunk(read.calls);
                self.out.push_back(data(&chunk));
            }
            (read.account, any)
        });
        let last = self.shape.closing(end, calls);
        self.out.extend(last.iter().map(data));
        self.out.push_back(Bytes::from_static(b"data: [DONE]\n\n"));
        self.closing = true;
    }

    fn fail(&mut self, failure: &Failure) {
        self.out
            .push_back(Bytes::from(format!("data: {}\n\n", failure.json(false))));
        self.closing = true;
    }

    /// Takes one event and queues what it makes. Returns false when the event
    /// made nothing to send and the stream is still open.
    fn take(&mut self, ev: Event) -> bool {
        match ev {
            Event::Admitted => false,
            Event::Token(first) => {
                let mut text = String::new();
                let mut next = Some(first);
                let mut gathered = 0;
                while let Some(id) = next.take() {
                    match self.writer.token(id) {
                        Ok(s) => text.push_str(&s),
                        Err(fault) => {
                            self.say(&text);
                            self.fail(&fault.failure());
                            return true;
                        }
                    }
                    gathered += 1;
                    if gathered < MAX_TOKENS_PER_CHUNK {
                        match self.rx.try_recv() {
                            Ok(Event::Token(id)) => next = Some(id),
                            Ok(other) => self.held = Some(other),
                            Err(_) => {}
                        }
                    }
                }
                self.say(&text)
            }
            Event::Done {
                reason,
                prefix_hit_tokens,
            } => {
                match self.writer.end(reason, prefix_hit_tokens) {
                    Ok(end) => self.end(&end),
                    Err(fault) => self.fail(&fault.failure()),
                }
                true
            }
            failure => {
                let failure = Failure::of_event(&failure).expect("every other event is a failure");
                self.fail(&failure);
                true
            }
        }
    }
}

impl Body for TextSse {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = &mut *self;
        loop {
            if let Some(bytes) = this.out.pop_front() {
                if this.out.is_empty() && this.closing {
                    this.finished = true;
                }
                this.beat.sent();
                return Poll::Ready(Some(Ok(Frame::data(bytes))));
            }
            // A stream that is closing is finished once its last words left.
            if this.finished {
                return Poll::Ready(None);
            }
            let ev = match this.held.take().or_else(|| this.first.take()) {
                Some(ev) => ev,
                None => match this.rx.poll_recv(cx) {
                    Poll::Pending => {
                        let line = ready!(this.beat.poll(cx));
                        return Poll::Ready(Some(Ok(Frame::data(line))));
                    }
                    Poll::Ready(Some(ev)) => ev,
                    // Sender dropped with no terminal event.
                    Poll::Ready(None) => Event::Error(OmError::EngineGone),
                },
            };
            this.take(ev);
        }
    }

    fn is_end_stream(&self) -> bool {
        self.finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fault_keeps_its_kind_in_the_status_it_becomes() {
        let egress = Fault::Egress(OmError::Refused("transduce.egress: x (id=1)".into()));
        assert_eq!(
            egress.failure().json(false),
            r#"{"error":{"code":"egress_refused","message":"transduce.egress: x (id=1)"}}"#
        );
        let engine = Fault::Engine("text.reply: y (tokens=2)".into());
        assert_eq!(
            engine.failure().json(false),
            r#"{"error":{"code":"engine_fault","message":"text.reply: y (tokens=2)"}}"#
        );
    }

    #[test]
    fn calls_leave_a_reply_only_when_tools_were_offered_and_the_model_ended_it() {
        let shape = Shape {
            route: TextRoute::ChatCompletions,
            id: 7,
            created: 0,
            model: "m".into(),
            prompt_tokens: 3,
            usage_chunk: false,
        };
        let tools: Vec<crate::tools::Json> =
            serde_json::from_str(r#"[{"type":"function","function":{"name":"f"}}]"#).unwrap();
        let (_, tools) = crate::tools::offered(&tools).unwrap();
        let end = |reason| End {
            reason,
            completion_tokens: 5,
            egress: EgressReceipt::default(),
            prefix_hit_tokens: 0,
        };
        let call = "<tool_call>\n<function=f>\n</function>\n</tool_call>";
        let seen = |text: &str, reason, tools: &[Offered]| {
            let v = shape.collected(text, &end(reason), tools);
            let c = &v["choices"][0];
            (
                c["message"].clone(),
                c["finish_reason"].clone(),
                v["om"]["tool_calls"].clone(),
            )
        };
        let plain = |text: &str| json!({"role": "assistant", "content": text});
        let two = format!("Both.\n\n{call}\n{call}");
        let (message, reason, om) = seen(&two, FinishReason::Stop, &tools);
        // As the model wrote it; the template trims it when it comes back.
        assert_eq!(message["content"], json!("Both.\n\n"));
        let ids: Vec<&Value> = (0..2).map(|k| &message["tool_calls"][k]["id"]).collect();
        assert_eq!(ids, [&json!("call-7-0"), &json!("call-7-1")]);
        assert_eq!(
            message["tool_calls"][1]["function"],
            json!({"name": "f", "arguments": "{}"})
        );
        assert_eq!((reason, om), (json!("tool_calls"), json!({"read": 2})));
        assert_eq!(
            seen(call, FinishReason::Stop, &tools).0["content"],
            Value::Null
        );

        // The output limit ended it: none of its calls is one, whole or not.
        assert_eq!(
            seen(&two, FinishReason::Length, &tools),
            (
                plain(&two),
                json!("length"),
                json!({"refused": "max_tokens ended the reply", "at": 7, "id": "call-7-0", "name": null})
            )
        );
        assert_eq!(
            seen("no ca", FinishReason::Length, &tools),
            (plain("no ca"), json!("length"), json!({"read": 0}))
        );
        assert_eq!(
            seen(call, FinishReason::Stop, &[]),
            (plain(call), json!("stop"), Value::Null)
        );
        assert_eq!(
            seen("no call", FinishReason::Stop, &tools),
            (plain("no call"), json!("stop"), json!({"read": 0}))
        );
        let (message, reason, om) = seen("<tool_call>\nf()", FinishReason::Stop, &tools);
        assert_eq!(
            (message, reason),
            (plain("<tool_call>\nf()"), json!("stop"))
        );
        assert!(om["refused"].as_str().unwrap().contains("call=0"), "{om}");
        assert_eq!((&om["at"], &om["name"]), (&json!(0), &Value::Null));
    }

    /// The reply `om-harness-model` tests its reader on is one this server
    /// writes, byte for byte.
    #[test]
    fn a_reply_that_leaves_the_form_says_where_the_call_opens() {
        let shape = Shape {
            route: TextRoute::ChatCompletions,
            id: 7,
            created: 0,
            model: "m".into(),
            prompt_tokens: 3,
            usage_chunk: false,
        };
        let tools: Vec<crate::tools::Json> =
            serde_json::from_str(r#"[{"type":"function","function":{"name":"shell"}}]"#).unwrap();
        let (_, tools) = crate::tools::offered(&tools).unwrap();
        let end = End {
            reason: FinishReason::Stop,
            completion_tokens: 5,
            egress: EgressReceipt::default(),
            prefix_hit_tokens: 0,
        };
        let text = "Je l'écris.\n\n<tool_call>\n<function=shell>\n<parameter=script>\ntouch ran\n</function>\n</tool_call>";
        let said = shape.collected(text, &end, &tools);
        assert_eq!(
            said["om"]["tool_calls"],
            json!({
                "refused": "\"\\n</parameter>\\n\" is missing (call=0)",
                "at": "Je l'écris.\n\n".len(),
                "id": "call-7-0",
                "name": "shell",
            })
        );
        let kept = include_str!("../tests/fixtures/reply-left-form.json");
        assert_eq!(format!("{said:#}\n"), kept);
    }
}
