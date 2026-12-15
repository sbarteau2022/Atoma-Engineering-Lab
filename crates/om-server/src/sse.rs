//! Server-sent-event response body fed by an engine event channel.
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.

use crate::engine::{reference_label_json, Event};
use bytes::Bytes;
use hyper::body::{Body, Frame};
use std::convert::Infallible;
use std::pin::Pin;
use std::task::{Context, Poll};
use tokio::sync::mpsc;

/// Most tokens coalesced into one `token` event when several are ready.
const MAX_TOKENS_PER_FRAME: usize = 64;

/// Streams `event: token` frames, then exactly one terminal frame
/// (`done` or `error`). Dropping it closes the event channel, which is the
/// engine's cancellation signal.
pub(crate) struct SseBody {
    /// Sent before anything else when the engine is the reference executor:
    /// one `engine` event that says so. Also repeated in the terminal frame.
    preamble: Option<Bytes>,
    labelled: bool,
    first: Option<Event>,
    rx: mpsc::Receiver<Event>,
    /// Terminal event met while coalescing; sent as the next frame.
    held: Option<Event>,
    finished: bool,
    sent: u64,
}

impl SseBody {
    /// `labelled` is true when the engine is the reference executor: the
    /// stream then opens with an `engine` event and its terminal frame
    /// carries the same label.
    pub(crate) fn new(first: Event, rx: mpsc::Receiver<Event>, labelled: bool) -> Self {
        let preamble = labelled.then(|| {
            Bytes::from(format!(
                "event: engine\ndata: {}\n\n",
                reference_label_json()
            ))
        });
        Self {
            preamble,
            labelled,
            first: Some(first),
            rx,
            held: None,
            finished: false,
            sent: 0,
        }
    }

    fn terminal(&mut self, ev: Event) -> Bytes {
        self.finished = true;
        match ev {
            Event::Done {
                reason,
                prefix_hit_tokens,
            } => {
                let engine = if self.labelled {
                    format!(",\"engine\":{}", reference_label_json())
                } else {
                    String::new()
                };
                Bytes::from(format!(
                    "event: done\ndata: {{\"reason\":\"{}\",\"tokens\":{},\"prefix_hit_tokens\":{}{engine}}}\n\n",
                    reason.as_str(),
                    self.sent,
                    prefix_hit_tokens
                ))
            }
            Event::Token(_) => unreachable!("terminal() is only called with Done or a failure"),
            failure => {
                let failure = crate::http::Failure::of_event(&failure)
                    .expect("every event but Token and Done is a failure");
                Bytes::from(format!(
                    "event: error\ndata: {}\n\n",
                    failure.json(self.labelled)
                ))
            }
        }
    }

    fn tokens(&mut self, toks: &[u32]) -> Bytes {
        self.sent += toks.len() as u64;
        let mut s = String::with_capacity(32 + toks.len() * 7);
        s.push_str("event: token\ndata: {\"t\":[");
        for (i, t) in toks.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str(&t.to_string());
        }
        s.push_str("]}\n\n");
        Bytes::from(s)
    }
}

impl Body for SseBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
        let this = &mut *self;
        if this.finished {
            return Poll::Ready(None);
        }
        if let Some(bytes) = this.preamble.take() {
            return Poll::Ready(Some(Ok(Frame::data(bytes))));
        }
        if let Some(ev) = this.held.take() {
            return Poll::Ready(Some(Ok(Frame::data(this.terminal(ev)))));
        }
        let ev = match this.first.take() {
            Some(ev) => ev,
            None => match this.rx.poll_recv(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(Some(ev)) => ev,
                // Sender dropped with no terminal event.
                Poll::Ready(None) => Event::Error(om_ir::OmError::EngineGone),
            },
        };
        let first_tok = match ev {
            Event::Token(t) => t,
            other => return Poll::Ready(Some(Ok(Frame::data(this.terminal(other))))),
        };
        let mut toks = vec![first_tok];
        while toks.len() < MAX_TOKENS_PER_FRAME {
            match this.rx.try_recv() {
                Ok(Event::Token(t)) => toks.push(t),
                Ok(other) => {
                    this.held = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }
        Poll::Ready(Some(Ok(Frame::data(this.tokens(&toks)))))
    }

    fn is_end_stream(&self) -> bool {
        self.finished
    }
}
