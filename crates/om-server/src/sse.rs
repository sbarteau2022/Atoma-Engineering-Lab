//! Server-sent-event response body fed by an engine event channel.

use crate::engine::Event;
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
    first: Option<Event>,
    rx: mpsc::Receiver<Event>,
    /// Terminal event met while coalescing; sent as the next frame.
    held: Option<Event>,
    finished: bool,
    sent: u64,
}

impl SseBody {
    pub(crate) fn new(first: Event, rx: mpsc::Receiver<Event>) -> Self {
        Self {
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
            Event::Done { reason, prefix_hit_tokens } => Bytes::from(format!(
                "event: done\ndata: {{\"reason\":\"{}\",\"tokens\":{},\"prefix_hit_tokens\":{}}}\n\n",
                reason.as_str(),
                self.sent,
                prefix_hit_tokens
            )),
            Event::Error(e) => Bytes::from(format!("event: error\ndata: {}\n\n", crate::http::error_json(&e))),
            Event::Token(_) => unreachable!("terminal() is only called with Done or Error"),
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
