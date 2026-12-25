//! Server-sent-event response body fed by an engine event channel.
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.

use crate::engine::{reference_label_json, Event};
use bytes::Bytes;
use hyper::body::{Body, Frame};
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{ready, Context, Poll};
use std::time::Duration;
use tokio::sync::mpsc;
use tokio::time::{sleep, Instant, Sleep};

/// Most tokens coalesced into one `token` event when several are ready.
const MAX_TOKENS_PER_FRAME: usize = 64;

/// A comment line, which the event-stream format has readers ignore.
const KEEP_ALIVE: &[u8] = b": keep-alive\n\n";

/// Says [`KEEP_ALIVE`] on a stream that has sent nothing for a while, so that
/// a client can tell a server that is still reading its prompt from one that
/// is gone, and a proxy does not close the connection. The event-stream
/// standard advises one "every 15 seconds or so" (HTML, section 9.2.7).
pub(crate) struct Beat {
    every: Duration,
    /// When the stream last sent anything.
    last: Instant,
    timer: Pin<Box<Sleep>>,
}

impl Beat {
    pub(crate) fn new(every: Duration) -> Self {
        Self {
            every,
            last: Instant::now(),
            timer: Box::pin(sleep(every)),
        }
    }

    /// Something went out. The timer is not moved, only the time it is held
    /// against: a token costs one reading of the clock.
    pub(crate) fn sent(&mut self) {
        self.last = Instant::now();
    }

    /// The comment line, once the stream has been silent for `every`.
    pub(crate) fn poll(&mut self, cx: &mut Context<'_>) -> Poll<Bytes> {
        loop {
            ready!(self.timer.as_mut().poll(cx));
            let due = self.last + self.every;
            if due <= Instant::now() {
                self.sent();
                self.timer.as_mut().reset(self.last + self.every);
                return Poll::Ready(Bytes::from_static(KEEP_ALIVE));
            }
            self.timer.as_mut().reset(due);
        }
    }
}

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
    beat: Beat,
}

impl SseBody {
    /// `labelled` is true when the engine is the reference executor: the
    /// stream then opens with an `engine` event and its terminal frame
    /// carries the same label. `keep_alive`: see [`Beat`].
    pub(crate) fn new(
        first: Event,
        rx: mpsc::Receiver<Event>,
        labelled: bool,
        keep_alive: Duration,
    ) -> Self {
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
            beat: Beat::new(keep_alive),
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
            Event::Admitted | Event::Token(_) => {
                unreachable!("terminal() is only called with Done or a failure")
            }
            failure => {
                let failure = crate::http::Failure::of_event(&failure)
                    .expect("every other event is a failure");
                Bytes::from(format!(
                    "event: error\ndata: {}\n\n",
                    failure.json(self.labelled)
                ))
            }
        }
    }

    /// The next frame the engine's events make; `None` after the last.
    fn next(&mut self, cx: &mut Context<'_>) -> Poll<Option<Bytes>> {
        if self.finished {
            return Poll::Ready(None);
        }
        if let Some(bytes) = self.preamble.take() {
            return Poll::Ready(Some(bytes));
        }
        if let Some(ev) = self.held.take() {
            return Poll::Ready(Some(self.terminal(ev)));
        }
        let first = loop {
            let ev = match self.first.take() {
                Some(ev) => ev,
                // `None`: the sender was dropped with no terminal event.
                None => ready!(self.rx.poll_recv(cx))
                    .unwrap_or(Event::Error(om_ir::OmError::EngineGone)),
            };
            match ev {
                Event::Admitted => {}
                Event::Token(t) => break t,
                other => return Poll::Ready(Some(self.terminal(other))),
            }
        };
        let mut toks = vec![first];
        while toks.len() < MAX_TOKENS_PER_FRAME {
            match self.rx.try_recv() {
                Ok(Event::Admitted) => {}
                Ok(Event::Token(t)) => toks.push(t),
                Ok(other) => {
                    self.held = Some(other);
                    break;
                }
                Err(_) => break,
            }
        }
        Poll::Ready(Some(self.tokens(&toks)))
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
        let bytes = match this.next(cx) {
            Poll::Ready(Some(bytes)) => {
                this.beat.sent();
                bytes
            }
            Poll::Ready(None) => return Poll::Ready(None),
            Poll::Pending => ready!(this.beat.poll(cx)),
        };
        Poll::Ready(Some(Ok(Frame::data(bytes))))
    }

    fn is_end_stream(&self) -> bool {
        self.finished
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;

    /// The timer runs from the last thing sent and not from its own start.
    #[tokio::test]
    async fn a_comment_goes_out_only_when_nothing_else_has() {
        const LONG: Duration = Duration::from_secs(3600);
        // The timer has run out, and something was sent just now: no comment,
        // and the timer now waits for that moment.
        let mut beat = Beat {
            every: LONG,
            last: Instant::now(),
            timer: Box::pin(sleep(Duration::ZERO)),
        };
        let due = beat.last + LONG;
        for _ in 0..100 {
            let silent = poll_fn(|cx| Poll::Ready(beat.poll(cx).is_pending())).await;
            assert!(silent, "a stream that is speaking says no comment");
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
        assert!(poll_fn(|cx| Poll::Ready(beat.poll(cx).is_pending())).await);
        assert_eq!(beat.timer.deadline(), due);
        // Silent for as long as it may be: one comment, and then the next
        // stretch begins.
        let mut beat = Beat::new(Duration::from_millis(20));
        let before = Instant::now();
        for n in 1..=3u32 {
            let line = poll_fn(|cx| beat.poll(cx)).await;
            assert_eq!(line, ": keep-alive\n\n");
            assert!(before.elapsed() >= Duration::from_millis(19) * n, "{n}");
        }
    }
}
