//! The seam between the HTTP edge and the engine.
//!
//! The edge never calls the engine. It puts a [`Submission`] on a bounded
//! channel and reads [`Event`]s back on a per-request channel. Three rules
//! follow from that shape:
//!
//! - **Backpressure.** The submission channel is bounded and the edge uses
//!   `try_send`, so a full queue is an immediate [`OmError::Busy`] (HTTP 429)
//!   and never an unbounded backlog.
//! - **Ordering.** Every submission carries a sequence number taken at the
//!   edge, so the engine side can order its inputs without a clock.
//! - **Cancellation.** When the client goes away the edge drops the event
//!   receiver. The engine sees `events.is_closed()` (or awaits
//!   `events.closed()`) and stops spending work on the request.

use om_ir::{HoleId, OmError};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// One generation request in token space. Text is a separate, unbuilt layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerateRequest {
    pub prompt_tokens: Vec<u32>,
    /// At least 1.
    pub max_new_tokens: u32,
    pub stop_tokens: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_new_tokens` reached.
    Length,
    /// A stop token was generated.
    Stop,
}

impl FinishReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            FinishReason::Length => "length",
            FinishReason::Stop => "stop",
        }
    }
}

/// What the engine reports for one request, in order. `Done` or `Error` is
/// always last; dropping the sender without either is reported to the client
/// as [`OmError::EngineGone`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    Token(u32),
    Done {
        reason: FinishReason,
        prefix_hit_tokens: u32,
    },
    Error(OmError),
}

/// A request on its way to the engine.
#[derive(Debug)]
pub struct Submission {
    /// Edge sequence number, unique and increasing for this process.
    pub id: u64,
    pub request: GenerateRequest,
    pub events: mpsc::Sender<Event>,
}

#[derive(Clone, Debug)]
enum Link {
    /// No engine in this process: every submission is hole `H-ENGINE-01`.
    Unlinked,
    Linked(mpsc::Sender<Submission>),
}

/// Cloneable handle the edge uses to reach the engine.
#[derive(Clone, Debug)]
pub struct EngineHandle {
    link: Link,
    next_id: Arc<AtomicU64>,
}

impl EngineHandle {
    /// A handle with no engine behind it. Generation fails loud with the hole.
    pub fn unlinked() -> Self {
        Self {
            link: Link::Unlinked,
            next_id: Arc::new(AtomicU64::new(1)),
        }
    }

    /// A handle and the receiving end the engine side reads. `queue` is the
    /// number of submissions that may wait before the edge answers `Busy`.
    pub fn channel(queue: usize) -> (Self, mpsc::Receiver<Submission>) {
        let (tx, rx) = mpsc::channel(queue.max(1));
        (
            Self {
                link: Link::Linked(tx),
                next_id: Arc::new(AtomicU64::new(1)),
            },
            rx,
        )
    }

    pub fn is_linked(&self) -> bool {
        matches!(self.link, Link::Linked(_))
    }

    /// Queue a request without waiting. Returns its sequence number and the
    /// event stream. `event_buffer` bounds how far the engine may run ahead
    /// of a slow client before its `send` waits.
    pub fn try_submit(
        &self,
        request: GenerateRequest,
        event_buffer: usize,
    ) -> Result<(u64, mpsc::Receiver<Event>), OmError> {
        let tx = match &self.link {
            Link::Unlinked => return Err(OmError::hole(HoleId::Engine01)),
            Link::Linked(tx) => tx,
        };
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, rx) = mpsc::channel(event_buffer.max(1));
        match tx.try_send(Submission {
            id,
            request,
            events,
        }) {
            Ok(()) => Ok((id, rx)),
            Err(mpsc::error::TrySendError::Full(_)) => Err(OmError::Busy),
            Err(mpsc::error::TrySendError::Closed(_)) => Err(OmError::EngineGone),
        }
    }
}
