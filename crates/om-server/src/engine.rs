//! The seam between the HTTP edge and the engine.
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.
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
//!
//! A handle is one of three things: **unlinked** (no engine in this process;
//! every submission is hole `H-ENGINE-01`), **linked** to whatever reads the
//! other end of its channel (the transport tests read it themselves), or
//! **driven**: linked to an executor through the scheduler driver
//! ([`crate::backend`]). A reply that came from the reference executor
//! ([`crate::reference`]) says so wherever the edge speaks (see
//! [`REFERENCE_LABEL`]); one from the MLX executor ([`crate::mlx`]) is a
//! model's output and carries no label.

use crate::edge_log::Gated;
use om_gate::CredentialDigest;
use om_ir::digest::Digest32;
use om_ir::lane::Lane;
use om_ir::text::Span;
use om_ir::{HoleId, OmError};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tokio::sync::mpsc;

/// What every reply from the reference executor says about itself, in the
/// words the edge uses everywhere (headers, JSON bodies, event streams, the
/// startup line). The reference executor is the CPU stand-in of
/// `om-engine-sys`: it loads no weights and computes its tokens as a
/// deterministic function of the plan, so they prove the machinery (the
/// scheduler, the driver, the logs), not a model.
pub const REFERENCE_LABEL: &str = "reference executor: the CPU stand-in of om-engine-sys; it loads no weights and its tokens are not a model's output";

/// The value of the `x-om-engine` header on every response the edge makes
/// (see [`crate::http`]) when the engine is the reference executor.
pub const REFERENCE_HEADER: &str = "reference-executor; loads-no-weights";

/// The `engine` object of a reference-executor server: in every JSON body and
/// event stream a generation route makes of a request it has read, and in
/// `GET /v1/models` and `GET /v1/engine`.
pub(crate) fn reference_label_json() -> Value {
    json!({
        "kind": "reference-executor",
        "loads_weights": false,
        "label": REFERENCE_LABEL,
    })
}

/// What a backend could not tell anyone, counted so that no reason
/// vanishes. Each count is also written to stderr, with its reason, when it
/// happens. `GET /v1/engine` reports all three.
#[derive(Debug, Default)]
pub struct Faults {
    cancel_refusals: AtomicU64,
    pump_faults: AtomicU64,
    lost_faults: AtomicU64,
}

impl Faults {
    /// Cancels of departed clients' requests that the driver refused for a
    /// reason other than "it had already ended", or that never ran.
    pub fn cancel_refusals(&self) -> u64 {
        self.cancel_refusals.load(Ordering::SeqCst)
    }

    /// Request pumps that ended abnormally (a panic).
    pub fn pump_faults(&self) -> u64 {
        self.pump_faults.load(Ordering::SeqCst)
    }

    /// Engine faults that found their client already gone.
    pub fn lost_faults(&self) -> u64 {
        self.lost_faults.load(Ordering::SeqCst)
    }

    pub(crate) fn count_cancel_refusal(&self) {
        self.cancel_refusals.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn count_pump_fault(&self) {
        self.pump_faults.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn count_lost_fault(&self) {
        self.lost_faults.fetch_add(1, Ordering::SeqCst);
    }
}

/// Which executor a backend drives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineKind {
    /// The CPU stand-in, which loads no weights.
    Reference,
    /// The MLX executor over a checkpoint with a passing PR-MLX-3 row.
    Mlx {
        /// `om-weights-digest-v1` of the loaded files, in hex.
        weights_digest: String,
        /// The ledger row that admits it.
        row: &'static str,
        /// The MLX version this build links.
        mlx_version: &'static str,
        /// What the backend was attached and planned with, each value with
        /// where it was read (packet B1-FACTS).
        facts: Vec<AttachFact>,
    },
}

/// One value a backend was attached or planned with, and where it was read:
/// a field of the checkpoint's files, of the admitting ledger row, an
/// executor requirement, an operator flag or a rule of the memory plan. It is
/// the entry of the run's activation record (packet INT-5).
pub use om_drive::ActivationEntry as AttachFact;

/// What `GET /v1/engine` reports of a backend: what was asked of it, as
/// numbers and words the operator gave, and the faults it could not pass on.
#[derive(Clone, Debug)]
pub struct BackendInfo {
    pub kind: EngineKind,
    /// `shadow` or `off`. The server cannot offer acting.
    pub regulator: &'static str,
    /// The combined identity digest the run stands for, in hex. On the
    /// reference executor no weights are loaded; the digest is the statement
    /// of which weights.
    pub identity: String,
    /// The digest of the activation served under, in hex: what the run
    /// manifest binds (packet INT-5).
    pub activation: String,
    /// The draft lane as the activation states it, and who chose it or what
    /// was measured; `None` when none was asked for (packet DRAFT-ON).
    pub draft: Option<AttachFact>,
    /// Where the run record is written at shutdown.
    pub run_dir: String,
    /// Pages in the K/V page pool.
    pub pages: u32,
    /// Tokens one page holds.
    pub page_tokens: u32,
    /// Sequences the scheduler runs at once, at most.
    pub max_running: u32,
    /// Requests that may wait for a place to run, at most.
    pub max_waiting: u32,
    /// Query tokens per step plan, prefill chunks and decode rows together.
    pub token_budget: u32,
    /// Most positions one request may take; `None` when only the pool bounds it.
    pub max_positions: Option<u32>,
    /// Prefix reuse: `off`, `pages` (token-chain hash index) or `dag` (the
    /// typed DAG, packet DAG-2b).
    pub prefix: &'static str,
    /// Steps the driver keeps in flight: 1, or 2 (packet ASYNC-1: the
    /// scheduler plans step N+1 while the engine runs step N). The depth
    /// served, which is 1 when the configuration can never plan a step
    /// ahead (packet F3-CAPTURE).
    pub pipeline_depth: u32,
    /// The depth asked (`--pipeline-depth`, or the engine's default).
    pub pipeline_depth_asked: u32,
    /// Why the configuration can never plan a step ahead
    /// (`om_sched::NoAhead::name`), `None` when some step may be.
    pub no_step_ahead: Option<&'static str>,
    /// The scheduler policy's name (packet SC-7, `--sched-policy`).
    pub sched_policy: &'static str,
    /// Messages the driver's ingress holds before a submit is refused.
    pub ingress: usize,
    pub faults: Arc<Faults>,
    /// Whether the driver thread still runs, and why it ended if not
    /// (packet WAL-1, audit B1 item 5): what `/healthz` answers from.
    pub liveness: Liveness,
    /// The id of the run record this backend writes (packet SEAL,
    /// [`crate::edge_log`]), sent as `x-om-record` on every reply of a
    /// request the driver admitted. `None` for a backend that writes none.
    pub record: Option<om_ir::digest::Digest32>,
}

/// Reads whether the engine behind a backend is alive. The default never
/// reports an end (nothing is watched): only the backend that spawned the
/// driver thread watches it.
#[derive(Clone, Default)]
pub struct Liveness {
    pub(crate) prior: crate::history::Prior,
    pub(crate) hypercore: Option<om_drive::hypercore::Watch>,
    engine: Option<Arc<dyn Fn() -> Option<String> + Send + Sync>>,
    record: RecordClosed,
}

/// Set once, with the reason, when a run record can take no more: the server
/// then refuses work before doing it, and `/healthz` answers 503. The reason
/// names no path.
pub(crate) type RecordClosed = Arc<std::sync::OnceLock<&'static str>>;

impl Liveness {
    /// Watches the driver thread behind `handle`.
    pub fn watching(handle: om_drive::ServiceHandle) -> Self {
        let hypercore = handle.hypercore();
        Self {
            hypercore: Some(hypercore),
            ..Self::from_fn(move || handle.stopped_why())
        }
    }

    /// Reads the engine's state from `read`: for an edge test that needs an
    /// engine that has stopped without stopping one.
    pub fn from_fn(read: impl Fn() -> Option<String> + Send + Sync + 'static) -> Self {
        Self {
            engine: Some(Arc::new(read)),
            hypercore: None,
            prior: Default::default(),
            record: RecordClosed::default(),
        }
    }

    /// `None` while the engine runs; why it ended once it has.
    pub fn stopped_why(&self) -> Option<String> {
        self.engine.as_ref().and_then(|read| read())
    }

    /// `None` while the run record takes entries; why it does not once it
    /// stopped.
    pub fn record_closed(&self) -> Option<&'static str> {
        self.record.get().copied()
    }

    /// The backend's end of [`Liveness::record_closed`].
    pub(crate) fn record(&self) -> RecordClosed {
        Arc::clone(&self.record)
    }
}

impl std::fmt::Debug for Liveness {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.stopped_why() {
            None => f.write_str("Liveness(alive)"),
            Some(why) => write!(f, "Liveness(stopped: {why})"),
        }
    }
}

/// One generation request in token space. The text routes turn text into one
/// ([`crate::text`]); `/v1/generate` takes ids as they are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GenerateRequest {
    pub prompt_tokens: Vec<u32>,
    /// At least 1.
    pub max_new_tokens: u32,
    pub stop_tokens: Vec<u32>,
    /// Packet DAG-2b. The typed spans the transducer gave the prompt (text
    /// routes); `None` on the token route. A backend whose prefix index is
    /// the typed DAG submits them; any other backend submits untyped, since
    /// spans name nothing in a page index.
    pub spans: Option<Vec<Span>>,
    /// Packet SC-3. The request's class, agent and workflow, from the body's
    /// `lane` member (read by `text::lane_of`); interactive with no agent
    /// and no workflow when the body names none. The driven backend records
    /// it with the submit. The `fcfs-lane` policies (`--sched-policy`)
    /// schedule by the class; nothing schedules by the agent or workflow id.
    pub lane: Lane,
    /// Packet SYS-1 (RELAY-2): a recorded reply to commit token by token
    /// (teacher forcing, [`om_sched::RequestSampling::Forced`]). `None` on
    /// every request the HTTP edge makes: a client never chooses the tokens
    /// it is answered with. Only the in-process load driver
    /// ([`crate::relay_load`]) sets it.
    pub forced: Option<Vec<u32>>,
}

/// Why a reply ended without a failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_new_tokens` reached.
    Length,
    /// A stop token was generated.
    Stop,
}

impl FinishReason {
    /// The word on the wire: `length` or `stop`.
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
    /// The engine took the request and its [`Ticket`] is set: what can still
    /// go wrong is a fault of the engine and no longer an answer about the
    /// request. A streamed reply opens on it, before the first token exists.
    /// An engine that never says it opens the reply with its first token.
    Admitted,
    Token(u32),
    Done {
        reason: FinishReason,
        prefix_hit_tokens: u32,
    },
    Error(OmError),
    /// The engine side is at a capacity it states, and the request may be
    /// sent again later: HTTP 429 with `retry-after`. The text has the house
    /// shape `site: what (key=value, ...)`.
    Backpressure(String),
    /// The engine side failed or stopped and says why: HTTP 503. The text has
    /// the house shape `site: what (key=value, ...)`.
    EngineFault(String),
}

/// What the edge knows of a request that the engine does not need, for its
/// log ([`crate::edge_log`]).
#[derive(Clone, Copy, Debug)]
pub struct Asked {
    /// SHA-256 of the HTTP body the request was read from (packet SEAL).
    pub body: Digest32,
    /// The sign-in decision that let it in.
    pub gated: Gated,
}

/// A request on its way to the engine.
#[derive(Debug)]
pub struct Submission {
    /// Edge sequence number, unique and increasing for this process.
    pub id: u64,
    pub request: GenerateRequest,
    pub events: mpsc::Sender<Event>,
    /// What the edge log states beside the ticket.
    pub asked: Asked,
    /// Whose prefix cache the request reads and fills, where a server tells
    /// principals apart ([`crate::auth`]); `None`: everyone's one.
    pub(crate) owner: Option<CredentialDigest>,
    /// Set by the backend to the driver's ticket once the driver admitted
    /// the request, before its first event is sent (packet SEAL).
    pub ticket: Ticket,
}

/// Where the driver's ticket of a request is left for the edge: set once, by
/// the backend, before the request's first event.
pub type Ticket = Arc<std::sync::OnceLock<u64>>;

#[derive(Clone, Debug)]
enum Link {
    /// No engine in this process: every submission is hole `H-ENGINE-01`.
    Unlinked,
    Linked(mpsc::Sender<Submission>),
    /// An executor behind the scheduler driver ([`crate::backend`]).
    Driven(mpsc::Sender<Submission>, Arc<BackendInfo>),
}

/// Cloneable handle the edge uses to reach the engine.
#[derive(Clone, Debug)]
pub struct EngineHandle {
    link: Link,
    next_id: Arc<AtomicU64>,
    /// The working memory the engine has needed beside its plan (packet
    /// AIN-8). `None`: the backend was started with no memory plan.
    memory: Option<Arc<om_drive::MemoryWatch>>,
}

impl EngineHandle {
    /// A handle with no engine behind it. Generation fails loud with the hole.
    pub fn unlinked() -> Self {
        Self {
            link: Link::Unlinked,
            next_id: Arc::new(AtomicU64::new(1)),
            memory: None,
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
                memory: None,
            },
            rx,
        )
    }

    /// As [`EngineHandle::channel`], for a backend over the scheduler driver:
    /// `GET /v1/engine` reports `info`, and the edge labels every reply when
    /// the executor is the reference one.
    pub fn driven_channel(queue: usize, info: BackendInfo) -> (Self, mpsc::Receiver<Submission>) {
        let (tx, rx) = mpsc::channel(queue.max(1));
        (
            Self {
                link: Link::Driven(tx, Arc::new(info)),
                next_id: Arc::new(AtomicU64::new(1)),
                memory: None,
            },
            rx,
        )
    }

    /// This handle, reporting the working memory `memory` follows.
    pub fn with_memory(self, memory: Option<Arc<om_drive::MemoryWatch>>) -> Self {
        Self { memory, ..self }
    }

    /// The working memory the engine has needed beside its plan, when it was
    /// started with one.
    pub fn memory(&self) -> Option<&om_drive::MemoryWatch> {
        self.memory.as_deref()
    }

    pub fn is_linked(&self) -> bool {
        matches!(self.link, Link::Linked(_) | Link::Driven(..))
    }

    /// Whether the engine behind this handle is the reference executor.
    pub fn is_reference(&self) -> bool {
        self.backend_info()
            .is_some_and(|i| i.kind == EngineKind::Reference)
    }

    /// What the backend was started with, when there is one.
    pub fn backend_info(&self) -> Option<&BackendInfo> {
        match &self.link {
            Link::Driven(_, info) => Some(info),
            _ => None,
        }
    }

    /// Queue a request without waiting, stating the body the request was
    /// read from and the decision that let it in. Returns its sequence
    /// number, the event stream, and where the driver's ticket will be once
    /// the request is admitted (packet SEAL). `event_buffer` bounds how far
    /// the engine may run ahead of a slow client before its `send` waits.
    pub fn try_submit_body(
        &self,
        request: GenerateRequest,
        event_buffer: usize,
        asked: Asked,
    ) -> Result<(u64, mpsc::Receiver<Event>, Ticket), OmError> {
        self.try_submit_owned(request, event_buffer, asked, None)
    }

    /// The same, saying whose prefix cache the request is for.
    pub(crate) fn try_submit_owned(
        &self,
        request: GenerateRequest,
        event_buffer: usize,
        asked: Asked,
        owner: Option<CredentialDigest>,
    ) -> Result<(u64, mpsc::Receiver<Event>, Ticket), OmError> {
        let tx = match &self.link {
            Link::Unlinked => return Err(OmError::hole(HoleId::Engine01)),
            Link::Linked(tx) | Link::Driven(tx, _) => tx,
        };
        // The place first and the id after, so that a request refused for
        // want of one takes no id and leaves no gap in them.
        let place = match tx.try_reserve() {
            Ok(place) => place,
            Err(mpsc::error::TrySendError::Full(())) => return Err(OmError::Busy),
            Err(mpsc::error::TrySendError::Closed(())) => return Err(OmError::EngineGone),
        };
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (events, rx) = mpsc::channel(event_buffer.max(1));
        let ticket = Ticket::default();
        place.send(Submission {
            id,
            request,
            events,
            asked,
            owner,
            ticket: Arc::clone(&ticket),
        });
        Ok((id, rx, ticket))
    }
}

#[cfg(test)]
mod tests {
    use super::Liveness;

    #[test]
    fn what_closes_the_record_is_read_back() {
        let watch = Liveness::default();
        assert_eq!(watch.record_closed(), None);
        watch.record().set("full").unwrap();
        assert_eq!(watch.record_closed(), Some("full"));
    }
}
