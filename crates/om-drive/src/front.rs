//! The thread front: a handle that submits, cancels and streams, in front of
//! one driver thread.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; this front answers audit findings F5 and F9 of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! Std threads and bounded std channels only; there is no runtime. The
//! [`Driver`] lives wholly inside its own thread (it is not `Send`: the
//! scheduler's policy shares the regulator with the pipeline through an
//! `Rc`), so a [`Service`] is built from a `Send` configuration and the
//! thread opens the driver itself.
//!
//! # One ordered ingress (audit F5, F9)
//!
//! Every submit, cancel, tick and shutdown from every client goes through one
//! bounded channel into the driver thread, which takes them in the order the
//! channel gives them and applies each to the scheduler as one input. The
//! scheduler's input log is therefore the ingress order, with the steps the
//! thread took between messages. Dropping a [`TokenStream`] sends a `Cancel`
//! on that same channel; it cannot overtake the submit it follows, because
//! the submit was acknowledged before the stream existed. A drop never waits:
//! when the channel is full the request is noted beside it, and the driver
//! takes what is noted before its next message.
//!
//! # Backpressure
//!
//! [`ServiceHandle::submit`] never blocks on a full ingress: it returns
//! [`SubmitError::IngressFull`], and the caller decides. The scheduler's own
//! bound on its waiting queue arrives as
//! `SubmitError::Rejected(DriveError::Refused(QueueFull))`.
//!
//! # Streams
//!
//! The driver thread never waits for a client. Each request has a queue of
//! its tokens, at most `max_new_tokens`, and its outcome, behind a mutex.
//! A client takes them one of two ways, and may mix them:
//!
//! - **Blocking:** [`TokenStream::next_token`] and [`TokenStream::outcome`]
//!   wait on the stream's condition variable. One thread per waiting client.
//! - **Async (packet PUMP-1):** [`TokenStream::recv`] and
//!   [`TokenStream::ended`] are futures. The stream keeps the waker of the
//!   last poll that found nothing; the driver thread wakes it when it pushes
//!   a token or ends the request. A waiting client holds no thread, so an
//!   async edge carries any number of live requests on its own workers. No
//!   runtime is named: the futures are `std::future`, polled by whatever
//!   executor the caller has.
//!
//! The driver thread pushes all of a request's tokens from a step before it
//! wakes that stream, and wakes each stream once per step, not once per token.
//!
//! If the driver thread ends for any reason, every stream it holds that has
//! not ended is ended with [`Outcome::DriverStopped`] by the stream's sink
//! being dropped, so no client waits forever, blocking or async.
//!
//! # Acks
//!
//! A submit, cancel or tick is answered on a one-shot reply slot that the
//! caller may wait on blocking ([`ServiceHandle::submit`],
//! [`ServiceHandle::cancel`]) or as a future
//! ([`ServiceHandle::submit_async`], [`ServiceHandle::cancel_async`]). A slot
//! the driver thread drops unanswered (it ended) answers
//! [`SubmitError::Closed`], as a dropped channel did.

use crate::activation::Activation;
use crate::config::{DriveConfig, EngineSpec};
use crate::driver::{DriveError, DriveStats, Driver, Outcome, ShutdownMode};
use crate::memory::{MemoryWatch, PlannedMemory};
use crate::pipeline::ServedDepth;
use crate::policy::refuse;
use crate::run::RunRecord;
use om_core::Identity;
use om_engine_sys::engine::{OverlapStats, StateCounts, StepProgramStats};
use om_ir::text::Span;
use om_ir::OmError;
use om_sched::types::{Lane, Request, RequestSampling};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::future::poll_fn;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::task::{Context, Poll, Waker};
use std::thread::JoinHandle;

/// What a client asks for; the handle assigns the request id (the ticket).
#[derive(Clone, Debug, PartialEq)]
pub struct SubmitSpec {
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    pub sampling: RequestSampling,
    pub stop_tokens: Vec<u32>,
    pub cache_salt: Vec<u8>,
    /// In scheduler ticks (see [`ServiceHandle::tick`]).
    pub deadline: Option<u64>,
    /// Packet DAG-2b. The typed spans of the prompt, for a scheduler whose
    /// prefix index is the typed DAG; `None` is an untyped submit. The
    /// scheduler refuses spans under any other index (refusal 45) and spans
    /// that do not tile the prompt (44).
    pub spans: Option<Vec<Span>>,
    /// Packet SC-3. The request's class, agent and workflow, recorded with
    /// the submit and hashed into its input receipt. The `fcfs-lane` policies
    /// order admission, take and preemption by the class; agent and
    /// workflow are only recorded.
    pub lane: Lane,
}

/// Why a submit did not give a stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// The ingress channel is full. Nothing was sent; try again later.
    IngressFull,
    /// The driver refused the request, or has stopped.
    Rejected(DriveError),
    /// The service has shut down.
    Closed,
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubmitError::IngressFull => write!(f, "drive.ingress: the ingress channel is full"),
            SubmitError::Rejected(e) => write!(f, "{e}"),
            SubmitError::Closed => write!(f, "drive.ingress: the service has shut down"),
        }
    }
}

impl std::error::Error for SubmitError {}

/// The state of one reply: its value, or that its sender is gone.
struct ReplyState {
    value: Option<Result<(), DriveError>>,
    /// The driver side dropped the slot without answering.
    dropped: bool,
    waker: Option<Waker>,
}

struct ReplySlot {
    mu: Mutex<ReplyState>,
    cv: Condvar,
}

impl ReplySlot {
    fn lock(&self) -> std::sync::MutexGuard<'_, ReplyState> {
        match self.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }

    /// Sets the answer once (the first writer wins) and wakes the waiter.
    fn settle(&self, value: Option<Result<(), DriveError>>) {
        let mut g = self.lock();
        if g.value.is_some() || g.dropped {
            return;
        }
        match value {
            Some(v) => g.value = Some(v),
            None => g.dropped = true,
        }
        let waker = g.waker.take();
        drop(g);
        self.cv.notify_all();
        if let Some(w) = waker {
            w.wake();
        }
    }
}

/// The driver thread's end of a reply. Dropping it unanswered answers
/// "the service has stopped" ([`SubmitError::Closed`]).
struct Ack(Arc<ReplySlot>);

impl Ack {
    fn send(self, r: Result<(), DriveError>) {
        self.0.settle(Some(r));
    }
}

impl Drop for Ack {
    fn drop(&mut self) {
        // No-op after `send`: the slot already has its value.
        self.0.settle(None);
    }
}

/// The caller's end of a reply.
struct AckWait(Arc<ReplySlot>);

fn reply() -> (Ack, AckWait) {
    let slot = Arc::new(ReplySlot {
        mu: Mutex::new(ReplyState {
            value: None,
            dropped: false,
            waker: None,
        }),
        cv: Condvar::new(),
    });
    (Ack(Arc::clone(&slot)), AckWait(slot))
}

/// What a reply came to: the driver's answer, or `Closed` if it ended first.
fn reply_result(value: Option<Result<(), DriveError>>) -> Result<(), SubmitError> {
    match value {
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => Err(SubmitError::Rejected(e)),
        None => Err(SubmitError::Closed),
    }
}

impl AckWait {
    /// Blocks for the answer.
    fn wait(self) -> Result<(), SubmitError> {
        let mut g = self.0.lock();
        loop {
            if let Some(v) = g.value.take() {
                return reply_result(Some(v));
            }
            if g.dropped {
                return reply_result(None);
            }
            g = match self.0.cv.wait(g) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
    }

    fn poll(&self, cx: &mut Context<'_>) -> Poll<Result<(), SubmitError>> {
        let mut g = self.0.lock();
        if let Some(v) = g.value.take() {
            return Poll::Ready(reply_result(Some(v)));
        }
        if g.dropped {
            return Poll::Ready(reply_result(None));
        }
        store_waker(&mut g.waker, cx);
        Poll::Pending
    }

    /// Waits for the answer without holding a thread.
    async fn answered(self) -> Result<(), SubmitError> {
        poll_fn(|cx| self.poll(cx)).await
    }
}

/// Keeps the waker of the latest poll, cloning only when it changed.
fn store_waker(slot: &mut Option<Waker>, cx: &mut Context<'_>) {
    match slot {
        Some(w) if w.will_wake(cx.waker()) => {}
        _ => *slot = Some(cx.waker().clone()),
    }
}

enum Msg {
    Submit {
        req: Request,
        spans: Option<Vec<Span>>,
        sink: Sink,
        ack: Ack,
    },
    Cancel {
        request: u64,
        /// Where the scheduler's answer goes. A dropped stream has no one to
        /// answer; a client that cancels by ticket does.
        ack: Option<Ack>,
    },
    Tick {
        now: u64,
        ack: Ack,
    },
    Shutdown {
        mode: ShutdownMode,
        dir: Option<PathBuf>,
    },
    /// Nothing but a reason to look at [`Left`].
    Wake,
}

/// The requests whose streams were dropped while the ingress was full.
#[derive(Clone, Default)]
struct Left(Arc<Mutex<Vec<u64>>>);

impl Left {
    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        self.0.lock().unwrap_or_else(|p| p.into_inner())
    }
}

struct Inner {
    tokens: VecDeque<u32>,
    end: Option<Outcome>,
    /// The waker of the last async poll that found nothing to take.
    waker: Option<Waker>,
}

struct Shared {
    mu: Mutex<Inner>,
    cv: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        // A poisoned lock means a thread panicked holding it; the data (a
        // queue and an outcome) is still whole, and a client must not hang.
        match self.mu.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }
}

/// The driver thread's end of a stream. Dropping it before the request ended
/// ends the stream with `DriverStopped`.
struct Sink {
    shared: Arc<Shared>,
}

impl Sink {
    /// Queues a step's tokens for this request, then wakes its client once.
    fn push_all(&self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let mut g = self.shared.lock();
        g.tokens.extend(tokens.iter().copied());
        let waker = g.waker.take();
        drop(g);
        self.wake(waker);
    }

    fn end(&self, outcome: Outcome) {
        let mut g = self.shared.lock();
        if g.end.is_none() {
            g.end = Some(outcome);
        }
        let waker = g.waker.take();
        drop(g);
        self.wake(waker);
    }

    /// Wakes a blocking waiter and an async one, outside the lock.
    fn wake(&self, waker: Option<Waker>) {
        self.shared.cv.notify_all();
        if let Some(w) = waker {
            w.wake();
        }
    }
}

impl Drop for Sink {
    fn drop(&mut self) {
        self.end(Outcome::DriverStopped {
            why: "the driver thread ended before the request did".to_string(),
        });
    }
}

/// A client's end of one request: its tokens as the steps produce them, then
/// its outcome. Dropping it before the request ended cancels the request.
pub struct TokenStream {
    ticket: u64,
    shared: Arc<Shared>,
    tx: SyncSender<Msg>,
    left: Left,
}

impl TokenStream {
    /// The request id.
    pub fn ticket(&self) -> u64 {
        self.ticket
    }

    /// The next token, waiting for it; `None` once the request has ended and
    /// every token has been taken.
    pub fn next_token(&mut self) -> Option<u32> {
        let mut g = self.shared.lock();
        loop {
            if let Some(t) = g.tokens.pop_front() {
                return Some(t);
            }
            if g.end.is_some() {
                return None;
            }
            g = match self.shared.cv.wait(g) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
    }

    /// Waits for the request to end and returns its outcome. Tokens not yet
    /// taken stay in the stream.
    pub fn outcome(&self) -> Outcome {
        let mut g = self.shared.lock();
        loop {
            if let Some(o) = &g.end {
                return o.clone();
            }
            g = match self.shared.cv.wait(g) {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
        }
    }

    /// Whether the request has ended. Tokens may still be waiting to be
    /// taken. Never waits.
    pub fn has_ended(&self) -> bool {
        self.shared.lock().end.is_some()
    }

    /// Polls for the next token: `Ready(Some)` a token, `Ready(None)` once
    /// the request has ended and every token has been taken, `Pending` with
    /// the waker kept until the driver thread pushes or ends.
    pub fn poll_token(&mut self, cx: &mut Context<'_>) -> Poll<Option<u32>> {
        let mut g = self.shared.lock();
        if let Some(t) = g.tokens.pop_front() {
            return Poll::Ready(Some(t));
        }
        if g.end.is_some() {
            return Poll::Ready(None);
        }
        store_waker(&mut g.waker, cx);
        Poll::Pending
    }

    /// Polls for the outcome. Tokens not yet taken stay in the stream.
    pub fn poll_outcome(&self, cx: &mut Context<'_>) -> Poll<Outcome> {
        let mut g = self.shared.lock();
        if let Some(o) = &g.end {
            return Poll::Ready(o.clone());
        }
        store_waker(&mut g.waker, cx);
        Poll::Pending
    }

    /// The next token, as a future that holds no thread while it waits;
    /// `None` once the request has ended and every token has been taken.
    /// Cancel-safe: a dropped future takes nothing.
    pub async fn recv(&mut self) -> Option<u32> {
        poll_fn(|cx| self.poll_token(cx)).await
    }

    /// The outcome, as a future that holds no thread while it waits.
    pub async fn ended(&self) -> Outcome {
        poll_fn(|cx| self.poll_outcome(cx)).await
    }

    /// Takes every token and the outcome, waiting for both.
    pub fn collect(mut self) -> (Vec<u32>, Outcome) {
        let mut tokens = Vec::new();
        while let Some(t) = self.next_token() {
            tokens.push(t);
        }
        let outcome = self.outcome();
        (tokens, outcome)
    }
}

impl Iterator for TokenStream {
    type Item = u32;
    fn next(&mut self) -> Option<u32> {
        self.next_token()
    }
}

impl Drop for TokenStream {
    fn drop(&mut self) {
        if self.shared.lock().end.is_none() {
            // The same ordered ingress as every submit, without waiting for
            // room in it: a drop can run on an async worker. If the driver
            // thread is gone there is nothing left to cancel.
            //
            // No ack: nobody is waiting for it. The scheduler's answer is not
            // lost with it: a refused cancel (the request ended first) is a
            // `Refused` record in the decision log, and the stream's own
            // outcome says how the request ended.
            let cancel = Msg::Cancel {
                request: self.ticket,
                ack: None,
            };
            if let Err(TrySendError::Full(_)) = self.tx.try_send(cancel) {
                // Left where the driver looks after each message it takes.
                // The wake is for a driver that emptied the ingress since:
                // one still full will be read, and the list with it.
                self.left.lock().push(self.ticket);
                let _ = self.tx.try_send(Msg::Wake);
            }
        }
    }
}

/// A cloneable way to talk to the service.
#[derive(Clone)]
pub struct ServiceHandle {
    hypercore: crate::hypercore::Watch,
    tx: SyncSender<Msg>,
    left: Left,
    next: Arc<AtomicU64>,
    stopped: Stopped,
    memory: Option<Arc<MemoryWatch>>,
}

/// Why the driver thread ended, once it has (packet WAL-1, audit B1 item 5):
/// the fault's text, `shut down`, or a panic. Readable from any handle
/// without a message, so a health check can answer while the ingress is
/// full or nobody reads it.
#[derive(Clone, Default)]
struct Stopped(Arc<Mutex<Option<String>>>);

impl Stopped {
    fn set(&self, why: String) {
        let mut g = self.0.lock().unwrap_or_else(|p| p.into_inner());
        // The first cause stands: a later "the thread ended" adds nothing.
        if g.is_none() {
            *g = Some(why);
        }
    }

    fn get(&self) -> Option<String> {
        self.0.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}

/// Marks the thread ended when it unwinds or returns without saying why.
struct EndGuard(Stopped);

impl Drop for EndGuard {
    fn drop(&mut self) {
        let why = if std::thread::panicking() {
            "the driver thread panicked"
        } else {
            "the driver thread ended"
        };
        self.0.set(why.to_string());
    }
}

impl ServiceHandle {
    pub fn hypercore(&self) -> crate::hypercore::Watch {
        self.hypercore.clone()
    }

    /// `None` while the driver thread runs; once it has ended, why: the
    /// fault that stopped it, `shut down`, or a panic.
    pub fn stopped_why(&self) -> Option<String> {
        self.stopped.get()
    }

    /// The run's working memory beside its plan (packet AIN-8), as the driver
    /// thread last read it; `None` when the service was given no plan.
    pub fn memory(&self) -> Option<Arc<MemoryWatch>> {
        self.memory.clone()
    }

    fn request(&self, spec: SubmitSpec) -> (Request, Option<Vec<Span>>) {
        let req = Request {
            id: self.next.fetch_add(1, Ordering::SeqCst),
            prompt: spec.prompt,
            max_new_tokens: spec.max_new_tokens,
            sampling: spec.sampling,
            stop_tokens: spec.stop_tokens,
            cache_salt: spec.cache_salt,
            deadline: spec.deadline,
            lane: spec.lane,
        };
        (req, spec.spans)
    }

    fn stream(&self, id: u64, shared: Arc<Shared>) -> TokenStream {
        TokenStream {
            ticket: id,
            shared,
            tx: self.tx.clone(),
            left: self.left.clone(),
        }
    }

    /// Puts a submit on the ingress without waiting for room.
    fn send_submit(&self, spec: SubmitSpec) -> Result<(u64, Arc<Shared>, AckWait), SubmitError> {
        let (req, spans, shared, sink) = self.parts(spec);
        let id = req.id;
        let (ack, wait) = reply();
        match self.tx.try_send(Msg::Submit {
            req,
            spans,
            sink,
            ack,
        }) {
            Ok(()) => Ok((id, shared, wait)),
            Err(TrySendError::Full(_)) => Err(SubmitError::IngressFull),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Closed),
        }
    }

    fn parts(&self, spec: SubmitSpec) -> (Request, Option<Vec<Span>>, Arc<Shared>, Sink) {
        let (req, spans) = self.request(spec);
        let shared = Arc::new(Shared {
            mu: Mutex::new(Inner {
                tokens: VecDeque::new(),
                end: None,
                waker: None,
            }),
            cv: Condvar::new(),
        });
        let sink = Sink {
            shared: Arc::clone(&shared),
        };
        (req, spans, shared, sink)
    }

    /// Submits without waiting for room in the ingress. Returns when the
    /// driver thread has applied the submit to the scheduler: a stream if it
    /// accepted, the refusal if not.
    pub fn submit(&self, spec: SubmitSpec) -> Result<TokenStream, SubmitError> {
        let (id, shared, wait) = self.send_submit(spec)?;
        wait.wait()?;
        Ok(self.stream(id, shared))
    }

    /// [`ServiceHandle::submit`] as a future: the same ingress, the same
    /// answers, and no thread held while the driver thread answers. A full
    /// ingress is refused at once, as there.
    ///
    /// Dropping the future after the submit went out does not withdraw it:
    /// the driver still applies it, and with no stream to follow it the
    /// request runs to its end unread. Await it to its answer.
    pub async fn submit_async(&self, spec: SubmitSpec) -> Result<TokenStream, SubmitError> {
        let (id, shared, wait) = self.send_submit(spec)?;
        wait.answered().await?;
        Ok(self.stream(id, shared))
    }

    /// Cancels a request by ticket, on the ordered ingress, and waits for the
    /// scheduler's answer. The request ends with `FinishReason::Cancelled`. A
    /// ticket that is not live (it ended first, or never existed) or that is
    /// already being finished is the scheduler's typed refusal, as
    /// `SubmitError::Rejected(DriveError::Refused(..))`.
    pub fn cancel(&self, ticket: u64) -> Result<(), SubmitError> {
        let (ack, wait) = reply();
        self.tx
            .send(Msg::Cancel {
                request: ticket,
                ack: Some(ack),
            })
            .map_err(|_| SubmitError::Closed)?;
        wait.wait()
    }

    /// [`ServiceHandle::cancel`] as a future. Unlike `cancel`, it does not
    /// wait for room in a full ingress: it answers
    /// [`SubmitError::IngressFull`] with nothing sent, and the caller
    /// decides (retry, or fall back to the blocking `cancel`).
    pub async fn cancel_async(&self, ticket: u64) -> Result<(), SubmitError> {
        let (ack, wait) = reply();
        match self.tx.try_send(Msg::Cancel {
            request: ticket,
            ack: Some(ack),
        }) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => return Err(SubmitError::IngressFull),
            Err(TrySendError::Disconnected(_)) => return Err(SubmitError::Closed),
        }
        wait.answered().await
    }

    /// Advances the scheduler's logical clock, on the ordered ingress, and
    /// waits for it to be applied.
    pub fn tick(&self, now: u64) -> Result<(), SubmitError> {
        let (ack, wait) = reply();
        self.tx
            .send(Msg::Tick { now, ack })
            .map_err(|_| SubmitError::Closed)?;
        wait.wait()
    }
}

/// The text a panic carried, when it carried text.
pub(crate) fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "the panic carried no text".to_string()
    }
}

/// What a joined driver thread says: its own result, or, if it panicked, a
/// refusal that carries the panic's text.
pub(crate) fn thread_end<T>(joined: std::thread::Result<Result<T, OmError>>) -> Result<T, OmError> {
    match joined {
        Ok(r) => r,
        Err(payload) => Err(refuse(
            "drive.service",
            "the driver thread panicked",
            format!("panic=\"{}\"", panic_text(payload.as_ref())),
        )),
    }
}

/// What the driver thread leaves behind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShutdownEnd {
    /// The written run, when a directory was given.
    pub record: Option<RunRecord>,
    pub stats: DriveStats,
    /// The steps the engine enqueued ahead over the whole run.
    pub overlap: OverlapStats,
    /// Where the recurrent states of the run were kept (packet RES).
    pub states: StateCounts,
    /// Passes that computed several sequences' rows, and those rows
    /// (`Engine::rows_in_one_pass`).
    pub rows: (u64, u64),
    /// The step program's setting and counts over the whole run (packet
    /// T-S1a).
    pub step_program: StepProgramStats,
    /// Stage OFF: what the restore store did and the wall times of the
    /// last spills and restores, when restore points were attached.
    pub restore: Option<(crate::restore::RestoreStats, Vec<crate::restore::IoTime>)>,
}

/// What [`Service::spawn_with`] attaches to the driver after it opens.
#[derive(Clone, Debug, Default)]
pub struct SpawnOptions {
    /// The restore-point store (stage OFF), as in
    /// [`Service::spawn_with_restore`].
    pub restore: Option<PathBuf>,
    /// The run journal (packet WAL-1): the directory the run record is
    /// written into as the run goes, and the steps between checkpoints. A
    /// shutdown that writes the run must then name this same directory.
    pub journal: Option<(PathBuf, u32)>,
    /// The memory plan the run's working memory is set beside (packet AIN-8).
    /// An engine whose pools are not the planned size is refused (AIN-11), and
    /// the driver thread reads the engine's counters after each step, and
    /// [`ServiceHandle::memory`] gives what they showed. `None` reads nothing.
    pub memory: Option<PlannedMemory>,
}

/// What a driver opened as: the values its configuration does not hold.
#[derive(Clone, Debug)]
pub struct Opened {
    pub served: ServedDepth,
    /// The run's activation, `None` when it was given none. It says more
    /// than the one given where the driver measured something itself (packet
    /// DRAFT-ON: `draft`).
    pub activation: Option<Activation>,
}

/// A driver thread and its ingress.
pub struct Service {
    handle: ServiceHandle,
    opened: Opened,
    join: Option<JoinHandle<Result<ShutdownEnd, OmError>>>,
}

/// Messages taken from the ingress between two steps, at most.
const BATCH: usize = 64;

fn deliver(driver: &mut Driver, sinks: &mut BTreeMap<u64, Sink>) {
    // Group a step's tokens by request, keeping each request's order, so a
    // stream is locked and woken once per step however many tokens it got
    // (a draft lane can give several).
    let mut by_request: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for (request, token) in driver.take_produced() {
        by_request.entry(request).or_default().push(token);
    }
    for (request, tokens) in &by_request {
        if let Some(s) = sinks.get(request) {
            s.push_all(tokens);
        }
    }
    for e in driver.take_ended() {
        if let Some(s) = sinks.remove(&e.request) {
            s.end(e.outcome);
        }
    }
}

fn answer(ack: Ack, r: Result<(), DriveError>) {
    // A client that has given up on its ack is not an error of the driver:
    // the slot holds the answer and nobody reads it.
    ack.send(r);
}

/// Three counters MLX keeps under its allocator's lock, and no call into the
/// engine's own state: cheap enough for every step.
fn read_memory(driver: &mut Driver, watch: Option<&MemoryWatch>) {
    if let Some(watch) = watch {
        watch.read(driver.engine_mut().memory());
    }
}

fn run(
    mut driver: Driver,
    rx: Receiver<Msg>,
    left: &Left,
    stopped: &Stopped,
    memory: Option<&MemoryWatch>,
) -> Result<ShutdownEnd, OmError> {
    let mut sinks: BTreeMap<u64, Sink> = BTreeMap::new();
    let mut shutdown: Option<(ShutdownMode, Option<PathBuf>)> = None;
    // The error that stopped the driver, kept (audit B1 item 2: it was
    // dropped, and the shutdown then failed with "could not settle").
    let mut fault: Option<String> = None;
    'serve: loop {
        // Take what is waiting, in order, then one step.
        let mut taken = 0;
        loop {
            let busy = !driver.core().is_idle();
            // A cancel that found the ingress full comes first. The lock is
            // given back before the driver waits.
            let dropped = left.lock().pop();
            let msg = if let Some(request) = dropped {
                Some(Msg::Cancel { request, ack: None })
            } else if busy {
                match rx.try_recv() {
                    Ok(m) => Some(m),
                    Err(TryRecvError::Empty) => None,
                    Err(TryRecvError::Disconnected) => {
                        shutdown = Some((ShutdownMode::Cancel, None));
                        break 'serve;
                    }
                }
            } else {
                match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => {
                        shutdown = Some((ShutdownMode::Cancel, None));
                        break 'serve;
                    }
                }
            };
            let Some(msg) = msg else { break };
            match msg {
                Msg::Submit {
                    req,
                    spans,
                    sink,
                    ack,
                } => {
                    let id = req.id;
                    let r = match spans {
                        None => driver.submit(req),
                        Some(spans) => driver.submit_typed(req, spans),
                    };
                    match r {
                        Ok(()) => {
                            sinks.insert(id, sink);
                            answer(ack, Ok(()));
                        }
                        Err(e) => {
                            let fatal =
                                matches!(e, DriveError::Fault { .. } | DriveError::Stopped { .. });
                            if fatal {
                                fault = Some(e.to_string());
                            }
                            answer(ack, Err(e));
                            if fatal {
                                deliver(&mut driver, &mut sinks);
                                break 'serve;
                            }
                        }
                    }
                }
                Msg::Cancel { request, ack } => {
                    let r = driver.cancel(request);
                    let fatal = !matches!(r, Ok(()) | Err(DriveError::Refused(_)));
                    if let (true, Err(e)) = (fatal, &r) {
                        fault = Some(e.to_string());
                    }
                    if let Some(ack) = ack {
                        answer(ack, r);
                    }
                    if fatal {
                        deliver(&mut driver, &mut sinks);
                        break 'serve;
                    }
                }
                Msg::Tick { now, ack } => {
                    let r = driver.tick(now);
                    let fatal = matches!(
                        r,
                        Err(DriveError::Fault { .. } | DriveError::Stopped { .. })
                    );
                    if let (true, Err(e)) = (fatal, &r) {
                        fault = Some(e.to_string());
                    }
                    answer(ack, r);
                    if fatal {
                        deliver(&mut driver, &mut sinks);
                        break 'serve;
                    }
                }
                Msg::Wake => {}
                Msg::Shutdown { mode, dir } => {
                    shutdown = Some((mode, dir));
                    deliver(&mut driver, &mut sinks);
                    break 'serve;
                }
            }
            deliver(&mut driver, &mut sinks);
            taken += 1;
            if taken >= BATCH {
                break;
            }
        }
        if !driver.core().is_idle() {
            let stepped = driver.step();
            // Before the step's fault is looked at: a run that ended for want
            // of memory shows what it took.
            read_memory(&mut driver, memory);
            if let Err(e) = stepped {
                fault = Some(e.to_string());
                deliver(&mut driver, &mut sinks);
                break 'serve;
            }
            deliver(&mut driver, &mut sinks);
        }
    }
    if let Some(why) = fault {
        // A faulted driver settles nothing and closes no run. Every live
        // request already has its end (DriverStopped, carrying `why`). With
        // a journal the record up to the last checkpoint is on disk, marked
        // with the fault; `verify_unclosed` checks it.
        deliver(&mut driver, &mut sinks);
        drop(sinks);
        stopped.set(why.clone());
        // A write that failed beside the fault is named too.
        let points = match driver.close_restore_points() {
            Err(e) if !why.contains(&e.to_string()) => format!(", restore_points=\"{e}\""),
            _ => String::new(),
        };
        let record = match driver.journal_dir() {
            Some(d) => format!("unclosed run record in {}", d.display()),
            None => "no run record: no journal was attached".to_string(),
        };
        return Err(refuse(
            "drive.service",
            "the driver stopped on a fault",
            format!("why=\"{why}\", record=\"{record}\"{points}"),
        ));
    }
    // Settle what is live, then write the run if a directory was given.
    let (mode, dir) = shutdown.unwrap_or((ShutdownMode::Cancel, None));
    let settled = driver.shutdown(mode);
    read_memory(&mut driver, memory);
    deliver(&mut driver, &mut sinks);
    // Anything still in a sink was not ended by the driver: the sinks' drop
    // ends it with DriverStopped.
    drop(sinks);
    settled.map_err(|e| {
        refuse(
            "drive.service",
            "the driver could not settle at shutdown",
            e,
        )
    })?;
    let stats = driver.stats();
    let overlap = driver.overlap()?;
    let states = driver.engine_mut().state_counts()?;
    let rows = driver.engine_mut().rows_in_one_pass()?;
    let step_program = driver.step_program()?;
    let restore = driver.restore_stats().zip(driver.restore_times());
    let record = match dir {
        Some(d) => Some(driver.finish(&d)?),
        None => {
            driver.close_restore_points()?;
            None
        }
    };
    stopped.set("shut down".to_string());
    Ok(ShutdownEnd {
        record,
        stats,
        overlap,
        states,
        rows,
        step_program,
        restore,
    })
}

impl Service {
    /// Starts the driver thread. The driver is opened inside it; an error
    /// opening it is returned here.
    pub fn spawn(
        cfg: DriveConfig,
        spec: EngineSpec,
        identity: Identity,
        ingress: usize,
    ) -> Result<Service, OmError> {
        Service::spawn_with_restore(cfg, spec, identity, ingress, None)
    }

    /// [`Service::spawn`], with the restore-point store (stage OFF,
    /// ONE_MIND.md §3.4.5.6) attached right after the driver opens. `Some`
    /// needs a scheduler that spills checkpoints and refuses otherwise; a
    /// scheduler that spills with `None` stops at its first spill, by name.
    pub fn spawn_with_restore(
        cfg: DriveConfig,
        spec: EngineSpec,
        identity: Identity,
        ingress: usize,
        restore: Option<std::path::PathBuf>,
    ) -> Result<Service, OmError> {
        Service::spawn_with(
            cfg,
            spec,
            identity,
            ingress,
            SpawnOptions {
                restore,
                ..SpawnOptions::default()
            },
        )
    }

    /// [`Service::spawn`] with the options of [`SpawnOptions`], each
    /// attached right after the driver opens, before anything is submitted.
    pub fn spawn_with(
        cfg: DriveConfig,
        spec: EngineSpec,
        identity: Identity,
        ingress: usize,
        opts: SpawnOptions,
    ) -> Result<Service, OmError> {
        let SpawnOptions {
            restore,
            journal,
            memory,
        } = opts;
        let memory = memory.map(|planned| Arc::new(MemoryWatch::new(planned)));
        let thread_memory = memory.clone();
        if ingress == 0 {
            return Err(refuse(
                "drive.service",
                "the ingress needs room for a message",
                "ingress=0",
            ));
        }
        let (tx, rx) = sync_channel::<Msg>(ingress);
        let (ready_tx, ready_rx) =
            sync_channel::<Result<(crate::hypercore::Watch, Opened), OmError>>(1);
        let left = Left::default();
        let thread_left = left.clone();
        let stopped = Stopped::default();
        let thread_stopped = stopped.clone();
        let join = std::thread::Builder::new()
            .name("om-drive".to_string())
            .spawn(move || {
                let _end = EndGuard(thread_stopped.clone());
                let opened = Driver::open(cfg, &spec, identity).and_then(|mut d| {
                    if let Some(watch) = &thread_memory {
                        watch.report().planned.check_pools(&d.engine_mut().caps())?;
                    }
                    if let Some(dir) = &restore {
                        d.attach_restore_points(dir)?;
                    }
                    if let Some((dir, every)) = &journal {
                        d.attach_journal(dir, *every)?;
                    }
                    read_memory(&mut d, thread_memory.as_deref());
                    Ok(d)
                });
                let driver = match opened {
                    Ok(d) => {
                        let _ = ready_tx.send(Ok((
                            d.hypercore().watch(),
                            Opened {
                                served: d.served_depth(),
                                activation: d.activation().cloned(),
                            },
                        )));
                        d
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.clone()));
                        return Err(e);
                    }
                };
                let memory = thread_memory.as_deref();
                let r = run(driver, rx, &thread_left, &thread_stopped, memory);
                if let Err(e) = &r {
                    thread_stopped.set(e.to_string());
                }
                r
            })
            .map_err(|e| {
                refuse(
                    "drive.service",
                    "cannot start the driver thread",
                    format!("error=\"{e}\""),
                )
            })?;
        match ready_rx.recv() {
            Ok(Ok((hypercore, opened))) => Ok(Service {
                opened,
                handle: ServiceHandle {
                    hypercore,
                    tx,
                    left,
                    next: Arc::new(AtomicU64::new(1)),
                    stopped,
                    memory,
                },
                join: Some(join),
            }),
            Ok(Err(e)) => {
                // The thread returns this same error right after sending it;
                // anything else it says (a panic) is added, not dropped.
                Err(match thread_end(join.join()) {
                    Err(joined) if joined.to_string() != e.to_string() => refuse(
                        "drive.service",
                        "the driver thread refused to open and then ended otherwise",
                        format!("open=\"{e}\", ended=\"{joined}\""),
                    ),
                    _ => e,
                })
            }
            Err(_) => Err(match thread_end(join.join()) {
                Err(joined) => refuse(
                    "drive.service",
                    "the driver thread ended before it was ready",
                    format!("ended=\"{joined}\""),
                ),
                Ok(_) => refuse(
                    "drive.service",
                    "the driver thread ended before it was ready, without an error",
                    "",
                ),
            }),
        }
    }

    /// What the driver opened as.
    pub fn opened(&self) -> &Opened {
        &self.opened
    }

    /// A handle to submit through. Clone it for more clients.
    pub fn handle(&self) -> ServiceHandle {
        self.handle.clone()
    }

    /// Stops the service: the driver settles its live requests as `mode`
    /// says, writes the run into `dir` if one is given, and the thread is
    /// joined. Requests submitted after this message was taken are not
    /// accepted: their callers get [`SubmitError::Closed`].
    pub fn shutdown(
        mut self,
        mode: ShutdownMode,
        dir: Option<&Path>,
    ) -> Result<ShutdownEnd, OmError> {
        let Some(join) = self.join.take() else {
            return Err(refuse(
                "drive.service",
                "the service is already shut down",
                "",
            ));
        };
        // The thread may already be gone (a fault); its result says why.
        let _ = self.handle.tx.send(Msg::Shutdown {
            mode,
            dir: dir.map(Path::to_path_buf),
        });
        thread_end(join.join())
    }
}

impl Drop for Service {
    /// Cancels what is live and joins the thread. A drop cannot return the
    /// thread's result; [`Service::shutdown`] does. What a client would have
    /// learned from it, it has: every request that did not end got its
    /// outcome, `DriverStopped` carrying the cause when the driver faulted.
    fn drop(&mut self) {
        if let Some(join) = self.join.take() {
            // The thread may be gone already (a fault); then there is no one
            // to message.
            let _ = self.handle.tx.send(Msg::Shutdown {
                mode: ShutdownMode::Cancel,
                dir: None,
            });
            let _ = join.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::sync::mpsc::TryRecvError;

    fn spec() -> SubmitSpec {
        SubmitSpec {
            prompt: vec![1, 2, 3],
            max_new_tokens: 2,
            sampling: RequestSampling::Greedy,
            stop_tokens: Vec::new(),
            cache_salt: Vec::new(),
            deadline: None,
            spans: None,
            lane: Lane::interactive(),
        }
    }

    fn handle(room: usize) -> (ServiceHandle, Receiver<Msg>) {
        let (tx, rx) = sync_channel::<Msg>(room);
        (
            ServiceHandle {
                hypercore: Default::default(),
                tx,
                left: Left::default(),
                next: Arc::new(AtomicU64::new(1)),
                stopped: Stopped::default(),
                memory: None,
            },
            rx,
        )
    }

    // Audit F6: the ingress is bounded and a full one is a typed answer, not a
    // wait and not a drop. The integration test
    // `backpressure_is_typed_at_the_ingress_and_at_the_queue` meets it through
    // a racing driver thread; here the channel is full by construction.
    #[test]
    fn a_full_ingress_is_a_typed_refusal_that_sends_nothing() {
        let (h, rx) = handle(1);
        let filled =
            h.tx.try_send(Msg::Cancel {
                request: 99,
                ack: None,
            })
            .is_ok();
        assert!(filled);
        assert_eq!(h.submit(spec()).err(), Some(SubmitError::IngressFull));
        assert_eq!(h.submit(spec()).err(), Some(SubmitError::IngressFull));
        // Only the message that was there is there: the refused submits left
        // nothing behind, and nothing waited.
        assert!(matches!(rx.try_recv(), Ok(Msg::Cancel { request: 99, .. })));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));
        // With room again the same call goes in (it then waits for an answer
        // no driver gives here, so it is checked on the channel, not awaited).
        let h2 = h.clone();
        let t = std::thread::spawn(move || h2.submit(spec()).err());
        let Ok(Msg::Submit { ack, .. }) = rx.recv() else {
            panic!("the submit did not arrive")
        };
        drop(ack);
        assert_eq!(t.join().unwrap(), Some(SubmitError::Closed));
        // A driver that is gone is Closed, not Full.
        drop(rx);
        assert_eq!(h.submit(spec()).err(), Some(SubmitError::Closed));
    }

    // Audit F18: a panic of the driver thread said only "panicked". Its text
    // is the reason.
    #[test]
    fn a_panicked_driver_thread_is_a_refusal_that_carries_the_panic() {
        let two = 2;
        let formatted = std::thread::spawn(move || -> Result<(), OmError> {
            panic!("the pool broke at page {two}")
        })
        .join();
        let e = thread_end(formatted).unwrap_err().to_string();
        assert!(
            e.starts_with("drive.service: the driver thread panicked (panic=\""),
            "{e}"
        );
        assert!(e.contains("the pool broke at page 2"), "{e}");

        let plain = std::thread::spawn(|| -> Result<(), OmError> { panic!("plain text") }).join();
        let e = thread_end(plain).unwrap_err().to_string();
        assert!(e.contains("plain text"), "{e}");

        let odd = std::thread::spawn(|| -> Result<(), OmError> {
            std::panic::panic_any(5u32);
        })
        .join();
        let e = thread_end(odd).unwrap_err().to_string();
        assert!(e.contains("the panic carried no text"), "{e}");

        // A thread that ended on its own error says that error, untouched; one
        // that ended well says nothing.
        let own = refuse("drive.service", "settling failed", "k=1");
        let joined = std::thread::spawn({
            let own = own.clone();
            move || -> Result<u8, OmError> { Err(own) }
        })
        .join();
        assert_eq!(thread_end(joined).unwrap_err().to_string(), own.to_string());
        assert_eq!(
            thread_end(std::thread::spawn(|| -> Result<u8, OmError> { Ok(3) }).join()).unwrap(),
            3
        );
    }

    /// A waker that counts its wakes; no runtime.
    struct Count(AtomicU64);

    impl std::task::Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counting() -> (Arc<Count>, Waker) {
        let c = Arc::new(Count(AtomicU64::new(0)));
        (Arc::clone(&c), Waker::from(Arc::clone(&c)))
    }

    fn stream_and_sink(h: &ServiceHandle) -> (TokenStream, Sink) {
        let (req, _, shared, sink) = h.parts(spec());
        (h.stream(req.id, shared), sink)
    }

    fn done() -> Outcome {
        Outcome::DriverStopped {
            why: "test end".to_string(),
        }
    }

    // Packet PUMP-1: an async client waits without a thread and is woken by
    // the driver's push, once per step however many tokens the step gave.
    #[test]
    fn an_async_stream_is_woken_once_per_step_and_then_by_its_end() {
        let (h, _rx) = handle(4);
        let (mut stream, sink) = stream_and_sink(&h);
        let (count, waker) = counting();
        let mut cx = Context::from_waker(&waker);
        assert_eq!(stream.poll_token(&mut cx), Poll::Pending);
        assert!(!stream.has_ended());
        sink.push_all(&[7, 8, 9]);
        assert_eq!(
            count.0.load(Ordering::SeqCst),
            1,
            "one wake for three tokens"
        );
        for t in [7, 8, 9] {
            assert_eq!(stream.poll_token(&mut cx), Poll::Ready(Some(t)), "in order");
        }
        assert_eq!(stream.poll_token(&mut cx), Poll::Pending);
        // An empty step wakes nobody.
        sink.push_all(&[]);
        assert_eq!(count.0.load(Ordering::SeqCst), 1);
        assert_eq!(stream.poll_outcome(&mut cx), Poll::Pending);
        sink.end(done());
        assert_eq!(count.0.load(Ordering::SeqCst), 2, "the end wakes");
        assert!(stream.has_ended());
        assert_eq!(stream.poll_token(&mut cx), Poll::Ready(None));
        assert_eq!(stream.poll_outcome(&mut cx), Poll::Ready(done()));
        // The end is set once: a second end (the sink's drop) changes nothing.
        drop(sink);
        assert_eq!(stream.poll_outcome(&mut cx), Poll::Ready(done()));
        // An ended stream sends no cancel when dropped.
        drop(stream);
        assert!(matches!(_rx.try_recv(), Err(TryRecvError::Empty)));
    }

    // A driver thread that ends drops the sink: the async client is woken and
    // told DriverStopped, never left pending.
    #[test]
    fn a_dropped_sink_wakes_the_async_client_with_driver_stopped() {
        let (h, _rx) = handle(4);
        let (mut stream, sink) = stream_and_sink(&h);
        let (count, waker) = counting();
        let mut cx = Context::from_waker(&waker);
        sink.push_all(&[5]);
        assert_eq!(stream.poll_token(&mut cx), Poll::Ready(Some(5)));
        assert_eq!(stream.poll_token(&mut cx), Poll::Pending);
        drop(sink);
        assert_eq!(count.0.load(Ordering::SeqCst), 1);
        assert_eq!(stream.poll_token(&mut cx), Poll::Ready(None));
        let Poll::Ready(Outcome::DriverStopped { why }) = stream.poll_outcome(&mut cx) else {
            panic!("the end is DriverStopped");
        };
        assert!(why.contains("driver thread ended"), "{why}");
    }

    // The latest poll's waker is the one woken (a task that moved between
    // workers polls with a new waker).
    #[test]
    fn the_latest_waker_is_the_one_woken() {
        let (h, _rx) = handle(4);
        let (mut stream, sink) = stream_and_sink(&h);
        let (first, w1) = counting();
        let (second, w2) = counting();
        assert_eq!(
            stream.poll_token(&mut Context::from_waker(&w1)),
            Poll::Pending
        );
        assert_eq!(
            stream.poll_token(&mut Context::from_waker(&w2)),
            Poll::Pending
        );
        sink.push_all(&[1]);
        assert_eq!(first.0.load(Ordering::SeqCst), 0);
        assert_eq!(second.0.load(Ordering::SeqCst), 1);
    }

    // A reply slot answers once, wakes its waiter, and a slot dropped
    // unanswered is Closed, blocking or async, as a dropped channel was.
    #[test]
    fn a_reply_answers_once_and_an_unanswered_one_is_closed() {
        let (count, waker) = counting();
        let mut cx = Context::from_waker(&waker);

        let (ack, wait) = reply();
        assert_eq!(wait.poll(&mut cx), Poll::Pending);
        ack.send(Ok(()));
        assert_eq!(count.0.load(Ordering::SeqCst), 1);
        assert_eq!(wait.poll(&mut cx), Poll::Ready(Ok(())));

        let (ack, wait) = reply();
        assert_eq!(wait.poll(&mut cx), Poll::Pending);
        drop(ack);
        assert_eq!(count.0.load(Ordering::SeqCst), 2);
        assert_eq!(wait.poll(&mut cx), Poll::Ready(Err(SubmitError::Closed)));

        let (ack, wait) = reply();
        let e = DriveError::Stopped {
            why: "x".to_string(),
        };
        ack.send(Err(e.clone()));
        assert_eq!(wait.wait(), Err(SubmitError::Rejected(e)));

        let (ack, wait) = reply();
        drop(ack);
        assert_eq!(wait.wait(), Err(SubmitError::Closed));
    }

    // The async submit and cancel take the same ingress and answer the same
    // way; neither waits for room.
    #[test]
    fn async_submit_and_cancel_refuse_a_full_ingress_and_send_nothing() {
        let (h, rx) = handle(1);
        assert!(h
            .tx
            .try_send(Msg::Cancel {
                request: 99,
                ack: None
            })
            .is_ok());
        let (_c, waker) = counting();
        let mut cx = Context::from_waker(&waker);
        let mut sub = std::pin::pin!(h.submit_async(spec()));
        assert!(matches!(
            sub.as_mut().poll(&mut cx),
            Poll::Ready(Err(SubmitError::IngressFull))
        ));
        let mut can = std::pin::pin!(h.cancel_async(3));
        assert_eq!(
            can.as_mut().poll(&mut cx),
            Poll::Ready(Err(SubmitError::IngressFull))
        );
        assert!(matches!(rx.try_recv(), Ok(Msg::Cancel { request: 99, .. })));
        assert!(matches!(rx.try_recv(), Err(TryRecvError::Empty)));

        // With room, the submit goes in and waits; the driver's answer wakes
        // it and gives the stream.
        let (count, waker) = counting();
        let mut cx = Context::from_waker(&waker);
        let mut sub = std::pin::pin!(h.submit_async(spec()));
        assert!(sub.as_mut().poll(&mut cx).is_pending());
        // The sink is held, as the driver thread holds it: dropping it would
        // end the stream.
        let Ok(Msg::Submit { ack, req, sink, .. }) = rx.try_recv() else {
            panic!("the submit did not arrive")
        };
        answer(ack, Ok(()));
        assert_eq!(count.0.load(Ordering::SeqCst), 1);
        let Poll::Ready(Ok(stream)) = sub.as_mut().poll(&mut cx) else {
            panic!("the stream is given")
        };
        assert_eq!(stream.ticket(), req.id);

        // A cancel's refusal is the scheduler's answer, passed through.
        let mut can = std::pin::pin!(h.cancel_async(req.id));
        assert!(can.as_mut().poll(&mut cx).is_pending());
        let Ok(Msg::Cancel {
            ack: Some(ack),
            request,
        }) = rx.try_recv()
        else {
            panic!("the cancel did not arrive")
        };
        assert_eq!(request, req.id);
        drop(ack);
        assert_eq!(
            can.as_mut().poll(&mut cx),
            Poll::Ready(Err(SubmitError::Closed))
        );
        // The stream is live: dropping it sends its own cancel.
        drop(stream);
        assert!(matches!(rx.try_recv(), Ok(Msg::Cancel { ack: None, .. })));
        drop(sink);
        // A driver that is gone is Closed.
        drop(rx);
        let mut sub = std::pin::pin!(h.submit_async(spec()));
        assert!(matches!(
            sub.as_mut().poll(&mut cx),
            Poll::Ready(Err(SubmitError::Closed))
        ));
    }
}

#[cfg(test)]
mod drop_tests {
    use super::*;

    /// Dropping a stream holds no thread, a full ingress or not: an async
    /// edge drops them on its own workers.
    #[test]
    fn dropping_a_stream_does_not_wait_for_room_in_a_full_ingress() {
        let (tx, _rx) = sync_channel::<Msg>(1);
        tx.try_send(Msg::Cancel {
            request: 9,
            ack: None,
        })
        .unwrap_or_else(|_| panic!("the ingress is empty"));
        let stream = TokenStream {
            ticket: 7,
            shared: Arc::new(Shared {
                mu: Mutex::new(Inner {
                    tokens: VecDeque::new(),
                    end: None,
                    waker: None,
                }),
                cv: Condvar::new(),
            }),
            tx,
            left: Left::default(),
        };
        let (done, waited) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            drop(stream);
            done.send(()).unwrap();
        });
        waited
            .recv_timeout(std::time::Duration::from_secs(20))
            .expect("the drop waits");
    }
}
