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
//! the submit was acknowledged before the stream existed.
//!
//! # Backpressure
//!
//! [`ServiceHandle::submit`] never blocks on a full ingress: it returns
//! [`SubmitError::IngressFull`], and the caller decides. The scheduler's own
//! bound on its waiting queue arrives as
//! `SubmitError::Rejected(DriveError::Refused(QueueFull))`.
//! [`ServiceHandle::submit_blocking`] waits for room.
//!
//! # Streams
//!
//! The driver thread never waits for a client. Each request has a queue of
//! its tokens, at most `max_new_tokens`, and its outcome, behind a mutex and
//! a condition variable; the client blocks on the condition variable, the
//! driver thread pushes. If the driver thread ends for any reason, every
//! stream it holds that has not ended is ended with
//! [`Outcome::DriverStopped`] by the stream's sink being dropped, so no
//! client waits forever.

use crate::config::{DriveConfig, EngineSpec};
use crate::driver::{DriveError, DriveStats, Driver, Outcome, ShutdownMode};
use crate::policy::refuse;
use crate::run::RunRecord;
use om_core::Identity;
use om_engine_sys::engine::OverlapStats;
use om_ir::text::Span;
use om_ir::OmError;
use om_sched::types::{Request, RequestSampling};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// What a client asks for; the handle assigns the request id (the ticket).
#[derive(Clone, Debug, PartialEq)]
pub struct SubmitSpec {
    pub prompt: Vec<u32>,
    pub max_new_tokens: u32,
    pub sampling: RequestSampling,
    pub stop_tokens: Vec<u32>,
    pub cache_salt: Vec<u8>,
    pub deadline: Option<u64>,
    /// Packet DAG-2b. The typed spans of the prompt, for a scheduler whose
    /// prefix index is the typed DAG; `None` is an untyped submit. The
    /// scheduler refuses spans under any other index (refusal 45) and spans
    /// that do not tile the prompt (44).
    pub spans: Option<Vec<Span>>,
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

type Ack = SyncSender<Result<(), DriveError>>;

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
}

struct Inner {
    tokens: VecDeque<u32>,
    end: Option<Outcome>,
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
    fn push(&self, token: u32) {
        self.shared.lock().tokens.push_back(token);
        self.shared.cv.notify_all();
    }

    fn end(&self, outcome: Outcome) {
        let mut g = self.shared.lock();
        if g.end.is_none() {
            g.end = Some(outcome);
        }
        drop(g);
        self.shared.cv.notify_all();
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
            // The same ordered ingress as every submit. If the driver thread
            // is gone the send fails and there is nothing left to cancel.
            //
            // No ack: nobody is waiting for it. The scheduler's answer is not
            // lost with it: a refused cancel (the request ended first) is a
            // `Refused` record in the decision log, and the stream's own
            // outcome says how the request ended.
            let _ = self.tx.send(Msg::Cancel {
                request: self.ticket,
                ack: None,
            });
        }
    }
}

/// A cloneable way to talk to the service.
#[derive(Clone)]
pub struct ServiceHandle {
    tx: SyncSender<Msg>,
    next: Arc<AtomicU64>,
}

impl ServiceHandle {
    fn request(&self, spec: SubmitSpec) -> (Request, Option<Vec<Span>>) {
        let req = Request {
            id: self.next.fetch_add(1, Ordering::SeqCst),
            prompt: spec.prompt,
            max_new_tokens: spec.max_new_tokens,
            sampling: spec.sampling,
            stop_tokens: spec.stop_tokens,
            cache_salt: spec.cache_salt,
            deadline: spec.deadline,
        };
        (req, spec.spans)
    }

    fn after_ack(
        &self,
        id: u64,
        shared: Arc<Shared>,
        ack: Receiver<Result<(), DriveError>>,
    ) -> Result<TokenStream, SubmitError> {
        match ack.recv() {
            Ok(Ok(())) => Ok(TokenStream {
                ticket: id,
                shared,
                tx: self.tx.clone(),
            }),
            Ok(Err(e)) => Err(SubmitError::Rejected(e)),
            Err(_) => Err(SubmitError::Closed),
        }
    }

    fn parts(&self, spec: SubmitSpec) -> (Request, Option<Vec<Span>>, Arc<Shared>, Sink) {
        let (req, spans) = self.request(spec);
        let shared = Arc::new(Shared {
            mu: Mutex::new(Inner {
                tokens: VecDeque::new(),
                end: None,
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
        let (req, spans, shared, sink) = self.parts(spec);
        let id = req.id;
        let (ack_tx, ack_rx) = sync_channel(1);
        match self.tx.try_send(Msg::Submit {
            req,
            spans,
            sink,
            ack: ack_tx,
        }) {
            Ok(()) => self.after_ack(id, shared, ack_rx),
            Err(TrySendError::Full(_)) => Err(SubmitError::IngressFull),
            Err(TrySendError::Disconnected(_)) => Err(SubmitError::Closed),
        }
    }

    /// As [`ServiceHandle::submit`], waiting for room in the ingress.
    pub fn submit_blocking(&self, spec: SubmitSpec) -> Result<TokenStream, SubmitError> {
        let (req, spans, shared, sink) = self.parts(spec);
        let id = req.id;
        let (ack_tx, ack_rx) = sync_channel(1);
        self.tx
            .send(Msg::Submit {
                req,
                spans,
                sink,
                ack: ack_tx,
            })
            .map_err(|_| SubmitError::Closed)?;
        self.after_ack(id, shared, ack_rx)
    }

    /// Cancels a request by ticket, on the ordered ingress, and waits for the
    /// scheduler's answer. The request ends with `FinishReason::Cancelled`. A
    /// ticket that is not live (it ended first, or never existed) or that is
    /// already being finished is the scheduler's typed refusal, as
    /// `SubmitError::Rejected(DriveError::Refused(..))`.
    pub fn cancel(&self, ticket: u64) -> Result<(), SubmitError> {
        let (ack_tx, ack_rx) = sync_channel(1);
        self.tx
            .send(Msg::Cancel {
                request: ticket,
                ack: Some(ack_tx),
            })
            .map_err(|_| SubmitError::Closed)?;
        match ack_rx.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(SubmitError::Rejected(e)),
            Err(_) => Err(SubmitError::Closed),
        }
    }

    /// Advances the scheduler's logical clock, on the ordered ingress, and
    /// waits for it to be applied.
    pub fn tick(&self, now: u64) -> Result<(), SubmitError> {
        let (ack_tx, ack_rx) = sync_channel(1);
        self.tx
            .send(Msg::Tick { now, ack: ack_tx })
            .map_err(|_| SubmitError::Closed)?;
        match ack_rx.recv() {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(SubmitError::Rejected(e)),
            Err(_) => Err(SubmitError::Closed),
        }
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
    /// Passes that computed several sequences' rows, and those rows
    /// (`Engine::rows_in_one_pass`).
    pub rows: (u64, u64),
}

/// A driver thread and its ingress.
pub struct Service {
    handle: ServiceHandle,
    join: Option<JoinHandle<Result<ShutdownEnd, OmError>>>,
}

/// Messages taken from the ingress between two steps, at most.
const BATCH: usize = 64;

fn deliver(driver: &mut Driver, sinks: &mut BTreeMap<u64, Sink>) {
    for (request, token) in driver.take_produced() {
        if let Some(s) = sinks.get(&request) {
            s.push(token);
        }
    }
    for e in driver.take_ended() {
        if let Some(s) = sinks.remove(&e.request) {
            s.end(e.outcome);
        }
    }
}

fn answer(ack: Ack, r: Result<(), DriveError>) {
    // A client that has given up on its ack is not an error of the driver.
    let _ = ack.send(r);
}

fn run(mut driver: Driver, rx: Receiver<Msg>) -> Result<ShutdownEnd, OmError> {
    let mut sinks: BTreeMap<u64, Sink> = BTreeMap::new();
    let mut shutdown: Option<(ShutdownMode, Option<PathBuf>)> = None;
    'serve: loop {
        // Take what is waiting, in order, then one step.
        let mut taken = 0;
        loop {
            let busy = !driver.core().is_idle();
            let msg = if busy {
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
                    answer(ack, r);
                    if fatal {
                        deliver(&mut driver, &mut sinks);
                        break 'serve;
                    }
                }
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
            if driver.step().is_err() {
                deliver(&mut driver, &mut sinks);
                break 'serve;
            }
            deliver(&mut driver, &mut sinks);
        }
    }
    // Settle what is live, then write the run if a directory was given.
    let (mode, dir) = shutdown.unwrap_or((ShutdownMode::Cancel, None));
    let settled = driver.shutdown(mode);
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
    let rows = driver.engine_mut().rows_in_one_pass()?;
    let record = match dir {
        Some(d) => Some(driver.finish(&d)?),
        None => None,
    };
    Ok(ShutdownEnd {
        record,
        stats,
        overlap,
        rows,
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
        if ingress == 0 {
            return Err(refuse(
                "drive.service",
                "the ingress needs room for a message",
                "ingress=0",
            ));
        }
        let (tx, rx) = sync_channel::<Msg>(ingress);
        let (ready_tx, ready_rx) = sync_channel::<Result<(), OmError>>(1);
        let join = std::thread::Builder::new()
            .name("om-drive".to_string())
            .spawn(move || {
                let driver = match Driver::open(cfg, &spec, identity) {
                    Ok(d) => {
                        let _ = ready_tx.send(Ok(()));
                        d
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.clone()));
                        return Err(e);
                    }
                };
                run(driver, rx)
            })
            .map_err(|e| {
                refuse(
                    "drive.service",
                    "cannot start the driver thread",
                    format!("error=\"{e}\""),
                )
            })?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Service {
                handle: ServiceHandle {
                    tx,
                    next: Arc::new(AtomicU64::new(1)),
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
        }
    }

    fn handle(room: usize) -> (ServiceHandle, Receiver<Msg>) {
        let (tx, rx) = sync_channel::<Msg>(room);
        (
            ServiceHandle {
                tx,
                next: Arc::new(AtomicU64::new(1)),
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
}
