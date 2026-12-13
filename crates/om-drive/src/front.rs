//! The thread front: a handle that submits, cancels and streams, in front of
//! one driver thread.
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
        sink: Sink,
        ack: Ack,
    },
    Cancel {
        request: u64,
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
            let _ = self.tx.send(Msg::Cancel {
                request: self.ticket,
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
    fn request(&self, spec: SubmitSpec) -> Request {
        Request {
            id: self.next.fetch_add(1, Ordering::SeqCst),
            prompt: spec.prompt,
            max_new_tokens: spec.max_new_tokens,
            sampling: spec.sampling,
            stop_tokens: spec.stop_tokens,
            cache_salt: spec.cache_salt,
            deadline: spec.deadline,
        }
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

    fn parts(&self, spec: SubmitSpec) -> (Request, Arc<Shared>, Sink) {
        let req = self.request(spec);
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
        (req, shared, sink)
    }

    /// Submits without waiting for room in the ingress. Returns when the
    /// driver thread has applied the submit to the scheduler: a stream if it
    /// accepted, the refusal if not.
    pub fn submit(&self, spec: SubmitSpec) -> Result<TokenStream, SubmitError> {
        let (req, shared, sink) = self.parts(spec);
        let id = req.id;
        let (ack_tx, ack_rx) = sync_channel(1);
        match self.tx.try_send(Msg::Submit {
            req,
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
        let (req, shared, sink) = self.parts(spec);
        let id = req.id;
        let (ack_tx, ack_rx) = sync_channel(1);
        self.tx
            .send(Msg::Submit {
                req,
                sink,
                ack: ack_tx,
            })
            .map_err(|_| SubmitError::Closed)?;
        self.after_ack(id, shared, ack_rx)
    }

    /// Cancels a request by ticket, on the ordered ingress. The request ends
    /// with `FinishReason::Cancelled` unless it has ended already.
    pub fn cancel(&self, ticket: u64) -> Result<(), SubmitError> {
        self.tx
            .send(Msg::Cancel { request: ticket })
            .map_err(|_| SubmitError::Closed)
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

/// What the driver thread leaves behind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShutdownEnd {
    /// The written run, when a directory was given.
    pub record: Option<RunRecord>,
    pub stats: DriveStats,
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
                Msg::Submit { req, sink, ack } => {
                    let id = req.id;
                    match driver.submit(req) {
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
                Msg::Cancel { request } => match driver.cancel(request) {
                    Ok(()) | Err(DriveError::Refused(_)) => {}
                    Err(_) => {
                        deliver(&mut driver, &mut sinks);
                        break 'serve;
                    }
                },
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
    let record = match dir {
        Some(d) => Some(driver.finish(&d)?),
        None => None,
    };
    Ok(ShutdownEnd { record, stats })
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
                let _ = join.join();
                Err(e)
            }
            Err(_) => {
                let _ = join.join();
                Err(refuse(
                    "drive.service",
                    "the driver thread ended before it was ready",
                    "",
                ))
            }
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
        match join.join() {
            Ok(r) => r,
            Err(_) => Err(refuse("drive.service", "the driver thread panicked", "")),
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        if let Some(join) = self.join.take() {
            let _ = self.handle.tx.send(Msg::Shutdown {
                mode: ShutdownMode::Cancel,
                dir: None,
            });
            let _ = join.join();
        }
    }
}
