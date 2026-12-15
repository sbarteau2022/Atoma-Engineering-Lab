//! The reference-executor backend: generation requests run through the
//! scheduler driver `om-drive` (ONE_MIND.md sections 3.2, 3.3, 3.4.1, 3.4.5,
//! 3.6; hole `H-ENGINE-01`).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.4.1 and
//! §3.4.5, hole H-ENGINE-01). It drives `om-drive`; the source's driver
//! (record IR-A-SCHED-01) is not carried. No source file is carried.
//!
//! # What this is, and what it is not
//!
//! The only engine in this repository is the CPU **reference executor** bound
//! in `om-engine-sys`. It loads no weights: its tokens are a deterministic
//! function of the step plan, so they prove the machinery (admission,
//! scheduling, stepping, streaming, cancellation, the logs and their replay),
//! not a model's numbers. This backend is therefore opt-in
//! (`om-server --engine reference`) and says so everywhere: the startup line,
//! `x-om-engine` on every response, an `engine` object in every JSON body and
//! event stream of the generation routes, and `GET /v1/engine`
//! ([`crate::engine::REFERENCE_LABEL`]). Without the flag nothing here runs
//! and every generation request still answers `H-ENGINE-01`.
//!
//! The reference executor refuses a model whose vocabulary is above 4,096
//! ids (`vocab_size above the CPU oracle limit`), so a real checkpoint such
//! as Qwen3.5-0.8B (248,320 ids) cannot be served by it. The start then fails
//! with that refusal; no vocabulary is shrunk or invented.
//!
//! # The wire
//!
//! ```text
//! HTTP request -> (transducer, text routes) -> EngineHandle::try_submit
//!   -> bounded seam channel -> bridge task -> om_drive::ServiceHandle::submit
//!   -> om_drive::TokenStream -> pump thread -> Event::Token ... Done | failure
//!   -> HTTP response (collected ids, or a server-sent-event stream)
//! ```
//!
//! - **One ordered submit path.** One bridge task takes the seam's
//!   submissions in the order the edge numbered them and submits each to the
//!   driver, waiting for the driver's answer before the next, so the driver's
//!   input log is the edge's order.
//! - **One pump per live request.** A [`TokenStream`] blocks on a condition
//!   variable, so each accepted request holds one thread of tokio's blocking
//!   pool from its submit to its end. [`MAX_LIVE`] bounds the requests the
//!   scheduler may hold (running plus waiting) below that pool.
//! - **Typed backpressure.** A full ingress and the scheduler's full waiting
//!   queue are [`Event::Backpressure`] (HTTP 429, `retry-after`), each with
//!   the house text `site: what (key=value, ...)`. A request the scheduler
//!   refuses for its own content is `Invalid`; a driver that has stopped is
//!   [`Event::EngineFault`] (503).
//! - **Disconnect is cancel.** The edge drops the event receiver when the
//!   client goes. A watcher sees it and sends the cancel on the driver's
//!   ordered ingress; the request ends `Cancelled` and its pages return to the
//!   pool. A request whose client left before it was submitted is never
//!   submitted.
//! - **No reason vanishes.** When the client is gone there is no response to
//!   carry a reason, so it goes to stderr and into a counter that
//!   `GET /v1/engine` reports ([`Faults`]): `cancel_refusals` (the driver
//!   refused the cancel of a departed client's request, other than "it had
//!   already ended" or "the driver had stopped", which are silent by design;
//!   see `classify_cancel`), `pump_faults` (a pump ended abnormally; a
//!   client still there gets one `engine_fault` outcome) and `lost_faults` (an
//!   engine fault found its client gone). The driver's refused-step texts
//!   (`Driver::failures`) are not reachable through `om_drive::Service`, which
//!   exposes only the count `steps_failed` at shutdown; that count is printed
//!   with the run totals.
//! - **One run record.** [`Reference::shutdown`] stops the bridge, shuts the
//!   service down in **Drain** mode (every live request runs to its end) and
//!   writes the four logs and the manifest to the run directory. The manifest
//!   digest it returns is what [`om_drive::verify_run`] wants.
//!
//! # Stated limits
//!
//! - Sampling is greedy and a request has no deadline: the edge has no field
//!   for either, and none is invented. The scheduler's tick is never advanced.
//! - The regulator is `Shadow` or `Off`. `Acting` cannot be chosen here.
//! - Request ids in the run record are the driver's tickets (1, 2, ...), not
//!   the edge's `x-om-request-id`, which also counts requests refused before
//!   they reached the driver.
//! - One step in flight, no depth-2, logs kept in memory until shutdown (a
//!   crash loses the run): all of `om-drive`'s own limits stand.

use crate::engine::{EngineHandle, Event, Faults, FinishReason, ReferenceInfo, Submission};
use om_core::{Attach, GeometryExtras, Identity, ModelSource};
use om_discover::{discover, template, vocabulary, Checkpoint};
use om_drive::{
    regulator_policy, unit_weights, DriveConfig, DriveError, EngineSpec, Outcome, Service,
    ServiceHandle, ShutdownEnd, ShutdownMode, SubmitError, SubmitSpec, TokenStream,
};
use om_ir::core::{
    AdapterDigest, ElementTypes, KernelFamily, KernelTypes, MathClass, NumericProfile,
};
use om_ir::model::Dtype;
use om_ir::regulator::Mode;
use om_ir::text::{Template, Vocabulary};
use om_ir::OmError;
use om_sched::determinism::Mode as DetMode;
use om_sched::types::{FinishReason as SchedFinish, RequestSampling, SchedulerConfig};
use om_sched::RefusalKind;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinError, JoinHandle};

/// Tokens per page of the reference pool.
pub const PAGE_TOKENS: u32 = 16;
/// Query tokens per step plan.
const TOKEN_BUDGET: u32 = 256;
/// Prefill tokens per sequence per step.
const PREFILL_CHUNK: u32 = 64;
/// Most requests (running plus waiting) the scheduler may hold. Each holds one
/// thread of tokio's blocking pool (512 by default) while it lives.
pub const MAX_LIVE: u32 = 256;

/// The element type the reference executor computes and stores in.
const REFERENCE_DTYPE: Dtype = Dtype::F32;

fn refuse(site: &str, what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

/// What the regulator may be asked to do from the server. There is no
/// `Acting`: a regulator that changes the plan is not offered here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegulatorChoice {
    /// No receipts.
    Off,
    /// The default is returned and the regulator's proposal is recorded.
    Shadow,
}

impl RegulatorChoice {
    pub const fn name(self) -> &'static str {
        match self {
            RegulatorChoice::Off => "off",
            RegulatorChoice::Shadow => "shadow",
        }
    }

    fn mode(self) -> Mode {
        match self {
            RegulatorChoice::Off => Mode::Off,
            RegulatorChoice::Shadow => Mode::Shadow,
        }
    }
}

/// What the reference backend is started with. Every field has a default; none
/// is a tuned value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceConfig {
    /// Pages in the reference pool, [`PAGE_TOKENS`] tokens each.
    pub pages: u32,
    /// Sequences the scheduler runs at once.
    pub max_running: u32,
    /// Requests that may wait before a submit is refused (`QueueFull`).
    pub max_waiting: u32,
    /// Messages the driver's ingress holds before a submit is refused
    /// (`IngressFull`).
    pub ingress: usize,
    /// Submissions the edge may queue before it answers 429 itself.
    pub queue: usize,
    pub regulator: RegulatorChoice,
    /// Checkpoint stride in pages for a recurrent model. Packet SV-2,
    /// ONE_MIND.md §8.4.9. `None` is not a number: a recurrent model is
    /// refused until the caller states one. A model with no recurrent layer
    /// leaves this `None`.
    pub checkpoint_stride: Option<u32>,
}

impl Default for ReferenceConfig {
    fn default() -> Self {
        Self {
            pages: 256,
            max_running: 4,
            max_waiting: 64,
            ingress: 64,
            queue: 64,
            regulator: RegulatorChoice::Shadow,
            checkpoint_stride: None,
        }
    }
}

/// The identity and the engine spec of a checkpoint folder, for the reference
/// executor: the model's shape and facts from `config.json` and the weight
/// files' headers, the weights digest over every tensor (`om-weights-digest-v1`:
/// the folder's weight files are read once, here), the vocabulary and the
/// chat template from the same folder. The reference executor loads none of
/// the weights; the digest is the statement of which weights the run stands
/// for, and the profile (`CpuReference`) says no kernel set computed with
/// them.
///
/// Every refusal of discovery and of the attach passes through unchanged.
pub fn attach_checkpoint(dir: &Path) -> Result<(Identity, EngineSpec), OmError> {
    let checkpoint = discover(dir)?;
    attach(checkpoint, &vocabulary(dir)?, &template(dir)?)
}

/// As [`attach_checkpoint`], with the vocabulary and the template given by the
/// caller instead of read from the folder.
pub fn attach(
    checkpoint: Checkpoint,
    vocabulary: &Vocabulary,
    template: &Template,
) -> Result<(Identity, EngineSpec), OmError> {
    let weights_digest = checkpoint.weights_digest()?;
    let facts = checkpoint.description.facts();
    let elements = ElementTypes::for_model(
        &facts,
        KernelTypes {
            store: REFERENCE_DTYPE,
            activation: REFERENCE_DTYPE,
            accumulation: REFERENCE_DTYPE,
        },
    );
    let identity = Identity::attach(Attach {
        weights_digest,
        vocabulary,
        template,
        model: ModelSource::Description(&checkpoint.description),
        extras: GeometryExtras::REFERENCE_EXECUTOR,
        elements,
        profile: NumericProfile {
            kernel_family: KernelFamily::CpuReference,
            math_class: MathClass::PlainLoopPlatformLibm,
        },
        adapter: AdapterDigest::NONE,
    })?;
    Ok((
        identity,
        EngineSpec {
            model: checkpoint.description,
            kv_dtype: REFERENCE_DTYPE,
        },
    ))
}

/// The engine spec of a checkpoint folder, as a run of it was made: what
/// `om_drive::verify_run` is handed to replay on a fresh reference engine.
/// Reads `config.json` and the weight headers only; no weight is hashed.
pub fn engine_spec(dir: &Path) -> Result<EngineSpec, OmError> {
    Ok(EngineSpec {
        model: discover(dir)?.description,
        kv_dtype: REFERENCE_DTYPE,
    })
}

/// The scheduler's configuration for a model on the reference pool.
pub fn scheduler_config(spec: &EngineSpec, cfg: &ReferenceConfig) -> SchedulerConfig {
    let has_recurrent = spec
        .model
        .facts()
        .layers
        .iter()
        .any(|l| l.kind.is_recurrent());
    SchedulerConfig {
        page_tokens: PAGE_TOKENS,
        page_count: cfg.pages,
        snapshot_count: if has_recurrent {
            (4 * cfg.max_running).max(8)
        } else {
            0
        },
        vocab_size: spec.model.vocab_size,
        has_recurrent,
        mode: DetMode::Deterministic,
        max_running: cfg.max_running,
        max_seqs_per_step: cfg.max_running,
        token_budget: TOKEN_BUDGET,
        prefill_chunk: PREFILL_CHUNK,
        prefix_cache: true,
        max_waiting: cfg.max_waiting,
        persist: false,
        checkpoint_stride: if has_recurrent {
            cfg.checkpoint_stride
        } else {
            None
        },
    }
}

/// A running reference backend: the driver thread and the bridge that feeds
/// it from the edge.
pub struct Reference {
    service: Option<Service>,
    stop: Option<oneshot::Sender<()>>,
    bridge: Option<JoinHandle<()>>,
    run_dir: PathBuf,
}

impl Reference {
    /// Starts the driver thread and the bridge task, and returns the handle
    /// the edge submits through. Must be called inside a tokio runtime.
    ///
    /// Refuses, naming the cause: a run directory that already holds files
    /// (a record is written once, never over another) or cannot be made; a
    /// scheduler that could hold more requests than [`MAX_LIVE`]; and every
    /// refusal of the engine, the scheduler and the regulator on open (for
    /// example a vocabulary above the reference executor's limit).
    pub fn start(
        identity: Identity,
        spec: EngineSpec,
        cfg: ReferenceConfig,
        run_dir: &Path,
    ) -> Result<(Reference, EngineHandle), OmError> {
        let site = "server.reference";
        if u64::from(cfg.max_waiting) + u64::from(cfg.max_running) > u64::from(MAX_LIVE) {
            return Err(refuse(
                site,
                "the scheduler could hold more live requests than the pump threads allow",
                format!(
                    "max_waiting={}, max_running={}, max_live={MAX_LIVE}",
                    cfg.max_waiting, cfg.max_running
                ),
            ));
        }
        prepare_run_dir(run_dir)?;
        let sched = scheduler_config(&spec, &cfg);
        let drive = DriveConfig {
            sched,
            regulator: regulator_policy(cfg.regulator.mode(), cfg.max_running, unit_weights()?)?,
            ms_per_tick: 1,
        };
        let faults = Arc::new(Faults::default());
        let info = ReferenceInfo {
            regulator: cfg.regulator.name(),
            identity: identity.digest().to_string(),
            run_dir: run_dir.display().to_string(),
            pages: cfg.pages,
            page_tokens: PAGE_TOKENS,
            max_running: cfg.max_running,
            max_waiting: cfg.max_waiting,
            ingress: cfg.ingress,
            faults: Arc::clone(&faults),
        };
        let salt = identity.digest().0.to_vec();
        let service = Service::spawn(drive, spec, identity, cfg.ingress)?;
        let (engine, submissions) = EngineHandle::reference_channel(cfg.queue, info);
        let (stop, stopped) = oneshot::channel();
        let bridge = tokio::spawn(bridge(
            submissions,
            Bridge {
                handle: service.handle(),
                salt,
                ingress: cfg.ingress,
                faults,
            },
            stopped,
        ));
        Ok((
            Reference {
                service: Some(service),
                stop: Some(stop),
                bridge: Some(bridge),
                run_dir: run_dir.to_path_buf(),
            },
            engine,
        ))
    }

    /// Stops taking submissions, settles every live request in **Drain** mode
    /// (each runs to its end), writes the run record into the run directory
    /// and returns it.
    ///
    /// Submissions still queued at the seam, and any that arrive after this
    /// call, are answered [`Event::EngineFault`]: they never reached the
    /// driver.
    pub async fn shutdown(mut self) -> Result<ShutdownEnd, OmError> {
        if let Some(stop) = self.stop.take() {
            // The send fails only when the bridge already ended (its channel
            // closed): then there is nothing left to stop.
            let _ = stop.send(());
        }
        if let Some(bridge) = self.bridge.take() {
            bridge.await.map_err(|e| {
                refuse(
                    "server.reference",
                    "the bridge task did not end cleanly",
                    format!("error=\"{e}\""),
                )
            })?;
        }
        let dir = self.run_dir.clone();
        let Some(service) = self.service.take() else {
            return Err(refuse(
                "server.reference",
                "the reference backend is already shut down",
                "",
            ));
        };
        match tokio::task::spawn_blocking(move || service.shutdown(ShutdownMode::Drain, Some(&dir)))
            .await
        {
            Ok(end) => end,
            Err(e) => Err(refuse(
                "server.reference",
                "the shutdown task did not end cleanly",
                format!("error=\"{e}\""),
            )),
        }
    }
}

/// The run directory must be new or empty, and must be makeable now: a
/// refusal here is at start, not after a day of serving.
fn prepare_run_dir(dir: &Path) -> Result<(), OmError> {
    let site = "server.run_dir";
    let at = || format!("path={}", dir.display());
    match std::fs::read_dir(dir) {
        Ok(mut entries) => {
            if entries.next().is_some() {
                return Err(refuse(
                    site,
                    "the run directory is not empty; a run record is written once",
                    at(),
                ));
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir_all(dir).map_err(|e| {
                refuse(
                    site,
                    "cannot create the run directory",
                    format!("{}, error=\"{e}\"", at()),
                )
            })
        }
        Err(e) => Err(refuse(
            site,
            "cannot read the run directory",
            format!("{}, error=\"{e}\"", at()),
        )),
    }
}

struct Bridge {
    handle: ServiceHandle,
    salt: Vec<u8>,
    ingress: usize,
    faults: Arc<Faults>,
}

/// The engine side of the seam: takes the edge's submissions in order and
/// hands each to the driver.
async fn bridge(
    mut submissions: mpsc::Receiver<Submission>,
    b: Bridge,
    mut stopped: oneshot::Receiver<()>,
) {
    loop {
        let sub = tokio::select! {
            biased;
            _ = &mut stopped => break,
            sub = submissions.recv() => match sub {
                Some(sub) => sub,
                None => break,
            },
        };
        submit_one(&b, sub).await;
    }
    // No more submissions: whatever is queued never reaches the driver.
    submissions.close();
    while let Ok(sub) = submissions.try_recv() {
        tell(
            &sub.events,
            Event::EngineFault(
                "server.reference: the server is shutting down; the request was not submitted (state=stopping)"
                    .to_string(),
            ),
            &b.faults,
        )
        .await;
    }
}

async fn submit_one(b: &Bridge, sub: Submission) {
    let Submission {
        request, events, ..
    } = sub;
    // A client that left before its turn is not submitted: there is nothing
    // to cancel and nothing to run.
    if events.is_closed() {
        return;
    }
    let spec = SubmitSpec {
        prompt: request.prompt_tokens,
        max_new_tokens: request.max_new_tokens,
        sampling: RequestSampling::Greedy,
        stop_tokens: request.stop_tokens,
        cache_salt: b.salt.clone(),
        deadline: None,
    };
    let handle = b.handle.clone();
    let submitted = tokio::task::spawn_blocking(move || handle.submit(spec)).await;
    let stream = match submitted {
        Ok(Ok(stream)) => stream,
        Ok(Err(e)) => {
            tell(&events, event_of_submit_error(&e, b.ingress), &b.faults).await;
            return;
        }
        Err(e) => {
            tell(
                &events,
                Event::EngineFault(format!(
                    "server.reference: the submit task did not end cleanly (error=\"{e}\")"
                )),
                &b.faults,
            )
            .await;
            return;
        }
    };
    tokio::spawn(follow(
        b.handle.clone(),
        stream,
        events,
        Arc::clone(&b.faults),
    ));
}

/// Sends the last word to a client. A refusal or a fault for a client that
/// has left reaches no one: a refusal is still counted in the run's own
/// totals (`refused`), and a fault is counted and written to stderr by
/// [`Faults::lose`].
async fn tell(events: &mpsc::Sender<Event>, event: Event, faults: &Faults) {
    if let Err(lost) = events.send(event).await {
        if let Event::EngineFault(text) = lost.0 {
            lose(faults, &text);
        }
    }
}

/// An engine fault that found its client gone: counted, and said on stderr.
fn lose(faults: &Faults, text: &str) {
    faults.count_lost_fault();
    eprintln!(
        "om-server: server.reference: an engine fault found its client gone (fault=\"{text}\")"
    );
}

/// What the driver answered to a cancel for a departed client.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum CancelAnswer {
    /// The driver took the cancel.
    Delivered,
    /// An expected answer that loses nothing; the words say why.
    Moot(&'static str),
    /// Anything else: the text is the reason, in the house shape.
    Refused(String),
}

/// Which answers to a cancel are silent by design.
///
/// Two are: `sched.cancel: no live request has this id`, because the request
/// ended in the moment between the client leaving and the cancel arriving
/// (its end is in the logs already); and a closed ingress, because the driver
/// has stopped and every stream it still held ended with `DriverStopped`.
/// Every other answer is a reason somebody must see, including
/// `AlreadyCancelling`: this backend sends one cancel per request, so a second
/// one would be a defect.
pub(crate) fn classify_cancel(answer: &Result<(), SubmitError>, ticket: u64) -> CancelAnswer {
    match answer {
        Ok(()) => CancelAnswer::Delivered,
        Err(SubmitError::Rejected(DriveError::Refused(r))) if r.kind == RefusalKind::UnknownRequest => {
            CancelAnswer::Moot("the request had already ended")
        }
        Err(SubmitError::Closed) => CancelAnswer::Moot("the driver had already stopped"),
        Err(e) => CancelAnswer::Refused(format!(
            "server.reference: the driver did not take the cancel of a departed client's request (request={ticket}, reason=\"{e}\")"
        )),
    }
}

/// Counts and says what a cancel came to. The client is gone, so stderr and
/// the counter are where an unexpected reason goes.
fn settle_cancel(joined: Result<Result<(), SubmitError>, JoinError>, ticket: u64, faults: &Faults) {
    let text = match joined {
        Ok(answer) => match classify_cancel(&answer, ticket) {
            CancelAnswer::Delivered | CancelAnswer::Moot(_) => return,
            CancelAnswer::Refused(text) => text,
        },
        Err(e) => format!(
            "server.reference: the cancel task did not end cleanly (request={ticket}, error=\"{e}\")"
        ),
    };
    faults.count_cancel_refusal();
    eprintln!("om-server: {text}");
}

/// Counts and says how a pump ended when it did not end by itself, and gives
/// a client that is still there its one outcome.
async fn settle_pump(
    joined: Result<(), JoinError>,
    ticket: u64,
    events: &mpsc::Sender<Event>,
    faults: &Faults,
) {
    let Err(e) = joined else { return };
    let text = format!(
        "server.reference: the pump of a request ended abnormally (request={ticket}, error=\"{e}\")"
    );
    faults.count_pump_fault();
    eprintln!("om-server: {text}");
    // A pump that panicked never sent its last event: this is the only one.
    tell(events, Event::EngineFault(text), faults).await;
}

/// Carries one accepted request to its end, and cancels it when its client
/// goes first.
async fn follow(
    handle: ServiceHandle,
    stream: TokenStream,
    events: mpsc::Sender<Event>,
    faults: Arc<Faults>,
) {
    let ticket = stream.ticket();
    let ended = Arc::new(AtomicBool::new(false));
    let mut pump = tokio::task::spawn_blocking({
        let events = events.clone();
        let ended = Arc::clone(&ended);
        let faults = Arc::clone(&faults);
        move || pump(stream, &events, &ended, &faults)
    });
    let joined = tokio::select! {
        joined = &mut pump => joined,
        () = events.closed() => {
            if !ended.load(Ordering::SeqCst) {
                // The client is gone and the request is still live: cancel on
                // the driver's ordered ingress, then let the pump see the end.
                let answer = tokio::task::spawn_blocking(move || handle.cancel(ticket)).await;
                settle_cancel(answer, ticket, &faults);
            }
            pump.await
        }
    };
    settle_pump(joined, ticket, &events, &faults).await;
}

/// Moves a stream's tokens into the event channel, then its end. Runs on a
/// blocking thread: `next_token` waits on a condition variable.
fn pump(
    mut stream: TokenStream,
    events: &mpsc::Sender<Event>,
    ended: &AtomicBool,
    faults: &Faults,
) {
    let mut client_gone = false;
    while let Some(t) = stream.next_token() {
        if events.blocking_send(Event::Token(t)).is_err() {
            client_gone = true;
            break;
        }
    }
    let ticket = stream.ticket();
    if client_gone {
        // The watcher cancels the request; wait for it to end so that the
        // stream's own drop does not send a second cancel.
        let outcome = stream.outcome();
        ended.store(true, Ordering::SeqCst);
        departed(faults, &outcome, ticket);
        return;
    }
    ended.store(true, Ordering::SeqCst);
    let outcome = stream.outcome();
    if events
        .blocking_send(event_of_outcome(&outcome, ticket))
        .is_err()
    {
        // The client left between its last token and its end.
        departed(faults, &outcome, ticket);
    }
}

/// How a request whose client has gone ended. Its own end, or the cancel the
/// watcher sent, loses nothing; an engine fault or a stopped driver is a
/// reason nobody can be told, so it is counted and written to stderr.
fn departed(faults: &Faults, outcome: &Outcome, ticket: u64) {
    let expected = matches!(
        outcome,
        Outcome::Completed(c) if matches!(
            c.reason,
            SchedFinish::Length | SchedFinish::Stop | SchedFinish::Cancelled
        )
    );
    if !expected {
        if let Event::EngineFault(text) = event_of_outcome(outcome, ticket) {
            lose(faults, &text);
        }
    }
}

/// The text of a finish reason as `key=value` pairs.
fn reason_text(r: SchedFinish) -> String {
    match r {
        SchedFinish::Length => "reason=length".to_string(),
        SchedFinish::Stop => "reason=stop".to_string(),
        SchedFinish::Engine(status) => format!("reason=engine, status={status}"),
        SchedFinish::StepFailed(status) => format!("reason=step_failed, status={status}"),
        SchedFinish::Cancelled => "reason=cancelled".to_string(),
        SchedFinish::Deadline => "reason=deadline".to_string(),
        SchedFinish::PoolExhausted => "reason=pool_exhausted".to_string(),
    }
}

/// The last event of a request, from how the driver says it ended.
pub(crate) fn event_of_outcome(outcome: &Outcome, ticket: u64) -> Event {
    match outcome {
        Outcome::Completed(c) => match c.reason {
            SchedFinish::Length => Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: c.prefix_hit_tokens,
            },
            SchedFinish::Stop => Event::Done {
                reason: FinishReason::Stop,
                prefix_hit_tokens: c.prefix_hit_tokens,
            },
            other => Event::EngineFault(format!(
                "drive.outcome: the request did not end by length or stop (request={ticket}, {}, tokens={})",
                reason_text(other),
                c.tokens.len()
            )),
        },
        Outcome::DriverStopped { why } => Event::EngineFault(format!(
            "drive.outcome: the driver stopped before the request ended (request={ticket}, why=\"{why}\")"
        )),
    }
}

/// The event that answers a submit the driver did not take.
pub(crate) fn event_of_submit_error(e: &SubmitError, ingress: usize) -> Event {
    match e {
        SubmitError::IngressFull => Event::Backpressure(format!("{e} (ingress={ingress})")),
        SubmitError::Closed => Event::EngineFault(format!("{e} (state=closed)")),
        SubmitError::Rejected(DriveError::Refused(r)) => match r.kind {
            RefusalKind::QueueFull => Event::Backpressure(r.to_string()),
            RefusalKind::EmptyPrompt
            | RefusalKind::ZeroMaxNew
            | RefusalKind::TokenOutOfVocab
            | RefusalKind::PositionsOverflow
            | RefusalKind::BadSampling
            | RefusalKind::FieldTooLong
            | RefusalKind::ExceedsPool => Event::Error(OmError::Invalid(r.to_string())),
            RefusalKind::Invariant | RefusalKind::Faulted | RefusalKind::PolicyAnswer => {
                Event::EngineFault(r.to_string())
            }
            _ => Event::Error(OmError::Refused(r.to_string())),
        },
        SubmitError::Rejected(DriveError::IdTooLarge { .. }) => {
            Event::Error(OmError::Refused(e.to_string()))
        }
        SubmitError::Rejected(DriveError::Stopped { .. } | DriveError::Fault { .. }) => {
            Event::EngineFault(e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_sched::types::Completion;
    use om_sched::Refusal;

    fn refused(kind: RefusalKind, request: u64, detail: [u64; 3]) -> SubmitError {
        SubmitError::Rejected(DriveError::Refused(Refusal::new(kind, request, detail)))
    }

    #[test]
    fn a_full_ingress_and_a_full_queue_are_backpressure_with_the_house_text() {
        assert_eq!(
            event_of_submit_error(&SubmitError::IngressFull, 3),
            Event::Backpressure(
                "drive.ingress: the ingress channel is full (ingress=3)".to_string()
            )
        );
        assert_eq!(
            event_of_submit_error(&refused(RefusalKind::QueueFull, 7, [5, 4, 0]), 3),
            Event::Backpressure(
                "sched.submit: the waiting queue is full (request=7, waiting=5, max_waiting=4)"
                    .to_string()
            )
        );
    }

    #[test]
    fn what_is_wrong_with_the_request_is_invalid_and_the_rest_is_a_refusal_or_a_fault() {
        let invalid = [
            (RefusalKind::EmptyPrompt, "sched.submit: the prompt is empty (request=2)"),
            (
                RefusalKind::ZeroMaxNew,
                "sched.submit: max_new_tokens must be at least 1 (request=2)",
            ),
            (
                RefusalKind::TokenOutOfVocab,
                "sched.submit: a prompt token is not below vocab_size (request=2, token=9, vocab_size=4)",
            ),
            (
                RefusalKind::PositionsOverflow,
                "sched.submit: prompt plus max_new_tokens exceeds the u32 position space (request=2, prompt_len=9, max_new=4)",
            ),
            (
                RefusalKind::BadSampling,
                "sched.submit: seeded sampling needs a finite temperature above 0 and 0 < top_p <= 1 (request=2)",
            ),
            (
                RefusalKind::FieldTooLong,
                "sched.submit: a field is longer than the encoding limit (request=2, field=9, len=4, max=0)",
            ),
            (
                RefusalKind::ExceedsPool,
                "sched.submit: prompt plus max_new_tokens cannot fit the page pool (request=2, need_pages=9, pool_pages=4, page_tokens=0)",
            ),
        ];
        for (kind, text) in invalid {
            assert_eq!(
                event_of_submit_error(&refused(kind, 2, [9, 4, 0]), 1),
                Event::Error(OmError::Invalid(text.to_string())),
                "{kind:?}"
            );
        }
        // A kind the edge cannot produce is still a refusal with its text.
        assert_eq!(
            event_of_submit_error(&refused(RefusalKind::DuplicateId, 2, [0; 3]), 1),
            Event::Error(OmError::Refused(
                "sched.submit: a live request already has this id (request=2)".to_string()
            ))
        );
        // A latched scheduler is the engine's fault, not the client's.
        for kind in [
            RefusalKind::Invariant,
            RefusalKind::Faulted,
            RefusalKind::PolicyAnswer,
        ] {
            assert!(
                matches!(
                    event_of_submit_error(&refused(kind, 0, [1, 2, 3]), 1),
                    Event::EngineFault(_)
                ),
                "{kind:?}"
            );
        }
        assert_eq!(
            event_of_submit_error(
                &SubmitError::Rejected(DriveError::IdTooLarge { id: 1 << 49 }),
                1
            ),
            Event::Error(OmError::Refused(
                "drive.submit: the request id is not below 2^48 (id=562949953421312, max=281474976710655)"
                    .to_string()
            ))
        );
        for e in [
            SubmitError::Rejected(DriveError::Stopped {
                why: "shut down".into(),
            }),
            SubmitError::Rejected(DriveError::Fault { why: "boom".into() }),
        ] {
            let Event::EngineFault(text) = event_of_submit_error(&e, 1) else {
                panic!("{e:?} is an engine fault");
            };
            assert!(text.starts_with("drive."), "{text}");
        }
        assert_eq!(
            event_of_submit_error(&SubmitError::Closed, 1),
            Event::EngineFault(
                "drive.ingress: the service has shut down (state=closed)".to_string()
            )
        );
    }

    fn completed(reason: SchedFinish) -> Outcome {
        Outcome::Completed(Completion {
            id: 4,
            tokens: vec![1, 2, 3],
            reason,
            prefix_hit_tokens: 16,
            steps: 3,
        })
    }

    #[test]
    fn only_length_and_stop_are_a_normal_end() {
        assert_eq!(
            event_of_outcome(&completed(SchedFinish::Length), 4),
            Event::Done {
                reason: FinishReason::Length,
                prefix_hit_tokens: 16
            }
        );
        assert_eq!(
            event_of_outcome(&completed(SchedFinish::Stop), 4),
            Event::Done {
                reason: FinishReason::Stop,
                prefix_hit_tokens: 16
            }
        );
        for (reason, text) in [
            (SchedFinish::Engine(-3), "reason=engine, status=-3"),
            (SchedFinish::StepFailed(-5), "reason=step_failed, status=-5"),
            (SchedFinish::Cancelled, "reason=cancelled"),
            (SchedFinish::Deadline, "reason=deadline"),
            (SchedFinish::PoolExhausted, "reason=pool_exhausted"),
        ] {
            assert_eq!(
                event_of_outcome(&completed(reason), 4),
                Event::EngineFault(format!(
                    "drive.outcome: the request did not end by length or stop (request=4, {text}, tokens=3)"
                ))
            );
        }
        assert_eq!(
            event_of_outcome(
                &Outcome::DriverStopped {
                    why: "fault".into()
                },
                4
            ),
            Event::EngineFault(
                "drive.outcome: the driver stopped before the request ended (request=4, why=\"fault\")"
                    .to_string()
            )
        );
    }

    #[test]
    fn the_regulator_choice_has_no_acting_and_names_its_mode() {
        assert_eq!(RegulatorChoice::Shadow.mode(), Mode::Shadow);
        assert_eq!(RegulatorChoice::Off.mode(), Mode::Off);
        assert_eq!(RegulatorChoice::Shadow.name(), "shadow");
        assert_eq!(RegulatorChoice::Off.name(), "off");
        assert_eq!(
            ReferenceConfig::default().regulator,
            RegulatorChoice::Shadow
        );
    }
    fn unknown_request() -> SubmitError {
        refused(RefusalKind::UnknownRequest, 7, [0; 3])
    }

    #[test]
    fn only_a_request_that_ended_first_or_a_stopped_driver_is_a_silent_cancel() {
        assert_eq!(classify_cancel(&Ok(()), 7), CancelAnswer::Delivered);
        assert!(matches!(
            classify_cancel(&Err(unknown_request()), 7),
            CancelAnswer::Moot(_)
        ));
        assert!(matches!(
            classify_cancel(&Err(SubmitError::Closed), 7),
            CancelAnswer::Moot(_)
        ));
        // A second cancel would be a defect of this backend: it is said.
        let CancelAnswer::Refused(text) =
            classify_cancel(&Err(refused(RefusalKind::AlreadyCancelling, 7, [0; 3])), 7)
        else {
            panic!("AlreadyCancelling is not silent");
        };
        assert_eq!(
            text,
            "server.reference: the driver did not take the cancel of a departed client's request (request=7, reason=\"sched.cancel: the request is already being finished (request=7)\")"
        );
        // Whatever else the scheduler or the driver says is said too.
        for e in [
            refused(RefusalKind::Faulted, 7, [1, 2, 3]),
            refused(RefusalKind::Invariant, 0, [1, 2, 3]),
            SubmitError::IngressFull,
        ] {
            assert!(
                matches!(classify_cancel(&Err(e), 7), CancelAnswer::Refused(_)),
                "every other answer is a reason somebody must see"
            );
        }
    }

    #[tokio::test]
    async fn an_unexpected_cancel_answer_and_a_failed_cancel_task_are_counted() {
        let faults = Faults::default();
        settle_cancel(Ok(Ok(())), 1, &faults);
        settle_cancel(Ok(Err(unknown_request())), 2, &faults);
        settle_cancel(Ok(Err(SubmitError::Closed)), 3, &faults);
        assert_eq!(
            faults.cancel_refusals(),
            0,
            "the expected answers count nothing"
        );
        settle_cancel(
            Ok(Err(refused(RefusalKind::AlreadyCancelling, 4, [0; 3]))),
            4,
            &faults,
        );
        assert_eq!(faults.cancel_refusals(), 1);
        let panicked = tokio::task::spawn_blocking(|| -> Result<(), SubmitError> {
            panic!("the cancel thread broke")
        })
        .await;
        settle_cancel(panicked, 5, &faults);
        assert_eq!(faults.cancel_refusals(), 2, "a join error is a reason too");
        assert_eq!((faults.pump_faults(), faults.lost_faults()), (0, 0));
    }

    #[tokio::test]
    async fn a_pump_that_panicked_is_counted_and_its_client_gets_exactly_one_outcome() {
        let faults = Faults::default();
        let (tx, mut rx) = mpsc::channel(4);
        let panicked = tokio::task::spawn_blocking(|| panic!("the pump broke")).await;
        settle_pump(panicked, 9, &tx, &faults).await;
        drop(tx);
        let Some(Event::EngineFault(text)) = rx.recv().await else {
            panic!("the client is told");
        };
        assert!(
            text.starts_with(
                "server.reference: the pump of a request ended abnormally (request=9, error=\""
            ) && text.contains("the pump broke"),
            "{text}"
        );
        assert!(rx.recv().await.is_none(), "exactly one outcome");
        assert_eq!((faults.pump_faults(), faults.lost_faults()), (1, 0));

        // A pump that ended by itself says nothing.
        let (tx, mut rx) = mpsc::channel(4);
        settle_pump(Ok(()), 9, &tx, &faults).await;
        drop(tx);
        assert!(rx.recv().await.is_none());
        assert_eq!(faults.pump_faults(), 1);

        // With no client left, the fault is still counted twice over: it
        // happened, and nobody could be told.
        let (tx, rx) = mpsc::channel(4);
        drop(rx);
        let panicked = tokio::task::spawn_blocking(|| panic!("again")).await;
        settle_pump(panicked, 10, &tx, &faults).await;
        assert_eq!((faults.pump_faults(), faults.lost_faults()), (2, 1));
    }

    #[test]
    fn a_departed_client_loses_only_the_faults_nobody_was_told() {
        let faults = Faults::default();
        for reason in [
            SchedFinish::Length,
            SchedFinish::Stop,
            SchedFinish::Cancelled,
        ] {
            departed(&faults, &completed(reason), 4);
        }
        assert_eq!(faults.lost_faults(), 0);
        departed(&faults, &completed(SchedFinish::Engine(-3)), 4);
        departed(&faults, &completed(SchedFinish::Deadline), 4);
        departed(
            &faults,
            &Outcome::DriverStopped {
                why: "fault".into(),
            },
            4,
        );
        assert_eq!(faults.lost_faults(), 3);
    }
}
