//! The reference-executor backend: generation requests run through the
//! scheduler driver `om-drive` (ONE_MIND.md sections 3.2, 3.3, 3.4.1, 3.4.5,
//! 3.6; hole `H-ENGINE-01`).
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

use crate::engine::{EngineHandle, Event, FinishReason, ReferenceInfo, Submission};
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
use tokio::task::JoinHandle;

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
        let info = ReferenceInfo {
            regulator: cfg.regulator.name(),
            identity: identity.digest().to_string(),
            run_dir: run_dir.display().to_string(),
            pages: cfg.pages,
            page_tokens: PAGE_TOKENS,
            max_running: cfg.max_running,
            max_waiting: cfg.max_waiting,
            ingress: cfg.ingress,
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
            // The bridge may already be gone (its channel closed); then there
            // is nothing to stop.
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
        let _ = sub
            .events
            .send(Event::EngineFault(
                "server.reference: the server is shutting down; the request was not submitted (state=stopping)"
                    .to_string(),
            ))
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
            let _ = events.send(event_of_submit_error(&e, b.ingress)).await;
            return;
        }
        Err(e) => {
            let _ = events
                .send(Event::EngineFault(format!(
                    "server.reference: the submit task did not end cleanly (error=\"{e}\")"
                )))
                .await;
            return;
        }
    };
    tokio::spawn(follow(b.handle.clone(), stream, events));
}

/// Carries one accepted request to its end, and cancels it when its client
/// goes first.
async fn follow(handle: ServiceHandle, stream: TokenStream, events: mpsc::Sender<Event>) {
    let ticket = stream.ticket();
    let ended = Arc::new(AtomicBool::new(false));
    let mut pump = tokio::task::spawn_blocking({
        let events = events.clone();
        let ended = Arc::clone(&ended);
        move || pump(stream, &events, &ended)
    });
    tokio::select! {
        _ = &mut pump => {}
        () = events.closed() => {
            if !ended.load(Ordering::SeqCst) {
                // The client is gone and the request is still live: cancel on
                // the driver's ordered ingress, then let the pump see the end.
                let _ = tokio::task::spawn_blocking(move || handle.cancel(ticket)).await;
            }
            let _ = pump.await;
        }
    }
}

/// Moves a stream's tokens into the event channel, then its end. Runs on a
/// blocking thread: `next_token` waits on a condition variable.
fn pump(mut stream: TokenStream, events: &mpsc::Sender<Event>, ended: &AtomicBool) {
    let mut client_gone = false;
    while let Some(t) = stream.next_token() {
        if events.blocking_send(Event::Token(t)).is_err() {
            client_gone = true;
            break;
        }
    }
    if client_gone {
        // The watcher cancels the request; wait for it to end so that the
        // stream's own drop does not send a second cancel.
        let _ = stream.outcome();
        ended.store(true, Ordering::SeqCst);
        return;
    }
    ended.store(true, Ordering::SeqCst);
    let outcome = stream.outcome();
    let _ = events.blocking_send(event_of_outcome(&outcome, stream.ticket()));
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
}
