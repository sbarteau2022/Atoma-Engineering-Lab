//! A generation backend: an engine behind the scheduler driver `om-drive`,
//! and the bridge that feeds it from the HTTP edge (ONE_MIND.md sections 3.2,
//! 3.3, 3.4.1, 3.4.5, 3.6).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.4.1 and
//! §3.4.5, as part of `reference.rs`; split out 2026-12-15 for packet S-2, so
//! the reference executor and the MLX executor share one path). It drives
//! `om-drive`; the source's driver (record IR-A-SCHED-01) is not carried. No
//! source file is carried.
//!
//! [`crate::reference`] starts one over the CPU reference executor and
//! [`crate::mlx`] one over the MLX executor. Nothing here knows which.
//!
//! # The wire
//!
//! ```text
//! HTTP request -> (transducer, text routes) -> EngineHandle::try_submit
//!   -> bounded seam channel -> bridge task -> om_drive::ServiceHandle::submit
//!   -> om_drive::TokenStream -> follower task -> Event::Token ... Done | failure
//!   -> HTTP response (collected ids, or a server-sent-event stream)
//! ```
//!
//! - **One ordered submit path.** One bridge task takes the seam's
//!   submissions in the order the edge numbered them and submits each to the
//!   driver, waiting for the driver's answer before the next, so the driver's
//!   input log is the edge's order.
//! - **One async follower per live request, no thread (packet PUMP-1).**
//!   The submit and its answer are futures
//!   ([`ServiceHandle::submit_async`]), and each accepted request is carried
//!   by one tokio task that awaits its [`TokenStream`] (`recv`, `ended`): the
//!   driver thread wakes it when a step gives the request tokens or ends it.
//!   A waiting request costs a task and a channel, not a thread, so the
//!   number of live requests is bounded by the scheduler's own
//!   `max_running + max_waiting` and by memory, not by tokio's blocking
//!   pool. (Until 2026-12-18 each request held one blocking thread from
//!   submit to end and `MAX_LIVE = 256` capped the scheduler below the pool;
//!   both are gone. ONE_MIND.md §11 records why.)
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
//! - **One run record.** [`Backend::shutdown`] stops the bridge, shuts the
//!   service down in **Drain** mode (every live request runs to its end) and
//!   writes the four logs and the manifest to the run directory. The manifest
//!   digest it returns is what [`om_drive::verify_run`] wants.
//!
//! # Stated limits
//!
//! - Sampling is greedy and a request has no deadline: the edge has no field
//!   for either, and none is invented. The scheduler's tick is never advanced.
//! - A request's lane (packet SC-3) is submitted and recorded as the body
//!   gave it, interactive when it gave none; the scheduler does not act on
//!   it yet (packets SC-1 and SC-2 will).
//! - The regulator is `Shadow` or `Off`. `Acting` cannot be chosen here.
//! - Request ids in the run record are the driver's tickets (1, 2, ...), not
//!   the edge's `x-om-request-id`, which also counts requests refused before
//!   they reached the driver.
//! - The run record is written into the run directory as the run goes
//!   (packet WAL-1, `--checkpoint-every`): a run that dies keeps its record
//!   up to its last checkpoint, and `verify-run --unclosed` checks it. A
//!   driver thread that has ended makes `/healthz` answer 503 with the
//!   reason ([`crate::engine::Liveness`]). All of `om-drive`'s other limits
//!   stand.

use crate::edge_log::{EdgeWriter, RecordId};
use crate::engine::{
    BackendInfo, EngineHandle, EngineKind, Event, Faults, FinishReason, Liveness, Submission,
};
use crate::width_store::WidthFile;
use om_core::Identity;
use om_drive::activation::{logged_entries, prefix_name};
use om_drive::{
    regulator_policy, unit_weights, Activation, ActivationEntry, DraftSource, DriveConfig,
    DriveError, EngineSpec, Outcome, Service, ServiceHandle, ShutdownEnd, ShutdownMode,
    SpawnOptions, SubmitError, SubmitSpec, TokenStream,
};
use om_engine_ir::substrate::Substrate;
use om_intel::EngineDigest;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_sched::types::{FinishReason as SchedFinish, PrefixIndex, RequestSampling, SchedulerConfig};
use om_sched::RefusalKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::sync::{mpsc, oneshot};
use tokio::task::{JoinError, JoinHandle};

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

    const fn mode(self) -> Mode {
        match self {
            RegulatorChoice::Off => Mode::Off,
            RegulatorChoice::Shadow => Mode::Shadow,
        }
    }
}

/// What a backend is started with, whichever engine it drives.
#[derive(Clone, Debug)]
pub struct BackendConfig {
    pub sched: SchedulerConfig,
    /// Messages the driver's ingress holds before a submit is refused.
    pub ingress: usize,
    /// Submissions the edge may queue before it answers 429 itself.
    pub queue: usize,
    pub regulator: RegulatorChoice,
    /// Most positions one request may take. `None`: only the pool bounds it.
    pub max_positions: Option<u32>,
    /// Steps in flight, 1 or 2 (packet ASYNC-1, ONE_MIND.md §3.4.1.1). The
    /// driver refuses any other number.
    pub pipeline_depth: u32,
    /// The scheduler policy (packet SC-7, `--sched-policy`). The step cost
    /// is always the executor's own (`StepCost::Reported`): a stated table
    /// is a simulation input and is not served.
    pub sched_policy: om_drive::SchedPolicy,
    /// Where evicted recurrent checkpoints are spilled and restored from
    /// (`--restore-points`, stage OFF, ONE_MIND.md §3.4.5.6). `Some` only
    /// with `sched.spill_snapshots` on; the driver refuses any other pair.
    pub restore_points: Option<PathBuf>,
    /// Steps between run-journal checkpoints (packet WAL-1,
    /// `--checkpoint-every`, default 1). The run record is written into the
    /// run directory as the run goes; a run that dies keeps its record up to
    /// the last checkpoint, which `verify-run --unclosed` checks.
    pub checkpoint_every: u32,
    /// The file of measured width costs (packet INT-4, `--width-costs`).
    /// `None` reads and writes nothing.
    pub width_costs: Option<PathBuf>,
    /// What the engine was attached as, for the run's activation: the part
    /// `verify-run` computes again.
    pub attached: Vec<ActivationEntry>,
    /// What the engine's flags chose. [`Backend::start`] adds what the
    /// backend itself chooses: the entries a log also states
    /// ([`om_drive::activation::logged_entries`]), the depth served, the
    /// draft lane and the position bound.
    pub planned: Vec<ActivationEntry>,
}

/// The entries of the attached part that every engine has: which engine, the
/// machine it runs on (every field of the hardware record but the CPU's
/// display name) and the build of the native engine.
pub(crate) fn engine_entries(engine: &str) -> Result<Vec<ActivationEntry>, OmError> {
    // A new field of the record stops this compiling until it is placed.
    let Substrate {
        os,
        arch,
        logical_cores,
        perf_cores,
        memory_bytes,
        page_bytes,
        backends,
        cpu_name: _,
    } = om_engine_sys::describe()?;
    let machine = format!(
        "os={} arch={} logical_cores={logical_cores} perf_cores={} memory_bytes={memory_bytes} \
         page_bytes={page_bytes} backends={backends}",
        os.name(),
        arch.name(),
        perf_cores.map_or("not-reported".to_string(), |n| n.to_string()),
    );
    Ok(vec![
        ActivationEntry::new("engine", engine, "--engine"),
        ActivationEntry::new("machine", machine, "probed: the hardware record"),
        ActivationEntry::new(
            "engine_build",
            EngineDigest::of(om_engine_sys::ENGINE_BUILD)?.to_string(),
            "built: the compiled native sources and switches",
        ),
    ])
}

/// A running backend: the driver thread and the bridge that feeds
/// it from the edge.
pub struct Backend {
    service: Option<Service>,
    stop: Option<oneshot::Sender<()>>,
    bridge: Option<JoinHandle<()>>,
    run_dir: PathBuf,
    width_file: Option<WidthFile>,
}

impl Backend {
    /// Where the run's width costs go once its record is written: `None`
    /// without `--width-costs`.
    pub fn width_file(&self) -> Option<WidthFile> {
        self.width_file.clone()
    }

    /// Starts the driver thread and the bridge task, and returns the handle
    /// the edge submits through. Must be called inside a tokio runtime.
    ///
    /// Refuses, naming the cause: a run directory that already holds files
    /// (a record is written once, never over another) or cannot be made; and
    /// every refusal of the engine, the scheduler and the regulator on open.
    pub fn start(
        kind: EngineKind,
        identity: Identity,
        spec: EngineSpec,
        cfg: BackendConfig,
        run_dir: &Path,
    ) -> Result<(Backend, EngineHandle), OmError> {
        let BackendConfig {
            sched,
            ingress,
            queue,
            regulator,
            max_positions,
            pipeline_depth,
            sched_policy,
            width_costs,
            attached,
            mut planned,
            restore_points,
            checkpoint_every,
        } = cfg;
        // Read and refused, if it must be, before anything is started.
        let width_file = match width_costs {
            None => None,
            Some(path) => {
                let arch = match kind {
                    EngineKind::Reference => None,
                    EngineKind::Mlx { .. } => Some(om_engine_sys::describe_accelerator_arch()),
                };
                Some(WidthFile::new(
                    &path,
                    sched_policy,
                    &om_engine_sys::describe()?,
                    arch.as_ref(),
                    identity.record().parts().weights.0,
                )?)
            }
        };
        let width_seeds = match &width_file {
            None => None,
            Some(f) => f.seeds(sched.max_running)?,
        };
        prepare_run_dir(run_dir)?;
        let faults = Arc::new(Faults::default());
        // With the draft lane on, every running sequence holds two regulator
        // entries, the pooled key's and the lane's; the driver refuses fewer.
        let entries = match spec.draft {
            Some(_) => sched.max_running.saturating_mul(2),
            None => sched.max_running,
        };
        let mut drive = DriveConfig {
            // With the lane on, its length is under the throttle, whose
            // base must be the lane's longest draft.
            regulator: match spec.draft {
                Some(_) => {
                    om_drive::lane_regulator_policy(regulator.mode(), entries, unit_weights()?)?
                }
                None => regulator_policy(regulator.mode(), entries, unit_weights()?)?,
            },
            sched,
            ms_per_tick: 1,
            pipeline_depth,
            length_history: om_drive::LengthHistory::Withheld,
            sched_policy,
            step_cost: om_drive::StepCost::Reported,
            width_seeds,
            // Set below: it states the depth served, which is read from this.
            activation: None,
        };
        // Packet F3-CAPTURE: the depth the driver serves, and why it is not
        // the one asked.
        let served = om_drive::served_depth(&drive, spec.draft.is_some())?;
        let logged = logged_entries(
            &drive.sched,
            regulator.mode(),
            sched_policy,
            drive.width_seeds.as_ref(),
        );
        for (name, value) in logged {
            // The engine's own plan states some of these already, with the
            // rule that chose them.
            let stated = attached.iter().chain(&planned).any(|e| e.name == name);
            let Some(value) = value.filter(|_| !stated) else {
                continue;
            };
            let source = match name {
                "regulator" => "--regulator",
                "sched_policy" => "--sched-policy",
                "spill_snapshots" => "--restore-points",
                "width_seeds" => "--width-costs: the file as read at start",
                _ => "the scheduler configuration",
            };
            planned.push(ActivationEntry::new(name, value, source));
        }
        planned.push(ActivationEntry::new(
            "pipeline_depth",
            served.depth.to_string(),
            format!("--pipeline-depth {}, as the driver serves it", served.asked),
        ));
        if let Some(lane) = &spec.draft {
            let source = match lane.source {
                DraftSource::Session => "lookup",
                DraftSource::Recall(_) => "recall",
            };
            planned.push(ActivationEntry::new(
                "draft",
                format!("{source} {:?}", lane.length),
                "--draft",
            ));
        }
        if let Some(n) = max_positions {
            planned.push(ActivationEntry::new(
                "max_positions",
                n.to_string(),
                "--context",
            ));
        }
        let stated = Activation::new(attached, planned)?;
        let activation = stated.digest().to_string();
        drive.activation = Some(stated);
        let sched = &drive.sched;
        let mut info = BackendInfo {
            kind,
            regulator: regulator.name(),
            identity: identity.digest().to_string(),
            activation,
            run_dir: run_dir.display().to_string(),
            pages: sched.page_count,
            page_tokens: sched.page_tokens,
            max_running: sched.max_running,
            max_waiting: sched.max_waiting,
            token_budget: sched.token_budget,
            max_positions,
            prefix: prefix_name(sched),
            pipeline_depth: served.depth,
            pipeline_depth_asked: served.asked,
            no_step_ahead: served.no_ahead.map(|n| n.name()),
            sched_policy: sched_policy.name(),
            ingress,
            faults: Arc::clone(&faults),
            liveness: Liveness::default(),
            record: None,
        };
        let typed = sched.prefix_cache && sched.prefix_index == PrefixIndex::Dag;
        let salt = identity.digest().0.to_vec();
        let identity_digest = identity.digest();
        let activation_digest = drive
            .activation
            .as_ref()
            .map_or(om_ir::digest::Digest32::ZERO, |a| a.digest());
        let service = Service::spawn_with(
            drive,
            spec,
            identity,
            ingress,
            SpawnOptions {
                restore: restore_points,
                journal: Some((run_dir.to_path_buf(), checkpoint_every)),
            },
        )?;
        info.liveness = Liveness::watching(service.handle());
        // Packet SEAL: the record's id and the edge's admission log, beside
        // the run record the journal just created (crate::edge_log).
        let record = RecordId::draw(identity_digest, activation_digest)?;
        record.write(run_dir)?;
        let edge = EdgeWriter::create(run_dir, record.record)?;
        info.record = Some(record.record);
        let (engine, submissions) = EngineHandle::driven_channel(queue, info);
        let (stop, stopped) = oneshot::channel();
        let bridge = tokio::spawn(bridge(
            submissions,
            Bridge {
                handle: service.handle(),
                salt,
                typed,
                ingress,
                max_positions,
                faults,
                edge: std::sync::Mutex::new(edge),
            },
            stopped,
        ));
        Ok((
            Backend {
                service: Some(service),
                stop: Some(stop),
                bridge: Some(bridge),
                run_dir: run_dir.to_path_buf(),
                width_file,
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
                    "server.backend",
                    "the bridge task did not end cleanly",
                    format!("error=\"{e}\""),
                )
            })?;
        }
        let dir = self.run_dir.clone();
        let Some(service) = self.service.take() else {
            return Err(refuse(
                "server.backend",
                "the backend is already shut down",
                "",
            ));
        };
        match tokio::task::spawn_blocking(move || service.shutdown(ShutdownMode::Drain, Some(&dir)))
            .await
        {
            Ok(end) => end,
            Err(e) => Err(refuse(
                "server.backend",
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
    /// The scheduler's prefix index is the typed DAG: requests go with their
    /// spans (packet DAG-2b).
    typed: bool,
    ingress: usize,
    /// Most positions one request may take (prompt plus new tokens less the
    /// last). `None`: only the pool bounds it.
    max_positions: Option<u32>,
    faults: Arc<Faults>,
    /// The edge's admission log (packet SEAL). Only the bridge task appends.
    edge: std::sync::Mutex<EdgeWriter>,
}

/// Prefix reuse a backend is started with (`--prefix`, packet DAG-2b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixChoice {
    /// No reuse.
    Off,
    /// The page index: blocks found by their token-chain hash, whoever wrote
    /// them.
    Pages,
    /// The typed DAG (ONE_MIND.md §3.5.2): blocks found by span path, only
    /// those the request's own planned prefill wrote; text routes submit
    /// their spans.
    Dag,
}

impl PrefixChoice {
    pub fn parse(v: &str) -> Result<PrefixChoice, String> {
        match v {
            "off" => Ok(PrefixChoice::Off),
            "pages" => Ok(PrefixChoice::Pages),
            "dag" => Ok(PrefixChoice::Dag),
            _ => Err(format!("--prefix {v}: need off, pages or dag")),
        }
    }

    /// `(prefix_cache, prefix_index)` of the scheduler.
    pub const fn sched(self) -> (bool, PrefixIndex) {
        match self {
            PrefixChoice::Off => (false, PrefixIndex::Pages),
            PrefixChoice::Pages => (true, PrefixIndex::Pages),
            PrefixChoice::Dag => (true, PrefixIndex::Dag),
        }
    }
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
                "server.backend: the server is shutting down; the request was not submitted (state=stopping)"
                    .to_string(),
            ),
            &b.faults,
        )
        .await;
    }
}

async fn submit_one(b: &Bridge, sub: Submission) {
    let Submission {
        request,
        events,
        body,
        ticket,
        id,
    } = sub;
    // A client that left before its turn is not submitted: there is nothing
    // to cancel and nothing to run.
    if events.is_closed() {
        return;
    }
    if let Some(max) = b.max_positions {
        // The last new token is never fed back, so it takes no position.
        let positions = (request.prompt_tokens.len() as u64 + u64::from(request.max_new_tokens))
            .saturating_sub(1);
        if positions > u64::from(max) {
            let e = OmError::Invalid(format!(
                "server.backend: the request is longer than one sequence's share of the page pool \
                 (prompt_tokens={}, max_new_tokens={}, max_positions={max})",
                request.prompt_tokens.len(),
                request.max_new_tokens
            ));
            tell(&events, Event::Error(e), &b.faults).await;
            return;
        }
    }
    let prompt = request.prompt_tokens.clone();
    let spec = SubmitSpec {
        prompt: request.prompt_tokens,
        max_new_tokens: request.max_new_tokens,
        sampling: match request.forced {
            None => RequestSampling::Greedy,
            Some(tokens) => RequestSampling::Forced(tokens),
        },
        stop_tokens: request.stop_tokens,
        cache_salt: b.salt.clone(),
        deadline: None,
        spans: if b.typed { request.spans } else { None },
        lane: request.lane,
    };
    // Awaited to its answer: the bridge takes the next submission only after
    // this one is applied, so the driver's input log is the edge's order.
    let stream = match b.handle.submit_async(spec).await {
        Ok(stream) => stream,
        Err(e) => {
            tell(&events, event_of_submit_error(&e, b.ingress), &b.faults).await;
            return;
        }
    };
    // Packet SEAL: the admission is on disk before the request's first token
    // can reach its client. A log that cannot be written ends the request
    // (dropping its stream cancels it): a reply the record cannot place is
    // not served.
    let appended = match b.edge.lock() {
        Ok(mut w) => w.append(id, stream.ticket(), body, &prompt),
        Err(_) => Err(OmError::Refused(
            "server.edge_log: the edge log's lock was poisoned by a panic".to_string(),
        )),
    };
    if let Err(e) = appended {
        drop(stream);
        tell(&events, Event::EngineFault(e.to_string()), &b.faults).await;
        return;
    }
    // Set once, here; the edge reads it only after the first event.
    let _ = ticket.set(stream.ticket());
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
        "om-server: server.backend: an engine fault found its client gone (fault=\"{text}\")"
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
            "server.backend: the driver did not take the cancel of a departed client's request (request={ticket}, reason=\"{e}\")"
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
            "server.backend: the cancel task did not end cleanly (request={ticket}, error=\"{e}\")"
        ),
    };
    faults.count_cancel_refusal();
    eprintln!("om-server: {text}");
}

/// Counts and says how a request's follower ended when it did not end by
/// itself (a panic), and gives a client that is still there its one outcome.
/// The counter keeps its wire name `pump_faults`.
async fn settle_pump(
    joined: Result<(), JoinError>,
    ticket: u64,
    events: &mpsc::Sender<Event>,
    faults: &Faults,
) {
    let Err(e) = joined else { return };
    let text = format!(
        "server.backend: the follower of a request ended abnormally (request={ticket}, error=\"{e}\")"
    );
    faults.count_pump_fault();
    eprintln!("om-server: {text}");
    // A follower that panicked never sent its last event: this is the only
    // one.
    tell(events, Event::EngineFault(text), faults).await;
}

/// Carries one accepted request to its end in its own task, and settles that
/// task if it panicked.
async fn follow(
    handle: ServiceHandle,
    stream: TokenStream,
    events: mpsc::Sender<Event>,
    faults: Arc<Faults>,
) {
    let ticket = stream.ticket();
    let carried = tokio::spawn(carry(handle, stream, events.clone(), Arc::clone(&faults))).await;
    settle_pump(carried, ticket, &events, &faults).await;
}

/// What woke the follower.
enum Woke {
    /// The stream gave a token, or `None`: the request ended and every token
    /// was taken.
    Token(Option<u32>),
    /// The client went.
    ClientGone,
}

/// Moves a stream's tokens into the event channel, then its end, awaiting
/// both: no thread is held while the request waits for a step. When the
/// client goes first, the request is cancelled on the driver's ordered
/// ingress and its end is awaited, so the stream's own drop sends no second
/// cancel.
async fn carry(
    handle: ServiceHandle,
    mut stream: TokenStream,
    events: mpsc::Sender<Event>,
    faults: Arc<Faults>,
) {
    let ticket = stream.ticket();
    loop {
        let woke = tokio::select! {
            // Tokens first: a token the request has is delivered before a
            // departure is acted on, as the pump thread did.
            biased;
            t = stream.recv() => Woke::Token(t),
            () = events.closed() => Woke::ClientGone,
        };
        match woke {
            Woke::Token(Some(t)) => {
                if events.send(Event::Token(t)).await.is_err() {
                    break;
                }
            }
            Woke::Token(None) => {
                let outcome = stream.ended().await;
                if events
                    .send(event_of_outcome(&outcome, ticket))
                    .await
                    .is_err()
                {
                    // The client left between its last token and its end.
                    departed(&faults, &outcome, ticket);
                }
                return;
            }
            Woke::ClientGone => break,
        }
    }
    // The client is gone. A request still live is cancelled; one that ended
    // in the same moment needs no cancel (and would be refused as unknown).
    if !stream.has_ended() {
        cancel_departed(&handle, ticket, &faults).await;
    }
    let outcome = stream.ended().await;
    departed(&faults, &outcome, ticket);
}

/// Cancels a departed client's request without holding a thread. A full
/// ingress is the one case that waits for room, and only then on a blocking
/// thread, for as long as the driver takes to drain one message.
async fn cancel_departed(handle: &ServiceHandle, ticket: u64, faults: &Faults) {
    let answer = match handle.cancel_async(ticket).await {
        Err(SubmitError::IngressFull) => {
            let handle = handle.clone();
            tokio::task::spawn_blocking(move || handle.cancel(ticket)).await
        }
        other => Ok(other),
    };
    settle_cancel(answer, ticket, faults);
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
            crate::reference::ReferenceConfig::default().regulator,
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
            "server.backend: the driver did not take the cancel of a departed client's request (request=7, reason=\"sched.cancel: the request is already being finished (request=7)\")"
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
                "server.backend: the follower of a request ended abnormally (request=9, error=\""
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
