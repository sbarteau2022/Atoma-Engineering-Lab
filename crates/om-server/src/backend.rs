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
//! HTTP request -> (transducer, text routes) -> EngineHandle::try_submit_body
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
//!   writes the five logs and the manifest to the run directory. The manifest
//!   digest it returns is what [`om_drive::verify_run`] wants.
//!
//! # Stated limits
//!
//! - Sampling is greedy (the forced replies of `relay-load` apart) and a
//!   request has no deadline: the edge has no field for either, and none is
//!   invented. The scheduler's tick is never advanced.
//! - A request's lane (packet SC-3) is submitted and recorded as the body
//!   gave it, interactive when it gave none. Of the scheduler policies only
//!   `fcfs-lane` and `fcfs-lane+width` (`--sched-policy`) act on its class.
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
    BackendInfo, EngineHandle, EngineKind, Event, Faults, FinishReason, Liveness, RecordClosed,
    Submission,
};
use crate::width_store::WidthFile;
use om_core::Identity;
use om_drive::activation::{logged_entries, prefix_name};
use om_drive::lane::STATED;
use om_drive::{
    regulator_policy, unit_weights, Activation, ActivationEntry, DriveConfig, DriveError,
    EngineSpec, Outcome, Service, ServiceHandle, ShutdownEnd, ShutdownMode, SpawnOptions,
    SubmitError, SubmitSpec, TokenStream,
};
use om_engine_ir::substrate::Substrate;
use om_gate::CredentialDigest;
use om_intel::EngineDigest;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_sched::types::{FinishReason as SchedFinish, PrefixIndex, RequestSampling, SchedulerConfig};
use om_sched::RefusalKind;
use sha2::{Digest as _, Sha256};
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
    /// Packet SSD-ON. The folder above is the server's own choice and not the
    /// operator's: it is removed when the run ends.
    pub restore_points_by_default: bool,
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
    /// The memory plan the working memory is reported beside (packet AIN-8).
    /// `None` for an engine that no such plan sizes: the reference executor.
    pub memory: Option<om_drive::PlannedMemory>,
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
    history: Option<crate::history::Writer>,
    service: Option<Service>,
    stop: Option<oneshot::Sender<()>>,
    bridge: Option<JoinHandle<()>>,
    run_dir: PathBuf,
    /// The restore folder to remove when the run ends.
    own_restore: Option<PathBuf>,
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
            restore_points_by_default,
            checkpoint_every,
            memory,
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
        // Here and not later: the driver spawned below is what first opens
        // these folders, and it makes one that is missing with the umask.
        prepare_folders(run_dir, restore_points.as_deref())?;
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
                "spill_snapshots" if restore_points_by_default => {
                    "on by default with --prefix dag, beside --run-dir"
                }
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
        // Packet DRAFT-ON: a lane that measures its prices when the driver
        // opens is stated by the driver, below.
        if let Some(lane) = spec.draft.as_ref().filter(|l| !l.is_measured_at_open()) {
            planned.push(ActivationEntry::new(STATED, lane.stated(), "--draft"));
        }
        if let Some(n) = max_positions {
            planned.push(ActivationEntry::new(
                "max_positions",
                n.to_string(),
                "--context",
            ));
        }
        let stated = Activation::new(attached, planned)?;
        drive.activation = Some(stated);
        let sched = &drive.sched;
        let mut info = BackendInfo {
            kind,
            regulator: regulator.name(),
            identity: identity.digest().to_string(),
            activation: String::new(),
            draft: None,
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
        let typed = sends_spans(sched.prefix_cache, sched.prefix_index, sched.piece_tokens);
        let own_restore = restore_points.clone().filter(|_| restore_points_by_default);
        let salt = identity.digest().0.to_vec();
        let identity_digest = identity.digest();
        let service = Service::spawn_with(
            drive,
            spec,
            identity,
            ingress,
            SpawnOptions {
                restore: restore_points,
                journal: Some((run_dir.to_path_buf(), checkpoint_every)),
                memory,
            },
        )?;
        // What the driver opened as: with what it measured then.
        let opened = service.opened();
        info.pipeline_depth = opened.served.depth;
        info.no_step_ahead = opened.served.no_ahead.map(|n| n.name());
        let mut activation_digest = om_ir::digest::Digest32::ZERO;
        if let Some(a) = &opened.activation {
            activation_digest = a.digest();
            info.draft = a.get(STATED).cloned();
        }
        info.activation = activation_digest.to_string();
        info.liveness = Liveness::watching(service.handle());
        let history = crate::history::Writer::start(
            service.handle().hypercore(),
            identity_digest,
            activation_digest,
            &mut info.liveness.prior,
        );
        // Packet SEAL: the record's id and the edge's admission log, beside
        // the run record the journal just created (crate::edge_log).
        let record = RecordId::draw(identity_digest, activation_digest)?;
        record.write(run_dir)?;
        let edge = EdgeWriter::create(run_dir, record.record)?;
        info.record = Some(record.record);
        let closed = info.liveness.record();
        let (engine, submissions) = EngineHandle::driven_channel(queue, info);
        let engine = engine.with_memory(service.handle().memory());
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
                edge: Arc::new(std::sync::Mutex::new(edge)),
                closed,
            },
            stopped,
        ));
        Ok((
            Backend {
                service: Some(service),
                history,
                stop: Some(stop),
                bridge: Some(bridge),
                run_dir: run_dir.to_path_buf(),
                own_restore,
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
        let own_restore = self.own_restore.take();
        let history = self.history.take();
        let end = move || {
            let end = service.shutdown(ShutdownMode::Drain, Some(&dir));
            if let Some(writer) = history {
                writer.finish()
            }
            // The run's record stands without it, so one that stays is said
            // and fails nothing.
            if let Some(Err(e)) = own_restore.map(|d| om_drive::restore::remove_folder(&d)) {
                eprintln!("om-server: the run's restore points stay: {e}");
            }
            end
        };
        match tokio::task::spawn_blocking(end).await {
            Ok(end) => end,
            Err(e) => Err(refuse(
                "server.backend",
                "the shutdown task did not end cleanly",
                format!("error=\"{e}\""),
            )),
        }
    }
}

/// The folders a backend writes what clients sent into, made ready before
/// anything is started: the run directory, and the folder of restore
/// points when the run has one (second review, finding SP-7).
///
/// What a refused start leaves (third review, finding R3-6). The run
/// directory is made or closed before the folder of restore points is
/// looked at, so a start that is refused for the folder of restore points
/// leaves an empty run directory, closed (mode 0700). The next start takes
/// it: an empty run directory is a new one.
fn prepare_folders(run_dir: &Path, restore_points: Option<&Path>) -> Result<(), OmError> {
    prepare_run_dir(run_dir)?;
    if let Some(dir) = restore_points {
        restore_points_dir(dir).map_err(|why| {
            refuse(
                "server.restore_points",
                "the folder of restore points is not private",
                why,
            )
        })?;
    }
    Ok(())
}

/// The run directory must be new or empty, and must be makeable now: a
/// refusal here is at start, not after a day of serving. It is left closed
/// to every other account ([`crate::private`]).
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
        }
        // Made below, closed from the start.
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(refuse(
                site,
                "cannot read the run directory",
                format!("{}, error=\"{e}\"", at()),
            ))
        }
    }
    // Packet HARDEN-1: the record holds what clients sent; no other account
    // of the machine enters its directory. It is this account's own, made
    // closed or closed here, and empty once closed.
    crate::private::keep_empty(dir)
        .map_err(|why| refuse(site, "the run directory is not private", why))
}

/// Second review, finding SP-7. The folder of `--restore-points` holds
/// recurrent checkpoints and pages computed from what clients sent, and the
/// engine makes it with the process's umask, which on most machines lets
/// every local account read them. It is made this account's own closed
/// directory before the engine is built ([`crate::private::keep`]: not a
/// link, not another account's, mode 0700, under directories no other
/// account can change). Unlike the run directory it may hold files: the
/// store removes the restore points an earlier run left (packet MEM-1). A
/// refusal names the flag.
///
/// Third review, finding R3-3. What the folder holds was taken on trust,
/// and the store opens `lock` and `index.sqlite` there and writes
/// `<hash>.snap.tmp`, each through a link if one stands at the name. So an
/// entry another account put there while the folder was writable for it was
/// written through as this account (and, until packet MEM-1, restored into
/// later runs: a start now removes every `<hash>.snap` and `<hash>.page`). Once the folder is closed, each of its entries
/// is held to the rule for a name inside a kept directory
/// ([`crate::private::entries_are_own`]: this account's own regular file or
/// directory, no link, no second name, no pipe, socket or device). The
/// first entry that fails refuses the start, and the folder stays closed.
/// The look is one level deep: the folder's own entries, and nothing inside
/// a directory entry.
///
/// Fourth review, finding S4-1. A folder that cannot be listed is refused
/// in its own words. It was refused as holding an entry that is not this
/// account's own, with the advice to remove the entry, when no entry had
/// been found: the shared rule takes this account's own folder whose mode
/// keeps its owner from reading it (0300), and the listing then fails. The
/// refusal names the flag, the folder and the system's error, and says what
/// to do. The folder keeps its mode. The same holds for a folder its owner
/// can list and not enter (0400, 0600), which the review of that fix found
/// still refused as holding another account's entry.
fn restore_points_dir(dir: &Path) -> Result<(), String> {
    use crate::private::NotOwn;
    crate::private::keep(dir).map_err(|why| format!("--restore-points {why}"))?;
    crate::private::entries_are_own(dir).map_err(|not| match not {
        NotOwn::CannotList(why) => format!(
            "--restore-points {}: the folder cannot be listed ({why}), so what it holds was \
             not looked at; give its owner the right to read it (mode 0700), or name another \
             folder",
            dir.display()
        ),
        NotOwn::CannotEnter(why) => format!(
            "--restore-points {}: the folder cannot be entered ({why}), so what it holds was \
             not looked at; give its owner the right to enter it (mode 0700), or name another \
             folder",
            dir.display()
        ),
        NotOwn::Entry(why) => format!(
            "--restore-points {}: the folder holds an entry that is not this account's own \
             restore point, and the store would remove it or write through it as this \
             account ({why}); remove the entry, or name a folder that holds only this \
             account's own restore points",
            dir.display()
        ),
    })
}

/// Whether requests go to the scheduler with their spans: under the typed DAG
/// (packet DAG-2b), and with pieces (packet PIECE-SERVE), whose ends also fall
/// at the last page edge inside each span. Without spans the scheduler reads
/// the whole prompt as one span, and a piece would cross a turn's edge.
fn sends_spans(prefix_cache: bool, index: PrefixIndex, piece_tokens: Option<u32>) -> bool {
    (prefix_cache && index.typed()) || piece_tokens.is_some()
}

struct Bridge {
    handle: ServiceHandle,
    salt: Vec<u8>,
    /// Requests go with their spans: the scheduler's prefix index is the
    /// typed DAG (packet DAG-2b), or it reads prompts in pieces that also end
    /// inside spans (packet PIECE-SERVE).
    typed: bool,
    ingress: usize,
    /// Most positions one request may take (prompt plus new tokens less the
    /// last). `None`: only the pool bounds it.
    max_positions: Option<u32>,
    faults: Arc<Faults>,
    /// The edge's admission log (packet SEAL). Only the bridge task appends.
    edge: Arc<std::sync::Mutex<EdgeWriter>>,
    /// Set when `edge` can take no more.
    closed: RecordClosed,
}

impl Bridge {
    /// [`EdgeWriter::takes`], noting the first time it does not. What a client
    /// is told names no path; the server's error output does.
    fn record_takes(&self) -> bool {
        let takes = match self.edge.lock() {
            Ok(w) => w.takes().map_err(|e| e.to_string()),
            Err(_) => Err("server.edge_log: the edge log's lock was poisoned by a panic".into()),
        };
        match takes {
            Ok(()) => true,
            Err(e) => {
                if self.closed.set("the edge log takes no more").is_ok() {
                    eprintln!("om-server: {e}; no further request is taken");
                }
                false
            }
        }
    }
}

/// Prefix reuse a backend is started with (`--prefix`, packet DAG-2b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixChoice {
    /// No reuse.
    Off,
    /// The page index: blocks found by their token-chain hash, whoever of
    /// one principal wrote them (the salt, [`cache_salt`]).
    Pages,
    /// The typed DAG (ONE_MIND.md §3.5.2): blocks found by span path, only
    /// those a request's planned prefill wrote (never a decode step's); text
    /// routes submit their spans.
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

/// The salt a request's cached prefix is filed under: the run's own, or one
/// made of it and the principal's credential digest, which the log then holds
/// in neither form. The submit records it, so a replay needs nothing more.
fn cache_salt(run: &[u8], owner: Option<CredentialDigest>) -> Vec<u8> {
    let Some(owner) = owner else {
        return run.to_vec();
    };
    let mut h = Sha256::new();
    h.update(b"om-server-prefix-owner-v1");
    h.update(run);
    h.update(owner.digest().0);
    h.finalize().to_vec()
}

/// The engine side of the seam: takes the edge's submissions in order and
/// hands each to the driver, group-committing ready admissions to `edge.log`.
async fn bridge(
    mut submissions: mpsc::Receiver<Submission>,
    b: Bridge,
    mut stopped: oneshot::Receiver<()>,
) {
    let mut batch = Vec::with_capacity(64);
    loop {
        let first = tokio::select! {
            biased;
            _ = &mut stopped => break,
            sub = submissions.recv() => match sub {
                Some(sub) => sub,
                None => break,
            },
        };
        batch.push(first);
        // Only the bridge appends. Leave overflow queued for the next
        // pass so a short final batch can consume the last available slots.
        let limit = b.edge.lock().map_or(0, |w| w.batch_limit());
        while batch.len() < limit {
            let Ok(sub) = submissions.try_recv() else {
                break;
            };
            batch.push(sub);
        }
        submit_batch(&b, &mut batch).await;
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

async fn submit_batch(b: &Bridge, batch: &mut Vec<Submission>) {
    let mut admitted = Vec::with_capacity(batch.len());
    let mut entries = Vec::with_capacity(batch.len());
    for sub in batch.drain(..) {
        if sub.events.is_closed() {
            continue;
        }
        let req = sub.request;
        if let Some(max) = b.max_positions {
            let positions =
                (req.prompt_tokens.len() as u64 + u64::from(req.max_new_tokens)).saturating_sub(1);
            if positions > u64::from(max) {
                let e = OmError::Invalid(format!(
                    "server.backend: the request is longer than one sequence's share of the page pool \
                     (prompt_tokens={}, max_new_tokens={}, max_positions={max})",
                    req.prompt_tokens.len(),
                    req.max_new_tokens
                ));
                tell(&sub.events, Event::Error(e), &b.faults).await;
                continue;
            }
        }
        if !b.record_takes() {
            let msg = "server.edge_log: the run record takes no more requests; the server's error output says why".into();
            tell(&sub.events, Event::EngineFault(msg), &b.faults).await;
            continue;
        }
        let prompt = req.prompt_tokens.clone();
        let spec = SubmitSpec {
            prompt: req.prompt_tokens,
            max_new_tokens: req.max_new_tokens,
            sampling: req
                .forced
                .map_or(RequestSampling::Greedy, RequestSampling::Forced),
            stop_tokens: req.stop_tokens,
            cache_salt: cache_salt(&b.salt, sub.owner),
            deadline: None,
            spans: if b.typed { req.spans } else { None },
            lane: req.lane,
        };
        let stream = match b.handle.submit_async(spec).await {
            Ok(stream) => stream,
            Err(e) => {
                tell(&sub.events, event_of_submit_error(&e, b.ingress), &b.faults).await;
                continue;
            }
        };
        entries.push((sub.id, stream.ticket(), sub.asked, prompt));
        admitted.push((stream, sub.events, sub.ticket));
    }
    if admitted.is_empty() {
        return;
    }
    let edge = Arc::clone(&b.edge);
    let appended = tokio::task::spawn_blocking(move || {
        let poison = || OmError::Refused("server.edge_log: lock poisoned".into());
        edge.lock().map_err(|_| poison())?.append_batch(&entries)
    })
    .await
    .map_err(|e| OmError::Refused(format!("server.edge_log: task failed ({e})")))
    .and_then(|r| r);
    b.record_takes();
    if let Err(e) = appended {
        eprintln!("om-server: {e}");
        let words = "server.edge_log: the request could not be written to the run record and is not served; the server's error output says why";
        for (stream, events, _) in admitted {
            drop(stream);
            tell(&events, Event::EngineFault(words.into()), &b.faults).await;
        }
        return;
    }
    for (stream, events, ticket) in admitted {
        let _ = ticket.set(stream.ticket());
        let _ = events.try_send(Event::Admitted);
        tokio::spawn(follow(
            b.handle.clone(),
            stream,
            events,
            Arc::clone(&b.faults),
        ));
    }
}

/// Sends the last word to a client. A refusal or a fault for a client that
/// has left reaches no one: a refusal is still counted in the run's own
/// totals (`refused`), and a fault is counted and written to stderr by
/// [`lose`].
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

    /// Packet PIECE-SERVE (night review 2026-12-28): pieces send the spans
    /// whatever the prefix index is, as the typed DAG does; neither sends
    /// none. A survivor before this test: dropping the piece arm passed.
    #[test]
    fn requests_carry_their_spans_under_pieces_or_the_typed_dag() {
        for index in [PrefixIndex::Pages, PrefixIndex::Dag] {
            for cache in [false, true] {
                assert!(sends_spans(cache, index, Some(512)), "{cache} {index:?}");
                let dag = cache && index == PrefixIndex::Dag;
                assert_eq!(sends_spans(cache, index, None), dag, "{cache} {index:?}");
            }
        }
    }

    fn refused(kind: RefusalKind, request: u64, detail: [u64; 3]) -> SubmitError {
        SubmitError::Rejected(DriveError::Refused(Refusal::new(kind, request, detail)))
    }

    /// A new folder of this test's own, with mode 0700 whatever the umask
    /// is (third review, finding R3-5). The rule on the directories above a
    /// private folder refuses one that every account may write, and under
    /// umask 000 a folder made at the umask is one: the tests below failed
    /// there for their own base folder, not for what they test.
    #[cfg(unix)]
    fn closed_base(name: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;
        let base = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&base).unwrap();
        std::fs::set_permissions(&base, std::fs::Permissions::from_mode(0o700)).unwrap();
        base
    }

    /// Packet HARDEN-1: the run directory, made here or found empty and
    /// open, is closed to every other account before the record starts.
    #[cfg(unix)]
    #[test]
    fn private_the_run_directory_is_closed_to_other_accounts() {
        use std::os::unix::fs::PermissionsExt;
        let base = closed_base("om-run-private");
        let (made, found) = (base.join("made"), base.join("found"));
        std::fs::create_dir_all(&found).unwrap();
        std::fs::set_permissions(&found, std::fs::Permissions::from_mode(0o755)).unwrap();
        for dir in [&made, &found] {
            prepare_run_dir(dir).unwrap();
            let mode = std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777;
            assert_eq!(mode, 0o700, "{}", dir.display());
        }
        // Any other failure to read it is said, not passed over.
        let file = base.join("file");
        std::fs::write(&file, b"").unwrap();
        let refused = prepare_run_dir(&file).unwrap_err().to_string();
        assert!(
            refused.contains("cannot read the run directory"),
            "{refused}"
        );
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// HARDEN-1 review, SE-2 and SE-3: a mode of 0700 is not the whole
    /// rule. A link at the name is refused and what it points at is left as
    /// it was, and a directory of another account is refused whatever its
    /// mode: its owner would read the record.
    #[cfg(unix)]
    #[test]
    fn private_the_run_directory_is_this_accounts_own_and_not_a_link() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let base = closed_base("om-run-own");
        let (target, link) = (base.join("target"), base.join("link"));
        std::fs::create_dir_all(&target).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let refused = prepare_run_dir(&link).unwrap_err().to_string();
        assert!(
            refused.contains("server.run_dir: the run directory is not private")
                && refused.contains("the name is a link"),
            "{refused}"
        );
        let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode, 0o755);
        // Another account's directory: as root one is made; an ordinary
        // user has the root directory's parent of everything, `/`, which
        // holds something and is refused for that first, so there the
        // owner's rule is shown by om-private's own tests.
        if om_private::user() == Some(0) {
            let theirs = base.join("theirs");
            std::fs::create_dir(&theirs).unwrap();
            std::fs::set_permissions(&theirs, std::fs::Permissions::from_mode(0o700)).unwrap();
            std::os::unix::fs::chown(&theirs, Some(12345), None).unwrap();
            let refused = prepare_run_dir(&theirs).unwrap_err().to_string();
            assert!(
                refused.contains("belongs to another account")
                    && refused.contains("owner uid 12345"),
                "{refused}"
            );
            assert_eq!(std::fs::metadata(&theirs).unwrap().uid(), 12345);
            assert_eq!(std::fs::read_dir(&theirs).unwrap().count(), 0);
        } else {
            eprintln!(
                "NOT CHECKED (not root): a run directory of another account is refused. \
                 Run as root to check it (scripts/ci/root_tests.sh)."
            );
        }
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Second review, finding SP-7: the folder of `--restore-points` is
    /// held to the rule of the record folders before the engine makes it at
    /// the umask. Nothing there: made closed. Open to others: closed. A link
    /// at the name: refused by the flag's name, and what it points at left
    /// as it was. And the difference to the run directory: a folder that
    /// holds an earlier run's restore points is taken, where the run
    /// directory refuses anything that is not empty.
    #[cfg(unix)]
    #[test]
    fn private_the_restore_points_folder_is_closed_and_may_hold_earlier_points() {
        use std::os::unix::fs::PermissionsExt;
        let base = closed_base("om-restore-private");
        let mode = |dir: &Path| std::fs::metadata(dir).unwrap().permissions().mode() & 0o7777;
        let open = |dir: &Path| {
            std::fs::create_dir_all(dir).unwrap();
            std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        };
        let (made, found, held) = (base.join("made"), base.join("found"), base.join("held"));
        open(&found);
        open(&held);
        std::fs::write(held.join("0707.snap"), b"an earlier point").unwrap();
        for dir in [&made, &found, &held] {
            restore_points_dir(dir).unwrap();
            assert_eq!(mode(dir), 0o700, "{}", dir.display());
        }
        assert_eq!(
            std::fs::read(held.join("0707.snap")).unwrap(),
            b"an earlier point"
        );
        // The control for the last case: the run directory's rule refuses
        // the same folder.
        let refused = prepare_run_dir(&held).unwrap_err().to_string();
        assert!(
            refused.contains("the run directory is not empty"),
            "{refused}"
        );
        // A link at the name.
        let (target, link) = (base.join("target"), base.join("link"));
        open(&target);
        std::os::unix::fs::symlink(&target, &link).unwrap();
        let refused = restore_points_dir(&link).unwrap_err();
        assert!(
            refused.starts_with(&format!("--restore-points {}: ", link.display()))
                && refused.contains("the name is a link"),
            "{refused}"
        );
        assert_eq!(mode(&target), 0o755);
        // What a backend's start does with both folders: the same refusal
        // ends it, and with no restore points only the run directory is
        // looked at.
        let run = base.join("run");
        let refused = prepare_folders(&run, Some(&link)).unwrap_err().to_string();
        assert!(
            refused.starts_with(&format!(
                "server.restore_points: the folder of restore points is not private \
                 (--restore-points {}: ",
                link.display()
            )) && refused.contains("the name is a link"),
            "{refused}"
        );
        let points = base.join("points");
        prepare_folders(&base.join("run-2"), Some(&points)).unwrap();
        assert_eq!(mode(&points), 0o700);
        prepare_folders(&base.join("run-3"), None).unwrap();
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Third review, finding R3-3: what a folder of restore points already
    /// holds is not taken on trust. The store reads back or writes through
    /// every entry by name, so a link there (to a file that exists, or to
    /// nowhere), a file with a second name, and a file of another account
    /// each refuse the start, by the flag and the entry's name, and what
    /// the entry points at is left as it was. Control: a folder that holds
    /// this account's own files is taken, with the files as they were.
    #[cfg(unix)]
    #[test]
    fn private_the_restore_points_folder_holds_only_this_accounts_own_entries() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};
        let base = closed_base("om-restore-entries");
        let mode = |at: &Path| std::fs::metadata(at).unwrap().permissions().mode() & 0o7777;
        // A folder as an earlier run or another account's visit left it:
        // open to others until this start closes it.
        let folder = |name: &str| {
            let dir = base.join(name);
            std::fs::create_dir(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
            dir
        };
        let refused_for = |dir: &Path, entry: &str, why: &str| {
            let said = restore_points_dir(dir).unwrap_err();
            assert!(
                said.starts_with(&format!("--restore-points {}: ", dir.display()))
                    && said.contains(&format!("({}: ", dir.join(entry).display()))
                    && said.contains(why)
                    && said.ends_with(
                        "remove the entry, or name a folder that holds only this account's own \
                         restore points"
                    ),
                "{entry}: {said}"
            );
            // The folder was closed before its entries were looked at, and
            // the entry stands as it was.
            assert_eq!(mode(dir), 0o700, "{entry}");
            assert!(
                std::fs::symlink_metadata(dir.join(entry)).is_ok(),
                "{entry}"
            );
        };
        let outside = base.join("outside");
        std::fs::write(&outside, b"not a restore point").unwrap();
        let unchanged = || {
            assert_eq!(std::fs::read(&outside).unwrap(), b"not a restore point");
            assert!(std::fs::symlink_metadata(base.join("nowhere")).is_err());
        };
        // A link to a file that exists, where a restore point is read.
        let linked = folder("linked");
        std::os::unix::fs::symlink(&outside, linked.join("0707.snap")).unwrap();
        refused_for(&linked, "0707.snap", "the name is a link");
        // A link to nowhere, where the store makes its index.
        let dangling = folder("dangling");
        std::os::unix::fs::symlink(base.join("nowhere"), dangling.join("index.sqlite")).unwrap();
        refused_for(&dangling, "index.sqlite", "the name is a link");
        // A second name for a file that stands elsewhere, where the store
        // writes a restore point before it renames it.
        let second = folder("second");
        std::fs::hard_link(&outside, second.join("0707.snap.tmp")).unwrap();
        refused_for(&second, "0707.snap.tmp", "the file has a second name");
        unchanged();
        // Another account's file among this account's own. Only root can
        // make one.
        if om_private::user() == Some(0) {
            let theirs = folder("theirs");
            std::fs::write(theirs.join("0606.snap"), b"this account's own").unwrap();
            std::fs::write(theirs.join("0707.snap"), b"another account's").unwrap();
            std::os::unix::fs::chown(theirs.join("0707.snap"), Some(12345), None).unwrap();
            refused_for(&theirs, "0707.snap", "it belongs to another account");
            let after = std::fs::metadata(theirs.join("0707.snap")).unwrap();
            assert_eq!(after.uid(), 12345);
            assert_eq!(
                std::fs::read(theirs.join("0707.snap")).unwrap(),
                b"another account's"
            );
        } else {
            eprintln!(
                "NOT CHECKED (not root): a folder of restore points that holds a file of \
                 another account is refused. Run as root to check it \
                 (scripts/ci/root_tests.sh)."
            );
        }
        // The control: this account's own files, and nothing else.
        let own = folder("own");
        let held = [
            ("0707.snap", &b"an earlier point"[..], 0o644),
            ("index.sqlite", &b"an earlier index"[..], 0o600),
        ];
        for (name, bytes, open) in held {
            std::fs::write(own.join(name), bytes).unwrap();
            std::fs::set_permissions(own.join(name), std::fs::Permissions::from_mode(open))
                .unwrap();
        }
        restore_points_dir(&own).unwrap();
        assert_eq!(mode(&own), 0o700);
        for (name, bytes, open) in held {
            assert_eq!(std::fs::read(own.join(name)).unwrap(), bytes, "{name}");
            assert_eq!(mode(&own.join(name)), open, "{name}");
        }
        assert_eq!(std::fs::read_dir(&own).unwrap().count(), held.len());
        std::fs::remove_dir_all(&base).unwrap();
    }

    /// Fourth review, finding S4-1: a folder of restore points that cannot
    /// be listed is refused for that, in words that are true. The shared
    /// rule takes this account's own folder of mode 0300 (it is closed to
    /// every other account), and the listing then fails. The refusal was
    /// the one for an entry that is not this account's own, with the advice
    /// to remove the entry, when no entry had been found. It names the
    /// flag, the folder and the system's error, names no entry, and leaves
    /// the folder's mode as it was. Control: the same folder with mode 0700
    /// is taken, with what it holds. Root lists a folder whatever its mode
    /// says, so the refusal is a case for an ordinary user. Review of that
    /// fix: a folder its owner can list and not enter (0600, 0400) was
    /// still refused as holding an entry that is not this account's own;
    /// it is refused as a folder that cannot be entered.
    #[cfg(unix)]
    #[test]
    fn private_the_restore_points_folder_that_cannot_be_listed_is_refused_as_that() {
        use std::os::unix::fs::PermissionsExt;
        let base = closed_base("om-restore-unlisted");
        let mode = |at: &Path| std::fs::metadata(at).unwrap().permissions().mode() & 0o7777;
        let set = |at: &Path, to: u32| {
            std::fs::set_permissions(at, std::fs::Permissions::from_mode(to)).unwrap();
        };
        let dir = base.join("points");
        std::fs::create_dir(&dir).unwrap();
        std::fs::write(dir.join("0707.snap"), b"an earlier point").unwrap();
        set(&dir, 0o300);
        if om_private::user() == Some(0) {
            eprintln!(
                "NOT CHECKED (root): a folder of restore points that its owner cannot list \
                 (mode 0300) is refused as a folder that cannot be listed, and one its owner \
                 cannot enter (0600, 0400) as that. Root lists and enters a folder whatever \
                 its mode says; run this test as an ordinary user to check it."
            );
        } else {
            let system = std::fs::read_dir(&dir)
                .expect_err("its owner cannot list a folder of mode 0300")
                .to_string();
            let said = restore_points_dir(&dir);
            let left = mode(&dir);
            // Readable again before anything is asserted, so that a failure
            // leaves a folder the next run can remove.
            set(&dir, 0o700);
            let said = said.unwrap_err();
            assert_eq!(
                said,
                format!(
                    "--restore-points {}: the folder cannot be listed ({system}), so what it \
                     holds was not looked at; give its owner the right to read it (mode 0700), \
                     or name another folder",
                    dir.display()
                )
            );
            assert!(
                !said.contains("entry") && !said.contains("0707.snap"),
                "{said}"
            );
            assert_eq!(left, 0o300);
            for listed_only in [0o600, 0o400] {
                set(&dir, listed_only);
                let system = std::fs::symlink_metadata(dir.join("0707.snap"))
                    .expect_err("its owner cannot enter a folder without the right to")
                    .to_string();
                let said = restore_points_dir(&dir);
                let left = mode(&dir);
                set(&dir, 0o700);
                assert_eq!(
                    said.unwrap_err(),
                    format!(
                        "--restore-points {}: the folder cannot be entered ({system}), so what \
                         it holds was not looked at; give its owner the right to enter it (mode \
                         0700), or name another folder",
                        dir.display()
                    )
                );
                assert_eq!(left, listed_only);
            }
        }
        // The control: the same folder, which its owner can now read.
        set(&dir, 0o700);
        restore_points_dir(&dir).unwrap();
        assert_eq!(mode(&dir), 0o700);
        assert_eq!(
            std::fs::read(dir.join("0707.snap")).unwrap(),
            b"an earlier point"
        );
        std::fs::remove_dir_all(&base).unwrap();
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
