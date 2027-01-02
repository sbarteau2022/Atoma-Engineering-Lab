//! The synchronous, single-owner driver loop.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; this loop answers audit findings F1 and F3 of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! [`Driver`] owns one scheduler core, one engine, one core log and one
//! regulator (through its pipeline). There is no runtime and the loop has no
//! thread of its own (only the core log is written on other threads):
//! the caller submits, cancels and ticks, and calls [`Driver::step`] (or
//! [`Driver::run_until_idle`]) to run the engine. Time enters only as the
//! `now` of [`Driver::tick`], recorded as an input like every other.
//!
//! # Failure isolation (audit F1, F3)
//!
//! No error of one request ends another. A request the scheduler refuses at
//! submit is the call's `Err`; the driver is untouched. An engine that
//! refuses a whole plan ends that plan's sequences with
//! `FinishReason::StepFailed(status)`; every other request goes on. A
//! sequence the engine refuses alone would end that sequence alone (the
//! mapping keeps each status per sequence), but no plan the scheduler builds
//! can make the reference engine refuse one sequence and not another: the scheduler
//! validates every sequence the way the engine does, so that path is covered
//! by a test of the mapping on a constructed report and by no run of the
//! engine.
//!
//! What does stop the driver is a fault the driver cannot attribute to a
//! request: the scheduler latching an internal invariant, a policy answer
//! outside the options, a report that contradicts its plan, an engine that
//! does not answer in time, a log that cannot be written. Then every request
//! that has not ended gets exactly one [`Outcome::DriverStopped`], and every
//! later call returns [`DriveError::Stopped`].

use crate::config::{DriveConfig, EngineSpec};
use crate::pipeline::{build_engine, Pipeline, Ran, StepFailure};
use crate::policy::{refuse, RegSide};
use crate::record::StepKernels;
use crate::record::MAX_REQUEST_ID;
use crate::run::{manifest_of, write_manifest, write_run, RunRecord};
use om_core::Identity;
use om_engine_ir::substrate::Backend;
use om_engine_sys::engine::{Engine, OverlapStats, StepProgramStats};
use om_ir::text::Span;
use om_ir::OmError;
use om_regulator::ir::regulator::Mode;
use om_regulator::RegulatorLog;
use om_sched::abi::StepPlan;
use om_sched::record::{InputEvent, NoPlanReason};
use om_sched::types::Request;
use om_sched::{Completion, DecisionLog, InputLog, Output, Refusal, SchedulerCore};
use std::collections::{BTreeSet, VecDeque};
use std::fmt;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Packet MEM-5. Entries that no step follows leave memory for the journal
/// when they come to this many bytes, by [`ENTRY_BYTES`] and their tokens.
const HELD_BYTES: u64 = 1 << 20;
/// What an entry of the record takes beside its tokens, about.
const ENTRY_BYTES: u64 = 512;

/// Why a call of the driver did not do what it was asked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriveError {
    /// The scheduler refused the input. The driver is as it was.
    Refused(Refusal),
    /// The request id is at or above 2^48 and cannot be a core-log id.
    IdTooLarge { id: u64 },
    /// The driver has stopped (a fault, or a shutdown) and applies nothing.
    Stopped { why: String },
    /// This call found a fault and stopped the driver.
    Fault { why: String },
}

impl fmt::Display for DriveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DriveError::Refused(r) => write!(f, "{r}"),
            DriveError::IdTooLarge { id } => write!(
                f,
                "drive.submit: the request id is not below 2^48 (id={id}, max={MAX_REQUEST_ID})"
            ),
            DriveError::Stopped { why } => {
                write!(f, "drive.stopped: the driver is stopped (why=\"{why}\")")
            }
            DriveError::Fault { why } => {
                write!(
                    f,
                    "drive.fault: the driver stopped on a fault (why=\"{why}\")"
                )
            }
        }
    }
}

impl std::error::Error for DriveError {}

/// How a request ended, as its caller sees it. Exactly one per request that
/// the scheduler accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The scheduler finished it. The completion's reason says how: length,
    /// stop token, the engine's status for the sequence, a failed step,
    /// cancelled, deadline, or the pool.
    Completed(Completion),
    /// The driver stopped before the request ended.
    DriverStopped { why: String },
}

/// A request and how it ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ended {
    pub request: u64,
    pub outcome: Outcome,
}

/// What one [`Driver::step`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    /// A plan ran and the scheduler applied its result.
    Ran,
    /// A plan was refused by the engine as a whole; its sequences ended.
    Failed { status: i32 },
    /// No plan: nothing to do, or nothing could be planned.
    NoPlan(NoPlanReason),
}

/// One step of the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepReport {
    pub kind: StepKind,
    pub plan_id: Option<u64>,
    pub sequences: u32,
    /// The sum of the plan's query lengths.
    pub tokens_in: u32,
    /// 0 when the engine refused the plan.
    pub tokens_out: u32,
    /// Requests that ended during this step.
    pub ended: u32,
}

/// Totals of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriveStats {
    /// Plans concluded, the ones the engine refused included.
    pub steps: u64,
    pub steps_failed: u64,
    /// Query tokens of the steps that ran; a failed step adds none.
    pub tokens_in: u64,
    pub tokens_out: u64,
    /// Submits the scheduler queued.
    pub submitted: u64,
    /// Submits the scheduler refused; a refused cancel or tick is not counted.
    pub refused: u64,
    /// Outcomes filed, `DriverStopped` included.
    pub ended: u64,
    /// Packet ASYNC-1. Steps planned ahead, while the step before them ran.
    pub ahead_planned: u64,
    /// Packet ASYNC-1. Asks for a step ahead the scheduler declined because
    /// the step in flight could change it (`NoPlanReason::AheadUnsafe`).
    pub ahead_declined: u64,
}

/// How a shutdown treats requests that are still live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShutdownMode {
    /// Run every live request to its end.
    Drain,
    /// Cancel every live request (each cancel is an input), then run until
    /// idle.
    Cancel,
}

pub struct Driver {
    #[cfg(feature = "test-seam")]
    skip_observation: bool,
    hypercore: crate::hypercore::HyperCore,
    shape: Option<crate::hypercore::Shape>,
    last_record: Option<Instant>,
    previous_checkpoint: u64,
    executor_ns: Option<u64>,
    pipe: Pipeline,
    cfg: DriveConfig,
    live: BTreeSet<u64>,
    ended: VecDeque<Ended>,
    produced: Vec<(u64, u32)>,
    stats: DriveStats,
    closed: bool,
    /// Packet ASYNC-1. The plans handed to the engine and not finished, in
    /// plan order (at most `pipeline_depth`).
    flying: VecDeque<StepPlan>,
    /// Packet STEP-LEDGER. Nanoseconds each plan in `flying` took to plan and submit.
    staged: VecDeque<(u64, u64)>,
    /// The stages of the step just run, until `step` has its checkpoint's time.
    stages: Option<(u64, om_times::Stages)>,
    /// Packet WAL-1. A checkpoint every this many steps, once a journal is
    /// attached; 0 without one.
    journal_every: u32,
    /// Steps since the last checkpoint.
    since_checkpoint: u32,
    /// Packet MEM-5. About how many bytes of submits, cancels and ticks the
    /// logs took since then.
    since_bytes: u64,
    /// Packet TAP. When each request was admitted and ended and each step
    /// concluded, beside a journaled run's record; none without a journal.
    times: Option<om_times::Writer>,
}

/// How many tokens a step gave each request, in the order it gave them.
fn per_request(produced: &[(u64, u32)]) -> Vec<(u64, u32)> {
    let mut out: Vec<(u64, u32)> = Vec::new();
    for (ticket, _) in produced {
        match out.iter_mut().find(|(t, _)| t == ticket) {
            Some((_, n)) => *n += 1,
            None => out.push((*ticket, 1)),
        }
    }
    out
}

impl Driver {
    /// Opens a driver: builds the engine `spec` names under `identity`,
    /// allocates its pools, opens the scheduler on them with `cfg`'s
    /// scheduler policy under the regulator (and the draft lane, when `spec`
    /// has one), and starts the five logs.
    pub fn open(
        cfg: DriveConfig,
        spec: &EngineSpec,
        identity: Identity,
    ) -> Result<Driver, OmError> {
        let kernels = StepKernels::of(spec)?;
        let engine = build_engine(&cfg, spec, &identity)?;
        let mut driver = Driver::open_on(
            cfg,
            engine,
            identity,
            spec.executor.backend(),
            kernels,
            spec.draft.clone(),
        )?;
        // Only suggest the pair for uniform Metal quantization. The bound
        // variant alone cannot distinguish CUDA, exact math or overrides.
        if let crate::config::Executor::Mlx(src) = &spec.executor {
            use om_engine_sys::engine::{Math, PAGED_DECODE_BUILT};
            let w = &src.weights;
            if cfg!(target_os = "macos")
                && PAGED_DECODE_BUILT
                && matches!(src.math, Math::Pinned | Math::Library)
                && w.quant_group_size == 64
                && w.quant_rules
                    .iter()
                    .all(|r| r.bits == w.quant_bits && r.group_size == 64)
            {
                driver.hypercore.metal_bits = Some(w.quant_bits);
            }
        }
        Ok(driver)
    }

    /// As [`Driver::open`] with an engine the caller built (it must have
    /// been built as [`Driver::open`] would, and not have allocated pages).
    ///
    /// The driver cannot read which executor a caller-built engine runs, so
    /// it cannot hold an acting regulator to that executor's lossless sets
    /// (G-REG-5): a configuration whose regulator mode is `Acting` is
    /// refused here. Off and Shadow return the default at every point.
    pub fn open_with(
        cfg: DriveConfig,
        engine: Engine,
        identity: Identity,
    ) -> Result<Driver, OmError> {
        if cfg.regulator.mode() == Mode::Acting {
            return Err(refuse(
                "drive.open",
                "an acting regulator needs the executor the driver built, to read its lossless sets; a caller-built engine names none",
                "mode=Acting",
            ));
        }
        // The narrowest sets (every scheduler point at its default). Off and
        // Shadow never read them: neither acts on an option. A caller-built
        // engine states no spec, so the run binds no kernels.
        Driver::open_on(cfg, engine, identity, Backend::Mlx, None, None)
    }

    /// Opens on an engine built for `backend`, the executor whose lossless
    /// sets an acting regulator is held to.
    fn open_on(
        cfg: DriveConfig,
        engine: Engine,
        identity: Identity,
        backend: Backend,
        kernels: Option<StepKernels>,
        lane: Option<crate::lane::DraftLane>,
    ) -> Result<Driver, OmError> {
        let reg = RegSide::live(cfg.regulator);
        let mut pipe = Pipeline::open(&cfg, engine, identity, reg, backend, kernels.clone(), lane)?;
        pipe.observe_decode(true);
        let hypercore = crate::hypercore::HyperCore::new(pipe.identity_digest(), kernels);
        Ok(Driver {
            #[cfg(feature = "test-seam")]
            skip_observation: false,
            hypercore,
            shape: None,
            last_record: None,
            previous_checkpoint: 0,
            executor_ns: None,
            pipe,
            cfg,
            live: BTreeSet::new(),
            ended: VecDeque::new(),
            produced: Vec::new(),
            stats: DriveStats::default(),
            closed: false,
            flying: VecDeque::new(),
            staged: VecDeque::new(),
            stages: None,
            journal_every: 0,
            since_checkpoint: 0,
            since_bytes: 0,
            times: None,
        })
    }

    /// Packet WAL-1. Writes the run into `dir` as it goes (see
    /// [`crate::journal`]): the journal with the five log headers, a record
    /// now, one after every `every` steps that ran or failed a plan, and one
    /// when the submits, cancels and ticks since the last come to about 1 MiB
    /// (the frames gained and a checkpoint, one sync), so a
    /// run that faults or is killed leaves a record that
    /// [`crate::run::verify_unclosed`] checks up to its last checkpoint.
    /// [`Driver::finish`] must then be given the same directory. Call it
    /// right after opening, before any request; `dir` must be absent or
    /// empty.
    ///
    /// Packet TAP. The directory also gets a `times.log` ([`om_times`]): no
    /// part of the record, which is the same without it. If it can no longer
    /// be written, the driver stops as for a journal that cannot.
    pub fn attach_journal(&mut self, dir: &Path, every: u32) -> Result<(), OmError> {
        if every == 0 {
            return Err(refuse(
                "drive.journal",
                "a journal takes a checkpoint every one or more steps",
                "every=0",
            ));
        }
        let identity = self.pipe.identity_digest();
        self.pipe.attach_journal(dir, self.cfg.ms_per_tick)?;
        self.times = Some(om_times::Writer::create(
            dir,
            om_times::Side::Server,
            identity,
        )?);
        self.journal_every = every;
        Ok(())
    }

    /// For a test: ends the times log, so the next reading cannot be written.
    #[cfg(feature = "test-seam")]
    pub fn break_times(&mut self) -> Result<(), OmError> {
        match &mut self.times {
            Some(t) => t.close().map(|_| ()),
            None => Err(refuse("drive.times", "the run is not timed", "")),
        }
    }

    /// Packet WAL-1. The directory the run is written into as it goes.
    pub fn journal_dir(&self) -> Option<PathBuf> {
        self.pipe
            .journal()
            .and_then(|j| j.lock().ok().map(|j| j.dir().to_path_buf()))
    }

    /// Packet TAP. Writes one reading, when the run is timed.
    fn time(&mut self, what: &om_times::What) -> Result<(), OmError> {
        match &mut self.times {
            Some(t) => t.append(what).map(|_| ()),
            None => Ok(()),
        }
    }

    /// Packet STEP-LEDGER. The step's stages, and what is held after it: the
    /// engine's three counters (MLX keeps them under its allocator's lock;
    /// an executor that keeps none says nothing) and the two pools.
    fn time_stages(&mut self, plan: u64, stages: om_times::Stages) -> Result<(), DriveError> {
        if self.times.is_none() {
            return Ok(());
        }
        let m = self.pipe.engine.memory().ok();
        let core = &self.pipe.core;
        let cfg = core.config();
        let held = om_times::Held {
            active: m.map(|m| m.active_bytes),
            cache: m.map(|m| m.cache_bytes),
            peak: m.map(|m| m.peak_active_bytes),
            pages_used: cfg.page_count - core.free_page_count() as u32,
            pages: cfg.page_count,
            states_used: cfg.snapshot_count - core.free_snapshot_count() as u32,
            states: cfg.snapshot_count,
        };
        for what in [
            om_times::What::Stages { plan, stages },
            om_times::What::Memory(held),
        ] {
            if let Err(e) = self.time(&what) {
                return Err(self.die(&e));
            }
        }
        Ok(())
    }

    fn alive(&self) -> Result<(), DriveError> {
        if let Some(why) = self.pipe.is_dead() {
            return Err(DriveError::Stopped {
                why: why.to_string(),
            });
        }
        if self.closed {
            return Err(DriveError::Stopped {
                why: "shut down".to_string(),
            });
        }
        Ok(())
    }

    /// Stops the driver on a fault and ends every live request once. With a
    /// journal, the record up to the last checkpoint is made durable and
    /// marked with the fault (`fault.txt`); a failure to mark it is added to
    /// the fault's text, never hidden.
    fn die(&mut self, e: &OmError) -> DriveError {
        let mut why = e.to_string();
        self.pipe.kill(&why);
        if let Some(journal) = self.pipe.journal() {
            // The writer finishes the checkpoints queued before the fault;
            // a writer that refused (a failed write) has stopped taking them.
            let synced = self.pipe.sync_journal();
            let marked = journal
                .lock()
                .map_err(|_| refuse("drive.journal", "the journal's lock is poisoned", ""))
                .and_then(|j| j.fault(&why));
            for r in [synced, marked] {
                if let Err(m) = r {
                    why = format!("{why}; and the run record: {m}");
                }
            }
        }
        // Unless the times log is what failed, or fails now: it says so.
        if self.times.as_ref().is_some_and(|t| t.check().is_ok()) {
            let live: Vec<u64> = self.live.iter().copied().collect();
            for ticket in live {
                if let Err(m) = self.time(&om_times::What::Ended { ticket }) {
                    why = format!("{why}; and the times log: {m}");
                    break;
                }
            }
        }
        self.drain_stopped(&why);
        DriveError::Fault { why }
    }

    fn drain_stopped(&mut self, why: &str) {
        for id in std::mem::take(&mut self.live) {
            self.stats.ended += 1;
            self.ended.push_back(Ended {
                request: id,
                outcome: Outcome::DriverStopped {
                    why: why.to_string(),
                },
            });
        }
    }

    /// Takes the completions the pipeline produced and files them.
    fn flush(&mut self) -> Result<u32, OmError> {
        let mut n = 0;
        for c in std::mem::take(&mut self.pipe.completions) {
            if !self.live.remove(&c.id) {
                return Err(refuse(
                    "drive.complete",
                    "the scheduler completed a request the driver does not hold live",
                    format!("request={}", c.id),
                ));
            }
            self.time(&om_times::What::Ended { ticket: c.id })?;
            self.stats.ended += 1;
            n += 1;
            self.ended.push_back(Ended {
                request: c.id,
                outcome: Outcome::Completed(c),
            });
        }
        Ok(n)
    }

    fn apply(&mut self, event: InputEvent) -> Result<Output, DriveError> {
        let out = match self.pipe.apply(event) {
            Ok(o) => o,
            Err(e) => return Err(self.die(&e)),
        };
        if let Err(e) = self.flush() {
            return Err(self.die(&e));
        }
        Ok(out)
    }

    /// Submits a request. The scheduler's refusal (queue full, a bad prompt,
    /// a duplicate id, a deadline in the past, a request that cannot fit the
    /// pool) is the `Err`; the request does not exist and no outcome follows.
    pub fn submit(&mut self, req: Request) -> Result<(), DriveError> {
        self.submit_event(req, None)
    }

    /// Packet DAG-2b. Submits a request with the typed spans of its prompt
    /// (`InputEvent::SubmitTyped`). The scheduler refuses it unless its prefix
    /// index is the typed DAG (refusal 45) and the spans tile the prompt (44);
    /// the refusals are the `Err`, as for [`Driver::submit`].
    pub fn submit_typed(&mut self, req: Request, spans: Vec<Span>) -> Result<(), DriveError> {
        self.submit_event(req, Some(spans))
    }

    fn submit_event(&mut self, req: Request, spans: Option<Vec<Span>>) -> Result<(), DriveError> {
        self.alive()?;
        if req.id > MAX_REQUEST_ID {
            return Err(DriveError::IdTooLarge { id: req.id });
        }
        let id = req.id;
        let bytes = ENTRY_BYTES
            + 4 * req.prompt.len() as u64
            + spans.as_ref().map_or(0, |s| 16 * s.len() as u64);
        let event = match spans {
            None => InputEvent::Submit(req),
            Some(spans) => InputEvent::SubmitTyped {
                request: req,
                spans,
            },
        };
        let output = self.apply(event)?;
        self.took(bytes)?;
        match output {
            Output::Queued => {
                self.live.insert(id);
                self.stats.submitted += 1;
                match self.time(&om_times::What::Admitted { ticket: id }) {
                    Ok(()) => Ok(()),
                    Err(e) => Err(self.die(&e)),
                }
            }
            Output::Refused(r) => {
                self.stats.refused += 1;
                Err(DriveError::Refused(r))
            }
            other => Err(self.die(&refuse(
                "drive.submit",
                "the scheduler answered a submit with another output",
                format!("output={other:?}"),
            ))),
        }
    }

    /// Cancels a request. It ends between steps, with
    /// `FinishReason::Cancelled`, and its pages go back to the pool at once.
    pub fn cancel(&mut self, id: u64) -> Result<(), DriveError> {
        self.alive()?;
        let output = self.apply(InputEvent::Cancel { request: id })?;
        self.took(ENTRY_BYTES)?;
        match output {
            Output::Cancelled { .. } => Ok(()),
            Output::Refused(r) => Err(DriveError::Refused(r)),
            other => Err(self.die(&refuse(
                "drive.cancel",
                "the scheduler answered a cancel with another output",
                format!("output={other:?}"),
            ))),
        }
    }

    /// Advances the scheduler's logical clock to `now`; requests whose
    /// deadline is not after it end with `FinishReason::Deadline`.
    pub fn tick(&mut self, now: u64) -> Result<(), DriveError> {
        self.alive()?;
        let output = self.apply(InputEvent::Tick { now })?;
        self.took(ENTRY_BYTES)?;
        match output {
            Output::Ticked { .. } => Ok(()),
            Output::Refused(r) => Err(DriveError::Refused(r)),
            other => Err(self.die(&refuse(
                "drive.tick",
                "the scheduler answered a tick with another output",
                format!("output={other:?}"),
            ))),
        }
    }

    /// Read-only execution graph for this attachment. Never consulted by the scheduler.
    pub fn hypercore(&self) -> &crate::hypercore::HyperCore {
        &self.hypercore
    }
    /// Benchmark control. Excluded from serving builds.
    #[cfg(feature = "test-seam")]
    pub fn disable_observation_for_test(&mut self) {
        self.skip_observation = true;
        self.pipe.observe_decode(false);
    }

    fn observing(&self) -> bool {
        #[cfg(feature = "test-seam")]
        {
            !self.skip_observation
        }
        #[cfg(not(feature = "test-seam"))]
        {
            true
        }
    }

    /// Measurement seam (issue 348): what the last step waited to hand its
    /// receipts to the log's writer. Only under the `test-seam` feature.
    #[cfg(feature = "test-seam")]
    #[doc(hidden)]
    pub fn handoff_ns(&self) -> u64 {
        self.pipe.handoff_ns()
    }

    /// One turn of the loop: applies the result (or the failure) of one
    /// step. With no step in flight it first asks the scheduler for a plan
    /// and hands it to the engine. At pipeline depth 2 (packet ASYNC-1) it
    /// then asks for the step after it, which the engine queues behind the
    /// one running, before it waits for the oldest step's result: the
    /// scheduler plans while the engine runs.
    pub fn step(&mut self) -> Result<StepReport, DriveError> {
        self.shape = None;
        let prior = self.last_record.take();
        let report = self.step_once()?;
        let t = (self.stages.is_some()
            && (self.times.is_some()
                || self.journal_every > 0 && self.since_checkpoint + 1 >= self.journal_every))
            .then(Instant::now);
        if report.plan_id.is_some() && self.journal_every > 0 {
            self.since_checkpoint += 1;
            if self.since_checkpoint >= self.journal_every {
                self.checkpoint()?;
            }
        }
        if let Some((plan, mut stages)) = self.stages.take() {
            stages.journal = since(t);
            self.time_stages(plan, stages)?;
            if !self.observing() {
                return Ok(report);
            }
            let sample = crate::hypercore::Sample {
                gap: between(prior, self.last_record),
                wait: stages.wait,
                record: stages.record,
                handoff: self.pipe.handoff_ns(),
                checkpoint: self.previous_checkpoint,
                executor: self.executor_ns,
            };
            self.previous_checkpoint = if self.journal_every > 0 && self.since_checkpoint == 0 {
                stages.journal
            } else {
                0
            };
            // A departing row drains overlap. Its gap is not a steady decode
            // cost, even when the next request refills the very same width.
            if report.ended == 0 {
                self.hypercore.observe(self.shape, sample);
            } else {
                self.hypercore.depart(self.shape);
            }
            if report.ended != 0 || self.pipe.core.is_idle() {
                self.last_record = None;
            }
        }
        Ok(report)
    }

    /// Packet MEM-5. A submit, a cancel or a tick is an entry of the record
    /// too, also a refused one, and no step need follow it: their entries go
    /// to the journal when they come to [`HELD_BYTES`].
    fn took(&mut self, bytes: u64) -> Result<(), DriveError> {
        self.since_bytes += bytes;
        if self.journal_every > 0 && self.since_bytes >= HELD_BYTES {
            self.checkpoint()?;
        }
        Ok(())
    }

    fn checkpoint(&mut self) -> Result<(), DriveError> {
        (self.since_checkpoint, self.since_bytes) = (0, 0);
        match self.pipe.checkpoint(self.cfg.ms_per_tick) {
            Ok(()) => Ok(()),
            Err(e) => Err(self.die(&e)),
        }
    }

    fn step_once(&mut self) -> Result<StepReport, DriveError> {
        self.alive()?;
        let ended_before = self.stats.ended;
        // HyperCore also reads the step clocks without a journal.
        if self.pipe.in_flight() == 0 {
            let t0 = self.times.is_some().then(Instant::now);
            let out = self.apply(InputEvent::RequestStep)?;
            match out {
                Output::Plan { plan, .. } => {
                    let t1 = self.times.is_some().then(Instant::now);
                    if let Err(e) = self.pipe.submit(&plan) {
                        return Err(self.die(&e));
                    }
                    self.staged.push_back((between(t0, t1), since(t1)));
                    self.flying.push_back(plan);
                }
                Output::NoPlan { reason, .. } => {
                    return Ok(StepReport {
                        kind: StepKind::NoPlan(reason),
                        plan_id: None,
                        sequences: 0,
                        tokens_in: 0,
                        tokens_out: 0,
                        ended: (self.stats.ended - ended_before) as u32,
                    })
                }
                Output::Refused(r) => {
                    return Err(self.die(&refuse(
                        "drive.step",
                        "the scheduler refused a step request",
                        format!("refusal=\"{r}\""),
                    )))
                }
                other => {
                    return Err(self.die(&refuse(
                        "drive.step",
                        "the scheduler answered a step request with another output",
                        format!("output={other:?}"),
                    )))
                }
            }
        }
        if self.pipe.served().depth > 1 && self.pipe.in_flight() == 1 {
            let t0 = self.times.is_some().then(Instant::now);
            match self.apply(InputEvent::RequestStepAhead)? {
                Output::Plan { plan, .. } => {
                    let t1 = self.times.is_some().then(Instant::now);
                    if let Err(e) = self.pipe.submit(&plan) {
                        return Err(self.die(&e));
                    }
                    self.stats.ahead_planned += 1;
                    self.staged.push_back((between(t0, t1), since(t1)));
                    self.flying.push_back(plan);
                }
                Output::NoPlan {
                    reason: NoPlanReason::AheadUnsafe,
                    ..
                } => self.stats.ahead_declined += 1,
                Output::NoPlan { .. } => {}
                other => {
                    return Err(self.die(&refuse(
                        "drive.step",
                        "the scheduler answered a request for a step ahead with another output",
                        format!("output={other:?}"),
                    )))
                }
            }
        }
        let Some(plan) = self.flying.pop_front() else {
            return Err(self.die(&refuse(
                "drive.step",
                "no step in flight after a plan was submitted",
                "",
            )));
        };
        let plan_id = plan.plan_id();
        let sequences = plan.seqs().len() as u32;
        let tokens_in: u32 = plan.seqs().iter().map(|s| s.query_len).sum();
        let (planned, submit) = self.staged.pop_front().unwrap_or_default();
        let timed = self.times.is_some() || self.observing();
        let t_wait = timed.then(Instant::now);
        let (ran_plan, executed) = match self.pipe.finish(plan_id) {
            Ok(x) => x,
            Err(e) => return Err(self.die(&e)),
        };
        let t_record = timed.then(Instant::now);
        let engine = if timed { executed.stamps() } else { None };
        self.executor_ns = engine.and_then(|e| e.exec_end.checked_sub(e.start));
        let stamps = self.times.is_some().then_some(engine);
        let ran = match self.pipe.conclude(&ran_plan, executed) {
            Ok(r) => r,
            Err(e) => return Err(self.die(&e)),
        };
        if let Some(engine) = stamps {
            let (status, tokens) = match &ran {
                Ran::Result { produced, .. } => (0, per_request(produced)),
                Ran::Failed { status } => (*status, Vec::new()),
            };
            let step = om_times::What::Step {
                plan: plan_id,
                status,
                engine,
                tokens,
            };
            if let Err(e) = self.time(&step) {
                return Err(self.die(&e));
            }
        }
        self.stats.steps += 1;
        let t_apply = timed.then(Instant::now);
        self.last_record = t_apply;
        let mut stages = om_times::Stages {
            planned,
            submit,
            wait: between(t_wait, t_record),
            record: between(t_record, t_apply),
            apply: 0,
            journal: 0,
        };
        match ran {
            Ran::Result { result, produced } => {
                let tokens_out = produced.len() as u32;
                if tokens_out == sequences {
                    self.shape = self.pipe.decode_shape();
                }
                self.produced.extend(produced);
                match self.apply(InputEvent::StepResult(result))? {
                    Output::Stepped { .. } => {
                        if self.times.is_some() {
                            stages.apply = since(t_apply);
                        }
                        self.stages = Some((plan_id, stages));
                    }
                    other => {
                        return Err(self.die(&refuse(
                            "drive.step",
                            "the scheduler did not take the engine's result",
                            format!("plan_id={plan_id}, output={other:?}"),
                        )))
                    }
                }
                self.stats.tokens_in += u64::from(tokens_in);
                self.stats.tokens_out += u64::from(tokens_out);
                Ok(StepReport {
                    kind: StepKind::Ran,
                    plan_id: Some(plan_id),
                    sequences,
                    tokens_in,
                    tokens_out,
                    ended: (self.stats.ended - ended_before) as u32,
                })
            }
            Ran::Failed { status } => {
                match self.apply(InputEvent::StepFailed { plan_id, status })? {
                    Output::StepFailed { .. } => {
                        if self.times.is_some() {
                            stages.apply = since(t_apply);
                        }
                        self.stages = Some((plan_id, stages));
                    }
                    other => {
                        return Err(self.die(&refuse(
                            "drive.step",
                            "the scheduler did not take the engine's failure",
                            format!("plan_id={plan_id}, output={other:?}"),
                        )))
                    }
                }
                self.stats.steps_failed += 1;
                Ok(StepReport {
                    kind: StepKind::Failed { status },
                    plan_id: Some(plan_id),
                    sequences,
                    tokens_in,
                    tokens_out: 0,
                    ended: (self.stats.ended - ended_before) as u32,
                })
            }
        }
    }

    /// Steps until nothing is waiting or running. A step that plans nothing
    /// although work exists is a fault: the loop would not end.
    pub fn run_until_idle(&mut self) -> Result<DriveStats, DriveError> {
        loop {
            if self.pipe.core.is_idle() {
                return Ok(self.stats);
            }
            let r = self.step()?;
            if let StepKind::NoPlan(reason) = r.kind {
                if reason == NoPlanReason::Idle {
                    return Ok(self.stats);
                }
                return Err(self.die(&refuse(
                    "drive.run",
                    "work exists and the scheduler planned nothing",
                    format!(
                        "reason={reason:?}, waiting={}, running={}",
                        self.pipe.core.waiting_ids().len(),
                        self.pipe.core.running_ids().len()
                    ),
                )));
            }
        }
    }

    /// Takes the outcomes of the requests that ended since the last call, in
    /// the order they ended.
    pub fn take_ended(&mut self) -> Vec<Ended> {
        self.ended.drain(..).collect()
    }

    /// Takes the tokens steps produced since the last call, in order, as
    /// `(request, token)`.
    pub fn take_produced(&mut self) -> Vec<(u64, u32)> {
        std::mem::take(&mut self.produced)
    }

    /// Requests the scheduler accepted that have not ended.
    pub fn live(&self) -> &BTreeSet<u64> {
        &self.live
    }

    pub fn stats(&self) -> DriveStats {
        self.stats
    }

    /// The scheduler core, read only (counters, pool accounting,
    /// `check_conservation`).
    pub fn core(&self) -> &SchedulerCore {
        &self.pipe.core
    }

    /// The core's page and snapshot accounting. After every step of a correct
    /// driver this is `Ok`.
    pub fn check_conservation(&self) -> Result<(), OmError> {
        self.pipe.conserved()
    }

    /// The engine. A test uses this to break the engine's state behind the
    /// scheduler's back; nothing in the driver does. The thread front reads
    /// the engine's memory, state and row counts through it.
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.pipe.engine
    }

    /// Stage OFF (packet GDN-REPLAY, ONE_MIND.md §3.4.5.6). Opens the
    /// store in `dir` that the scheduler's evicted checkpoints are spilled
    /// to and restored from: page files and a SQLite index
    /// ([`crate::restore::RestoreStore`]). A run whose scheduler has
    /// `spill_snapshots` on must call this before its first step, or the
    /// first eviction stops the driver by name; any other run is refused.
    /// A refusal here leaves the driver as it was.
    pub fn attach_restore_points(&mut self, dir: &std::path::Path) -> Result<(), OmError> {
        if let Err(e) = self.alive() {
            return Err(OmError::Refused(e.to_string()));
        }
        self.pipe.attach_restore_points(dir)
    }

    /// Stage OFF. What the restore store has done, when one is attached.
    pub fn restore_stats(&self) -> Option<crate::restore::RestoreStats> {
        self.pipe.restore_points().map(|r| r.stats)
    }

    /// Stage OFF. The wall times of the last spills and restores, in order
    /// (measurement only; see [`crate::restore::IoTime`]).
    pub fn restore_times(&self) -> Option<Vec<crate::restore::IoTime>> {
        self.pipe.restore_points().map(|r| r.times())
    }

    /// Packet MEM-2, for tests: what the disk is said to have left, in place
    /// of asking the file system.
    #[cfg(any(test, feature = "test-seam"))]
    pub fn set_disk_room(&mut self, room: crate::restore::Room) {
        self.pipe.set_room(Some(room));
    }

    /// For tests: waits until every restore point is a file.
    #[cfg(any(test, feature = "test-seam"))]
    pub fn flush_restore_points(&mut self) -> Result<(), OmError> {
        self.pipe.flush_restore_points()
    }

    /// Context pages the receipt recorder read and digested, and digests it
    /// reused because the page was not written since (packet B1-REC).
    pub fn page_digest_counts(&self) -> (u64, u64) {
        self.pipe.page_digest_counts()
    }

    /// Checks every page digest the receipt recorder reuses against the
    /// page's bytes; a stale one fails the step with a refusal that names the
    /// page. Costs the reads the cache saves; for tests and audits.
    pub fn set_page_digest_check(&mut self, on: bool) {
        self.pipe.set_page_digest_check(on);
    }

    /// Packet F3-CAPTURE. The steps in flight asked, the steps in flight
    /// served, and why a configuration that can never plan a step ahead is
    /// served one.
    pub fn served_depth(&self) -> crate::pipeline::ServedDepth {
        self.pipe.served()
    }

    /// What the run runs under, as given with what opening measured
    /// (packet DRAFT-ON: the `draft` entry of a lane that takes its prices
    /// then).
    pub fn activation(&self) -> Option<&crate::Activation> {
        self.pipe.activation()
    }

    /// Whether the engine copies what each step wrote for the recorder
    /// (step capture, packet ASYNC-1): on only when two steps are served.
    /// Without it the recorder reads pages live, and the page digest check
    /// ([`Driver::set_page_digest_check`]) reads them.
    pub fn step_capture(&self) -> bool {
        self.pipe.engine.capture()
    }

    /// The draft lane's survival and cost tables as this run built them,
    /// `None` when the lane is off (packet B1-LANE). Rebuilt from the logs by
    /// [`crate::LaneTables::rebuild`].
    pub fn lane_tables(&self) -> Option<crate::lane::LaneTables> {
        self.pipe.lane_tables()
    }

    /// Experimental. Skip building an entire successor when a row reaches
    /// its output limit. Requires depth-one overlap and no draft lane.
    pub fn enable_terminal_guard(&mut self) -> Result<(), OmError> {
        self.pipe.enable_terminal_guard()
    }

    /// Experimental MLX overlap within a fresh prompt batch. Call before the first step.
    pub fn enable_prefill_pipeline(&mut self) -> Result<(), OmError> {
        self.pipe.engine.enable_prefill_pipeline()
    }

    /// Prompts submitted before committing the preceding prompt.
    pub fn prefill_pipelined(&self) -> Result<u64, OmError> {
        self.pipe.engine.prefill_pipelined()
    }

    /// What became of the steps the engine enqueued ahead (packet S-7b).
    pub fn overlap(&self) -> Result<OverlapStats, OmError> {
        self.pipe.engine.overlap_stats()
    }

    /// The step program's setting and counts (packet T-S1a).
    pub fn step_program(&self) -> Result<StepProgramStats, OmError> {
        self.pipe.engine.step_program_stats()
    }

    /// The scheduler's input log so far. As the other logs here, refused once
    /// a checkpoint took entries from it: a journaled run's record is read
    /// from its directory (packet MEM-5).
    pub fn input_log(&self) -> Result<&InputLog, OmError> {
        self.pipe.inputs.whole()
    }

    /// The scheduler's decision log so far.
    pub fn decision_log(&self) -> Result<&DecisionLog, OmError> {
        self.pipe.decisions.whole()
    }

    /// A copy of the persistent core's log so far, once the log writer has
    /// caught up.
    pub fn core_log(&self) -> Result<om_core::CoreLog, OmError> {
        self.pipe.core_log()
    }

    /// Proves states in the record by `states`, from the first request on.
    /// `Leaves` digests the whole state after every step: the replay of a run
    /// whose machine went wrong then names the step, for a digest of some
    /// 20 MB a step. The default proves what each step added and the whole
    /// state at a request's end. Refused once a request has begun.
    pub fn record_states_as(&mut self, states: om_core::StateScheme) -> Result<(), OmError> {
        self.pipe.record_states_as(states)
    }

    /// The text of the last whole-step failure, if any.
    pub fn last_failure(&self) -> Option<&str> {
        self.pipe.failures.back().map(|f| f.text.as_str())
    }

    /// The most recent plans the engine refused as a whole, oldest first, with
    /// the engine's status and its own text for each (the text is in no log).
    /// At most [`crate::MAX_FAILURES_KEPT`] are kept;
    /// [`Driver::failures_lost`] counts the older ones.
    pub fn failures(&self) -> &VecDeque<StepFailure> {
        &self.pipe.failures
    }

    /// How many failures fell out of [`Driver::failures`].
    pub fn failures_lost(&self) -> u64 {
        self.pipe.failures_lost
    }

    /// Entries live in the regulator.
    pub fn regulator_live(&self) -> usize {
        self.pipe.regulator_live()
    }

    /// Stops accepting requests and settles the live ones: [`ShutdownMode::Drain`]
    /// runs them to their end, [`ShutdownMode::Cancel`] cancels each (an input
    /// each) and runs until idle. Afterwards every request has ended.
    ///
    /// A request already finishing is not cancelled again: at depth 2 a step
    /// is in flight between calls, so a request can be finishing (a cancel, a
    /// deadline, or a stop or engine failure seen one step late) when the
    /// shutdown starts, and its end is already decided (review finding 1,
    /// `evidence/review/async-depth2-R15.txt`).
    pub fn shutdown(&mut self, mode: ShutdownMode) -> Result<(), DriveError> {
        self.alive()?;
        if mode == ShutdownMode::Cancel {
            let ids: Vec<u64> = self.live.iter().copied().collect();
            for id in ids {
                if self.core().is_doomed(id) {
                    continue;
                }
                self.cancel(id)?;
            }
        }
        self.run_until_idle()?;
        self.closed = true;
        Ok(())
    }

    /// Writes the run: the five logs and the manifest, into a new directory
    /// `dir`. Requires an idle, unfaulted driver. With a journal (packet
    /// WAL-1) `dir` must be the journal's: the last frames and a checkpoint
    /// are journaled, the five logs are written from the journal and the
    /// manifest after them, and the journal is removed; the files are then
    /// the ones written without one.
    ///
    /// Restore points still being written are waited for. One that could not
    /// be written is refused by name, after the run is written: every token of
    /// it was served, and none came from that file.
    pub fn finish(mut self, dir: &Path) -> Result<RunRecord, OmError> {
        let points = self.close_restore_points();
        let run = self.write(dir);
        let Err(why) = points else { return run };
        let run = match run {
            Ok(r) => format!("written in {}", r.dir.display()),
            Err(e) => format!("not written: {e}"),
        };
        Err(refuse(
            "drive.finish",
            "a restore point could not be written",
            format!("why=\"{why}\", run=\"{run}\""),
        ))
    }

    /// Waits until every restore point is a file, ends their writer, and
    /// returns the first write that failed. [`Driver::finish`] does this; a
    /// run that ends without a record calls it itself.
    pub fn close_restore_points(&mut self) -> Result<(), OmError> {
        self.pipe.close_restore_points()
    }

    fn write(mut self, dir: &Path) -> Result<RunRecord, OmError> {
        let ms = self.cfg.ms_per_tick;
        let Some(journal) = self.pipe.journal() else {
            let logs = self.pipe.into_logs()?;
            return write_run(logs, ms, dir);
        };
        let at = journal
            .lock()
            .map_err(|_| refuse("drive.journal", "the journal's lock is poisoned", ""))?
            .dir()
            .to_path_buf();
        if at != dir {
            return Err(refuse(
                "drive.finish",
                "a journaled run is closed in its own directory",
                format!("journal={}, asked={}", at.display(), dir.display()),
            ));
        }
        self.pipe.alive_for_finish()?;
        self.pipe.checkpoint(ms)?;
        if let Some(t) = &mut self.times {
            t.close()?;
        }
        // Joins the writer: every checkpoint queued is on disk after this.
        let logs = self.pipe.into_logs()?;
        let manifest = manifest_of(&logs, ms);
        let mut j = journal
            .lock()
            .map_err(|_| refuse("drive.journal", "the journal's lock is poisoned", ""))?;
        j.check_close(&manifest)?;
        let rec = write_manifest(manifest, j.write_logs()?, dir)?;
        j.retire()?;
        Ok(rec)
    }

    /// The regulator's log so far, for a test that reads it mid-run.
    pub fn regulator_log(&self) -> Result<Option<RegulatorLog>, OmError> {
        self.pipe.regulator_log()
    }
}

/// Nanoseconds from `a` to `b`; 0 when no clock was read.
fn between(a: Option<Instant>, b: Option<Instant>) -> u64 {
    match (a, b) {
        (Some(a), Some(b)) => u64::try_from(b.duration_since(a).as_nanos()).unwrap_or(u64::MAX),
        _ => 0,
    }
}

fn since(a: Option<Instant>) -> u64 {
    between(a, a.map(|_| Instant::now()))
}
