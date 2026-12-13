//! The one machine the live driver and the replay both run.
//!
//! [`Pipeline`] owns the scheduler core (with the regulated policy), the
//! engine, the core-log recorder, the regulator, and the scheduler's two logs.
//! Every input goes through [`Pipeline::apply`]; every plan goes through
//! [`Pipeline::execute`] and [`Pipeline::conclude`]. The live driver calls
//! them as requests arrive; [`crate::run::verify_run`] calls the same
//! functions with the inputs read from a log, so a replay is not a second
//! implementation that could agree with the first by accident.

use crate::config::{DriveConfig, EngineSpec};
use crate::map;
use crate::policy::{refuse, Knowledge, RegSide, RegulatedPolicy, Shared};
use crate::record::{PreRead, Recorder};
use om_core::{CoreLog, Identity};
use om_engine_sys::engine::{Engine, PoolConfig, StepReport};
use om_ir::core::Fact;
use om_ir::regulator::{ProposerKey, SeqId, SkipReason};
use om_ir::OmError;
use om_regulator::operator::pooled_key;
use om_regulator::RegulatorLog;
use om_sched::abi::{PageRef, SnapRef, StepPlan, StepResult, RT_OK, RT_UNSUPPORTED};
use om_sched::determinism::Mode as DetMode;
use om_sched::record::InputEvent;
use om_sched::types::Request;
use om_sched::{Completion, Decision, DecisionLog, InputLog, Output, SchedulerCore};
use std::cell::RefCell;
use std::collections::{BTreeSet, VecDeque};
use std::rc::Rc;

/// How many whole-step failures the pipeline remembers the text of. More
/// would grow with the run; the ones that fall out are counted
/// ([`Pipeline::failures_lost`]), never silently forgotten.
pub const MAX_FAILURES_KEPT: usize = 64;

/// One plan the engine refused as a whole: which plan, the engine's status,
/// and the engine's own text for it. The status is also in the scheduler's
/// logs; the text is in no log, so it is kept here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepFailure {
    pub plan_id: u64,
    pub status: i32,
    pub text: String,
}

/// What running one plan produced.
pub(crate) enum Executed {
    /// The engine answered; the scheduler's result is already derived.
    Report {
        report: Box<StepReport>,
        result: StepResult,
        pre: PreRead,
    },
    /// The engine (or the mapping) refused the whole plan.
    Failed { status: i32, text: String },
}

/// What a concluded plan means for the scheduler and the caller.
pub(crate) enum Ran {
    Result {
        result: StepResult,
        /// `(request, token)` the step produced, in plan order.
        produced: Vec<(u64, u32)>,
    },
    Failed {
        status: i32,
    },
}

pub(crate) struct Pipeline {
    pub core: SchedulerCore,
    shared: Rc<RefCell<Shared>>,
    pub engine: Engine,
    rec: Recorder,
    pub inputs: InputLog,
    pub decisions: DecisionLog,
    /// Completions the core produced and the caller has not taken.
    pub completions: Vec<Completion>,
    key: ProposerKey,
    regulated: BTreeSet<u64>,
    /// The most recent whole-step failures, oldest first, at most
    /// [`MAX_FAILURES_KEPT`].
    pub failures: VecDeque<StepFailure>,
    /// Failures that fell out of `failures`.
    pub failures_lost: u64,
    dead: Option<String>,
}

/// Builds the engine a configuration describes and checks it against the
/// identity and the scheduler configuration.
pub(crate) fn build_engine(
    cfg: &DriveConfig,
    spec: &EngineSpec,
    identity: &Identity,
) -> Result<Engine, OmError> {
    let s = &cfg.sched;
    let engine = Engine::reference(
        &spec.model,
        spec.kv_dtype,
        identity.record().parts().weights.0,
        PoolConfig {
            page_tokens: s.page_tokens,
            page_count: s.page_count,
            snapshot_count: s.snapshot_count,
            max_in_flight: 1,
        },
    )?;
    let caps = engine.caps();
    let parts = identity.record().parts();
    if parts.geometry.vocab_size != engine.vocab() || s.vocab_size != engine.vocab() {
        return Err(refuse(
            "drive.open",
            "the identity, the scheduler and the engine have different vocabulary sizes",
            format!(
                "identity={}, scheduler={}, engine={}",
                parts.geometry.vocab_size,
                s.vocab_size,
                engine.vocab()
            ),
        ));
    }
    for (what, stated, engine_dtype, present) in [
        (
            "kv",
            parts.elements.kv,
            caps.page_dtype,
            caps.attention_layers > 0,
        ),
        (
            "state",
            parts.elements.state,
            caps.snapshot_dtype,
            caps.recurrent_layers > 0,
        ),
    ] {
        if present && stated != Fact::Known(engine_dtype) {
            return Err(refuse(
                "drive.open",
                "the identity's element type is not the engine pool's",
                format!("field={what}, identity={stated:?}, engine={engine_dtype:?}"),
            ));
        }
    }
    if s.has_recurrent != (caps.recurrent_layers > 0) {
        return Err(refuse(
            "drive.open",
            "the scheduler's has_recurrent is not the engine's",
            format!(
                "scheduler={}, engine_recurrent_layers={}",
                s.has_recurrent, caps.recurrent_layers
            ),
        ));
    }
    Ok(engine)
}

fn check_config(cfg: &DriveConfig) -> Result<(), OmError> {
    if cfg.sched.mode != DetMode::Deterministic {
        return Err(refuse(
            "drive.open",
            "the engine binding runs deterministic only",
            format!("mode={:?}", cfg.sched.mode),
        ));
    }
    if cfg.ms_per_tick == 0 {
        return Err(refuse(
            "drive.open",
            "ms_per_tick must be at least 1",
            "ms_per_tick=0",
        ));
    }
    if cfg.sched.persist {
        return Err(refuse(
            "drive.open",
            "the driver has no store, so the persistence work the scheduler would ask for has nowhere to go",
            "persist=true",
        ));
    }
    if cfg.regulator.max_entries() < cfg.sched.max_running {
        return Err(refuse(
            "drive.open",
            "the regulator's max_entries is below the scheduler's max_running",
            format!(
                "max_entries={}, max_running={}",
                cfg.regulator.max_entries(),
                cfg.sched.max_running
            ),
        ));
    }
    Ok(())
}

impl Pipeline {
    pub fn open(
        cfg: &DriveConfig,
        engine: Engine,
        identity: Identity,
        reg: RegSide,
    ) -> Result<Pipeline, OmError> {
        check_config(cfg)?;
        let mut engine = engine;
        let pages: Vec<PageRef> = engine
            .alloc_pages(cfg.sched.page_count)?
            .into_iter()
            .map(|p| PageRef {
                index: p.index,
                generation: p.generation,
            })
            .collect();
        let snaps: Vec<SnapRef> = engine
            .alloc_snapshots(cfg.sched.snapshot_count)?
            .into_iter()
            .map(|s| SnapRef {
                index: s.index,
                generation: s.generation,
            })
            .collect();
        let mode = reg.mode();
        let shared = Rc::new(RefCell::new(Shared {
            reg,
            know: Knowledge::new(),
            fault: None,
        }));
        let policy = RegulatedPolicy::new(Rc::clone(&shared), mode);
        let (core, applied) =
            SchedulerCore::open(cfg.sched.clone(), pages, snaps, Box::new(policy))?;
        let mut p = Pipeline {
            core,
            shared,
            engine,
            rec: Recorder::new(identity, cfg.sched.page_tokens, cfg.ms_per_tick),
            inputs: InputLog::new(),
            decisions: DecisionLog::new(),
            completions: Vec::new(),
            key: pooled_key(),
            regulated: BTreeSet::new(),
            failures: VecDeque::new(),
            failures_lost: 0,
            dead: None,
        };
        p.keep(&applied)?;
        Ok(p)
    }

    pub fn is_dead(&self) -> Option<&str> {
        self.dead.as_deref()
    }

    /// Marks the pipeline stopped. Nothing is applied after this.
    pub fn kill(&mut self, why: &str) {
        if self.dead.is_none() {
            self.dead = Some(why.to_string());
        }
    }

    fn alive(&self) -> Result<(), OmError> {
        match &self.dead {
            None => Ok(()),
            Some(why) => Err(refuse(
                "drive.stopped",
                "the driver stopped after a fault",
                format!("fault=\"{why}\""),
            )),
        }
    }

    fn keep(&mut self, applied: &om_sched::Applied) -> Result<(), OmError> {
        self.inputs.push(applied.input.clone())?;
        for d in &applied.decisions {
            self.decisions.push(d.clone())?;
        }
        Ok(())
    }

    /// Applies one input: to the core, to the logs, and to the recorder and
    /// the regulator for what the core decided. A refusal of an ordinary input
    /// is an `Ok(Output::Refused(..))`; an `Err` is a fault of the driver.
    pub fn apply(&mut self, event: InputEvent) -> Result<Output, OmError> {
        self.alive()?;
        let submitted: Option<Request> = match &event {
            InputEvent::Submit(r) => Some(r.clone()),
            _ => None,
        };
        let applied = self.core.apply(event);
        let out = self.after(applied, submitted);
        if let Err(e) = &out {
            self.kill(&e.to_string());
        }
        out
    }

    fn after(
        &mut self,
        applied: om_sched::Applied,
        submitted: Option<Request>,
    ) -> Result<Output, OmError> {
        self.keep(&applied)?;
        if let Some(fault) = self.shared.borrow_mut().fault.take() {
            return Err(fault);
        }
        if !applied.io.is_empty() {
            // `check_config` refuses `persist`, so the core asks for none. If
            // it did, work would be dropped without a word: stop instead.
            return Err(refuse(
                "drive.apply",
                "the scheduler asked for persistence work and the driver has no store",
                format!("actions={}", applied.io.len()),
            ));
        }
        if let Some(f) = self.core.fault() {
            return Err(refuse(
                "drive.apply",
                "the scheduler latched a fault",
                format!("fault=\"{f}\""),
            ));
        }
        let now = self.core.now();
        if let (Some(req), Output::Queued) = (&submitted, &applied.output) {
            self.rec.submitted(req);
            self.shared
                .borrow_mut()
                .know
                .known_len
                .insert(req.id, req.prompt.len() as u32);
        }
        for d in &applied.decisions {
            match &d.body().decision {
                Decision::Admitted { request, .. } => {
                    self.rec.admitted(*request, now)?;
                    let key = self.key;
                    self.shared
                        .borrow_mut()
                        .reg
                        .event(|r| r.admit(SeqId(*request), &[key]))?;
                    self.regulated.insert(*request);
                }
                Decision::Preempted { victim, .. } => {
                    self.rec.preempted(*victim)?;
                    self.release(*victim)?;
                }
                Decision::Finished { request, .. } => self.release(*request)?,
                _ => {}
            }
        }
        let finished = match &applied.output {
            Output::Cancelled { finished }
            | Output::Ticked { finished }
            | Output::Plan { finished, .. }
            | Output::NoPlan { finished, .. }
            | Output::Stepped { finished }
            | Output::StepFailed { finished } => finished.clone(),
            _ => Vec::new(),
        };
        for c in finished {
            self.rec.finished(&c)?;
            self.shared.borrow_mut().know.known_len.remove(&c.id);
            self.completions.push(c);
        }
        Ok(applied.output)
    }

    fn release(&mut self, request: u64) -> Result<(), OmError> {
        if self.regulated.remove(&request) {
            self.shared
                .borrow_mut()
                .reg
                .event(|r| r.release(SeqId(request)))?;
        }
        Ok(())
    }

    /// Runs `plan` on the engine and derives the scheduler's result. Nothing
    /// is recorded yet. An `Err` is a broken engine contract.
    pub fn execute(&mut self, plan: &StepPlan) -> Result<Executed, OmError> {
        self.alive()?;
        let eplan = match map::engine_plan(plan) {
            Ok(p) => p,
            Err(e) => {
                return Ok(Executed::Failed {
                    status: RT_UNSUPPORTED,
                    text: e.to_string(),
                })
            }
        };
        // The context pages are read before the step. A page the engine no
        // longer knows cannot be read; the engine is still asked, so that the
        // refusal that ends the plan's sequences is its own typed status and
        // not a guess. If it accepts a plan whose pages could not be read,
        // the recorder cannot write the step and the contract is broken.
        let pre = self.rec.before(&mut self.engine, plan);
        match self.engine.run_detailed(&eplan) {
            Ok(report) => {
                let pre = pre.map_err(|e| {
                    refuse(
                        "drive.engine",
                        "the engine ran a plan whose context pages could not be read",
                        format!("plan_id={}, cause=\"{e}\"", plan.plan_id()),
                    )
                })?;
                let result = map::step_result(plan, &report)?;
                Ok(Executed::Report {
                    report: Box::new(report),
                    result,
                    pre,
                })
            }
            Err(f) => match map::classify(&f) {
                map::Failed::Step { status, text } => Ok(Executed::Failed {
                    status,
                    text: match pre {
                        Ok(_) => text,
                        Err(e) => format!("{text}; context pages unreadable: {e}"),
                    },
                }),
                map::Failed::Contract { text } => Err(refuse(
                    "drive.engine",
                    "the engine's contract broke",
                    format!("plan_id={}, cause=\"{text}\"", plan.plan_id()),
                )),
            },
        }
    }

    /// Records what an executed plan did: the core log's step receipts, the
    /// regulator's observations, and the measured rate the policy reads.
    pub fn conclude(&mut self, plan: &StepPlan, executed: Executed) -> Result<Ran, OmError> {
        self.alive()?;
        let out = self.conclude_inner(plan, executed);
        if let Err(e) = &out {
            self.kill(&e.to_string());
        }
        out
    }

    fn conclude_inner(&mut self, plan: &StepPlan, executed: Executed) -> Result<Ran, OmError> {
        let key = self.key;
        match executed {
            Executed::Failed { status, text } => {
                if self.failures.len() == MAX_FAILURES_KEPT {
                    self.failures.pop_front();
                    self.failures_lost += 1;
                }
                self.failures.push_back(StepFailure {
                    plan_id: plan.plan_id(),
                    status,
                    text,
                });
                for s in plan.seqs() {
                    self.shared
                        .borrow_mut()
                        .reg
                        .event(|r| r.skip(SeqId(s.seq_id), key, SkipReason::EngineError))?;
                }
                Ok(Ran::Failed { status })
            }
            Executed::Report {
                report,
                result,
                pre,
            } => {
                let produced = self.rec.record(&mut self.engine, plan, &report, pre)?;
                let receipt = om_ir::harness::Digest32(report.receipt_sha256);
                for (s, got) in plan.seqs().iter().zip(&report.seqs) {
                    let seq = SeqId(s.seq_id);
                    self.shared.borrow_mut().reg.event(|r| {
                        if got.status == RT_OK {
                            // The reference engine plans no drafts, so it reports
                            // none: drafted is 0 and the regulator writes a Skip
                            // with the typed reason NoDrafts.
                            r.observe_engine(seq, key, 0, 0, receipt)
                        } else {
                            r.skip(seq, key, SkipReason::EngineError)
                        }
                    })?;
                }
                let mut sh = self.shared.borrow_mut();
                if report.status == RT_OK {
                    let tokens: u64 = plan.seqs().iter().map(|s| u64::from(s.query_len)).sum();
                    sh.know.measure(
                        report
                            .timeline
                            .done_ns
                            .saturating_sub(report.timeline.submit_ns),
                        tokens,
                    );
                }
                for (id, _) in &produced {
                    if let Some(n) = sh.know.known_len.get_mut(id) {
                        *n += 1;
                    }
                }
                drop(sh);
                Ok(Ran::Result { result, produced })
            }
        }
    }

    /// Checks the core's conservation of pages and snapshots.
    pub fn conserved(&self) -> Result<(), OmError> {
        self.core.check_conservation().map_err(|r| {
            refuse(
                "drive.conservation",
                "the page accounting broke",
                format!("refusal=\"{r}\""),
            )
        })
    }

    pub fn regulator_position(&self) -> Option<(usize, usize)> {
        self.shared.borrow().reg.replay_position()
    }

    pub fn regulator_live(&self) -> usize {
        self.shared.borrow().reg.live_entries()
    }

    /// A copy of the regulator's log so far, when the regulator is live.
    pub fn regulator_log(&self) -> Option<RegulatorLog> {
        match &self.shared.borrow().reg {
            RegSide::Live { log, .. } => Some(log.clone()),
            RegSide::Replay { .. } => None,
        }
    }

    pub fn core_log(&self) -> &CoreLog {
        self.rec.log()
    }

    /// Ends the pipeline and hands over the four logs. Refuses while a
    /// request is live or a step is in flight.
    pub fn into_logs(self) -> Result<Logs, OmError> {
        if !self.core.is_idle() {
            return Err(refuse(
                "drive.finish",
                "the scheduler is not idle",
                format!(
                    "waiting={}, running={}, in_flight={}",
                    self.core.waiting_ids().len(),
                    self.core.running_ids().len(),
                    self.core.has_in_flight()
                ),
            ));
        }
        let Pipeline {
            core,
            shared,
            rec,
            inputs,
            decisions,
            dead,
            ..
        } = self;
        if let Some(why) = dead {
            return Err(refuse(
                "drive.finish",
                "the driver stopped after a fault",
                format!("fault=\"{why}\""),
            ));
        }
        let sched_policy = core.policy_digest();
        drop(core);
        let shared = Rc::try_unwrap(shared)
            .map_err(|_| {
                refuse(
                    "drive.finish",
                    "the policy still holds the shared state",
                    "",
                )
            })?
            .into_inner();
        let regulator = match shared.reg {
            RegSide::Live { log, .. } => log,
            RegSide::Replay { .. } => {
                return Err(refuse(
                    "drive.finish",
                    "a replay has no live regulator log",
                    "",
                ))
            }
        };
        Ok(Logs {
            inputs,
            decisions,
            core: rec.into_log()?,
            regulator,
            sched_policy,
        })
    }
}

/// The four logs of a run.
pub(crate) struct Logs {
    pub inputs: InputLog,
    pub decisions: DecisionLog,
    pub core: CoreLog,
    pub regulator: RegulatorLog,
    pub sched_policy: om_ir::harness::Digest32,
}
