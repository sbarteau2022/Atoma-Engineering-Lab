//! The one machine the live driver and the replay both run.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! [`Pipeline`] owns the scheduler core (with the regulated policy), the
//! engine, the core-log recorder, the regulator, and the scheduler's two logs.
//! Every input goes through [`Pipeline::apply`]; every plan goes through
//! [`Pipeline::submit`], [`Pipeline::finish`] and [`Pipeline::conclude`]
//! (a replayed failed step through [`Pipeline::submit_as_failed`]). The live driver calls
//! them as requests arrive; [`crate::run::verify_run`] calls the same
//! functions with the inputs read from a log, so a replay is not a second
//! implementation that could agree with the first by accident.

use crate::activation::{Activation, ActivationEntry};
use crate::config::{DriveConfig, EngineSpec, Executor, LengthHistory, MlxSource, SchedPolicy};
use crate::journal::{CheckpointParts, Journal};
use crate::lane::{
    DraftLane, DraftSource, DraftingPolicy, LaneState, LaneTables, MLX_DRAFTS, NO_LANE, STATED,
};
use crate::map;
use crate::policy::{
    prefill_choice, refuse, refused_enumeration, speculation_choice, Inner, Knowledge, RegSide,
    RegulatedPolicy, Shared,
};
use crate::price;
use crate::record::{
    alone_band, check_record, ForwardLog, ForwardRecord, PreRead, Recorder, StepKernels,
};
use om_core::ir::{LayerGeometry, PairLayout, PositionGeometry};
use om_core::{CoreLog, Identity, StateScheme};
use om_engine_ir::fact::Fact;
use om_engine_ir::ids::Phase;
use om_engine_ir::model::{
    F32Bits, LayerFacts, ModelFacts, ModelNumerics, PositionFacts, RopeFacts, RopeLayout,
    RotaryPairs,
};
use om_engine_ir::substrate::{Accelerator, Backend, Substrate};
use om_engine_sys::engine::{Engine, PageId, Pending, PoolConfig, SeqTops, SnapshotId, StepReport};
use om_intel::kernels::{bind, needs, Machine, Need, Registry};
use om_intel::resolve::Purpose;
use om_intel::speculation::{speculation_options, Candidate, Pass};
use om_ir::HoleId;
use om_ir::OmError;
use om_regulator::ir::regulator::{Mode, PlanAction, ProposerKey, SeqId, SkipReason, MAX_DRAFTS};
use om_regulator::operator::pooled_key;
use om_regulator::RegulatorLog;
use om_sched::abi::{PageRef, SnapRef, StepPlan, StepResult, RT_OK, RT_UNSUPPORTED};
use om_sched::determinism::Mode as DetMode;
use om_sched::record::InputEvent;
use om_sched::types::Request;
use om_sched::{Completion, Decision, DecisionLog, InputLog, NoAhead, Output, SchedulerCore};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

/// How many whole-step failures the pipeline remembers the text of. More
/// would grow with the run; the ones that fall out are counted
/// ([`crate::Driver::failures_lost`]), never silently forgotten.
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

impl Executed {
    /// Packet TAP. The engine's own clock readings of the step; none when it
    /// refused the plan whole.
    pub(crate) fn stamps(&self) -> Option<om_times::EngineStamps> {
        match self {
            Executed::Report { report, .. } => Some(om_times::EngineStamps {
                submit: report.timeline.submit_ns,
                start: report.timeline.start_ns,
                exec_end: report.timeline.exec_end_ns,
                done: report.timeline.done_ns,
            }),
            Executed::Failed { .. } => None,
        }
    }
}

/// Packet ASYNC-1. A plan handed to the engine and not yet finished.
struct Submitted {
    plan: StepPlan,
    state: SubState,
}

enum SubState {
    /// Queued on the engine. `pre` is the live context read, at depth 1;
    /// at depth 2 the context is read from the step captures when the step
    /// is finished.
    Engine {
        pending: Pending,
        pre: Option<Result<PreRead, OmError>>,
    },
    /// The mapping or the engine refused the plan whole at submit.
    Refused { status: i32, text: String },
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
    // None keeps the ordinary path. Some records the installed hold bit.
    terminal_guard: Option<bool>,
    /// Packet SC-4. What a step's logged cost is.
    step_cost: crate::config::StepCost,
    /// Packet INT-4. Written into the run directory with the logs.
    width_seeds: Option<crate::width::WidthSeeds>,
    /// Packet INT-5. Likewise.
    activation: Option<Activation>,
    rec: Recorder,
    pub inputs: InputLog,
    pub decisions: DecisionLog,
    /// Completions the core produced and the caller has not taken.
    pub completions: Vec<Completion>,
    key: ProposerKey,
    /// The draft lane's proposer key, when the lane is on (packet B1-LANE).
    lane_key: Option<ProposerKey>,
    regulated: BTreeSet<u64>,
    forward: ForwardLog,
    /// Built at submit ([`Pipeline::submit`], or
    /// [`Pipeline::submit_as_failed`] in a replay) and written in
    /// [`Pipeline::conclude`], which builds the records itself when none is
    /// pending.
    /// Keyed by plan id, in plan order: at depth 2 the step ahead's
    /// decision is made at its submit, before the step in flight concludes.
    pending_forward: VecDeque<(u64, Vec<ForwardRecord>)>,
    /// Packet ASYNC-1. Steps in flight at most (1 or 2): `served.depth`.
    depth: usize,
    /// Packet F3-CAPTURE. The depth asked, the depth served, and why.
    served: ServedDepth,
    /// Plans submitted and not finished, in plan order.
    submitted: VecDeque<Submitted>,
    /// The tokens the step collected last gave each sequence it ran
    /// without failing: what the engine relays into the next step.
    relay_src: BTreeMap<u64, u32>,
    prep: ForwardPrep,
    page_tokens: u32,
    /// The most recent whole-step failures, oldest first, at most
    /// [`MAX_FAILURES_KEPT`].
    pub failures: VecDeque<StepFailure>,
    /// Failures that fell out of `failures`.
    pub failures_lost: u64,
    dead: Option<String>,
    /// Stage OFF. Where evicted checkpoints are spilled and restored from,
    /// once attached ([`Pipeline::attach_restore_points`]).
    restore: Option<crate::restore::RestoreStore>,
    /// Packet MEM-2. How much the disk of the restore points has left. None
    /// in a replay, whose budgets come from the log.
    room: Option<crate::restore::Room>,
    /// The disk budget the scheduler has, and the files dropped when it was
    /// given.
    budget: Option<(u64, u64)>,
    /// Packet WAL-1. The run's journal, once attached
    /// ([`Pipeline::attach_journal`]).
    journal: Option<Arc<Mutex<Journal>>>,
}

/// Builds the engine a configuration describes and checks it against the
/// identity and the scheduler configuration.
pub(crate) fn build_engine(
    cfg: &DriveConfig,
    spec: &EngineSpec,
    identity: &Identity,
) -> Result<Engine, OmError> {
    let s = &cfg.sched;
    let served = served_depth(cfg, spec.draft.is_some())?;
    let pool = PoolConfig {
        page_tokens: s.page_tokens,
        page_count: s.page_count,
        snapshot_count: s.snapshot_count,
        max_in_flight: served.depth,
    };
    let engine = match &spec.executor {
        Executor::Reference => Engine::reference(
            &spec.model,
            spec.kv_dtype,
            identity.record().parts().weights.0,
            pool,
        )?,
        Executor::Mlx(source) => {
            let mut engine = mlx_engine(identity, spec, source, pool)?;
            engine.set_overlap(source.overlap)?;
            engine.set_step_program(source.step_program)?;
            engine.set_math(source.math)?;
            engine.set_state_residency(source.state_residency)?;
            if let Some(bytes) = source.cache_limit_bytes {
                engine.set_cache_limit(bytes)?;
            }
            engine
        }
    };
    let caps = engine.caps();
    if caps.attention_layers > 0 && caps.page_dtype != spec.kv_dtype {
        return Err(refuse(
            "drive.open",
            "the engine's page pool does not hold the element type the spec states",
            format!("spec={:?}, engine={:?}", spec.kv_dtype, caps.page_dtype),
        ));
    }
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

/// The MLX executor through the one entry that checks the files against the
/// identity.
#[cfg(feature = "mlx")]
fn mlx_engine(
    identity: &Identity,
    spec: &EngineSpec,
    source: &MlxSource,
    pool: PoolConfig,
) -> Result<Engine, OmError> {
    // Packet FX-5a. Fixed-point math is chosen when the engine is created
    // (its pools then hold fixed-point words); the other maths are set after
    // creation by `set_math`. So a source asking for `Fixed` creates the
    // engine fixed, and the `set_math(Fixed)` that follows asks for the math
    // it already has.
    let mut settings = source.settings.clone();
    if source.math == om_engine_sys::engine::Math::Fixed {
        settings.math = om_engine_sys::engine::Math::Fixed;
    }
    // The executor verifies drafts, in passes of 2, 4, 8 and 16 rows
    // (PR-VERIFY-M-1, R-036), only when it was created to.
    if spec.draft.is_some() {
        settings.test_arm = om_engine_sys::engine::TestArm::Verify;
    }
    om_core::mlx::mlx_engine(
        identity,
        om_core::mlx::MlxCheckpoint {
            dir: &source.dir,
            files: &source.files,
            description: &spec.model,
            weights: &source.weights,
            stated_conventions: &source.stated_conventions,
            weights_digest: source.weights_digest,
            kernel_answer: source.kernel_answer,
        },
        &settings,
        pool,
    )
}

#[cfg(not(feature = "mlx"))]
fn mlx_engine(
    _identity: &Identity,
    _spec: &EngineSpec,
    source: &MlxSource,
    _pool: PoolConfig,
) -> Result<Engine, OmError> {
    Err(refuse(
        "drive.open",
        "this build has no MLX executor; it needs the cargo feature mlx",
        format!("model={}", source.dir.display()),
    ))
}

/// Packet ASYNC-1. Refuses a `pipeline_depth` the scheduler cannot hold, and
/// `length_history` in-run outside an acting regulator over `fcfs-lazy-lru`.
fn check_depth(cfg: &DriveConfig) -> Result<(), OmError> {
    if !(1..=om_sched::machine::MAX_IN_FLIGHT as u32).contains(&cfg.pipeline_depth) {
        return Err(refuse(
            "drive.open",
            "pipeline_depth must be 1 or 2",
            format!("pipeline_depth={}", cfg.pipeline_depth),
        ));
    }
    if cfg.length_history == LengthHistory::InRun && cfg.sched_policy != SchedPolicy::FcfsLazyLru {
        return Err(refuse(
            "drive.open",
            "length_history in-run is a rule of the regulated policy over fcfs-lazy-lru; over fcfs-reuse it is not built, nor over fcfs-lane",
            format!("sched_policy={:?}, length_history=InRun", cfg.sched_policy),
        ));
    }
    if cfg.length_history == LengthHistory::InRun && cfg.regulator.mode() != Mode::Acting {
        return Err(refuse(
            "drive.open",
            "length_history in-run is a rule of the acting regulator; off and shadow run the default policy, which reads no history",
            format!("regulator_mode={:?}", cfg.regulator.mode()),
        ));
    }
    Ok(())
}

/// Packet F3-CAPTURE. The steps in flight a run is served with, and why
/// that is not what was asked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServedDepth {
    /// `DriveConfig::pipeline_depth`.
    pub asked: u32,
    /// The steps in flight the run holds at most: `asked`, or 1 when the
    /// configuration can never plan a step ahead.
    pub depth: u32,
    /// Why the configuration can never plan a step ahead, whatever was
    /// asked; `None` when some step may be.
    pub no_ahead: Option<NoAhead>,
}

/// Packet F3-CAPTURE. The depth `cfg` is served at, `lane` saying whether
/// the draft lane is on. A configuration the scheduler can never plan a
/// step ahead for (`om_sched::never_ahead`: a recurrent layer, the typed
/// prefix index, the draft lane) runs one step in flight: a second would
/// only cost the engine's step capture (a copy of every page and snapshot
/// each step writes) and turn the recorder's live page reads, and with them
/// the page digest check, off. The configuration does
/// not tell an operator's 2 from the default, so this is not a refusal; the
/// reason is reported ([`crate::Driver::served_depth`], [`crate::Verified`]).
pub fn served_depth(cfg: &DriveConfig, lane: bool) -> Result<ServedDepth, OmError> {
    check_depth(cfg)?;
    let no_ahead = om_sched::never_ahead(&cfg.sched, lane);
    Ok(ServedDepth {
        asked: cfg.pipeline_depth,
        depth: if no_ahead.is_some() {
            1
        } else {
            cfg.pipeline_depth
        },
        no_ahead,
    })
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
    check_depth(cfg)?;
    if cfg.width_seeds.is_some() && cfg.sched_policy.width_rule().is_none() {
        return Err(refuse(
            "drive.open",
            "width seeds are read by the width policy only",
            format!("sched_policy={:?}", cfg.sched_policy),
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

/// A sequence of a step that was not ranked (`Engine::set_tops`).
static UNRANKED: SeqTops = SeqTops {
    rows: Vec::new(),
    last: Vec::new(),
};

/// What a step wrote, by sequence: the token before, the tokens, and what the
/// model ranked.
fn wrote<'a>(
    plan: &StepPlan,
    report: &'a StepReport,
    produced: &[(u64, u32)],
) -> Vec<(u64, u32, Vec<u32>, &'a SeqTops)> {
    let of = |id| produced.iter().filter(move |p| p.0 == id).map(|p| p.1);
    let seqs = plan.seqs().iter().enumerate();
    seqs.filter_map(|(i, s)| {
        let tokens: Vec<u32> = of(s.seq_id).collect();
        let before = *plan.query_tokens(i)?.last()?;
        let tops = report.tops.get(i).unwrap_or(&UNRANKED);
        (!tokens.is_empty()).then_some((s.seq_id, before, tokens, tops))
    })
    .collect()
}

impl Pipeline {
    pub fn enable_terminal_guard(&mut self) -> Result<(), OmError> {
        if self.depth != 1
            || self.lane_key.is_some()
            || !self.submitted.is_empty()
            || !self.engine.overlap_stats()?.on
        {
            return Err(refuse(
                "drive.terminal_guard",
                "need idle depth-one overlap without drafting",
                "unsupported configuration",
            ));
        }
        self.terminal_guard.get_or_insert(false);
        Ok(())
    }

    pub fn open(
        cfg: &DriveConfig,
        engine: Engine,
        identity: Identity,
        reg: RegSide,
        backend: Backend,
        kernels: Option<StepKernels>,
        lane: Option<DraftLane>,
    ) -> Result<Pipeline, OmError> {
        let env = ForwardEnv::shipped()?;
        Pipeline::open_with(cfg, engine, identity, reg, backend, &env, kernels, lane)
    }

    /// `backend` is the executor `engine` was built with; an acting
    /// regulator is held to its lossless sets. `kernels` are the kernels the
    /// run binds, written into every step receipt (K-R3). `lane` turns the
    /// draft lane on (packet B1-LANE); it is refused with a regulator too
    /// small for two keys per sequence, and beside an acting one on the MLX
    /// executor.
    // Each argument is one independent input of the run (the merge of K-R3's
    // kernels and B1-LANE's lane made it eight).
    #[allow(clippy::too_many_arguments)]
    pub fn open_with(
        cfg: &DriveConfig,
        engine: Engine,
        identity: Identity,
        reg: RegSide,
        backend: Backend,
        env: &ForwardEnv,
        kernels: Option<StepKernels>,
        lane: Option<DraftLane>,
    ) -> Result<Pipeline, OmError> {
        check_config(cfg)?;
        let served = served_depth(cfg, lane.is_some())?;
        Pipeline::open_served(
            cfg, engine, identity, reg, backend, env, kernels, lane, served,
        )
    }

    /// [`Pipeline::open_with`] with the depth served decided by the caller.
    /// `open_with` passes `served_depth(cfg, lane.is_some())`; the crate's
    /// tests pass one that disagrees with the scheduler, to show the
    /// cross-check below refuses it by name (review of F3-CAPTURE, N1).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_served(
        cfg: &DriveConfig,
        engine: Engine,
        identity: Identity,
        reg: RegSide,
        backend: Backend,
        env: &ForwardEnv,
        kernels: Option<StepKernels>,
        lane: Option<DraftLane>,
        served: ServedDepth,
    ) -> Result<Pipeline, OmError> {
        check_config(cfg)?;
        if let Some(l) = &lane {
            l.check()?;
            // Acting would choose between lengths, and more than one is no
            // lossless set on MLX; lane N chooses its own.
            if reg.mode() == Mode::Acting && (l.is_counted() || backend != Backend::Reference) {
                return Err(refuse(
                    "drive.lane",
                    "an acting regulator does not choose lengths for the counted lane, nor on the MLX executor",
                    format!("executor={}, lane={:?}", backend.name(), l.source),
                ));
            }
            if let (DraftSource::Counted(c), Backend::Mlx) = (&l.source, backend) {
                if let Some(p) = c.prices.iter().find(|p| !MLX_DRAFTS.contains(&p.length)) {
                    return Err(refuse(
                        "drive.lane",
                        "a priced length is none the MLX executor verifies in one pass",
                        format!("length={}, verified={MLX_DRAFTS:?}", p.length),
                    ));
                }
            }
            if l.pools().is_some() && reg.mode() == Mode::Off {
                return Err(refuse(
                    "drive.lane",
                    "the draft pools need the regulator, which is off",
                    format!("lane={:?}", l.source),
                ));
            }
            let need = cfg.sched.max_running.saturating_mul(2);
            if cfg.regulator.max_entries() < need {
                return Err(refuse(
                    "drive.lane",
                    "the regulator's max_entries cannot hold the pooled key and the lane key of every running sequence",
                    format!(
                        "max_entries={}, max_running={}, need={need}",
                        cfg.regulator.max_entries(),
                        cfg.sched.max_running
                    ),
                ));
            }
            let l_base = cfg.regulator.bases().l_base();
            if l_base < MAX_DRAFTS {
                return Err(refuse(
                    "drive.lane",
                    "the lane's draft length is under the regulator's throttle, whose base draft cap is below the lane's longest draft; build the policy with lane_regulator_policy",
                    format!("l_base={l_base}, max_drafts={MAX_DRAFTS}"),
                ));
            }
        }
        let (mut engine, mut lane, mut served) = (engine, lane, served);
        let mut activation = cfg.activation.clone();
        if lane.as_ref().is_some_and(DraftLane::is_counted) {
            engine.set_tops(true)?;
        }
        let at_open = match &lane {
            Some(l) => match l.source {
                DraftSource::CountedAtOpen(dear) => Some(dear),
                _ => None,
            },
            None => None,
        };
        // Without the lane the run could hold two steps in flight, and the
        // engine was made for one; without an activation nothing would say
        // at which prices the run was made.
        if at_open.is_some() && (served_depth(cfg, false)?.depth != 1 || activation.is_none()) {
            return Err(refuse(
                "drive.lane",
                "the counted lane measures its prices with one step in flight and an activation to state them in",
                format!(
                    "pipeline_depth={}, activation={}",
                    cfg.pipeline_depth,
                    activation.is_some()
                ),
            ));
        }
        if served.depth > 1 {
            // Two steps in flight: the recorder cannot read a step's pages
            // live (the next step may already be writing them), so the engine
            // copies what each step wrote as it finishes (packet ASYNC-1).
            // Never for a configuration that cannot plan a step ahead
            // (packet F3-CAPTURE): it runs one step in flight.
            engine.set_capture(true)?;
        }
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
        if let Some(dear) = at_open {
            let pages: Vec<PageId> = pages.iter().map(page_id).collect();
            let slots: Vec<SnapshotId> = snaps.iter().map(snap_id).collect();
            let (counted, why) =
                price::measure(&mut engine, &pages, &slots, cfg.sched.page_tokens, dear)?;
            engine.set_tops(counted.is_some())?;
            lane = counted.map(|c| DraftLane {
                source: DraftSource::Counted(c),
                ..DraftLane::counted_at_open()
            });
            served = served_depth(cfg, lane.is_some())?;
            let said = lane.as_ref().map_or(NO_LANE.to_owned(), DraftLane::stated);
            activation = activation
                .map(|a| a.with(ActivationEntry::new(STATED, said, why)))
                .transpose()?;
        }
        let mode = reg.mode();
        let prep = forward_prep(&identity, env);
        let lane_state = lane
            .clone()
            .map(|l| LaneState::new(l, identity.digest(), reg.policy_digest()))
            .transpose()?;
        let lane_key = lane_state.as_ref().map(|l| l.key);
        let shared = Rc::new(RefCell::new(Shared {
            reg,
            know: match cfg.length_history {
                LengthHistory::Withheld => Knowledge::new(),
                LengthHistory::InRun => Knowledge::new().with_history(),
            }
            .with_pool(cfg.sched.page_count, cfg.sched.page_tokens),
            fault: None,
            backend,
            lane: lane_state,
        }));
        let regulated = RegulatedPolicy::over(
            Rc::clone(&shared),
            mode,
            match cfg.sched_policy {
                SchedPolicy::FcfsLazyLru => Inner::Lru,
                SchedPolicy::FcfsReuse => Inner::Reuse,
                SchedPolicy::FcfsLane
                | SchedPolicy::FcfsLaneWidth
                | SchedPolicy::FcfsLaneWidthV3 => Inner::Lane,
            },
        );
        let mut policy: Box<dyn om_sched::Policy> = match lane {
            Some(l) => Box::new(DraftingPolicy::new(regulated, Rc::clone(&shared), l)),
            None => Box::new(regulated),
        };
        if let Some(rule) = cfg.sched_policy.width_rule() {
            // Packet SC-4: the width point over the whole of the above.
            policy = Box::new(crate::width::WidthPolicy::over(
                policy,
                &cfg.regulator,
                cfg.sched.max_running,
                Rc::clone(&shared),
                cfg.width_seeds.as_ref(),
                rule,
            )?);
        }
        let (core, applied) = SchedulerCore::open(cfg.sched.clone(), pages, snaps, policy)?;
        if core.never_ahead() != served.no_ahead {
            return Err(refuse(
                "drive.open",
                "the depth served was decided on another reason than the scheduler's",
                format!(
                    "served={:?}, scheduler={:?}",
                    served.no_ahead,
                    core.never_ahead()
                ),
            ));
        }
        let mut p = Pipeline {
            core,
            shared,
            engine,
            terminal_guard: None,
            step_cost: cfg.step_cost.clone(),
            width_seeds: cfg.width_seeds.clone(),
            activation,
            rec: Recorder::new(identity, cfg.sched.page_tokens, cfg.ms_per_tick, kernels)?,
            inputs: InputLog::new(),
            decisions: DecisionLog::new(),
            completions: Vec::new(),
            key: pooled_key(),
            lane_key,
            regulated: BTreeSet::new(),
            forward: ForwardLog::new(mode),
            pending_forward: VecDeque::new(),
            depth: served.depth as usize,
            served,
            submitted: VecDeque::new(),
            relay_src: BTreeMap::new(),
            prep,
            page_tokens: cfg.sched.page_tokens,
            failures: VecDeque::new(),
            failures_lost: 0,
            dead: None,
            restore: None,
            room: None,
            budget: None,
            journal: None,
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
            InputEvent::SubmitTyped { request, .. } => Some(request.clone()),
            _ => None,
        };
        if self.budget.is_none() {
            // Not when the store is attached: a journal starts at the Open.
            if let Err(e) = self.measure_disk() {
                self.kill(&e.to_string());
                return Err(e);
            }
        }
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
        // Before the pages of an attempt that ends are moved or given away.
        for d in &applied.decisions {
            if let Decision::Preempted { victim: id, .. } | Decision::Finished { request: id, .. } =
                &d.body().decision
            {
                self.rec.ending(&mut self.engine, *id)?;
            }
        }
        if !applied.io.is_empty() {
            self.do_io(&applied.io)?;
        }
        if let Some(f) = self.core.fault() {
            // The index's own text, when it gave one (review B1-DAG F4).
            let cause = self
                .core
                .fault_cause()
                .map(|c| format!(", cause=\"{c}\""))
                .unwrap_or_default();
            return Err(refuse(
                "drive.apply",
                "the scheduler latched a fault",
                format!("fault=\"{f}\"{cause}"),
            ));
        }
        let now = self.core.now();
        if let (Some(req), Output::Queued) = (&submitted, &applied.output) {
            self.rec.submitted(req);
            self.shared.borrow_mut().know.queued(
                req.id,
                req.prompt.len() as u32,
                req.max_new_tokens,
            );
        }
        for d in &applied.decisions {
            match &d.body().decision {
                Decision::Admitted { request, .. } => {
                    self.rec.admitted(*request, now)?;
                    let mut keys = vec![self.key];
                    keys.extend(self.lane_key);
                    keys.sort();
                    self.shared
                        .borrow_mut()
                        .reg
                        .event(|r| r.admit(SeqId(*request), &keys))?;
                    self.regulated.insert(*request);
                    self.shared.borrow_mut().know.running.insert(*request);
                }
                Decision::Preempted { victim, .. } => {
                    self.shared.borrow_mut().know.running.remove(victim);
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
            {
                let mut sh = self.shared.borrow_mut();
                sh.know.finished(&c.reason, c.tokens.len() as u32);
                sh.know.ended(c.id);
            }
            self.completions.push(c);
        }
        Ok(applied.output)
    }

    /// Stage OFF. Opens the store evicted checkpoints are spilled to and
    /// restored from. Needed before the first step of a run whose scheduler
    /// has `spill_snapshots` on; refused on any other.
    pub fn attach_restore_points(&mut self, dir: &std::path::Path) -> Result<(), OmError> {
        if !self.core.config().spill_snapshots {
            return Err(refuse(
                "drive.restore",
                "restore points are attached to a run whose scheduler does not spill",
                "spill_snapshots=false",
            ));
        }
        self.restore = Some(crate::restore::RestoreStore::open(dir)?);
        self.room = Some(Box::new(crate::restore::free_bytes));
        Ok(())
    }

    /// Packet MEM-2. Replaces the measure of the disk's room; None measures
    /// nothing, for a replay.
    pub(crate) fn set_room(&mut self, room: Option<crate::restore::Room>) {
        self.room = room;
    }

    /// Packet MEM-2. Measures what the folder of restore points may hold and
    /// tells the scheduler: at first, when it fell, and when it rose after a
    /// file was dropped for the last one.
    fn measure_disk(&mut self) -> Result<(), OmError> {
        let (Some(room), Some(store)) = (self.room.as_mut(), self.restore.as_ref()) else {
            return Ok(());
        };
        let caps = self.engine.caps();
        let (page_bytes, snapshot_bytes) = (caps.page_bytes, caps.snapshot_bytes);
        let free = room(store.dir())?;
        let bytes = crate::restore::half_of_the_room(
            store.held_bytes(),
            store.index_bytes()?,
            free,
            page_bytes.saturating_add(snapshot_bytes),
        );
        let dropped = store.stats.dropped;
        // What waits for the writer is held and still counts as free, so the
        // room reads too large by up to half of it: a fall is real, a rise
        // waits until all is written.
        let news = match self.budget {
            None => true,
            Some((had, at)) => {
                bytes < had || (bytes > had && dropped > at && store.unwritten_bytes() == 0)
            }
        };
        if !news {
            return Ok(());
        }
        let applied = self.core.apply(InputEvent::DiskBudget {
            bytes,
            page_bytes,
            snapshot_bytes,
        });
        self.keep(&applied)?;
        if !matches!(applied.output, Output::DiskBudget) {
            return Err(refuse(
                "drive.apply",
                "the scheduler did not take the disk budget",
                format!("output={:?}", applied.output),
            ));
        }
        self.budget = Some((bytes, dropped));
        self.drop_files(&applied.io)
    }

    /// The scheduler's answer to a confirm or a budget: files to delete.
    fn drop_files(&mut self, io: &[om_sched::types::IoAction]) -> Result<(), OmError> {
        for a in io {
            match (a, self.restore.as_mut()) {
                (om_sched::types::IoAction::DropSpilled { hash, file }, Some(store)) => {
                    store.remove((*file).into(), hash)?;
                }
                _ => {
                    return Err(refuse(
                        "drive.apply",
                        "the scheduler asked for more than deletes where only deletes can follow",
                        format!("action={a:?}"),
                    ));
                }
            }
        }
        Ok(())
    }

    pub(crate) fn handoff_ns(&self) -> u64 {
        self.rec.handoff_ns
    }

    /// Attribute only whole, homogeneous decode steps. A mixed pass has no
    /// separate timers for its component shapes.
    pub(crate) fn decode_shape(&self, plan: &StepPlan) -> Option<crate::hypercore::Shape> {
        use om_engine_ir::kernel::ContextOctave;
        let width = u32::try_from(plan.seqs().len()).ok()?;
        if width > 8 {
            return None;
        }
        let context = plan.seqs().first()?.context_len.checked_add(1)?;
        for s in plan.seqs() {
            if s.draft_count != 0
                || s.embed_count != 0
                || s.context_len == 0
                || ContextOctave::of(s.context_len.checked_add(1)?) != ContextOctave::of(context)
                || !self
                    .rec
                    .is_decode_step(s.seq_id, s.context_len, s.query_len)
                    .ok()?
            {
                return None;
            }
        }
        Some(crate::hypercore::Shape { width, context })
    }

    /// The digest of the identity the run is opened under.
    pub(crate) fn identity_digest(&self) -> om_ir::digest::Digest32 {
        self.rec.identity_digest()
    }

    /// Packet WAL-1. Starts writing the run into `dir` as it goes (see
    /// [`crate::journal`]): creates the files with their headers and takes
    /// the first checkpoint, of the logs as they stand (the Open). Refused
    /// after the first step, a second time, or on a directory that is not
    /// empty.
    pub fn attach_journal(
        &mut self,
        dir: &std::path::Path,
        ms_per_tick: u32,
    ) -> Result<(), OmError> {
        if self.journal.is_some() {
            return Err(refuse("drive.journal", "the run already has a journal", ""));
        }
        if self.inputs.len() != 1 {
            return Err(refuse(
                "drive.journal",
                "a journal is attached before anything but the Open is applied",
                format!("inputs={}", self.inputs.len()),
            ));
        }
        let regulator = self.regulator_log()?.ok_or_else(|| {
            refuse(
                "drive.journal",
                "a replay has no live regulator log to write",
                "",
            )
        })?;
        let core = self.rec.log()?;
        let headers = [
            InputLog::encode_header(),
            DecisionLog::encode_header(),
            core.encode_header(),
            regulator.encode_header(),
            self.forward.encode_header(),
        ];
        let mut extra = Vec::new();
        if let Some(seeds) = &self.width_seeds {
            extra.push((crate::run::FILE_WIDTH_SEEDS, seeds.encode()));
        }
        if let Some(a) = &self.activation {
            extra.push((crate::run::FILE_ACTIVATION, a.encode()));
        }
        let journal = Journal::create(dir, headers, &extra)?;
        self.journal = Some(Arc::new(Mutex::new(journal)));
        self.checkpoint(ms_per_tick)?;
        self.rec.sync()
    }

    /// Packet WAL-1. Hands the writer the frames gained since the last
    /// checkpoint and queues a checkpoint behind them. The logs keep none of
    /// them (packet MEM-5). Nothing without a journal.
    pub fn checkpoint(&mut self, ms_per_tick: u32) -> Result<(), OmError> {
        let Some(journal) = &self.journal else {
            return Ok(());
        };
        let mut shared = self.shared.borrow_mut();
        let RegSide::Live { log: reg, .. } = &mut shared.reg else {
            return Err(refuse(
                "drive.journal",
                "a replay has no live regulator log to write",
                "",
            ));
        };
        let parts = CheckpointParts {
            tails: [
                self.inputs.take_frames(),
                self.decisions.take_frames(),
                reg.take_frames(),
                self.forward.take_frames(),
            ],
            counts: [
                self.inputs.len() as u64,
                self.decisions.len() as u64,
                reg.len() as u64,
                self.forward.len() as u64,
            ],
            heads: [
                self.inputs.head(),
                self.decisions.head(),
                reg.head(),
                self.forward.head(),
            ],
            sched_policy: self.core.policy_digest(),
            regulator_policy: om_regulator::policy_digest(reg.policy()),
            regulator_mode: reg.policy().mode(),
            ms_per_tick,
            activation: self.activation.as_ref().map(Activation::digest),
        };
        drop(shared);
        self.rec.checkpoint(parts, Arc::clone(journal))
    }

    /// Refuses a pipeline stopped by a fault: its logs are not a run to close.
    pub(crate) fn alive_for_finish(&self) -> Result<(), OmError> {
        if let Some(why) = &self.dead {
            return Err(refuse(
                "drive.finish",
                "the driver stopped after a fault",
                format!("fault=\"{why}\""),
            ));
        }
        Ok(())
    }

    /// Packet WAL-1. The journal, when one is attached.
    pub(crate) fn journal(&self) -> Option<Arc<Mutex<Journal>>> {
        self.journal.clone()
    }

    /// Packet WAL-1. Waits for every checkpoint queued so far to be on disk.
    pub fn sync_journal(&self) -> Result<(), OmError> {
        self.rec.sync()
    }

    /// Stage OFF. The store, when one is attached.
    pub fn restore_points(&self) -> Option<&crate::restore::RestoreStore> {
        self.restore.as_ref()
    }

    #[cfg(any(test, feature = "test-seam"))]
    pub(crate) fn flush_restore_points(&mut self) -> Result<(), OmError> {
        self.restore.as_mut().map_or(Ok(()), |s| s.flush())
    }

    /// Waits until every restore point is written and ends their writer; the
    /// first write that failed is returned.
    pub(crate) fn close_restore_points(&mut self) -> Result<(), OmError> {
        self.restore.as_mut().map_or(Ok(()), |s| s.close())
    }

    /// The scheduler's copy work for one input, in the order it was
    /// asked: before any step that input planned is submitted, because a
    /// spilled slot is free from that input on and a restored one is a
    /// planned step's state. A spill the store took is confirmed to the
    /// scheduler (`InputEvent::Spilled`) at once, before its file is written:
    /// the store gives the bytes back from then on, so the logs hold the
    /// confirmation right after the input that asked for it, whatever the
    /// disk's speed.
    fn do_io(&mut self, io: &[om_sched::types::IoAction]) -> Result<(), OmError> {
        use crate::restore::Kind;
        use om_sched::types::IoAction;
        let mut confirmed: Vec<(Kind, [u8; 32])> = Vec::new();
        for a in io {
            let Some(store) = self.restore.as_mut() else {
                return Err(refuse(
                    "drive.apply",
                    "the scheduler spills checkpoints and no restore store is attached",
                    "attach_restore_points was not called",
                ));
            };
            let started = std::time::Instant::now();
            let (spill, kind) = match a {
                IoAction::SpillSnapshot { hash, snap } => {
                    let bytes = self.engine.read_snapshot(snap_id(snap))?;
                    store.spill(hash, bytes)?;
                    confirmed.push((Kind::Snapshot, *hash));
                    (true, Kind::Snapshot)
                }
                IoAction::RestoreSnapshot { hash, snap } => {
                    let len = self.engine.caps().snapshot_bytes as usize;
                    let bytes = store.restore(hash, len)?;
                    self.engine.write_snapshot(snap_id(snap), &bytes)?;
                    (false, Kind::Snapshot)
                }
                // Revision 3 (page runs): an evicted page goes out as the
                // pool's own bytes, and comes back into a fresh page.
                IoAction::SpillPage { hash, page } => {
                    let bytes = self.engine.read_page(page_id(page))?;
                    store.spill_page(hash, bytes)?;
                    confirmed.push((Kind::Page, *hash));
                    (true, Kind::Page)
                }
                IoAction::RestorePage { hash, page } => {
                    let len = self.engine.caps().page_bytes as usize;
                    let bytes = store.restore_page(hash, len)?;
                    self.engine.write_page(page_id(page), &bytes)?;
                    (false, Kind::Page)
                }
                IoAction::DropSpilled { hash, file } => {
                    store.remove((*file).into(), hash)?;
                    continue;
                }
            };
            // Measurement only (PR-OFF-1, H-OFF-2): never part of the record.
            let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            store.note_time(crate::restore::IoTime { spill, kind, nanos });
        }
        let spilled = !confirmed.is_empty();
        for (kind, hash) in confirmed {
            let applied = match kind {
                Kind::Snapshot => self.core.apply(InputEvent::Spilled { hash }),
                Kind::Page => self.core.apply(InputEvent::PageSpilled { hash }),
            };
            self.keep(&applied)?;
            let ok = match kind {
                Kind::Snapshot => matches!(applied.output, Output::Spilled),
                Kind::Page => matches!(applied.output, Output::PageSpilled),
            };
            if !ok {
                return Err(refuse(
                    "drive.apply",
                    "the scheduler did not take a spill it asked for",
                    format!("output={:?}", applied.output),
                ));
            }
            self.drop_files(&applied.io)?;
        }
        if spilled {
            self.measure_disk()?;
        }
        if let Some(store) = self.restore.as_mut() {
            store.settled();
        }
        Ok(())
    }

    /// A request gave up its pages: it ended, for whatever cause, or it was
    /// preempted. The engine is told before the next plan can reuse them.
    fn release(&mut self, request: u64) -> Result<(), OmError> {
        self.engine.end_sequence(request)?;
        if let Some(lane) = self.shared.borrow_mut().lane.as_mut() {
            lane.forget(request);
        }
        if self.regulated.remove(&request) {
            self.shared
                .borrow_mut()
                .reg
                .event(|r| r.release(SeqId(request)))?;
        }
        Ok(())
    }

    fn prepare_forward(&mut self, plan: &StepPlan) -> Result<(), OmError> {
        if self.pending_forward.len() >= self.depth
            || self
                .pending_forward
                .iter()
                .any(|(id, _)| *id == plan.plan_id())
        {
            return Err(refuse(
                "drive.forward",
                "a step's forward decision was not recorded",
                format!(
                    "plan_id={}, pending={:?}",
                    plan.plan_id(),
                    self.pending_forward
                        .iter()
                        .map(|(id, _)| *id)
                        .collect::<Vec<_>>()
                ),
            ));
        }
        let records = self.build_forward(plan)?;
        self.pending_forward.push_back((plan.plan_id(), records));
        Ok(())
    }

    fn commit_forward(&mut self, plan: &StepPlan) -> Result<(), OmError> {
        if self.pending_forward.is_empty() {
            self.prepare_forward(plan)?;
        }
        let records = match self.pending_forward.pop_front() {
            Some((id, records)) if id == plan.plan_id() => records,
            other => {
                return Err(refuse(
                    "drive.forward",
                    "a step's forward decision is missing",
                    format!(
                        "plan_id={}, next_pending={:?}",
                        plan.plan_id(),
                        other.map(|(id, _)| id)
                    ),
                ))
            }
        };
        for record in records {
            self.forward.push(record)?;
        }
        Ok(())
    }

    fn build_forward(&mut self, plan: &StepPlan) -> Result<Vec<ForwardRecord>, OmError> {
        if self.forward.mode() == Mode::Off {
            return Ok(Vec::new());
        }
        let mode = self.forward.mode();
        let page_tokens = self.page_tokens;
        let mut out = Vec::with_capacity(plan.seqs().len());
        for index in 0..plan.seqs().len() {
            let seq = &plan.seqs()[index];
            let seq_id = seq.seq_id;
            let context = seq.context_len;
            let is_decode = self.rec.is_decode_step(seq_id, context, seq.query_len)?;
            let choice = if !is_decode {
                prefill_choice()
            } else {
                match self.enumerate(plan, index)? {
                    EnumOutcome::Refused { hole, cause } => refused_enumeration(hole, cause),
                    EnumOutcome::Offered { actions } => {
                        let mut shared = self.shared.borrow_mut();
                        let crate::policy::Shared {
                            reg, know, backend, ..
                        } = &mut *shared;
                        speculation_choice(
                            mode,
                            *backend,
                            reg,
                            know,
                            seq_id,
                            context,
                            page_tokens,
                            &actions,
                        )?
                    }
                }
            };
            let record = ForwardRecord {
                plan_id: plan.plan_id(),
                seq_id,
                class: choice.class,
                enumerated: choice.enumerated,
                option_count: choice.option_count,
                option_digest: choice.option_digest,
                regulator_answer: choice.regulator_answer,
                taken_answer: choice.taken_answer,
                hole: choice.hole,
                cause: choice.cause,
            };
            // Refuse here, before the engine runs, a cause the log cannot
            // hold unchanged; `ForwardLog::push` refuses it again.
            check_record(&record)?;
            out.push(record);
        }
        Ok(out)
    }

    /// Asks [`speculation_options`]. Purpose is verify, which binds only
    /// oracle entries; the served kernels are bound at attach, not here.
    ///
    /// A verify step (drafts, packet B1-LANE) is not enumerated: the draft
    /// lane chose its drafts on its own regulator key before the step was
    /// planned, so the step is the one action `Speculate { draft_len: D }`
    /// and there is nothing left to offer. Its pass is the verify pass of
    /// `query_len + D` rows, and the band asked is that pass's, the band the
    /// recorder names for the step ([`alone_band`]; review B1-LANE F5), not
    /// the band of a one-row decode. An operation with no variant in it is
    /// refused naming that band, as a decode step's is.
    fn enumerate(&self, plan: &StepPlan, index: usize) -> Result<EnumOutcome, OmError> {
        let substrate = match &self.prep.substrate {
            Ok(s) => s,
            Err(e) => {
                return Ok(EnumOutcome::Refused {
                    hole: hole_of(e),
                    cause: e.to_string(),
                })
            }
        };
        let accelerator = match &self.prep.accelerator {
            Ok(a) => a.as_ref(),
            Err(e) => {
                return Ok(EnumOutcome::Refused {
                    hole: hole_of(e),
                    cause: e.to_string(),
                })
            }
        };
        let needs = match &self.prep.needs {
            Ok(list) => list.as_slice(),
            Err((hole, cause)) => {
                return Ok(EnumOutcome::Refused {
                    hole: *hole,
                    cause: cause.clone(),
                })
            }
        };
        let machine = Machine {
            substrate,
            accelerator,
        };
        let seq = &plan.seqs()[index];
        if seq.draft_count > 0 {
            let draft_len = u8::try_from(seq.draft_count)
                .ok()
                .filter(|d| *d <= MAX_DRAFTS)
                .ok_or_else(|| {
                    refuse(
                        "drive.forward",
                        "a verify step carries more drafts than a plan action holds",
                        format!(
                            "plan_id={}, seq={}, drafts={}, max={MAX_DRAFTS}",
                            plan.plan_id(),
                            seq.seq_id,
                            seq.draft_count
                        ),
                    )
                })?;
            let band = alone_band(
                plan.plan_id(),
                seq.seq_id,
                Phase::Decode,
                seq.query_len,
                seq,
            )?;
            return Ok(
                match bind(&self.prep.registry, &machine, needs, Purpose::Verify, band) {
                    Ok(_) => EnumOutcome::Offered {
                        actions: vec![PlanAction::Speculate {
                            draft_len,
                            lanes: 0,
                        }],
                    },
                    Err(missing) => EnumOutcome::Refused {
                        hole: Some(missing.hole()),
                        cause: missing.to_string(),
                    },
                },
            );
        }
        let pass = pass_of(plan, index)?;
        match speculation_options(
            &self.prep.registry,
            &machine,
            needs,
            &pass,
            &draft_candidates(),
        ) {
            Ok(options) => Ok(EnumOutcome::Offered {
                actions: options.actions(),
            }),
            Err(refusal) => Ok(EnumOutcome::Refused {
                hole: refusal.hole(),
                cause: refusal.to_string(),
            }),
        }
    }

    /// A replay digests states as the recorded core log did, whatever new
    /// logs use. Refused once a request has begun.
    pub(crate) fn record_states_as(&mut self, states: StateScheme) -> Result<(), OmError> {
        self.rec.record_states_as(states)
    }

    /// [`Pipeline::submit`] then [`Pipeline::finish`]: runs `plan` and
    /// derives the scheduler's result, recording nothing yet. Refused by
    /// `finish` while an earlier step is in flight. The test seam's
    /// fault-injected runs use it.
    #[cfg(feature = "test-seam")]
    pub fn execute(&mut self, plan: &StepPlan) -> Result<Executed, OmError> {
        self.submit(plan)?;
        let (_, executed) = self.finish(plan.plan_id())?;
        Ok(executed)
    }

    /// Packet F3-CAPTURE. The depth asked, the depth served, and why.
    pub fn served(&self) -> ServedDepth {
        self.served
    }

    /// What the run runs under, with what opening measured.
    pub fn activation(&self) -> Option<&Activation> {
        self.activation.as_ref()
    }

    /// Steps submitted and not finished.
    pub fn in_flight(&self) -> usize {
        self.submitted.len()
    }

    /// Packet ASYNC-1. Hands `plan` to the engine and returns at once. The
    /// forward decision is made here, before the engine runs; at depth 1 the
    /// context pages are read here too. A plan the mapping or the engine
    /// refuses whole is kept as refused and answered by `finish`.
    pub fn submit(&mut self, plan: &StepPlan) -> Result<(), OmError> {
        self.alive()?;
        if self.submitted.len() >= self.depth {
            return Err(refuse(
                "drive.submit",
                "a plan was submitted with the pipeline full",
                format!(
                    "plan_id={}, depth={}, in_flight={}",
                    plan.plan_id(),
                    self.depth,
                    self.submitted.len()
                ),
            ));
        }
        if plan.has_relay() && self.depth < 2 {
            return Err(refuse(
                "drive.submit",
                "a plan with relays at pipeline depth 1",
                format!("plan_id={}", plan.plan_id()),
            ));
        }
        // Acting on a set with an option outside the lossless sets refuses
        // here, before the engine runs. The records themselves are written
        // in `conclude`.
        self.prepare_forward(plan)?;
        let planned = self
            .shared
            .borrow()
            .lane
            .as_ref()
            .and_then(|l| l.planned.clone());
        let admitted = planned.as_ref().map(|p| map::AdmittedDrafts {
            seq_id: p.seq,
            tokens: &p.tokens,
        });
        let (eplan, drafts) = match map::engine_plan_with_drafts(plan, admitted) {
            Ok(p) => p,
            Err(e) => {
                self.submitted.push_back(Submitted {
                    plan: plan.clone(),
                    state: SubState::Refused {
                        status: RT_UNSUPPORTED,
                        text: e.to_string(),
                    },
                });
                return Ok(());
            }
        };
        let relay = map::relay_ids(plan);
        // At depth 1 the context pages are read before the step. A page the
        // engine no longer knows cannot be read; the engine is still asked,
        // so that the refusal that ends the plan's sequences is its own
        // typed status and not a guess. If it accepts a plan whose pages
        // could not be read, the recorder cannot write the step and the
        // contract is broken.
        let pre = (self.depth == 1).then(|| self.rec.before(&mut self.engine, plan));
        // Lane N wants drafts next: no plain step is queued behind this one.
        // It drafts for a sequence that runs alone, so only such a step is
        // ranked: ranking costs each of several a part of every step
        // (packet DRAFT-ON, `evidence/metal4/draft-on/run2.txt`).
        let asks = self
            .shared
            .borrow_mut()
            .lane
            .as_mut()
            .map(|l| (std::mem::take(&mut l.hold), l.is_counted()));
        if let Some((hold, counted)) = asks {
            self.engine.hold_ahead(hold)?;
            self.engine.set_tops(counted && plan.seqs().len() == 1)?;
        }
        // A held graph is consumed as a whole. If one row must leave,
        // consume the current graph but do not build its unusable successor.
        if let Some(installed) = &mut self.terminal_guard {
            let sh = self.shared.borrow();
            let hold = plan
                .seqs()
                .iter()
                .any(|s| sh.know.terminal_query(s.seq_id, s.context_len, s.query_len));
            if hold != *installed {
                self.engine.hold_ahead(hold)?;
                *installed = hold;
            }
        }
        let state = match self.engine.submit(&eplan, &drafts, &relay) {
            Ok(pending) => SubState::Engine { pending, pre },
            Err(f) => match map::classify(&f) {
                map::Failed::Step { status, text } => SubState::Refused {
                    status,
                    text: match pre {
                        Some(Err(e)) => format!("{text}; context pages unreadable: {e}"),
                        _ => text,
                    },
                },
                map::Failed::Contract { text } => {
                    return Err(refuse(
                        "drive.engine",
                        "the engine's contract broke",
                        format!("plan_id={}, cause=\"{text}\"", plan.plan_id()),
                    ))
                }
            },
        };
        self.submitted.push_back(Submitted {
            plan: plan.clone(),
            state,
        });
        Ok(())
    }

    /// Packet ASYNC-1. Replay only: keeps `plan` as refused with the logged
    /// status, without the engine, after making its forward decision where
    /// the live run made it (at submit).
    pub fn submit_as_failed(&mut self, plan: &StepPlan, status: i32) -> Result<(), OmError> {
        self.alive()?;
        self.prepare_forward(plan)?;
        self.submitted.push_back(Submitted {
            plan: plan.clone(),
            state: SubState::Refused {
                status,
                text: "as logged".to_string(),
            },
        });
        Ok(())
    }

    /// Packet ASYNC-1. Waits for the oldest step, which must be `plan_id`.
    /// Returns the plan as the engine ran it (relays resolved) and what it
    /// produced; nothing is recorded yet.
    pub fn finish(&mut self, plan_id: u64) -> Result<(StepPlan, Executed), OmError> {
        self.alive()?;
        let front = self.submitted.front().map(|s| s.plan.plan_id());
        if front != Some(plan_id) {
            return Err(refuse(
                "drive.finish_step",
                "the step finished is not the oldest in flight",
                format!("plan_id={plan_id}, oldest={front:?}"),
            ));
        }
        let Some(sub) = self.submitted.pop_front() else {
            return Err(refuse("drive.finish_step", "no step in flight", ""));
        };
        let (pending, pre) = match sub.state {
            SubState::Refused { status, text } => {
                // The step did not run, so its rows are no relay's source:
                // the engine fails a relay whose source position does not
                // match, and the plan recorded keeps its placeholder.
                self.relay_src.clear();
                return Ok((sub.plan, Executed::Failed { status, text }));
            }
            SubState::Engine { pending, pre } => (pending, pre),
        };
        let report = match self.engine.collect(pending) {
            Ok(r) => r,
            Err(f) => {
                // The engine's relay source after a collection it refused is
                // not known here: no later relay is trusted.
                self.relay_src.clear();
                return match map::classify(&f) {
                    map::Failed::Step { status, text } => {
                        Ok((sub.plan, Executed::Failed { status, text }))
                    }
                    map::Failed::Contract { text } => Err(refuse(
                        "drive.engine",
                        "the engine's contract broke",
                        format!("plan_id={plan_id}, cause=\"{text}\""),
                    )),
                };
            }
        };
        // A relay the host could not resolve has no source the engine could
        // have used either; an answer OK for it is a broken contract (review
        // finding 4, `evidence/review/async-depth2-R15.txt`).
        for (i, (s, got)) in sub.plan.seqs().iter().zip(&report.seqs).enumerate() {
            if sub.plan.is_relay(i)
                && got.status == RT_OK
                && !self.relay_src.contains_key(&s.seq_id)
            {
                return Err(refuse(
                    "drive.engine",
                    "the engine ran a relay that had no source step",
                    format!("plan_id={plan_id}, seq_id={}", s.seq_id),
                ));
            }
        }
        let plan = if sub.plan.has_relay() {
            sub.plan.resolve_relays(&self.relay_src)
        } else {
            sub.plan
        };
        self.relay_src = plan
            .seqs()
            .iter()
            .zip(&report.seqs)
            .filter(|(_, got)| got.status == RT_OK)
            .filter_map(|(s, got)| got.tokens.last().map(|&t| (s.seq_id, t)))
            .collect();
        let pre = match pre {
            Some(p) => p,
            None => self.rec.before_captured(&plan),
        }
        .map_err(|e| {
            refuse(
                "drive.engine",
                "the engine ran a plan whose context pages could not be read",
                format!("plan_id={plan_id}, cause=\"{e}\""),
            )
        })?;
        let mut result = map::step_result(&plan, &report)?;
        if let crate::config::StepCost::Table(t) = &self.step_cost {
            // Packet SC-4: the stated table's cost for a step of this many
            // rows, logged as the step's cost.
            result.encode_ns = plan
                .seqs()
                .len()
                .checked_sub(1)
                .and_then(|i| t.get(i).copied())
                .unwrap_or(0);
        }
        Ok((
            plan,
            Executed::Report {
                report: Box::new(report),
                result,
                pre,
            },
        ))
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
        self.commit_forward(plan)?;
        let key = self.key;
        let planned = self
            .shared
            .borrow_mut()
            .lane
            .as_mut()
            .and_then(|l| l.planned.take());
        let drafted = planned.as_ref().map_or(0, |p| p.tokens.len());
        match executed {
            Executed::Failed { status, text } => {
                if let Some(l) = self.shared.borrow_mut().lane.as_mut() {
                    l.learn(drafted, &[]);
                }
                self.keep_failure(plan.plan_id(), status, text);
                for s in plan.seqs() {
                    self.rec.failed(s.seq_id);
                    self.shared
                        .borrow_mut()
                        .reg
                        .event(|r| r.skip(SeqId(s.seq_id), key, SkipReason::EngineError))?;
                }
                if let (Some(p), Some(lane)) = (&planned, self.lane_key) {
                    // The admitted drafts were not verified: a failed pass.
                    self.shared
                        .borrow_mut()
                        .reg
                        .event(|r| r.skip(SeqId(p.seq), lane, SkipReason::EngineError))?;
                }
                Ok(Ran::Failed { status })
            }
            Executed::Report {
                report,
                result,
                pre,
            } => {
                // Packet ASYNC-1: a sequence the scheduler marked to finish
                // ran in this step only because it was planned ahead; the
                // scheduler drops its token, so the record does too.
                let dropped: BTreeSet<u64> = plan
                    .seqs()
                    .iter()
                    .map(|s| s.seq_id)
                    .filter(|id| self.core.is_doomed(*id))
                    .collect();
                let produced = self
                    .rec
                    .record(&mut self.engine, plan, &report, pre, &dropped)?;
                if report.status != RT_OK {
                    // A sequence failed inside a step the engine ran: its own
                    // text is kept beside whole-step failures, so a reply that
                    // ends with an engine status can be told why.
                    let text = if report.failure.is_empty() {
                        "the engine gave no text for the failure".to_string()
                    } else {
                        report.failure.clone()
                    };
                    self.keep_failure(plan.plan_id(), report.status, text);
                }
                let receipt = om_ir::digest::Digest32(report.receipt_sha256);
                for (s, got) in plan.seqs().iter().zip(&report.seqs) {
                    let seq = SeqId(s.seq_id);
                    self.shared.borrow_mut().reg.event(|r| {
                        if got.status == RT_OK {
                            // The pooled key drafts nothing (the lane's
                            // drafts are observed on the lane key, below):
                            // drafted is 0 and the regulator writes a Skip
                            // with the typed reason NoDrafts.
                            r.observe_engine(seq, key, 0, 0, receipt)
                        } else {
                            r.skip(seq, key, SkipReason::EngineError)
                        }
                    })?;
                }
                if let (Some(p), Some(lane)) = (&planned, self.lane_key) {
                    self.conclude_lane(plan, &report, p, lane)?;
                }
                let mut sh = self.shared.borrow_mut();
                if let Some(l) = sh.lane.as_mut().filter(|l| l.is_counted()) {
                    l.learn(drafted, &wrote(plan, &report, &produced));
                }
                for (id, token) in &produced {
                    if let Some(l) = sh.lane.as_mut() {
                        l.follow(*id, *token);
                    }
                    sh.settle_chances(*id)?;
                }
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

    /// The draft lane's verify pass: the regulator observes the engine's
    /// counts under the lane's key, and the live tables take the pass.
    fn conclude_lane(
        &mut self,
        plan: &StepPlan,
        report: &StepReport,
        p: &crate::lane::Planned,
        lane: ProposerKey,
    ) -> Result<(), OmError> {
        let at = plan.seqs().iter().position(|s| s.seq_id == p.seq);
        let (Some(i), true) = (at, plan.seqs().len() == 1) else {
            return Err(refuse(
                "drive.lane",
                "the step with the lane's admitted drafts is not a plan of that one sequence",
                format!(
                    "plan_id={}, seq={}, seqs={}",
                    plan.plan_id(),
                    p.seq,
                    plan.seqs().len()
                ),
            ));
        };
        if plan.drafts_of(i) != Some(p.tokens.as_slice()) {
            return Err(refuse(
                "drive.lane",
                "the plan's drafts are not the lane's admitted drafts",
                format!("plan_id={}, seq={}", plan.plan_id(), p.seq),
            ));
        }
        let got = &report.seqs[i];
        let receipt = om_ir::digest::Digest32(report.receipt_sha256);
        let drafted = p.tokens.len() as u32;
        let seq = SeqId(p.seq);
        let mut sh = self.shared.borrow_mut();
        if got.status != RT_OK {
            return sh.reg.event(|r| r.skip(seq, lane, SkipReason::EngineError));
        }
        sh.reg
            .event(|r| r.observe_engine(seq, lane, drafted, got.accepted_drafts, receipt))?;
        if let Some(l) = sh.lane.as_mut() {
            if let (Some(audit), Some(probe)) = (&mut l.audit, &p.challenge) {
                audit.observe(probe, drafted as u8, got.accepted_drafts as u8, &got.tokens)?;
            }
            l.tables.record(
                lane,
                p.prefix_len,
                drafted as u8,
                got.accepted_drafts as u8,
                report.encode_ns,
            );
        }
        Ok(())
    }

    pub(crate) fn enable_recall_audit(&mut self) {
        if let Some(l) = self.shared.borrow_mut().lane.as_mut() {
            if let crate::lane::DraftSource::Recall(r) = &l.config.source {
                l.audit = Some(crate::recall_source::RecallAudit {
                    store: om_ir::digest::Digest32(r.store.digest()),
                    streams: Default::default(),
                    passes: Vec::new(),
                });
            }
        }
    }

    pub(crate) fn take_recall_audit(&mut self) -> Option<crate::recall_source::RecallAudit> {
        self.shared.borrow_mut().lane.as_mut()?.audit.take()
    }

    /// The draft lane's survival and cost tables as the run built them, when
    /// the lane is on.
    pub fn lane_tables(&self) -> Option<LaneTables> {
        self.shared.borrow().lane.as_ref().map(|l| l.tables.clone())
    }

    /// Keeps a failure's text, dropping the oldest past [`MAX_FAILURES_KEPT`]
    /// and counting it.
    fn keep_failure(&mut self, plan_id: u64, status: i32, text: String) {
        if self.failures.len() == MAX_FAILURES_KEPT {
            self.failures.pop_front();
            self.failures_lost += 1;
        }
        self.failures.push_back(StepFailure {
            plan_id,
            status,
            text,
        });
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

    pub(crate) fn forward_log(&self) -> &ForwardLog {
        &self.forward
    }

    /// A copy of the regulator's log so far, when the regulator is live.
    /// Refused once a checkpoint took receipts from it (packet MEM-5).
    pub fn regulator_log(&self) -> Result<Option<RegulatorLog>, OmError> {
        match &self.shared.borrow().reg {
            RegSide::Live { log, .. } => log.whole().cloned().map(Some),
            RegSide::Replay { .. } => Ok(None),
        }
    }

    pub fn core_log(&self) -> Result<CoreLog, OmError> {
        self.rec.log()
    }

    /// Context pages the recorder read and digested, and digests it reused
    /// because the page was not written since (packet B1-REC).
    pub fn page_digest_counts(&self) -> (u64, u64) {
        self.rec.page_digest_counts()
    }

    /// Checks every page digest the recorder reuses against the page's
    /// bytes, refusing a stale one by name (see `Recorder::set_verify_reuse`).
    pub fn set_page_digest_check(&mut self, on: bool) {
        self.rec.set_verify_reuse(on);
    }

    /// Ends the pipeline and hands over the logs. Refuses while a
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
            forward,
            pending_forward,
            dead,
            width_seeds,
            activation,
            ..
        } = self;
        if !pending_forward.is_empty() {
            return Err(refuse(
                "drive.finish",
                "a step's forward decision was not recorded",
                "",
            ));
        }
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
            forward,
            sched_policy,
            width_seeds,
            activation,
        })
    }
}

/// The logs of a run.
pub(crate) struct Logs {
    pub inputs: InputLog,
    pub decisions: DecisionLog,
    pub core: CoreLog,
    pub regulator: RegulatorLog,
    pub forward: ForwardLog,
    pub sched_policy: om_ir::digest::Digest32,
    pub width_seeds: Option<crate::width::WidthSeeds>,
    pub activation: Option<Activation>,
}

/// Result of deriving or supplying a model's kernel needs: either the list
/// of operations or `(hole, cause)` explaining why they could not be read.
pub type ForwardNeeds = Result<Vec<Need>, (Option<HoleId>, String)>;

/// What the forward-pass enumerator reads about the machine, the kernel
/// registry and (optionally) the model's needs. [`ForwardEnv::shipped`]
/// reads the real probes (`om_engine_sys::describe`,
/// `om_engine_sys::describe_accelerator`), `Registry::shipped()`, and derives
/// `needs` from the run's `Identity`.
#[derive(Clone, Debug)]
pub struct ForwardEnv {
    pub registry: Registry<'static>,
    pub substrate: Result<Substrate, OmError>,
    pub accelerator: Result<Option<Accelerator>, OmError>,
    /// `None` derives `needs` from `Identity` (`model_facts` then
    /// `needs`); `Some` supplies the needs or refusal `(hole, cause)` directly.
    pub needs: Option<ForwardNeeds>,
}

impl ForwardEnv {
    /// Probes the current machine and loads the shipped kernel registry.
    /// Any failure of `describe` or `describe_accelerator` (including
    /// `H-ACCEL-01` when no accelerator probe exists) is preserved and
    /// written into the forward record with its cause rather than converted
    /// to `None`.
    pub fn shipped() -> Result<Self, OmError> {
        let registry = Registry::shipped().map_err(|e| {
            refuse(
                "drive.open",
                "the shipped kernel registry is not accepted",
                e,
            )
        })?;
        Ok(Self {
            registry,
            substrate: om_engine_sys::describe(),
            accelerator: om_engine_sys::describe_accelerator(),
            needs: None,
        })
    }
}

/// What the forward enumerator was prepared with for one run. Failures of
/// `describe`, `describe_accelerator` or `model_facts` stay as `Err` with
/// their cause so each decode record reports why enumeration could not run;
/// "not looked" (`H-ACCEL-01`) is never collapsed into "none".
struct ForwardPrep {
    registry: Registry<'static>,
    substrate: Result<Substrate, OmError>,
    accelerator: Result<Option<Accelerator>, OmError>,
    needs: ForwardNeeds,
}

enum EnumOutcome {
    Offered { actions: Vec<PlanAction> },
    Refused { hole: Option<HoleId>, cause: String },
}

fn hole_of(e: &OmError) -> Option<HoleId> {
    match e {
        OmError::Hole { id, .. } => Some(*id),
        _ => None,
    }
}

fn forward_prep(identity: &Identity, env: &ForwardEnv) -> ForwardPrep {
    let needs = match &env.needs {
        Some(supplied) => supplied.clone(),
        None => match model_facts(identity) {
            Ok(facts) => match needs(&facts) {
                Ok(list) => Ok(list),
                Err(refusal) => Err((refusal.hole(), refusal.to_string())),
            },
            Err(e) => Err((hole_of(&e), e.to_string())),
        },
    };
    ForwardPrep {
        registry: env.registry,
        substrate: env.substrate.clone(),
        accelerator: env.accelerator.clone(),
        needs,
    }
}

fn bits_fact(fact: Fact<u32>) -> Fact<F32Bits> {
    match fact {
        Fact::Known(bits) => Fact::Known(F32Bits::from_bits(bits)),
        Fact::Unknown => Fact::Unknown,
        Fact::NotApplicable => Fact::NotApplicable,
    }
}

fn layer_facts(g: &LayerGeometry) -> LayerFacts {
    let position = match g.position {
        Fact::Known(PositionGeometry::None) => Fact::Known(PositionFacts::None),
        Fact::Known(PositionGeometry::Rope {
            kind,
            pairs,
            theta_bits,
            fraction_bits,
        }) => Fact::Known(PositionFacts::Rope(RopeFacts {
            kind,
            fraction: F32Bits::from_bits(fraction_bits),
            pairs: RotaryPairs {
                dims: pairs.dims,
                freq_dims: pairs.freq_dims,
                layout: match pairs.layout {
                    PairLayout::HalfSplit { partner_offset } => {
                        RopeLayout::HalfSplit { partner_offset }
                    }
                    PairLayout::Interleaved => RopeLayout::Interleaved,
                },
            },
            theta: F32Bits::from_bits(theta_bits),
        })),
        Fact::Unknown => Fact::Unknown,
        Fact::NotApplicable => Fact::NotApplicable,
    };
    LayerFacts {
        kind: g.kind,
        ffn: g.ffn,
        kv_heads: g.kv_heads,
        head_dim: g.head_dim,
        window: g.window,
        kv_source: g.kv_source,
        state_elems: g.state_elems,
        q_heads: g.q_heads,
        attn_scale: bits_fact(g.attn_scale),
        position,
        experts: g.experts,
    }
}

/// The model facts the identity's geometry states, so [`needs`] can be asked
/// what the forward pass uses. A field the geometry does not carry is not
/// filled in.
fn model_facts(identity: &Identity) -> Result<ModelFacts, OmError> {
    let parts = identity.record().parts();
    let g = &parts.geometry;
    let hidden_size = match g.hidden_size {
        Fact::Known(h) => h,
        _ => {
            return Err(refuse(
                "drive.forward",
                "the identity does not state hidden_size",
                format!("hidden_size={:?}", g.hidden_size),
            ))
        }
    };
    let dtype = match g.checkpoint_dtype {
        Fact::Known(d) => Some(d),
        Fact::Unknown => None,
        Fact::NotApplicable => {
            return Err(refuse(
                "drive.forward",
                "the identity marks the checkpoint element type not applicable",
                "",
            ))
        }
    };
    Ok(ModelFacts {
        layers: g.layers.iter().map(layer_facts).collect(),
        vocab_size: g.vocab_size,
        dtype,
        hidden_size,
        numerics: ModelNumerics {
            norm_eps: bits_fact(g.norm_eps),
            logit_softcap: g.logit_softcap,
            tied_embeddings: g.tied_embeddings,
            rope_scaling: g.rope_scaling,
            weights: parts.elements.weights,
        },
    })
}

fn draft_candidates() -> Vec<Candidate> {
    (1..=MAX_DRAFTS)
        .map(|draft_len| Candidate {
            draft_len,
            lanes: 0,
        })
        .collect()
}

fn pass_of(plan: &StepPlan, index: usize) -> Result<Pass, OmError> {
    let seqs = plan.seqs();
    let mut other_rows: u32 = 0;
    let mut other_context: u32 = 0;
    for (j, s) in seqs.iter().enumerate() {
        if j == index {
            continue;
        }
        other_rows = other_rows.checked_add(s.query_len).ok_or_else(|| {
            refuse(
                "drive.forward",
                "the other rows of the pass do not fit 32 bits",
                format!("plan_id={}", plan.plan_id()),
            )
        })?;
        let end = s.context_len.checked_add(s.query_len).ok_or_else(|| {
            refuse(
                "drive.forward",
                "another sequence's context after the step does not fit 32 bits",
                format!("plan_id={}, seq={}", plan.plan_id(), s.seq_id),
            )
        })?;
        other_context = other_context.max(end);
    }
    Ok(Pass {
        // The reference executor is the oracle, and verify binds oracle
        // entries only. The served MLX kernels are throughput entries, bound
        // at attach and not here.
        purpose: Purpose::Verify,
        context_tokens: seqs[index].context_len,
        other_rows,
        other_context_tokens: other_context,
    })
}

/// The engine's name for a scheduler snapshot slot.
fn snap_id(s: &SnapRef) -> SnapshotId {
    SnapshotId {
        index: s.index,
        generation: s.generation,
    }
}

/// The engine's name for a scheduler page.
fn page_id(p: &PageRef) -> PageId {
    PageId {
        index: p.index,
        generation: p.generation,
    }
}
