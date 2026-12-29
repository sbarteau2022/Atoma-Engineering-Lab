//! What a run is configured with.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.

use om_engine_ir::model::{Dtype, ModelDescription};
use om_engine_ir::substrate::Backend;
use om_engine_sys::engine::{Math, MlxSettings, StepProgram};
use om_engine_sys::weights::{FileSeen, WeightConventions, WeightsDesc};
use om_ir::q32::Q32_31;
use om_ir::OmError;
use om_regulator::ir::regulator::{
    Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights,
};
use om_sched::types::SchedulerConfig;
use std::path::PathBuf;

/// The engine a run builds: the model, the element type of its page pool, and
/// the executor that runs it. The fingerprint that goes into every engine
/// receipt is the identity's weights digest.
#[derive(Clone, Debug)]
pub struct EngineSpec {
    pub model: ModelDescription,
    /// The pool's element type. The MLX executor chooses its own, so there
    /// this is what the caller expects and a difference is refused.
    pub kv_dtype: Dtype,
    pub executor: Executor,
    /// The kernels the run binds, per band (K-R3): each step receipt then
    /// names the variant of every operation of its band (version 2). `None`
    /// binds none, and every step is written as version 1, as before.
    pub kernels: Option<om_core::KernelBinding>,
    /// The draft lane (packet B1-LANE). `None`, the default of every
    /// caller, plans no drafts; `Some` is the operator's `--draft lookup`,
    /// `--draft recall` or `--draft counted`. On the MLX executor it turns the
    /// passes that verify drafts on.
    pub draft: Option<crate::lane::DraftLane>,
}

/// Which executor runs the steps.
#[derive(Clone, Debug)]
pub enum Executor {
    /// The CPU reference executor. It loads no weights: the identity's
    /// weights digest is the caller's statement of which weights the run
    /// stands for.
    Reference,
    /// The MLX executor over the files of a checkpoint folder. Needs the
    /// `mlx` feature; without it opening the engine is refused by name.
    Mlx(Box<MlxSource>),
}

impl Executor {
    /// The backend that runs the steps: the one whose lossless sets an
    /// acting regulator is held to (`om_regulator::ir::regulator::acting_lossless`).
    pub fn backend(&self) -> Backend {
        match self {
            Executor::Reference => Backend::Reference,
            Executor::Mlx(_) => Backend::Mlx,
        }
    }
}

/// What the MLX executor loads, as `om-discover` read it from the folder.
#[derive(Clone, Debug)]
pub struct MlxSource {
    pub dir: PathBuf,
    /// The files as discovery read them. `om-core` refuses the engine when
    /// one is another file once the engine has loaded its weights.
    pub files: Vec<FileSeen>,
    pub weights: WeightsDesc,
    /// The weight conventions discovery stated, kept apart from `weights`,
    /// which the engine is handed (packet MC-1). `om-core` refuses an engine
    /// whose `weights.conventions` are not these, naming the convention: a
    /// descriptor changed after discovery stops there, by name. The folder is
    /// not read again; JSON is decoded once, at the edge (§3.2).
    pub stated_conventions: WeightConventions,
    /// `om-weights-digest-v1` of the files. It must be the identity's.
    pub weights_digest: [u8; 32],
    /// The known answer the engine must give (`om_core::mlx::MlxCheckpoint`).
    pub kernel_answer: Option<[u8; 32]>,
    pub settings: MlxSettings,
    /// The overlapped step (`Engine::set_overlap`, packet S-7b).
    pub overlap: bool,
    /// The persistent step program (`Engine::set_step_program`, packet
    /// T-S1a). The engine refuses it with `overlap` on.
    pub step_program: StepProgram,
    /// The math of the executor's transcendental ops (`Engine::set_math`,
    /// packet T-S1c).
    pub math: Math,
    /// Whether snapshots stay the step's arrays
    /// (`Engine::set_state_residency`, packet RES).
    pub state_residency: bool,
    /// Most bytes of freed buffers MLX keeps for this engine
    /// (`Engine::set_cache_limit`, packet MEM-1). `None` leaves MLX's
    /// default, which does not bound a process on a shared-memory machine.
    pub cache_limit_bytes: Option<u64>,
}

/// Configuration of a driver.
#[derive(Clone, Debug)]
pub struct DriveConfig {
    /// The scheduler's configuration. [`crate::Driver::open`] builds the
    /// engine's pool from `page_tokens`, `page_count` and `snapshot_count`,
    /// and refuses a `vocab_size` or `has_recurrent` that is not the
    /// engine's; [`crate::Driver::open_with`] does not make that comparison.
    /// `mode` must be `Deterministic`.
    pub sched: SchedulerConfig,
    /// The regulator's policy, whose mode is the run's regulator mode.
    /// `max_entries` must be at least `sched.max_running`.
    pub regulator: Policy,
    /// Milliseconds one scheduler tick stands for. It only converts a
    /// request's deadline, in ticks, into the core log's `time_budget_ms`
    /// (no decision reads it). At least 1.
    pub ms_per_tick: u32,
    /// Packet ASYNC-1 (ONE_MIND.md §3.4.1.1). Steps in flight at most: 1 runs
    /// plan, step, result in turn; 2 plans the next step while the engine
    /// runs one, where the scheduler finds that safe
    /// (`InputEvent::RequestStepAhead`), and records steps from the
    /// engine's step captures.
    pub pipeline_depth: u32,
    /// Packet LENGTH-HISTORY (`evidence/review/length-history.txt`). Whether
    /// the acting regulator prices an admission from the reply lengths this
    /// run has measured. `Withheld` is the policy of every run before the
    /// packet, byte for byte. `InRun` is another policy, with a name and
    /// digest of its own, and is refused outside `Acting` and over any
    /// scheduler policy but `FcfsLazyLru`.
    pub length_history: LengthHistory,
    /// Packet SC-1 (`evidence/review/sched-concurrency-r22.txt` D3). The
    /// scheduler policy the regulator is attached to. `FcfsLazyLru` is the
    /// policy of every run before the packet, byte for byte. `FcfsReuse`
    /// is another policy, with a name and digest of its own.
    pub sched_policy: SchedPolicy,
    /// Packet SC-4. What a step's logged cost is. `Reported` is every run
    /// before the packet, byte for byte.
    pub step_cost: StepCost,
    /// Packet INT-4. What the width controller starts from. `None` is every
    /// run before the packet; `Some` is refused under another scheduler
    /// policy than [`SchedPolicy::FcfsLaneWidth`].
    pub width_seeds: Option<crate::width::WidthSeeds>,
    /// Packet INT-5. What the run is served under, written into its record
    /// and bound by the manifest. `None` records none, and the manifest says
    /// so.
    pub activation: Option<crate::activation::Activation>,
}

/// Packet SC-1. Which scheduler policy a run uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedPolicy {
    /// `fcfs-lazy-lru`: LRU eviction, the most recently admitted sequence
    /// preempted ([`om_sched::FcfsLazyLru`]).
    FcfsLazyLru,
    /// `fcfs-reuse`: the lowest predicted reuse evicted, the lowest
    /// expected loss preempted with anti-thrash protection, a shrink before
    /// a preemption ([`om_sched::policy::FcfsReuse`]).
    FcfsReuse,
    /// Packet SC-2 (`evidence/review/sched-concurrency-r22.txt` D4).
    /// `fcfs-lane`: `fcfs-reuse` with bounded skip-ahead admission, class
    /// order with an overtake bound, a re-admission guard and class-first
    /// victims ([`om_sched::policy::FcfsLane`]).
    FcfsLane,
    /// Packet SC-4 (`evidence/review/sched-concurrency-r22.txt` D1).
    /// `fcfs-lane+width`: `fcfs-lane` (plain, or regulated in Acting) with
    /// the width chosen by SV-8's controller (`crate::width::WidthPolicy`).
    FcfsLaneWidth,
    /// Packet WIDTH-ROWS. `fcfs-lane+width` as version 3 filed a step
    /// (`crate::width::WidthRule::PlannedWidth`): what the replay of a
    /// record made under it runs. Not in [`SchedPolicy::ALL`], so no flag
    /// starts a run under it.
    FcfsLaneWidthV3,
}

impl SchedPolicy {
    /// Every policy, in the order a flag lists them.
    pub const ALL: [SchedPolicy; 4] = [
        SchedPolicy::FcfsLazyLru,
        SchedPolicy::FcfsReuse,
        SchedPolicy::FcfsLane,
        SchedPolicy::FcfsLaneWidth,
    ];

    /// The policy's name as its digest states it (packet SC-7: the server's
    /// `--sched-policy` value). Under an acting regulator the digest names
    /// the regulated variant; the server offers no acting.
    pub fn name(self) -> &'static str {
        match self {
            SchedPolicy::FcfsLazyLru => om_sched::policy::DEFAULT_POLICY_NAME,
            SchedPolicy::FcfsReuse => om_sched::policy::REUSE_POLICY_NAME,
            SchedPolicy::FcfsLane => om_sched::policy::LANE_POLICY_NAME,
            SchedPolicy::FcfsLaneWidth | SchedPolicy::FcfsLaneWidthV3 => {
                crate::width::WIDTH_POLICY_NAME
            }
        }
    }

    /// The width rule of a policy that answers the width point.
    pub fn width_rule(self) -> Option<crate::width::WidthRule> {
        match self {
            SchedPolicy::FcfsLaneWidth => Some(crate::width::WidthRule::RowsRun),
            SchedPolicy::FcfsLaneWidthV3 => Some(crate::width::WidthRule::PlannedWidth),
            _ => None,
        }
    }

    /// The policy [`SchedPolicy::name`] names, `None` for any other text.
    pub fn from_name(name: &str) -> Option<SchedPolicy> {
        SchedPolicy::ALL.into_iter().find(|p| p.name() == name)
    }
}

/// Packet SC-4. What a step's cost, as the scheduler's input log records it
/// (`StepResult::encode_ns`), is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StepCost {
    /// The executor's own `encode_ns`, as reported. Every run before the
    /// packet.
    Reported,
    /// A stated table instead: a step of `n` rows is logged as costing
    /// `table[n - 1]` nanoseconds (0, no measurement, past the table's
    /// end). A simulation input, for the reference engine; the log records
    /// the value fed, so a replay reads it as it reads a measured one.
    Table(Vec<u64>),
}

/// Whether the acting regulator may read the reply lengths the run has
/// measured (packet LENGTH-HISTORY).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LengthHistory {
    /// Nothing measured is read: a request is counted at its bound, prompt
    /// plus `max_new_tokens`.
    Withheld,
    /// The lengths of the run's last finished requests are read
    /// ([`crate::policy::HISTORY_WINDOW`]).
    InRun,
}

/// A regulator policy of `max_running` entries: policy version 1, base draft
/// length 1 and 1 lane, strained-band throttle, rho one half, and the weights
/// `weights`. A driver with the draft lane takes [`lane_regulator_policy`]
/// instead: the lane's length is cut by the throttle, which needs a base of
/// the lane's longest draft.
///
/// Rho and the weights are labelled uncalibrated by the regulator's own type
/// and are: nothing here measured them.
pub fn regulator_policy(mode: Mode, max_running: u32, weights: Weights) -> Result<Policy, OmError> {
    Policy::new(
        PolicyVersion(1),
        Bases::new(1, 1)?,
        mode,
        ThrottleRule::StrainedBand,
        max_running.max(1),
        Calibration::Uncalibrated {
            value: Q32_31::HALF,
        },
        Calibration::Uncalibrated { value: weights },
    )
}

/// [`regulator_policy`] for a driver with the draft lane on: the base draft
/// cap is [`MAX_DRAFTS`](om_regulator::ir::regulator::MAX_DRAFTS),
/// the lane's longest draft, and the throttle rule is proportional, so kappa's
/// caps and the
/// holding governor can cut a lane draft in proportion (audit 2026-12-21,
/// finding 1). With a base of 1 every throttled draft would be cut to one
/// token; the driver refuses a lane on a smaller base. `entries` must hold
/// two keys per running sequence (the pooled key and the lane's).
pub fn lane_regulator_policy(
    mode: Mode,
    entries: u32,
    weights: Weights,
) -> Result<Policy, OmError> {
    Policy::new(
        PolicyVersion(1),
        Bases::new(om_regulator::ir::regulator::MAX_DRAFTS, 1)?,
        mode,
        // Proportional, not the Strained band: on lane-shaped traces the
        // conviction z stays above the Strained line (-1.5) through 400
        // steps of sustained, alternating and random rejection, so a band
        // rule would never cut a lane draft (audit 2026-12-21, ONE_MIND
        // §3.6.1 row 1).
        ThrottleRule::Proportional,
        entries.max(1),
        Calibration::Uncalibrated {
            value: Q32_31::HALF,
        },
        Calibration::Uncalibrated { value: weights },
    )
}

/// Weights of one unit per token, microsecond and page, and none on the
/// surprise term (no predictor produces one). Chosen, not calibrated.
pub fn unit_weights() -> Result<Weights, OmError> {
    Weights::new(Q32_31::ZERO, Q32_31::ONE, Q32_31::ONE, Q32_31::ONE)
}
