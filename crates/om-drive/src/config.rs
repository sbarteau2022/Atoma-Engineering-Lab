//! What a run is configured with.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.

use om_ir::model::{Dtype, ModelDescription};
use om_ir::regulator::{
    Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights, Q32_31,
};
use om_ir::OmError;
use om_sched::types::SchedulerConfig;

/// The engine a run builds: the model the CPU reference executor is driven
/// with and the element type of its page pool. The reference executor loads
/// no weights; the fingerprint that goes into every engine receipt is the
/// identity's weights digest, the caller's statement of which weights the run
/// stands for.
#[derive(Clone, Debug)]
pub struct EngineSpec {
    pub model: ModelDescription,
    pub kv_dtype: Dtype,
}

/// Configuration of a driver.
#[derive(Clone, Debug)]
pub struct DriveConfig {
    /// The scheduler's configuration. `page_tokens`, `page_count`,
    /// `snapshot_count`, `vocab_size` and `has_recurrent` must match the
    /// engine; the driver checks and refuses a mismatch. `mode` must be
    /// `Deterministic`.
    pub sched: SchedulerConfig,
    /// The regulator's policy, whose mode is the run's regulator mode.
    /// `max_entries` must be at least `sched.max_running`.
    pub regulator: Policy,
    /// Milliseconds one scheduler tick stands for. It only converts a
    /// request's deadline, in ticks, into the core log's `time_budget_ms`
    /// (no decision reads it). At least 1.
    pub ms_per_tick: u32,
}

/// A regulator policy for a driver of `max_running` sequences: policy
/// version 1, base draft length 1 and 1 lane (no draft is ever planned),
/// proportional throttle, rho one half, and the weights `weights`.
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

/// Weights of one unit per token, microsecond and page, and none on the
/// surprise term (no predictor produces one). Chosen, not calibrated.
pub fn unit_weights() -> Result<Weights, OmError> {
    Weights::new(Q32_31::ZERO, Q32_31::ONE, Q32_31::ONE, Q32_31::ONE)
}
