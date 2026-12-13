//! The prediction operator (design sections 7, 8.1, 8.3; Amendment A1). It turns per-(sequence,
//! key) observations of draft acceptance into de-risk-only caps on speculation depth and MTP
//! lanes. Deterministic: `BTreeMap`, no clock, no RNG. Time spent is measured by the caller and
//! only recorded in receipts.

use super::fixed::{kappa_q, status_q, z_q};
use super::law::{kappa_f64, Status, CONV_DEF};
use super::observe::{observe_spec, AdapterSkip, SpecState, StepDetail, MAX_DRAFTS};
use super::{OBS_DEF, OPERATOR_DEF};
use crate::cordic::q32_31::Q32_31;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// 32-byte proposer key, equal to the key G0 uses for `ProposerStats` in the running arm (L12).
pub type KeyDigest = [u8; 32];

/// The single key used under G0-iso: SHA-256("pooled").
pub fn pooled_key() -> KeyDigest {
    Sha256::digest(b"pooled").into()
}

/// Qualified policy version the bases belong to. Bases never change within one version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PolicyVersion(pub u32);

/// Frozen per policy version (8.1): no high-water ratchet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bases {
    pub l_base: u32,
    pub lanes_base: u32,
}

/// Rejected configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BasesError {
    /// `l_base` must be in `1..=16` (8.1: `l_base <= min(16, drafter depth)`, and L2 needs >= 1).
    LBaseOutOfRange(u32),
}

/// Why a step produced no observation (section 7). State never changes on a skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoObservation {
    NoDrafts,
    /// Includes adapter-level invalid counts (`A > D` or `D > 16`): an engine contract violation.
    EngineError,
    Cancelled,
    RollbackFailure,
}

/// One reading (section 7, tags per L7 and Amendment A1).
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub seq_id: u64,
    pub key: KeyDigest,
    pub conv_def: &'static str,
    pub obs_def: &'static str,
    pub op_def: &'static str,
    pub policy_version: PolicyVersion,
    pub step: u64,
    /// Report only.
    pub z: f64,
    /// Report only (`kappa_f64`, law L9).
    pub kappa: f64,
    /// Control.
    pub z_q: Q32_31,
    /// Control.
    pub kappa_q: Q32_31,
    /// From `status_q` (control).
    pub status: Status,
    pub l_cap: u32,
    pub lanes_cap: u32,
    /// `None` before the first observation.
    pub mu: Option<f64>,
}

/// Everything a receipt records about one `observe` that produced an observation.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationRecord {
    pub reading: Reading,
    pub drafted: u32,
    pub accepted: u32,
    pub q: f64,
    pub mu_prev: Option<f64>,
    pub e: Option<f64>,
    /// `None` on a key's first observation, which sets the level and takes no law step.
    pub detail: Option<StepDetail>,
}

/// Everything a receipt records about a skip.
#[derive(Clone, Debug, PartialEq)]
pub struct SkipRecord {
    pub seq_id: u64,
    pub key: KeyDigest,
    pub policy_version: PolicyVersion,
    pub why: NoObservation,
    pub drafted: u32,
    pub accepted: u32,
    /// Caps in force, unchanged by the skip.
    pub l_cap: u32,
    pub lanes_cap: u32,
}

/// Result of one `observe` call, observed or skipped; both are receipted.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Observed(ObservationRecord),
    Skipped(SkipRecord),
}

/// Caps from the Q32.31 kappa only (8.1, law L9): equal to the base while kappa >= 1/2,
/// proportionally smaller below, never below 1 (L2), never above the base (L1).
pub fn caps_for(bases: Bases, kq: Q32_31) -> (u32, u32) {
    let half = i128::from(Q32_31::HALF.0);
    let frac = i128::from(kq.0.clamp(0, Q32_31::HALF.0));
    let cap = |base: u32| -> u32 {
        if base == 0 {
            return 0;
        }
        let scaled = (i128::from(base) * frac) / half;
        scaled.max(1) as u32
    };
    (cap(bases.l_base), cap(bases.lanes_base))
}

/// The operator. State is per (sequence, key), fresh at admission, discarded at release.
#[derive(Clone, Debug)]
pub struct PredictionOperator {
    bases: Bases,
    policy_version: PolicyVersion,
    state: BTreeMap<(u64, KeyDigest), SpecState>,
}

impl PredictionOperator {
    pub fn new(bases: Bases, policy_version: PolicyVersion) -> Result<Self, BasesError> {
        if bases.l_base == 0 || bases.l_base > MAX_DRAFTS {
            return Err(BasesError::LBaseOutOfRange(bases.l_base));
        }
        Ok(Self { bases, policy_version, state: BTreeMap::new() })
    }

    pub fn bases(&self) -> Bases {
        self.bases
    }

    pub fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    /// Fresh state for a newly admitted sequence: any leftover state for that id is dropped.
    pub fn admit(&mut self, seq_id: u64) {
        self.release(seq_id);
    }

    /// Completion or cancel: all of the sequence's per-key state is discarded.
    pub fn release(&mut self, seq_id: u64) {
        self.state.retain(|&(s, _), _| s != seq_id);
    }

    /// Test-only: plant a state directly, to probe caps at chosen z values.
    #[cfg(test)]
    pub(crate) fn set_state_for_test(&mut self, seq_id: u64, key: KeyDigest, st: SpecState) {
        self.state.insert((seq_id, key), st);
    }

    /// Current caps. Absent state is fresh neutral state, so caps equal the bases (L14).
    pub fn caps(&self, seq_id: u64, key: KeyDigest) -> (u32, u32) {
        match self.state.get(&(seq_id, key)) {
            Some(st) => caps_for(self.bases, kappa_q(z_q(st.conv.z))),
            None => (self.bases.l_base, self.bases.lanes_base),
        }
    }

    fn reading(&self, seq_id: u64, key: KeyDigest, st: &SpecState) -> Reading {
        let zq = z_q(st.conv.z);
        let kq = kappa_q(zq);
        let (l_cap, lanes_cap) = caps_for(self.bases, kq);
        Reading {
            seq_id,
            key,
            conv_def: CONV_DEF,
            obs_def: OBS_DEF,
            op_def: OPERATOR_DEF,
            policy_version: self.policy_version,
            step: st.conv.step,
            z: st.conv.z,
            kappa: kappa_f64(st.conv.z),
            z_q: zq,
            kappa_q: kq,
            status: status_q(zq),
            l_cap,
            lanes_cap,
            mu: st.mu,
        }
    }

    /// One completed verify step. Skips (no drafts, invalid counts) leave state unchanged and are
    /// returned as `Outcome::Skipped` so the caller can receipt them.
    pub fn observe_outcome(&mut self, seq_id: u64, key: KeyDigest, drafted: u32, accepted: u32) -> Outcome {
        let st = self.state.get(&(seq_id, key)).copied().unwrap_or(SpecState::FRESH);
        match observe_spec(&st, drafted, accepted) {
            Ok(o) => {
                self.state.insert((seq_id, key), o.state);
                Outcome::Observed(ObservationRecord {
                    reading: self.reading(seq_id, key, &o.state),
                    drafted,
                    accepted,
                    q: o.q,
                    mu_prev: o.mu_prev,
                    e: o.e,
                    detail: o.detail,
                })
            }
            Err(skip) => {
                let why = match skip {
                    AdapterSkip::NoDrafts => NoObservation::NoDrafts,
                    AdapterSkip::InvalidCounts => NoObservation::EngineError,
                };
                Outcome::Skipped(self.skip_record(seq_id, key, why, drafted, accepted))
            }
        }
    }

    /// Section 7 form of `observe_outcome`.
    pub fn observe(&mut self, seq_id: u64, key: KeyDigest, drafted: u32, accepted: u32) -> Result<Reading, NoObservation> {
        match self.observe_outcome(seq_id, key, drafted, accepted) {
            Outcome::Observed(r) => Ok(r.reading),
            Outcome::Skipped(s) => Err(s.why),
        }
    }

    /// A step the caller knows is not an observation (error, cancel, rollback failure).
    /// No state change; returns the record to receipt.
    pub fn skip(&self, seq_id: u64, key: KeyDigest, why: NoObservation) -> SkipRecord {
        self.skip_record(seq_id, key, why, 0, 0)
    }

    fn skip_record(&self, seq_id: u64, key: KeyDigest, why: NoObservation, drafted: u32, accepted: u32) -> SkipRecord {
        let (l_cap, lanes_cap) = self.caps(seq_id, key);
        SkipRecord { seq_id, key, policy_version: self.policy_version, why, drafted, accepted, l_cap, lanes_cap }
    }
}
