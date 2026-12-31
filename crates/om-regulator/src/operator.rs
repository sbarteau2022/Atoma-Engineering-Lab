//! The prediction operator: conviction kappa as the de-risk observer of the
//! unified MTP / speculative-decode loop. It turns per-(sequence, key)
//! observations of draft acceptance into de-risk-only caps on speculation
//! depth and lanes. Deterministic: `BTreeMap`, no clock, no RNG.
//!
//! Provenance: `sandbox/regulator/src/rt/predict/operator.rs` at `e2ef7dc524`:
//! [`pooled_key`] `:19`, [`caps_for`] `:112` (as [`caps_for_raw`], body
//! unchanged), [`PredictionOperator`] `:127`, `caps` `:166`, `reading` `:170`,
//! `observe_outcome` `:198`, `observe` `:224`, `skip` `:233`. Differences,
//! each an audit finding: ids and keys are typed (`SeqId`, `ProposerKey`);
//! release is a range removal over the ordered map, O(k log n) for the k
//! entries of the sequence, not a scan of all of them (Q2); bases are
//! validated whole and bound into the policy digest (Q4); the receipts, which
//! this file does not write, are in `receipt.rs` and `regulator.rs`.
//!
//! State is created lazily by [`PredictionOperator::observe`] as in the
//! source. The [`crate::Regulator`] does not use that path: it reserves every
//! entry at admission and refuses an observation of a key that was not
//! admitted, so its observe and decide calls allocate nothing (G-REG-3).

use crate::fixed::{kappa_q, status_q, z_q};
use crate::ir::regulator::{
    Bases, PolicyVersion, ProposerKey, Reading, SeqId, SkipReason, SpecState, MAX_KEYS_PER_SEQ,
};
use crate::law::{kappa_f64, Status};
use crate::observe::{observe_spec, AdapterSkip, SpecObservation};
use om_ir::q32::Q32_31;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// The pooled proposer's key, the single key under G0-iso: SHA-256("pooled")
/// (`operator.rs:19`). The served driver observes and decides under it; a
/// draft lane has its own key ([`crate::proposal::lane_key`]).
pub fn pooled_key() -> ProposerKey {
    ProposerKey(Sha256::digest(b"pooled").into())
}

/// Caps from the Q32.31 kappa only (8.1, law L9): equal to the base while kappa >= 1/2,
/// proportionally smaller below, never below 1 (L2), never above the base (L1).
/// Body unchanged from `operator.rs:112`; bases are raw so the source's own
/// law tests can probe bases the validated [`Bases`] type refuses.
pub fn caps_for_raw(l_base: u32, lanes_base: u32, kq: Q32_31) -> (u32, u32) {
    let half = i128::from(Q32_31::HALF.0);
    let frac = i128::from(kq.0.clamp(0, Q32_31::HALF.0));
    let cap = |base: u32| -> u32 {
        if base == 0 {
            return 0;
        }
        let scaled = (i128::from(base) * frac) / half;
        scaled.max(1) as u32
    };
    (cap(l_base), cap(lanes_base))
}

/// [`caps_for_raw`] over validated bases.
pub fn caps_for(bases: Bases, kq: Q32_31) -> (u32, u32) {
    caps_for_raw(u32::from(bases.l_base()), u32::from(bases.lanes_base()), kq)
}

/// The integer projection of a state: what control reads (law L9).
pub fn reading_of(bases: Bases, st: &SpecState) -> Reading {
    let zq = z_q(st.conv().z());
    let kq = kappa_q(zq);
    let (l_cap, lanes_cap) = caps_for(bases, kq);
    Reading {
        z_q: zq,
        kappa_q: kq,
        status: status_q(zq),
        l_cap: l_cap as u8,
        lanes_cap: lanes_cap as u8,
    }
}

/// One reading, with the report-only f64 fields beside the control ones
/// (`operator.rs:52`, tags dropped: they are in the receipt).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OperatorReading {
    pub seq: SeqId,
    pub key: ProposerKey,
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

/// A skip the caller records: no state change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SkipRecord {
    pub seq: SeqId,
    pub key: ProposerKey,
    pub why: SkipReason,
    /// Caps in force, unchanged by the skip.
    pub l_cap: u32,
    pub lanes_cap: u32,
}

const KEY_MIN: ProposerKey = ProposerKey([0x00; 32]);
const KEY_MAX: ProposerKey = ProposerKey([0xFF; 32]);

/// The operator. State is per (sequence, key), fresh at admission, discarded at release.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PredictionOperator {
    bases: Bases,
    policy_version: PolicyVersion,
    state: BTreeMap<(SeqId, ProposerKey), SpecState>,
}

impl PredictionOperator {
    pub fn new(bases: Bases, policy_version: PolicyVersion) -> Self {
        Self {
            bases,
            policy_version,
            state: BTreeMap::new(),
        }
    }

    pub fn bases(&self) -> Bases {
        self.bases
    }

    pub fn policy_version(&self) -> PolicyVersion {
        self.policy_version
    }

    /// Live (sequence, key) entries.
    pub fn len(&self) -> usize {
        self.state.len()
    }

    pub fn is_empty(&self) -> bool {
        self.state.is_empty()
    }

    /// Whether any key of `seq` is live. O(log n).
    pub fn is_live(&self, seq: SeqId) -> bool {
        self.state
            .range((seq, KEY_MIN)..=(seq, KEY_MAX))
            .next()
            .is_some()
    }

    pub fn state_of(&self, seq: SeqId, key: ProposerKey) -> Option<&SpecState> {
        self.state.get(&(seq, key))
    }

    /// Fresh state for a newly admitted sequence: any leftover state for that id is dropped.
    pub fn admit(&mut self, seq: SeqId) {
        self.release(seq);
    }

    /// Completion or cancel: all of the sequence's per-key state is discarded.
    /// A range removal: O(k log n) for the k entries of the sequence. Returns
    /// the number removed.
    pub fn release(&mut self, seq: SeqId) -> usize {
        let mut removed = 0;
        while let Some(&k) = self
            .state
            .range((seq, KEY_MIN)..=(seq, KEY_MAX))
            .next()
            .map(|(k, _)| k)
        {
            self.state.remove(&k);
            removed += 1;
        }
        removed
    }

    /// Release that returns the keys removed, ascending, so a receipt can
    /// name them. Refuses a sequence with no entry, and one with more than
    /// [`MAX_KEYS_PER_SEQ`] (admission never makes one).
    pub(crate) fn release_keys(
        &mut self,
        seq: SeqId,
    ) -> Result<([ProposerKey; MAX_KEYS_PER_SEQ], usize), OmError> {
        let mut keys = [KEY_MIN; MAX_KEYS_PER_SEQ];
        let mut n = 0;
        while let Some(&(_, key)) = self
            .state
            .range((seq, KEY_MIN)..=(seq, KEY_MAX))
            .next()
            .map(|(k, _)| k)
        {
            if n == MAX_KEYS_PER_SEQ {
                return Err(OmError::Refused(format!(
                    "regulator.release: a sequence holds more keys than admission allows (seq={}, max={MAX_KEYS_PER_SEQ})",
                    seq.0
                )));
            }
            self.state.remove(&(seq, key));
            keys[n] = key;
            n += 1;
        }
        if n == 0 {
            return Err(OmError::Refused(format!(
                "regulator.release: the sequence is not live (seq={})",
                seq.0
            )));
        }
        Ok((keys, n))
    }

    /// Creates fresh neutral state for one key. This is the only place the
    /// regulator allocates an entry of this operator.
    pub(crate) fn reserve(&mut self, seq: SeqId, key: ProposerKey) {
        self.state.insert((seq, key), SpecState::FRESH);
    }

    /// Replaces the state of an existing entry. Allocates nothing.
    pub(crate) fn replace(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        state: SpecState,
    ) -> Result<(), OmError> {
        match self.state.get_mut(&(seq, key)) {
            Some(slot) => {
                *slot = state;
                Ok(())
            }
            None => Err(not_admitted("regulator.observe", seq, key)),
        }
    }

    /// Plants a state, so that a test can put a key exactly at a bound that no
    /// short run of observations reaches. Only under `test-seam`.
    #[cfg(feature = "test-seam")]
    pub fn set_state(&mut self, seq: SeqId, key: ProposerKey, st: SpecState) {
        self.state.insert((seq, key), st);
    }

    /// Current caps. Absent state is fresh neutral state, so caps equal the bases (L14).
    pub fn caps(&self, seq: SeqId, key: ProposerKey) -> (u32, u32) {
        match self.state.get(&(seq, key)) {
            Some(st) => {
                let r = reading_of(self.bases, st);
                (u32::from(r.l_cap), u32::from(r.lanes_cap))
            }
            None => (
                u32::from(self.bases.l_base()),
                u32::from(self.bases.lanes_base()),
            ),
        }
    }

    fn reading(&self, seq: SeqId, key: ProposerKey, st: &SpecState) -> OperatorReading {
        let r = reading_of(self.bases, st);
        OperatorReading {
            seq,
            key,
            policy_version: self.policy_version,
            step: st.conv().step(),
            z: st.conv().z(),
            kappa: kappa_f64(st.conv().z()),
            z_q: r.z_q,
            kappa_q: r.kappa_q,
            status: r.status,
            l_cap: u32::from(r.l_cap),
            lanes_cap: u32::from(r.lanes_cap),
            mu: st.mu(),
        }
    }

    /// One completed verify step, state created lazily as in the source.
    ///
    /// Invariant (audit 2026-12-21, finding 7): an absent state is read as
    /// [`SpecState::FRESH`]. That is the source's lazy creation, and it is
    /// indistinguishable here from an admitted entry that is still fresh.
    /// [`crate::Regulator`] never relies on it: `admit` reserves the entry
    /// and every regulator event refuses a stream it has not admitted, so
    /// only this operator's own law tests reach the lazy path.
    /// Skips (no drafts, invalid counts) leave state unchanged and name the
    /// reason. A state the type refuses is an error, not a skip.
    pub fn observe(
        &mut self,
        seq: SeqId,
        key: ProposerKey,
        drafted: u32,
        accepted: u32,
    ) -> Result<Result<OperatorReading, SkipReason>, OmError> {
        let st = self
            .state
            .get(&(seq, key))
            .copied()
            .unwrap_or(SpecState::FRESH);
        match observe_spec(&st, drafted, accepted) {
            Ok(SpecObservation { state, .. }) => {
                self.state.insert((seq, key), state);
                Ok(Ok(self.reading(seq, key, &state)))
            }
            Err(AdapterSkip::NoDrafts) => Ok(Err(SkipReason::NoDrafts)),
            Err(AdapterSkip::InvalidCounts) => Ok(Err(SkipReason::EngineError)),
            Err(AdapterSkip::StateRefused) => Err(OmError::Refused(format!(
                "regulator.observe: the law's result was refused by the state type (seq={}, key={:?})",
                seq.0, key
            ))),
        }
    }

    /// A step the caller knows is not an observation (error, cancel, rollback failure).
    /// No state change; returns the record to receipt.
    pub fn skip(&self, seq: SeqId, key: ProposerKey, why: SkipReason) -> SkipRecord {
        let (l_cap, lanes_cap) = self.caps(seq, key);
        SkipRecord {
            seq,
            key,
            why,
            l_cap,
            lanes_cap,
        }
    }
}

pub(crate) fn not_admitted(site: &str, seq: SeqId, key: ProposerKey) -> OmError {
    OmError::Refused(format!(
        "{site}: the key was not admitted for this sequence (seq={}, key={})",
        seq.0,
        om_ir::digest::Digest32(key.0)
    ))
}
