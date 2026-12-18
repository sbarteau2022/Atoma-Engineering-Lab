//! In-motion selection controller, SV-8 cloud half (ONE_MIND.md §8.4.9 SV-8).
//! One controller serves one site: one kernel operation in one band. It picks
//! one variant among the lossless alternatives the registry offers there,
//! predicts the step's cost from its own belief, records the miss against the
//! measured cost in a receipt chain, and re-selects.
//!
//! Provenance: written in this repository (2026-12-15), rewritten 2026-12-18
//! after `evidence/review/kernel-policy-R15.txt`. No source file is carried.
//!
//! Vocabulary: a site is `(OperationId, BandId)` and a candidate is a
//! `VariantId`, the same ids the kernel registry (`om_ir::kernel`,
//! `om_intel::kernels`) and the v2 run receipts use. Costs are nanoseconds
//! per row of the pass, the registry's unit.
//!
//! The rule, in the order `decide` applies it:
//!
//! 1. A candidate with no measured cost is run first (reason `unmeasured`).
//!    The controller never ranks on a guess.
//! 2. If the best other candidate's belief beats the chosen one's by the
//!    stated hysteresis but is stale, or rests on fewer than
//!    [`CONFIRMING_RUNS`] consecutive runs, it is run to confirm (reason
//!    `confirm`). A belief of a variant that was not run on the step before
//!    is replaced by the new measurement, not blended with a value from
//!    another time, so a slowdown that hits every variant (heat, memory
//!    pressure) is seen on the challenger before any switch, and a recovery
//!    is seen in one run.
//! 3. With the stated exploration share, one other candidate is run
//!    (reason `explore`).
//! 4. Otherwise the chosen variant runs (reason `exploit`).
//!
//! `record` switches only when both beliefs are fresh, the challenger's is
//! confirmed and beats the chosen one's by the hysteresis, and the cool-down since the last switch
//! has passed (ONE_MIND.md §3.4.5: hysteresis and cool-down are required of
//! any in-motion policy).
//!
//! The controller has no clock. Two runs with the same seed, the same seeds
//! of cost and the same measured stream produce the same ledger, byte for
//! byte.

use crate::receipt::policy_digest;
use om_ir::core::{BandId, OperationId, VariantId};
use om_ir::harness::Digest32;
use om_ir::regulator::{ByteSink, Policy};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;

/// First bytes of a selection-ledger file.
pub const SELECTION_MAGIC: &[u8] = b"om-regulator-selection";
/// The selection-ledger version this build writes.
pub const SELECTION_VERSION: u16 = 2;

/// The parity receipt a variant holds against the oracle. A variant without
/// one of these is not a candidate: only variants that hold a bitwise or
/// row-invariant receipt may enter the candidate set (lossless-first, Q12).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LosslessReceipt {
    /// Every output byte is the oracle's output byte, for every input.
    Bitwise,
    /// Every output row equals the oracle's output row, with the row's
    /// permutation stated.
    RowInvariant,
}

impl LosslessReceipt {
    pub const fn name(self) -> &'static str {
        match self {
            LosslessReceipt::Bitwise => "bitwise",
            LosslessReceipt::RowInvariant => "row-invariant",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            LosslessReceipt::Bitwise => 0x01,
            LosslessReceipt::RowInvariant => 0x02,
        }
    }
}

impl fmt::Display for LosslessReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Where a controller acts: one kernel operation in one band.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Site {
    pub operation: OperationId,
    pub band: BandId,
}

impl fmt::Display for Site {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "operation={} band={}", self.operation.0, self.band.0)
    }
}

/// A certified candidate variant. The controller only admits variants carrying
/// a [`LosslessReceipt`], so the chosen variant is bitwise or row-invariant
/// with the oracle's output whichever one runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub variant: VariantId,
    pub receipt: LosslessReceipt,
    /// A cost measured on this device before the run (the calibration
    /// store's record), in nanoseconds per row. `None` when there is none:
    /// the controller then measures the variant before it ranks it.
    pub seed_cost: Option<u64>,
}

/// A share in thousandths. `0` means none; `1_000` means all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExplorationShare(u16);

impl ExplorationShare {
    pub const NONE: ExplorationShare = ExplorationShare(0);
    pub const DENOM: u32 = 1_000;

    /// Build a share. A value above 1_000 is refused by name.
    pub fn new(thousandths: u16) -> Result<ExplorationShare, OmError> {
        if u32::from(thousandths) > Self::DENOM {
            return Err(OmError::Refused(format!(
                "selection.exploration: share above 1 (got={thousandths}, denom={})",
                Self::DENOM
            )));
        }
        Ok(ExplorationShare(thousandths))
    }

    pub const fn thousandths(self) -> u16 {
        self.0
    }
}

impl fmt::Display for ExplorationShare {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.0, Self::DENOM)
    }
}

/// The controller's stated parameters. Every one is written into every
/// receipt, so a ledger can be audited without the constructor call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Share of steps on which another candidate is run to keep its belief
    /// current.
    pub exploration: ExplorationShare,
    /// A challenger must be cheaper than the chosen variant by more than
    /// this many thousandths of the chosen belief to take its place.
    pub hysteresis: u16,
    /// Steps after a switch during which no further switch is made.
    pub cooldown: u32,
    /// A belief not measured for more than this many steps is stale: it may
    /// prompt a confirming run but not a switch.
    pub stale_after: u32,
}

impl Tuning {
    /// Refuses a hysteresis of 1 or more (nothing could ever switch) and a
    /// `stale_after` of zero (every belief but the last measured would be
    /// stale, so every step would be a confirming run).
    pub fn new(
        exploration: ExplorationShare,
        hysteresis: u16,
        cooldown: u32,
        stale_after: u32,
    ) -> Result<Tuning, OmError> {
        if u32::from(hysteresis) >= ExplorationShare::DENOM {
            return Err(OmError::Refused(format!(
                "selection.tuning: hysteresis of 1 or more (got={hysteresis}, denom={})",
                ExplorationShare::DENOM
            )));
        }
        if stale_after == 0 {
            return Err(OmError::Refused(
                "selection.tuning: stale_after is zero".to_owned(),
            ));
        }
        Ok(Tuning {
            exploration,
            hysteresis,
            cooldown,
            stale_after,
        })
    }
}

/// Why `decide` returned the variant it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reason {
    /// The variant had no measured cost.
    Unmeasured,
    /// A stale belief that would win was run to confirm it.
    Confirm,
    /// The exploration share fell on this step.
    Explore,
    /// The chosen variant.
    Exploit,
}

impl Reason {
    pub const fn name(self) -> &'static str {
        match self {
            Reason::Unmeasured => "unmeasured",
            Reason::Confirm => "confirm",
            Reason::Explore => "explore",
            Reason::Exploit => "exploit",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Reason::Unmeasured => 0x01,
            Reason::Confirm => 0x02,
            Reason::Explore => 0x03,
            Reason::Exploit => 0x04,
        }
    }
}

impl fmt::Display for Reason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// What `decide` returns: the variant to run on this step, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub variant: VariantId,
    pub reason: Reason,
}

/// Consecutive runs a challenger's belief must rest on before it can take
/// the chosen variant's place: one sample is not a ranking.
pub const CONFIRMING_RUNS: u32 = 2;

/// How many steps a slowdown of the chosen variant alone may stay unanswered.
/// Quoted in `tests/selection.rs`; it holds for the tuning stated there.
pub const SLOWDOWN_RESPONSE_BOUND: u32 = 8;
/// How many steps the controller may take to return to a recovered variant
/// once a run on it has shown the recovery.
pub const RECOVERY_RESPONSE_BOUND: u32 = 8;

/// The ledger entry one step writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionReceiptBody {
    /// The regulator policy's digest.
    pub policy: Digest32,
    /// The previous receipt's digest, zero for the first.
    pub prev: Digest32,
    /// 0 for the first receipt, then consecutive.
    pub seq: u64,
    pub step: u64,
    pub site: Site,
    /// The variant that ran.
    pub ran: VariantId,
    pub reason: Reason,
    /// The controller's belief of the variant's cost before the step. `None`
    /// when it had no measurement of it.
    pub predicted: Option<u64>,
    pub measured: u64,
    /// Measured minus predicted, in the cost's unit. Zero when there was no
    /// prediction.
    pub error: i64,
    /// The chosen variant after this step's re-selection.
    pub chosen: VariantId,
    pub tuning: Tuning,
    pub receipt: LosslessReceipt,
}

impl SelectionReceiptBody {
    /// The canonical encoding this receipt is hashed over.
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(SELECTION_MAGIC);
        s.put(&SELECTION_VERSION.to_le_bytes());
        s.put(&self.policy.0);
        s.put(&self.prev.0);
        s.put(&self.seq.to_le_bytes());
        s.put(&self.step.to_le_bytes());
        s.put(&self.site.operation.0.to_le_bytes());
        s.put(&self.site.band.0.to_le_bytes());
        s.put(&self.ran.0.to_le_bytes());
        s.put(&[self.reason.tag()]);
        s.put(&[u8::from(self.predicted.is_some())]);
        s.put(&self.predicted.unwrap_or(0).to_le_bytes());
        s.put(&self.measured.to_le_bytes());
        s.put(&self.error.to_le_bytes());
        s.put(&self.chosen.0.to_le_bytes());
        s.put(&self.tuning.exploration.thousandths().to_le_bytes());
        s.put(&self.tuning.hysteresis.to_le_bytes());
        s.put(&self.tuning.cooldown.to_le_bytes());
        s.put(&self.tuning.stale_after.to_le_bytes());
        s.put(&[self.receipt.tag()]);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }
}

struct HashSink(Sha256);

impl ByteSink for HashSink {
    fn put(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

/// SHA-256 of a selection receipt body's canonical encoding.
pub fn selection_body_digest(body: &SelectionReceiptBody) -> Digest32 {
    let mut sink = HashSink(Sha256::new());
    body.encode_into(&mut sink);
    Digest32(sink.0.finalize().into())
}

/// A sealed selection receipt. The crate mints it; the ledger hands them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionReceipt {
    body: SelectionReceiptBody,
    digest: Digest32,
}

impl SelectionReceipt {
    pub fn body(&self) -> &SelectionReceiptBody {
        &self.body
    }

    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

/// The controller's prediction-error ledger: a hash chain of
/// [`SelectionReceipt`]s under one policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionLedger {
    policy_digest: Digest32,
    receipts: Vec<SelectionReceipt>,
    head: Digest32,
    next_seq: u64,
}

impl SelectionLedger {
    pub fn new(policy_digest: Digest32) -> SelectionLedger {
        SelectionLedger {
            policy_digest,
            receipts: Vec::new(),
            head: Digest32::ZERO,
            next_seq: 0,
        }
    }

    pub fn head(&self) -> Digest32 {
        self.head
    }

    pub fn len(&self) -> usize {
        self.receipts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.receipts.is_empty()
    }

    pub fn receipts(&self) -> &[SelectionReceipt] {
        &self.receipts
    }

    fn seal_and_append(&mut self, mut body: SelectionReceiptBody) -> SelectionReceipt {
        body.policy = self.policy_digest;
        body.prev = self.head;
        body.seq = self.next_seq;
        let digest = selection_body_digest(&body);
        let sealed = SelectionReceipt { body, digest };
        self.head = digest;
        self.next_seq += 1;
        self.receipts.push(sealed);
        sealed
    }
}

/// Deterministic xorshift64. No clock, no entropy source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Rng(u64);

impl Rng {
    fn from_seed(seed: u64) -> Rng {
        // A seed of zero is a degenerate state for xorshift; map it to a
        // stated non-zero.
        Rng(if seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            seed
        })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Return `true` with probability `thousandths/1000`.
    fn bernoulli(&mut self, thousandths: u16) -> bool {
        if thousandths == 0 {
            return false;
        }
        let r = self.next_u64() % (ExplorationShare::DENOM as u64);
        r < u64::from(thousandths)
    }

    /// A uniform integer in `[0, n)`. `n` must be non-zero.
    fn range(&mut self, n: usize) -> usize {
        // Modulo bias is below 2^-60 for a candidate set of a few variants.
        (self.next_u64() as usize) % n
    }
}

/// One EWMA update with the fixed weight 1/4 for the new observation. Integer
/// arithmetic only: `new = (3*old + obs) / 4`.
fn ewma_update(old: u64, obs: u64) -> u64 {
    let acc = (old as u128) * 3 + obs as u128;
    (acc / 4) as u64
}

/// What the controller holds of one candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Belief {
    /// Nanoseconds per row; `None` until there is a measurement.
    cost: Option<u64>,
    /// The step of the last run of the variant inside this controller.
    /// `None` for a belief that is only a seed: a seed is stale from the
    /// start, so it is confirmed before it can cause a switch.
    measured_at: Option<u64>,
    /// Consecutive runs the cost rests on; 0 for a seed.
    runs: u32,
}

/// The in-motion selection controller of one site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controller {
    site: Site,
    candidates: Vec<Candidate>,
    beliefs: Vec<Belief>,
    chosen: usize,
    tuning: Tuning,
    ledger: SelectionLedger,
    rng: Rng,
    /// The step the next `decide` is for.
    step: u64,
    /// The step of the last switch.
    switched_at: Option<u64>,
    /// What `decide` returned for the current step, until `record`.
    pending: Option<(usize, Reason)>,
}

impl Controller {
    /// Build a controller.
    ///
    /// Refused by name: an empty candidate list, a variant listed twice, a
    /// seed cost of zero. The first chosen variant is the lowest seed cost,
    /// ties and the no-seed case by the lower variant id.
    pub fn new(
        policy: &Policy,
        site: Site,
        mut candidates: Vec<Candidate>,
        tuning: Tuning,
        rng_seed: u64,
    ) -> Result<Controller, OmError> {
        if candidates.is_empty() {
            return Err(OmError::Refused(format!(
                "selection.controller: no candidate variant ({site})"
            )));
        }
        candidates.sort_by_key(|c| c.variant);
        for pair in candidates.windows(2) {
            if pair[0].variant == pair[1].variant {
                return Err(OmError::Refused(format!(
                    "selection.controller: a variant is listed twice ({site}, variant={})",
                    pair[0].variant.0
                )));
            }
        }
        if let Some(c) = candidates.iter().find(|c| c.seed_cost == Some(0)) {
            return Err(OmError::Refused(format!(
                "selection.controller: a seed cost of zero is not a measurement \
                 ({site}, variant={})",
                c.variant.0
            )));
        }
        let beliefs: Vec<Belief> = candidates
            .iter()
            .map(|c| Belief {
                cost: c.seed_cost,
                measured_at: None,
                runs: 0,
            })
            .collect();
        // Sorted by variant id, so `min_by_key` (first minimum) breaks a
        // tie by the lower id, and `None` sorts after every `Some`.
        let chosen = (0..beliefs.len())
            .min_by_key(|&i| (beliefs[i].cost.is_none(), beliefs[i].cost))
            .expect("not empty");
        Ok(Controller {
            site,
            candidates,
            beliefs,
            chosen,
            tuning,
            ledger: SelectionLedger::new(policy_digest(policy)),
            rng: Rng::from_seed(rng_seed),
            step: 0,
            switched_at: None,
            pending: None,
        })
    }

    pub fn site(&self) -> Site {
        self.site
    }

    pub fn tuning(&self) -> Tuning {
        self.tuning
    }

    pub fn ledger(&self) -> &SelectionLedger {
        &self.ledger
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn chosen(&self) -> VariantId {
        self.candidates[self.chosen].variant
    }

    /// Sorted by variant id.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// The controller's current belief of a candidate's cost, in nanoseconds
    /// per row. `None` for a variant that is no candidate or has no
    /// measurement.
    pub fn belief(&self, variant: VariantId) -> Option<u64> {
        let i = self.candidates.iter().position(|c| c.variant == variant)?;
        self.beliefs[i].cost
    }

    fn stale(&self, i: usize) -> bool {
        match self.beliefs[i].measured_at {
            None => true,
            Some(at) => self.step - at > u64::from(self.tuning.stale_after),
        }
    }

    fn confirmed(&self, i: usize) -> bool {
        !self.stale(i) && self.beliefs[i].runs >= CONFIRMING_RUNS
    }

    /// The other candidate with the lowest belief, if its belief beats the
    /// chosen one's by more than the hysteresis.
    fn challenger(&self) -> Option<usize> {
        let chosen = self.beliefs[self.chosen].cost?;
        let best = (0..self.beliefs.len())
            .filter(|&i| i != self.chosen)
            .filter_map(|i| self.beliefs[i].cost.map(|c| (c, i)))
            .min()?;
        let keep = u128::from(ExplorationShare::DENOM - u32::from(self.tuning.hysteresis));
        let wins =
            u128::from(best.0) * u128::from(ExplorationShare::DENOM) < u128::from(chosen) * keep;
        wins.then_some(best.1)
    }

    /// The variant to run on step `step`, which must be the controller's own
    /// next step. A second call before `record` is refused.
    pub fn decide(&mut self, step: u64) -> Result<Decision, OmError> {
        if step != self.step {
            return Err(OmError::Refused(format!(
                "selection.controller.decide: step mismatch ({}, controller={}, asked={step})",
                self.site, self.step
            )));
        }
        if self.pending.is_some() {
            return Err(OmError::Refused(format!(
                "selection.controller.decide: the last decision has no record ({}, step={step})",
                self.site
            )));
        }
        let unmeasured = (0..self.beliefs.len()).find(|&i| self.beliefs[i].cost.is_none());
        let (index, reason) = if let Some(i) = unmeasured {
            (i, Reason::Unmeasured)
        } else if let Some(i) = self.challenger().filter(|&i| !self.confirmed(i)) {
            (i, Reason::Confirm)
        } else if self.candidates.len() > 1
            && self.rng.bernoulli(self.tuning.exploration.thousandths())
        {
            let r = self.rng.range(self.candidates.len() - 1);
            (if r >= self.chosen { r + 1 } else { r }, Reason::Explore)
        } else {
            (self.chosen, Reason::Exploit)
        };
        self.pending = Some((index, reason));
        Ok(Decision {
            variant: self.candidates[index].variant,
            reason,
        })
    }

    /// Record the measured cost of the step `decide` last answered, in
    /// nanoseconds per row, re-select, and write the receipt. The prediction
    /// in the receipt is the controller's own belief before the step.
    ///
    /// Refused by name: no decision pending, a measured cost of zero.
    pub fn record(&mut self, measured: u64) -> Result<SelectionReceipt, OmError> {
        let Some((index, reason)) = self.pending else {
            return Err(OmError::Refused(format!(
                "selection.controller.record: no decision is pending ({}, step={})",
                self.site, self.step
            )));
        };
        if measured == 0 {
            return Err(OmError::Refused(format!(
                "selection.controller.record: a cost of zero is not a measurement \
                 ({}, step={})",
                self.site, self.step
            )));
        }
        let predicted = self.beliefs[index].cost;
        // The chosen variant runs on most steps and its belief is smoothed
        // across the steps another candidate took. Any other belief is
        // smoothed only over consecutive runs: blending a new sample into a
        // value from another time keeps the old regime alive for many steps.
        let consecutive = self.step > 0 && self.beliefs[index].measured_at == Some(self.step - 1);
        let blend = if index == self.chosen {
            !self.stale(index)
        } else {
            consecutive
        };
        self.beliefs[index] = match predicted {
            Some(old) if blend => Belief {
                cost: Some(ewma_update(old, measured)),
                measured_at: Some(self.step),
                runs: self.beliefs[index].runs.saturating_add(1),
            },
            _ => Belief {
                cost: Some(measured),
                measured_at: Some(self.step),
                runs: 1,
            },
        };
        let cooled = match self.switched_at {
            None => true,
            Some(at) => self.step - at >= u64::from(self.tuning.cooldown),
        };
        // A switch compares two beliefs of this run's present regime: the
        // chosen one must be fresh as well.
        if cooled && !self.stale(self.chosen) {
            if let Some(i) = self.challenger().filter(|&i| self.confirmed(i)) {
                self.chosen = i;
                self.switched_at = Some(self.step);
            }
        }
        let error = match predicted {
            Some(p) => (i128::from(measured) - i128::from(p))
                .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64,
            None => 0,
        };
        let receipt = self.ledger.seal_and_append(SelectionReceiptBody {
            policy: Digest32::ZERO,
            prev: Digest32::ZERO,
            seq: 0,
            step: self.step,
            site: self.site,
            ran: self.candidates[index].variant,
            reason,
            predicted,
            measured,
            error,
            chosen: self.candidates[self.chosen].variant,
            tuning: self.tuning,
            receipt: self.candidates[index].receipt,
        });
        self.step += 1;
        self.pending = None;
        Ok(receipt)
    }
}

/// The controllers of a run, one per site.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SelectionTable {
    sites: std::collections::BTreeMap<Site, Controller>,
}

impl SelectionTable {
    pub fn new() -> SelectionTable {
        SelectionTable::default()
    }

    /// Refuses a second controller for one site by name.
    pub fn insert(&mut self, controller: Controller) -> Result<(), OmError> {
        let site = controller.site();
        if self.sites.contains_key(&site) {
            return Err(OmError::Refused(format!(
                "selection.table: the site has a controller ({site})"
            )));
        }
        self.sites.insert(site, controller);
        Ok(())
    }

    /// Refuses a site with no controller by name: a kernel choice nothing
    /// decides is a hole, not a default.
    pub fn at(&mut self, site: Site) -> Result<&mut Controller, OmError> {
        self.sites.get_mut(&site).ok_or_else(|| {
            OmError::Refused(format!(
                "selection.table: no controller for the site ({site})"
            ))
        })
    }

    /// In site order.
    pub fn controllers(&self) -> impl Iterator<Item = &Controller> {
        self.sites.values()
    }
}

/// A variant without a lossless receipt is no candidate (lossless-first,
/// Q12). Refused with the variant's id.
pub fn require_receipt(
    variant: VariantId,
    receipt: Option<LosslessReceipt>,
) -> Result<LosslessReceipt, OmError> {
    receipt.ok_or_else(|| {
        OmError::Refused(format!(
            "selection.controller: a variant without a lossless receipt is not a candidate \
             (variant={})",
            variant.0
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ewma_weight_is_one_quarter_on_the_new_observation() {
        assert_eq!(ewma_update(100, 200), 125);
        assert_eq!(ewma_update(200, 100), 175);
        assert_eq!(ewma_update(0, 4), 1);
        assert_eq!(ewma_update(u64::MAX, u64::MAX), u64::MAX);
    }

    #[test]
    fn shares_and_tuning_refuse_what_they_state() {
        assert!(ExplorationShare::new(1_001).is_err());
        assert!(ExplorationShare::new(1_000).is_ok());
        assert!(Tuning::new(ExplorationShare::NONE, 1_000, 0, 1).is_err());
        assert!(Tuning::new(ExplorationShare::NONE, 999, 0, 0).is_err());
        assert!(Tuning::new(ExplorationShare::NONE, 999, 0, 1).is_ok());
    }
}
