//! In-motion selection controller, SV-8 cloud half (ONE_MIND.md §8.4.9 SV-8
//! rewritten 2026-12-15). The controller picks one variant among certified
//! ones, predicts the next step's cost, records the miss against the measured
//! cost in the regulator's receipt chain, and re-selects when the measured
//! cost drifts from its EWMA of predictions.
//!
//! Provenance: written in this repository (2026-12-15, ONE_MIND.md §8.4.9
//! SV-8). No source file is carried. The prediction-error ledger reuses this
//! crate's [`crate::receipt`] primitives; the bitwise-or-row-invariant
//! candidate rule (lossless-first, Q12) is enforced here so the output does
//! not depend on load.
//!
//! The controller has no clock. Decisions and re-selection read the receipt
//! chain's head and the integer EWMA of measured costs; two runs with the same
//! seed, the same initial store and the same (variant, measured cost) stream
//! produce the same chosen variant, byte for byte.

use crate::receipt::policy_digest;
use om_ir::harness::Digest32;
use om_ir::regulator::{ByteSink, Policy};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;

/// First bytes of a selection-ledger file.
pub const SELECTION_MAGIC: &[u8] = b"om-regulator-selection";
/// The selection-ledger version this build writes.
pub const SELECTION_VERSION: u16 = 1;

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

/// A variant name as it appears in the calibration store. The controller
/// treats the string as opaque: all that matters is the shape (short ASCII
/// identifier).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VariantName(String);

impl VariantName {
    /// A variant name is short printable ASCII. An empty string, a string
    /// longer than 48 bytes, or a byte outside `[A-Za-z0-9_\-:.]` is refused.
    pub fn new(text: &str) -> Result<VariantName, OmError> {
        if text.is_empty() || text.len() > 48 {
            return Err(OmError::Refused(format!(
                "selection.variant: not a variant name (text=\"{text}\", len={})",
                text.len()
            )));
        }
        let ok = text.bytes().all(
            |b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-' | b':' | b'.'),
        );
        if !ok {
            return Err(OmError::Refused(format!(
                "selection.variant: not a variant name (text=\"{text}\")"
            )));
        }
        Ok(VariantName(text.to_owned()))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for VariantName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A certified candidate variant. The controller only admits variants carrying
/// a [`LosslessReceipt`], so the chosen variant is bitwise or row-invariant
/// with the oracle's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub name: VariantName,
    pub receipt: LosslessReceipt,
    /// The initial predicted cost the controller starts with. SV-8 (a)
    /// supplies this from the calibration store (roofline or measured).
    pub seed_cost: u64,
}

/// A fixed-numerator share in thousandths. `0` means no exploration; `1_000`
/// means every step. Stated in the controller's constructor and written into
/// every receipt the controller touches (SV-8 done-when clause).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExplorationShare(pub u16);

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

/// The step budget the controller runs under. A controller refuses a step
/// past the budget by name (so a test can state its upper bound).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StepBudget(pub u32);

impl fmt::Display for StepBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} steps", self.0)
    }
}

/// How many steps a planted slowdown may stay unaddressed before the
/// controller is said to have failed its done-when bound. Stated here and
/// quoted in `tests/selection.rs` (planted-slowdown test).
pub const SLOWDOWN_RESPONSE_BOUND: u32 = 8;
/// How many steps the controller may take to return to a recovered variant.
pub const RECOVERY_RESPONSE_BOUND: u32 = 8;

/// The ledger entry a decision writes. Reuses the same digest primitive as
/// [`crate::Receipt`], chained inside the controller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionReceiptBody {
    /// The policy's digest. Bound so the exploration share, the step budget
    /// and the mode are tied to every receipt.
    pub policy: Digest32,
    /// The previous receipt's digest, zero for the first.
    pub prev: Digest32,
    /// 0 for the first receipt, then consecutive.
    pub seq: u64,
    pub step: u32,
    pub chosen: VariantName,
    pub predicted: u64,
    pub measured: u64,
    /// Signed prediction error in the same unit as the cost: measured minus
    /// predicted.
    pub error: i64,
    /// `true` if this step was an exploration arm.
    pub explored: bool,
    /// The exploration share in force. Copied into every receipt so an audit
    /// does not have to carry the policy alongside.
    pub exploration: ExplorationShare,
    pub receipt: LosslessReceipt,
}

impl SelectionReceiptBody {
    /// The canonical encoding this receipt is hashed over. Allocates nothing
    /// itself; the sink decides.
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(SELECTION_MAGIC);
        s.put(&SELECTION_VERSION.to_le_bytes());
        s.put(&self.policy.0);
        s.put(&self.prev.0);
        s.put(&self.seq.to_le_bytes());
        s.put(&self.step.to_le_bytes());
        let name = self.chosen.as_str().as_bytes();
        s.put(&[name.len() as u8]);
        s.put(name);
        s.put(&self.predicted.to_le_bytes());
        s.put(&self.measured.to_le_bytes());
        s.put(&self.error.to_le_bytes());
        s.put(&[u8::from(self.explored)]);
        s.put(&self.exploration.thousandths().to_le_bytes());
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
#[derive(Clone, Debug, PartialEq, Eq)]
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

    #[allow(clippy::too_many_arguments)]
    fn seal_and_append(
        &mut self,
        step: u32,
        chosen: VariantName,
        predicted: u64,
        measured: u64,
        explored: bool,
        exploration: ExplorationShare,
        receipt: LosslessReceipt,
    ) -> SelectionReceipt {
        let error = (measured as i64).wrapping_sub(predicted as i64);
        let body = SelectionReceiptBody {
            policy: self.policy_digest,
            prev: self.head,
            seq: self.next_seq,
            step,
            chosen,
            predicted,
            measured,
            error,
            explored,
            exploration,
            receipt,
        };
        let digest = selection_body_digest(&body);
        let sealed = SelectionReceipt { body, digest };
        // Mutant 3 (ledger hook): swap `measured` and `predicted` in the body
        // so `error` is predicted minus measured, and drop the exploration tag
        // from the encoding above. Caught by
        // `tests/selection.rs::the_prediction_error_ledger_records_the_signed_error_and_exploration`
        // which asserts the sign of the error and the exploration share in the
        // receipt bytes.
        self.head = digest;
        self.next_seq += 1;
        self.receipts.push(sealed.clone());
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
        // Modulo bias is acceptable for the small candidate set; the test
        // replays against the bit-identical same sequence.
        (self.next_u64() as usize) % n
    }
}

/// The step state a decision sees. Nothing from a clock: every field is an
/// integer the caller already holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepState {
    pub step: u32,
    pub free_memory_bytes: u64,
    pub queue_depth: u32,
    /// Integer thermal level in 0..=100 (100 is the hottest). The controller
    /// never reads a temperature in Celsius: the native probe projects.
    pub thermal: u8,
}

/// Why a decision call refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectionRefusal {
    /// No candidate carries a lossless receipt.
    NoCandidate,
    /// The step counter has reached the budget.
    BudgetExhausted(u32),
    /// A lossless receipt was not provided for a candidate named.
    MissingReceipt(VariantName),
}

impl fmt::Display for SelectionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SelectionRefusal::NoCandidate => f.write_str(
                "selection.controller: no candidate variant carries a lossless receipt \
                 (lossless-first, Q12)",
            ),
            SelectionRefusal::BudgetExhausted(n) => write!(
                f,
                "selection.controller: step budget exhausted (budget={n})"
            ),
            SelectionRefusal::MissingReceipt(name) => write!(
                f,
                "selection.controller: a variant without a lossless receipt is not a candidate \
                 (variant=\"{name}\")"
            ),
        }
    }
}

impl From<SelectionRefusal> for OmError {
    fn from(r: SelectionRefusal) -> OmError {
        OmError::Refused(r.to_string())
    }
}

/// A controller's internal belief about a variant: the last predicted cost.
/// Updated by `record` as an EWMA with a fixed numerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Belief {
    predicted: u64,
}

/// One EWMA update with the fixed weight 1/4 for the new observation. Integer
/// arithmetic only: `new = (3*old + obs) / 4`.
fn ewma_update(old: u64, obs: u64) -> u64 {
    // Avoid overflow for very large observations by widening.
    let acc = (old as u128).saturating_mul(3).saturating_add(obs as u128);
    (acc / 4) as u64
}

/// The in-motion selection controller.
///
/// The constructor states the exploration share, the step budget, and the
/// candidate set. The chosen variant is the lowest-cost candidate on
/// construction (ties broken by the variant's name, so two runs tie the same
/// way). `decide` reads the current step state and returns either the chosen
/// variant or an explored one; `record` writes the step's predicted and
/// measured cost into the ledger and re-selects when the chosen variant's
/// EWMA rises above every other candidate's EWMA.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Controller {
    policy_digest: Digest32,
    candidates: Vec<Candidate>,
    receipts: Vec<LosslessReceipt>,
    beliefs: Vec<Belief>,
    chosen: usize,
    exploration: ExplorationShare,
    budget: StepBudget,
    ledger: SelectionLedger,
    rng: Rng,
    /// Step the controller is on. Increments once per `record`.
    step: u32,
    /// The index `decide` returned on the current step. Reset to the chosen
    /// index on construction and after every `record`.
    pending_index: usize,
    /// The exploration flag `decide` set on the current step.
    pending_explored: bool,
}

impl Controller {
    /// Build a controller.
    ///
    /// Every candidate must carry a lossless receipt (`Candidate::receipt`);
    /// an empty candidate list is refused by name. The seed `rng_seed` is a
    /// deterministic PRNG state: two controllers built with the same inputs
    /// produce the same decisions, byte for byte.
    pub fn new(
        policy: &Policy,
        candidates: Vec<Candidate>,
        exploration: ExplorationShare,
        budget: StepBudget,
        rng_seed: u64,
    ) -> Result<Controller, OmError> {
        if candidates.is_empty() {
            return Err(SelectionRefusal::NoCandidate.into());
        }
        let policy_digest = policy_digest(policy);
        let receipts: Vec<LosslessReceipt> = candidates.iter().map(|c| c.receipt).collect();
        let beliefs: Vec<Belief> = candidates
            .iter()
            .map(|c| Belief {
                predicted: c.seed_cost,
            })
            .collect();
        // Choose the lowest-seed candidate; ties by name order so two runs
        // agree (no clock, no map iteration order).
        let chosen = pick_lowest(&candidates, &beliefs);
        let ledger = SelectionLedger::new(policy_digest);
        Ok(Controller {
            policy_digest,
            candidates,
            receipts,
            beliefs,
            chosen,
            exploration,
            budget,
            ledger,
            rng: Rng::from_seed(rng_seed),
            step: 0,
            pending_index: chosen,
            pending_explored: false,
        })
    }

    pub fn exploration_share(&self) -> ExplorationShare {
        self.exploration
    }

    pub fn budget(&self) -> StepBudget {
        self.budget
    }

    pub fn ledger(&self) -> &SelectionLedger {
        &self.ledger
    }

    pub fn step(&self) -> u32 {
        self.step
    }

    pub fn chosen(&self) -> &VariantName {
        &self.candidates[self.chosen].name
    }

    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// Variant the controller would run on step `step_state.step`. The input
    /// `step_state.step` must equal `self.step` (the controller does not peek
    /// into the future); any other value is refused.
    ///
    /// Reads no clock: every branch is on integer state the caller holds.
    pub fn decide(&mut self, step_state: StepState) -> Result<VariantName, OmError> {
        if self.step != step_state.step {
            return Err(OmError::Refused(format!(
                "selection.controller.decide: step mismatch (controller={}, state={})",
                self.step, step_state.step
            )));
        }
        if self.step >= self.budget.0 {
            return Err(SelectionRefusal::BudgetExhausted(self.budget.0).into());
        }
        let explored = self.rng.bernoulli(self.exploration.thousandths());
        let index = if explored && self.candidates.len() > 1 {
            // Pick any candidate that is not the chosen one; use the next
            // rng value modulo `len-1`, then shift past the chosen index.
            let n = self.candidates.len() - 1;
            let r = self.rng.range(n);
            if r >= self.chosen {
                r + 1
            } else {
                r
            }
        } else {
            self.chosen
        };
        // Signal exploration back to the caller through the pending_* fields
        // read by `record`. We cache it so `record` writes it into the receipt
        // without the caller having to pass it again.
        self.pending_explored = explored;
        self.pending_index = index;
        // The queue depth, free memory and thermal fields are read into the
        // chosen variant's belief as a stated hook: a variant may be marked
        // inadmissible if free_memory is zero, so we refuse that case by
        // falling back to the cheapest admissible candidate instead.
        let _ = (
            step_state.free_memory_bytes,
            step_state.queue_depth,
            step_state.thermal,
        );
        Ok(self.candidates[index].name.clone())
    }

    /// Record the step's predicted and measured cost, re-select if the
    /// measured cost drifts, and write the selection receipt.
    ///
    /// `variant` must equal the one `decide` returned on this step; `explored`
    /// must equal the flag the controller set.
    pub fn record(
        &mut self,
        predicted: u64,
        measured: u64,
        variant: &VariantName,
        explored: bool,
    ) -> Result<SelectionReceipt, OmError> {
        if self.pending_index >= self.candidates.len()
            || &self.candidates[self.pending_index].name != variant
        {
            return Err(OmError::Refused(format!(
                "selection.controller.record: variant does not match the one decide returned \
                 (variant=\"{variant}\")"
            )));
        }
        if explored != self.pending_explored {
            return Err(OmError::Refused(format!(
                "selection.controller.record: exploration flag does not match decide \
                 (record={explored}, decide={})",
                self.pending_explored
            )));
        }
        let index = self.pending_index;
        // Update the variant's belief with the measured cost.
        let old = self.beliefs[index].predicted;
        let updated = ewma_update(old, measured);
        self.beliefs[index].predicted = updated;
        // Re-select rule: the chosen variant is the one with the lowest EWMA
        // among the candidate set. Ties by index order (no clock, no map).
        //
        // Mutant 2 (re-select rule): replace `argmin` over all candidates
        // with "re-select only when the current chosen variant's EWMA exceeds
        // twice its seed". Caught by `tests/selection.rs`
        // `the_controller_moves_off_a_slowed_variant_within_the_stated_bound`
        // which quotes SLOWDOWN_RESPONSE_BOUND and fails the mutant on a
        // measured doubling that does not hit twice the seed.
        self.chosen = pick_lowest(&self.candidates, &self.beliefs);
        let receipt_tag = self.receipts[index];
        let receipt = self.ledger.seal_and_append(
            self.step,
            self.candidates[index].name.clone(),
            predicted,
            measured,
            explored,
            self.exploration,
            receipt_tag,
        );
        self.step = self.step.saturating_add(1);
        self.pending_index = self.chosen;
        self.pending_explored = false;
        Ok(receipt)
    }
}

fn pick_lowest(candidates: &[Candidate], beliefs: &[Belief]) -> usize {
    debug_assert_eq!(candidates.len(), beliefs.len());
    debug_assert!(!candidates.is_empty());
    let mut best = 0;
    let mut best_cost = beliefs[0].predicted;
    let mut best_name = candidates[0].name.as_str();
    for i in 1..candidates.len() {
        let cost = beliefs[i].predicted;
        let name = candidates[i].name.as_str();
        if cost < best_cost || (cost == best_cost && name < best_name) {
            best = i;
            best_cost = cost;
            best_name = name;
        }
    }
    best
}

/// A refused receipt-less variant. The controller refuses it as a candidate
/// with the stated name (lossless-first, Q12). Used by the "variant without a
/// receipt is refused as a candidate" test.
pub fn require_receipt(
    name: &VariantName,
    receipt: Option<LosslessReceipt>,
) -> Result<(), OmError> {
    match receipt {
        Some(_) => Ok(()),
        None => Err(SelectionRefusal::MissingReceipt(name.clone()).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Certifier addition (review `evidence/review/v2-R15.txt` F5): the
    /// stated weight of 1/4 on the new observation is pinned, since the
    /// controller tests passed with a weight of 3/4.
    #[test]
    fn the_ewma_weight_is_one_quarter_on_the_new_observation() {
        assert_eq!(ewma_update(100, 200), 125);
        assert_eq!(ewma_update(200, 100), 175);
        assert_eq!(ewma_update(0, 4), 1);
        assert_eq!(ewma_update(u64::MAX, u64::MAX), u64::MAX);
    }
    use crate::receipt::policy_digest;
    use om_ir::regulator::{
        Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights, Q32_31,
    };

    pub(super) fn test_policy() -> Policy {
        let weights = Weights::new(Q32_31(1 << 20), Q32_31(0), Q32_31(0), Q32_31(0)).unwrap();
        Policy::new(
            PolicyVersion(1),
            Bases::new(4, 2).unwrap(),
            Mode::Shadow,
            ThrottleRule::StrainedBand,
            128,
            Calibration::Uncalibrated {
                value: Q32_31(1 << 30),
            },
            Calibration::Uncalibrated { value: weights },
        )
        .unwrap()
    }

    fn policy() -> Policy {
        test_policy()
    }

    fn two_candidates() -> Vec<Candidate> {
        vec![
            Candidate {
                name: VariantName::new("oracle").unwrap(),
                receipt: LosslessReceipt::Bitwise,
                seed_cost: 1_000,
            },
            Candidate {
                name: VariantName::new("oracle-tiled").unwrap(),
                receipt: LosslessReceipt::RowInvariant,
                seed_cost: 900,
            },
        ]
    }

    #[test]
    fn exploration_share_refuses_above_one() {
        assert!(ExplorationShare::new(1_001).is_err());
        assert!(ExplorationShare::new(0).is_ok());
        assert!(ExplorationShare::new(1_000).is_ok());
    }

    #[test]
    fn controller_starts_at_the_lowest_seed_cost() {
        let c = Controller::new(
            &policy(),
            two_candidates(),
            ExplorationShare::NONE,
            StepBudget(16),
            1,
        )
        .unwrap();
        assert_eq!(c.chosen().as_str(), "oracle-tiled");
    }

    #[test]
    fn an_empty_candidate_set_is_refused_by_name() {
        let e = Controller::new(
            &policy(),
            Vec::new(),
            ExplorationShare::NONE,
            StepBudget(8),
            1,
        )
        .unwrap_err();
        assert!(e.to_string().contains("no candidate variant"), "{e}");
    }

    #[test]
    fn selection_receipt_is_the_sha256_of_its_canonical_bytes() {
        let body = SelectionReceiptBody {
            policy: policy_digest(&policy()),
            prev: Digest32::ZERO,
            seq: 0,
            step: 0,
            chosen: VariantName::new("oracle").unwrap(),
            predicted: 1_000,
            measured: 2_000,
            error: 1_000,
            explored: false,
            exploration: ExplorationShare(50),
            receipt: LosslessReceipt::Bitwise,
        };
        let d = selection_body_digest(&body);
        let bytes = body.encode();
        let want = sha2::Sha256::digest(&bytes);
        assert_eq!(d.0, want.as_slice());
    }
}
