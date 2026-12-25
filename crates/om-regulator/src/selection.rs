//! In-motion selection controller, SV-8 cloud half (ONE_MIND.md §8.4.9 SV-8).
//! One controller serves one site: one kernel operation in one band. It picks
//! one variant among the lossless alternatives the registry offers there,
//! predicts the step's cost from its own belief, records the miss against the
//! measured cost in a receipt chain, and re-selects.
//!
//! Provenance: written in this repository (2026-12-15), rewritten 2026-12-18
//! after `evidence/review/kernel-policy-R15.txt`, and its switch rule
//! rewritten the same day after `evidence/review/sv8-join-R15.txt` (blockers
//! B1 and B2). No source file is carried.
//!
//! Vocabulary: a site is `(OperationId, BandId)` and a candidate is a
//! `VariantId`, the same ids the kernel registry (`om_engine_ir::kernel`,
//! `om_intel::kernels`) and the v2 run receipts use. An id the vocabulary
//! does not hold is refused by name. Costs are nanoseconds per row of the
//! pass, the registry's unit.
//!
//! What the controller holds of a candidate is the costs of its last
//! consecutive runs, at most [`Tuning::window`] of them. A run of a variant
//! that is not the chosen one and did not run on the step before starts a
//! new window, so a value from another time is never mixed with a new one.
//! The chosen variant's window slides across the steps another candidate
//! took, unless it went stale.
//!
//! The rule, in the order `decide` applies it:
//!
//! 1. A candidate with no measured cost is run first (reason `unmeasured`).
//!    The controller never ranks on a guess. A width candidate that holds
//!    only a seed cost is also run once (same reason) after step
//!    `stale_after`: a seed stored too high never leads, so nothing else
//!    would measure it.
//! 2. A candidate *leads* when the highest cost in its window is below the
//!    lowest cost in the chosen variant's window by more than the stated
//!    hysteresis. If the leading candidate with the lowest such cost is
//!    stale, or its window is not full, it is run to confirm (reason
//!    `confirm`).
//! 3. With the stated exploration share, one other candidate is run
//!    (reason `explore`).
//! 4. Otherwise the chosen variant runs (reason `exploit`).
//!
//! `record` switches only when the chosen variant's window and the leading
//! candidate's are both full and fresh, and the dwell since the last switch
//! has passed (ONE_MIND.md §3.4.5: hysteresis and cool-down are required of
//! any in-motion policy). The dwell starts at the stated cool-down. A switch
//! away from a choice that held for less than twice the dwell doubles it. A
//! switch away from one that held longer halves it, never below the
//! cool-down, if the choice before that one held as well: one long hold
//! between two short ones gives nothing back. The dwell never grows past
//! [`Tuning::dwell_ceiling`] (version 4). So a switch says: every one of the
//! candidate's last `window` consecutive runs was cheaper, by more than the
//! hysteresis, than every one of the chosen variant's last `window` runs.
//! The margin therefore grows with the measured spread of both, and the
//! candidate's evidence is as long as the incumbent's.
//!
//! What follows from the rule, and what does not:
//!
//! - A candidate whose cost returns above the chosen variant's band-lowered
//!   minimum at least once in every `window` consecutive runs is never
//!   switched to, whatever its mean.
//! - A cost level that holds for `window` consecutive runs or more can be
//!   followed, `2 * window` steps late at most once the dwell has passed
//!   ([`Tuning::slowdown_response_bound`]). No rule that answers a slowdown
//!   in a bounded number of steps can tell a series that alternates between
//!   two such levels from a real change, so the dwell does it by outcome: as
//!   long as every second choice or more is left before it held twice the
//!   dwell, the dwell grows, and `n` early leavings take more than
//!   `cooldown * (2^(n-1) - 1)` steps, until the dwell reaches
//!   [`Tuning::dwell_ceiling`]; from there such a series is followed at
//!   most once per ceiling. Levels that all hold for more than twice the
//!   dwell are followed each time. Version 3 had no ceiling, and a dwell
//!   pumped by deliberate swaps made the controller deaf to a real
//!   slowdown for as long as the dwell (the review's S7: 32,767 steps); the
//!   worst case is now [`Tuning::worst_slowdown_response`].
//! - The mirror of the first bullet (finding N2, the incumbent lock): a
//!   chosen variant whose cost falls below every candidate's band-raised
//!   maximum at least once in every `window` consecutive runs is never
//!   left, whatever its mean. One cheap run in a window is enough; the
//!   review's S2 kept A at 800 / 2,000 (mean 1,400) against a steady 1,000
//!   for 5,000 steps at half-periods 6 and 7, +36 % to +38 % over the
//!   better fixed arm. Exploration does not break a lock whose cheap runs
//!   come in phases. The rule is not changed for it: any switch statistic
//!   that answers a real change in bounded time can be held by such a
//!   series (the first bullet's argument). It is held to PR-SV8-1's kill
//!   criterion (within 0.965 of the better fixed arm) on real timings.
//! - The price of these limits (finding N3) is measured, not bounded: for
//!   the review's S2 series under version 4, `tests/selection.rs` states
//!   the excess over the better fixed arm. Against version 3 the ceiling
//!   lowers it at half-period 8 and raises it at 16; at 800 / 2,000 it
//!   stays 11 % to 13 %, outside the kill criterion in simulation.
//! - Two variants of equal mean cost under noise wider than the hysteresis
//!   can still be switched between, with a probability that falls
//!   geometrically in `window`. `tests/selection.rs` states the counts for
//!   its tuning.
//!
//! An exact tie is never broken silently. The first choice among equal or
//! absent seed costs goes to the lower variant id and the ledger's header
//! names that rule; two leading candidates of equal cost go to the lower
//! variant id and the step's receipt names it. A candidate never takes the
//! chosen variant's place on a tie: leading is a strict inequality.
//!
//! Packet SC-4 (`evidence/review/sched-concurrency-r22.txt` D1): the same
//! controller over another vocabulary, [`Vocabulary::Width`]. Its candidates
//! are scheduler widths (the most sequences a step may hold), the candidate
//! id is the width itself, the site is [`WIDTH_SITE`], and every candidate's
//! receipt is [`LosslessReceipt::RowInvariant`]: a width changes only when a
//! row runs, never its bits (rows are row-invariant, S-7c). The rule, the
//! tuning, the ledger and its replay are the kernel vocabulary's; a kernel
//! ledger's bytes are unchanged (the header encodes the vocabulary only for
//! widths). Built with [`Controller::new_widths`].
//!
//! The controller has no clock. Its ledger opens with a header that holds
//! everything a replay needs besides the measured costs (policy, site,
//! tuning, candidates with their seed costs, where the seeds came from, the
//! rng seed), and [`SelectionLedger::replay`] rebuilds the run from the
//! header and the measured costs and refuses any receipt that differs.

use crate::ir::regulator::{ByteSink, Policy};
use crate::receipt::policy_digest;
use om_engine_ir::ids::{BandId, OperationId, VariantId};
use om_engine_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// First bytes of a selection-ledger file.
pub const SELECTION_MAGIC: &[u8] = b"om-regulator-selection";
/// The selection-ledger version this build writes. It stands for the rule in
/// the module text; every number the rule reads is in [`Tuning`].
/// Version 4 (packet SC-8, finding N1 of `evidence/review/sv8-join-R15.txt`):
/// the dwell has a ceiling, [`Tuning::dwell_ceiling`]. Version 3 had none.
pub const SELECTION_VERSION: u16 = 4;

/// The largest cost the controller takes, in nanoseconds per row. Above it a
/// signed prediction error would not fit the receipt's field.
pub const MAX_COST: u64 = i64::MAX as u64;

/// What makes a candidate lossless at its site: how its rows relate to the
/// rows of its family's definition (K-R2). It says nothing about the family's
/// own parity with a reference; that is the registry entry's `certified`
/// rows. A variant without one of these is not a candidate (lossless-first,
/// Q12).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LosslessReceipt {
    /// The variant names its family: its rows are the family's rows by
    /// definition (`om_engine_ir::kernel::Family::Own`).
    FamilyDefinition,
    /// Each row is bit-equal to the row the family's variant computes, shown
    /// by the test the registry entry names
    /// (`om_engine_ir::kernel::Family::EqualTo`).
    FamilyEqualRows,
    /// Packet SC-4. A scheduler width: it decides when a row runs, never its
    /// bits, because rows are row-invariant (S-7c). Only a width candidate
    /// carries it.
    RowInvariant,
}

impl LosslessReceipt {
    pub const fn name(self) -> &'static str {
        match self {
            LosslessReceipt::FamilyDefinition => "family-definition",
            LosslessReceipt::FamilyEqualRows => "family-equal-rows",
            LosslessReceipt::RowInvariant => "row-invariant",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            LosslessReceipt::FamilyDefinition => 0x01,
            LosslessReceipt::FamilyEqualRows => 0x02,
            LosslessReceipt::RowInvariant => 0x03,
        }
    }
}

impl fmt::Display for LosslessReceipt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Packet SC-4. What a controller's candidate ids name.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Vocabulary {
    /// Kernel variants at a kernel site (`om_engine_ir::kernel`).
    Kernel,
    /// Scheduler widths at [`WIDTH_SITE`]: the id is the width, at least 1.
    Width,
}

impl Vocabulary {
    pub const fn name(self) -> &'static str {
        match self {
            Vocabulary::Kernel => "kernel",
            Vocabulary::Width => "width",
        }
    }
}

/// Packet SC-4. The site of a width controller: no kernel operation or band
/// holds these ids, so a width ledger cannot be read as a kernel's.
pub const WIDTH_SITE: Site = Site {
    operation: OperationId(u16::MAX),
    band: BandId(u16::MAX),
};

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
/// a [`LosslessReceipt`], so the rows are the family's rows whichever one
/// runs.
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

/// The controller's stated parameters: every number its rule reads. They are
/// in the ledger's header and in every receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tuning {
    /// Share of steps on which another candidate is run to keep its belief
    /// current.
    pub exploration: ExplorationShare,
    /// A candidate's highest recent cost must be below the chosen variant's
    /// lowest recent cost by more than this many thousandths of the latter.
    pub hysteresis: u16,
    /// Steps after a switch during which no further switch is made, at the
    /// least: the floor of the controller's dwell (see the module text).
    pub cooldown: u32,
    /// A belief not measured for more than this many steps is stale: it may
    /// prompt a confirming run but not a switch.
    pub stale_after: u32,
    /// Consecutive runs a switch compares, of the candidate and of the
    /// chosen variant alike.
    pub window: u16,
}

impl Tuning {
    /// Refused by name:
    /// - a hysteresis of zero (any lower sample would lead) or of 1 or more
    ///   (nothing could lead);
    /// - a cool-down of zero (§3.4.5 requires one);
    /// - a window below 2 (one sample is not a ranking);
    /// - a `stale_after` below the window (the chosen variant's belief would
    ///   go stale during the confirming runs, so nothing could switch).
    pub fn new(
        exploration: ExplorationShare,
        hysteresis: u16,
        cooldown: u32,
        stale_after: u32,
        window: u16,
    ) -> Result<Tuning, OmError> {
        let refuse = |what: &str| {
            Err(OmError::Refused(format!(
                "selection.tuning: {what} (hysteresis={hysteresis}/{}, cooldown={cooldown}, \
                 stale_after={stale_after}, window={window})",
                ExplorationShare::DENOM
            )))
        };
        if hysteresis == 0 {
            return refuse("a hysteresis of zero is no band");
        }
        if u32::from(hysteresis) >= ExplorationShare::DENOM {
            return refuse("a hysteresis of 1 or more lets nothing lead");
        }
        if cooldown == 0 {
            return refuse("a cool-down of zero is no cool-down");
        }
        if window < 2 {
            return refuse("a window below 2 ranks on one sample");
        }
        if stale_after < u32::from(window) {
            return refuse("stale_after is below the window");
        }
        Ok(Tuning {
            exploration,
            hysteresis,
            cooldown,
            stale_after,
            window,
        })
    }

    /// Steps within which the controller leaves a chosen variant that alone
    /// became dearer than another candidate by more than the hysteresis, on
    /// every run, counted from the first dear run: `window` runs until every
    /// recent run of it is dear, then `window` confirming runs of the other.
    /// It holds when no exploration step falls among them and the dwell has
    /// passed.
    pub const fn slowdown_response_bound(&self) -> u32 {
        2 * self.window as u32
    }

    /// Steps within which the controller returns to a variant, counted from
    /// the first run that showed it cheaper by more than the hysteresis:
    /// that run and `window - 1` confirming runs. It holds when the dwell has
    /// passed.
    pub const fn recovery_response_bound(&self) -> u32 {
        self.window as u32
    }

    /// The most the dwell grows to (version 4, finding N1 of
    /// `evidence/review/sv8-join-R15.txt`): `stale_after`, or the cool-down
    /// when that is longer. Derived, not fitted: `stale_after` is the
    /// controller's own horizon past which a measurement is no evidence for
    /// a switch, and the dwell is evidence of the same kind (earlier choices
    /// were left early) used to hold the present choice, so it gets the same
    /// horizon. The cool-down stays its floor (ONE_MIND.md §3.4.5).
    pub const fn dwell_ceiling(&self) -> u32 {
        if self.stale_after > self.cooldown {
            self.stale_after
        } else {
            self.cooldown
        }
    }

    /// Steps within which the controller leaves a chosen variant that alone
    /// became dearer, whatever the dwell stands at: the dwell's ceiling,
    /// then [`Tuning::slowdown_response_bound`]. It holds when no
    /// exploration step falls among them.
    pub const fn worst_slowdown_response(&self) -> u32 {
        self.dwell_ceiling()
            .saturating_add(self.slowdown_response_bound())
    }

    fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(&self.exploration.thousandths().to_le_bytes());
        s.put(&self.hysteresis.to_le_bytes());
        s.put(&self.cooldown.to_le_bytes());
        s.put(&self.stale_after.to_le_bytes());
        s.put(&self.window.to_le_bytes());
    }
}

/// Why `decide` returned the variant it did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Reason {
    /// The variant had no measured cost.
    Unmeasured,
    /// A leading candidate whose window was stale or not full was run to
    /// confirm it.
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

/// Whether a step met an exact tie, and the rule that answered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tie {
    /// No tie.
    None,
    /// Two or more leading candidates had the same cost; the one with the
    /// lower variant id was taken.
    LeadersByLowerId,
}

impl Tie {
    pub const fn name(self) -> &'static str {
        match self {
            Tie::None => "none",
            Tie::LeadersByLowerId => "leaders-by-lower-id",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Tie::None => 0x00,
            Tie::LeadersByLowerId => 0x01,
        }
    }
}

/// The rule that made the first choice, before any step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum InitialRule {
    /// There is one candidate.
    Only,
    /// One candidate's seed cost is the lowest.
    LowestSeed,
    /// Two or more candidates share the lowest seed cost; the lower variant
    /// id was taken.
    SeedTieByLowerId,
    /// No candidate has a seed cost; the lower variant id was taken.
    NoSeedByLowerId,
}

impl InitialRule {
    pub const fn name(self) -> &'static str {
        match self {
            InitialRule::Only => "only",
            InitialRule::LowestSeed => "lowest-seed",
            InitialRule::SeedTieByLowerId => "seed-tie-by-lower-id",
            InitialRule::NoSeedByLowerId => "no-seed-by-lower-id",
        }
    }

    const fn tag(self) -> u8 {
        match self {
            InitialRule::Only => 0x01,
            InitialRule::LowestSeed => 0x02,
            InitialRule::SeedTieByLowerId => 0x03,
            InitialRule::NoSeedByLowerId => 0x04,
        }
    }
}

/// What `decide` returns: the variant to run on this step, and why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decision {
    pub variant: VariantId,
    pub reason: Reason,
}

struct HashSink(Sha256);

impl ByteSink for HashSink {
    fn put(&mut self, bytes: &[u8]) {
        self.0.update(bytes);
    }
}

/// What opens a ledger: everything that decides a run besides its measured
/// costs. The first receipt's `prev` is this header's digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionHeader {
    /// The regulator policy's digest.
    pub policy: Digest32,
    pub site: Site,
    pub tuning: Tuning,
    /// The seed of the exploration draws.
    pub rng_seed: u64,
    /// What the seed costs were read from: a digest the caller states, for
    /// the calibration store its key. `None` exactly when no candidate has
    /// a seed cost.
    pub seeds_from: Option<Digest32>,
    /// By variant id.
    pub candidates: Vec<Candidate>,
    /// The first chosen variant.
    pub initial: VariantId,
    pub initial_rule: InitialRule,
    /// Packet SC-4. What the candidate ids name.
    pub vocabulary: Vocabulary,
}

impl SelectionHeader {
    /// The canonical encoding the header is hashed over.
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(SELECTION_MAGIC);
        s.put(b"-header");
        // Packet SC-4: a kernel header's bytes are as before; a width
        // header says so before anything else.
        if self.vocabulary == Vocabulary::Width {
            s.put(b"-width");
        }
        s.put(&SELECTION_VERSION.to_le_bytes());
        s.put(&self.policy.0);
        s.put(&self.site.operation.0.to_le_bytes());
        s.put(&self.site.band.0.to_le_bytes());
        self.tuning.encode_into(s);
        s.put(&self.rng_seed.to_le_bytes());
        s.put(&[u8::from(self.seeds_from.is_some())]);
        s.put(&self.seeds_from.unwrap_or(Digest32::ZERO).0);
        s.put(&(self.candidates.len() as u32).to_le_bytes());
        for c in &self.candidates {
            s.put(&c.variant.0.to_le_bytes());
            s.put(&[c.receipt.tag()]);
            s.put(&[u8::from(c.seed_cost.is_some())]);
            s.put(&c.seed_cost.unwrap_or(0).to_le_bytes());
        }
        s.put(&self.initial.0.to_le_bytes());
        s.put(&[self.initial_rule.tag()]);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    /// SHA-256 of the canonical encoding.
    pub fn digest(&self) -> Digest32 {
        let mut sink = HashSink(Sha256::new());
        self.encode_into(&mut sink);
        Digest32(sink.0.finalize().into())
    }
}

/// The ledger entry one step writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionReceiptBody {
    /// The regulator policy's digest.
    pub policy: Digest32,
    /// The previous receipt's digest; the header's digest for the first.
    pub prev: Digest32,
    /// 0 for the first receipt, then consecutive.
    pub seq: u64,
    pub step: u64,
    pub site: Site,
    /// The variant that ran.
    pub ran: VariantId,
    pub reason: Reason,
    /// The controller's belief of the variant's cost before the step: the
    /// mean of its window, or its seed cost when it had not run. `None`
    /// when it had neither.
    pub predicted: Option<u64>,
    pub measured: u64,
    /// Measured minus predicted, in the cost's unit. Zero when there was no
    /// prediction.
    pub error: i64,
    /// The chosen variant after this step's re-selection.
    pub chosen: VariantId,
    /// Whether this step's confirming run or switch met an exact tie.
    pub tie: Tie,
    /// Steps after the last switch during which no further switch is made,
    /// as it stands after this step.
    pub dwell: u32,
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
        s.put(&[self.tie.tag()]);
        s.put(&self.dwell.to_le_bytes());
        self.tuning.encode_into(s);
        s.put(&[self.receipt.tag()]);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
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

/// The controller's prediction-error ledger: a header, then a hash chain of
/// [`SelectionReceipt`]s under one policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectionLedger {
    header: SelectionHeader,
    receipts: Vec<SelectionReceipt>,
    head: Digest32,
    next_seq: u64,
}

impl SelectionLedger {
    fn new(header: SelectionHeader) -> SelectionLedger {
        let head = header.digest();
        SelectionLedger {
            header,
            receipts: Vec::new(),
            head,
            next_seq: 0,
        }
    }

    pub fn header(&self) -> &SelectionHeader {
        &self.header
    }

    /// The last receipt's digest; the header's digest while there is none.
    pub fn head(&self) -> Digest32 {
        self.head
    }

    /// Receipts of the chain, those dropped included.
    pub fn len(&self) -> usize {
        self.next_seq as usize
    }

    pub fn is_empty(&self) -> bool {
        self.next_seq == 0
    }

    /// The receipts held: all, unless [`Controller::drop_receipts`] was used.
    pub fn receipts(&self) -> &[SelectionReceipt] {
        &self.receipts
    }

    fn seal_and_append(&mut self, mut body: SelectionReceiptBody) -> SelectionReceipt {
        body.policy = self.header.policy;
        body.prev = self.head;
        body.seq = self.next_seq;
        let digest = selection_body_digest(&body);
        let sealed = SelectionReceipt { body, digest };
        self.head = digest;
        self.next_seq += 1;
        self.receipts.push(sealed);
        sealed
    }

    /// Rebuild the run from the header and the measured cost of each
    /// receipt, under `policy`, and compare. Refused by name: a policy that
    /// is not the header's, a header the controller would not have written,
    /// the first receipt that differs from the one the rebuilt controller
    /// writes (its decision, its prediction, its re-selection or its place
    /// in the chain), a head that is not the last receipt's digest.
    pub fn replay(&self, policy: &Policy) -> Result<(), OmError> {
        let refuse = |what: &str, detail: String| {
            Err(OmError::Refused(format!(
                "selection.ledger.replay: {what} ({}, {detail})",
                self.header.site
            )))
        };
        if self.receipts.len() != self.len() {
            return refuse(
                "receipts were dropped from the ledger",
                format!("held={}, written={}", self.receipts.len(), self.len()),
            );
        }
        let h = &self.header;
        let mut again = Controller::build(
            h.vocabulary,
            policy,
            h.site,
            h.candidates.clone(),
            h.tuning,
            h.rng_seed,
            h.seeds_from,
        )?;
        if again.ledger.header != *h {
            return refuse(
                "the header is not the one a controller writes for its contents",
                format!(
                    "policy={}, initial={}, rule={}",
                    if again.ledger.header.policy == h.policy {
                        "same"
                    } else {
                        "differs"
                    },
                    h.initial.0,
                    h.initial_rule.name()
                ),
            );
        }
        for (seq, kept) in self.receipts.iter().enumerate() {
            again.decide(kept.body.step)?;
            let made = again.record(kept.body.measured)?;
            if made != *kept {
                return refuse(
                    "a receipt differs from the replayed one",
                    format!(
                        "seq={seq}, kept: ran={} reason={} chosen={}, replayed: ran={} \
                         reason={} chosen={}",
                        kept.body.ran.0,
                        kept.body.reason,
                        kept.body.chosen.0,
                        made.body.ran.0,
                        made.body.reason,
                        made.body.chosen.0
                    ),
                );
            }
        }
        if again.ledger.head != self.head {
            return refuse(
                "the head is not the last receipt's digest",
                format!("receipts={}", self.receipts.len()),
            );
        }
        Ok(())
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

/// What the controller holds of one candidate.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Belief {
    /// The cost the calibration store held, if any. Read only until the
    /// variant's first run in this controller.
    seed: Option<u64>,
    /// The costs of the last consecutive runs, oldest first, at most
    /// `Tuning::window` of them. Empty until the first run.
    window: VecDeque<u64>,
    /// The step of the last run of the variant inside this controller.
    /// `None` for a belief that is only a seed: a seed is stale from the
    /// start, so it is confirmed before it can cause a switch.
    measured_at: Option<u64>,
}

impl Belief {
    /// The highest recent cost; the seed when the variant has not run.
    fn high(&self) -> Option<u64> {
        self.window.iter().copied().max().or(self.seed)
    }

    /// The lowest recent cost; the seed when the variant has not run.
    fn low(&self) -> Option<u64> {
        self.window.iter().copied().min().or(self.seed)
    }

    /// The mean of the window, rounded down; the seed when the variant has
    /// not run.
    fn mean(&self) -> Option<u64> {
        if self.window.is_empty() {
            return self.seed;
        }
        let sum: u128 = self.window.iter().map(|&c| u128::from(c)).sum();
        Some((sum / self.window.len() as u128) as u64)
    }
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
    /// Steps after the last switch during which no further switch is made.
    dwell: u32,
    /// Whether the choice before the present one held for twice the dwell.
    settled: bool,
    /// What `decide` returned for the current step, until `record`.
    pending: Option<(usize, Reason, Tie)>,
}

impl Controller {
    /// Build a controller.
    ///
    /// Refused by name: a site or a variant whose id the kernel vocabulary
    /// (`om_engine_ir::kernel`) does not hold; an empty candidate list; a variant
    /// listed twice; a seed cost of zero or above [`MAX_COST`]; a seed cost
    /// with no `seeds_from`, or a `seeds_from` with no seed cost.
    ///
    /// The first chosen variant is the one with the lowest seed cost; among
    /// equal lowest seeds, and when there is no seed, the lower variant id.
    /// The header names which of those it was.
    pub fn new(
        policy: &Policy,
        site: Site,
        candidates: Vec<Candidate>,
        tuning: Tuning,
        rng_seed: u64,
        seeds_from: Option<Digest32>,
    ) -> Result<Controller, OmError> {
        Controller::build(
            Vocabulary::Kernel,
            policy,
            site,
            candidates,
            tuning,
            rng_seed,
            seeds_from,
        )
    }

    /// Packet SC-4. A controller whose candidates are the scheduler widths
    /// `widths` (each at least 1, at most `u16::MAX`), at [`WIDTH_SITE`],
    /// each with [`LosslessReceipt::RowInvariant`]. `seeds` is where the
    /// seed costs came from and the cost by width. The rule is the kernel
    /// vocabulary's, plus the one run of a seeded width (module text).
    /// Refused by name as [`Controller::new`] refuses, a width of zero or
    /// above `u16::MAX`, and a seed for a width that is no candidate.
    pub fn new_widths(
        policy: &Policy,
        widths: &[u32],
        seeds: Option<(Digest32, &BTreeMap<u32, u64>)>,
        tuning: Tuning,
        rng_seed: u64,
    ) -> Result<Controller, OmError> {
        let stray = seeds.and_then(|(_, costs)| costs.keys().find(|w| !widths.contains(w)));
        if let Some(w) = stray {
            return Err(OmError::Refused(format!(
                "selection.controller: a seed cost for a width that is no candidate \
                 ({WIDTH_SITE}, width={w})"
            )));
        }
        let mut candidates = Vec::with_capacity(widths.len());
        for &w in widths {
            let id = u16::try_from(w).ok().filter(|&id| id >= 1).ok_or_else(|| {
                OmError::Refused(format!(
                    "selection.controller: a width outside 1..=65535 is no candidate \
                     ({WIDTH_SITE}, width={w})"
                ))
            })?;
            candidates.push(Candidate {
                variant: VariantId(id),
                receipt: LosslessReceipt::RowInvariant,
                seed_cost: seeds.and_then(|(_, costs)| costs.get(&w).copied()),
            });
        }
        Controller::build(
            Vocabulary::Width,
            policy,
            WIDTH_SITE,
            candidates,
            tuning,
            rng_seed,
            seeds.map(|(from, _)| from),
        )
    }

    fn build(
        vocabulary: Vocabulary,
        policy: &Policy,
        site: Site,
        mut candidates: Vec<Candidate>,
        tuning: Tuning,
        rng_seed: u64,
        seeds_from: Option<Digest32>,
    ) -> Result<Controller, OmError> {
        let refuse = |what: &str, detail: String| {
            OmError::Refused(format!("selection.controller: {what} ({site}{detail})"))
        };
        match vocabulary {
            Vocabulary::Kernel => {
                if Operation::from_id(site.operation).is_none() {
                    return Err(refuse(
                        "the site's operation id is not in the kernel vocabulary",
                        String::new(),
                    ));
                }
                if let Err(e) = Band::from_id(site.band) {
                    return Err(refuse(
                        "the site's band id is not in the kernel vocabulary",
                        format!(": {e}"),
                    ));
                }
            }
            Vocabulary::Width => {
                if site != WIDTH_SITE {
                    return Err(refuse(
                        "a width controller's site is not the width site",
                        String::new(),
                    ));
                }
            }
        }
        if candidates.is_empty() {
            return Err(refuse("no candidate variant", String::new()));
        }
        candidates.sort_by_key(|c| c.variant);
        for pair in candidates.windows(2) {
            if pair[0].variant == pair[1].variant {
                return Err(refuse(
                    "a variant is listed twice",
                    format!(", variant={}", pair[0].variant.0),
                ));
            }
        }
        for c in &candidates {
            let wrong = match vocabulary {
                Vocabulary::Kernel if KernelVariant::from_id(c.variant).is_none() => {
                    Some("a candidate's variant id is not in the kernel vocabulary")
                }
                Vocabulary::Kernel if c.receipt == LosslessReceipt::RowInvariant => {
                    Some("a row-invariant receipt names a width, not a kernel variant")
                }
                Vocabulary::Width if c.variant.0 == 0 => Some("a width of zero is no width"),
                Vocabulary::Width if c.receipt != LosslessReceipt::RowInvariant => {
                    Some("a width candidate's receipt is not row-invariant")
                }
                _ => None,
            };
            if let Some(what) = wrong {
                return Err(refuse(
                    what,
                    format!(", variant={}, receipt={}", c.variant.0, c.receipt),
                ));
            }
            match c.seed_cost {
                Some(0) => {
                    return Err(refuse(
                        "a seed cost of zero is not a measurement",
                        format!(", variant={}", c.variant.0),
                    ))
                }
                Some(cost) if cost > MAX_COST => {
                    return Err(refuse(
                        "a seed cost above the largest cost the ledger holds",
                        format!(", variant={}, seed={cost}, max={MAX_COST}", c.variant.0),
                    ))
                }
                _ => {}
            }
        }
        let seeded = candidates.iter().filter(|c| c.seed_cost.is_some()).count();
        match (seeded, seeds_from) {
            (0, Some(_)) => {
                return Err(refuse(
                    "a source of seed costs is stated and no candidate has one",
                    String::new(),
                ))
            }
            (n, None) if n > 0 => {
                return Err(refuse(
                    "a seed cost has no stated source",
                    format!(", seeded={n}"),
                ))
            }
            _ => {}
        }
        let beliefs: Vec<Belief> = candidates
            .iter()
            .map(|c| Belief {
                seed: c.seed_cost,
                window: VecDeque::new(),
                measured_at: None,
            })
            .collect();
        // Sorted by variant id, so `min_by_key` (first minimum) takes the
        // lower id among equals, and `None` sorts after every `Some`.
        let chosen = (0..beliefs.len())
            .min_by_key(|&i| (beliefs[i].seed.is_none(), beliefs[i].seed))
            .expect("not empty");
        let lowest = beliefs[chosen].seed;
        let initial_rule = if candidates.len() == 1 {
            InitialRule::Only
        } else if lowest.is_none() {
            InitialRule::NoSeedByLowerId
        } else if beliefs.iter().filter(|b| b.seed == lowest).count() > 1 {
            InitialRule::SeedTieByLowerId
        } else {
            InitialRule::LowestSeed
        };
        let header = SelectionHeader {
            policy: policy_digest(policy),
            site,
            tuning,
            rng_seed,
            seeds_from,
            candidates: candidates.clone(),
            initial: candidates[chosen].variant,
            initial_rule,
            vocabulary,
        };
        Ok(Controller {
            site,
            candidates,
            beliefs,
            chosen,
            tuning,
            ledger: SelectionLedger::new(header),
            rng: Rng::from_seed(rng_seed),
            step: 0,
            switched_at: None,
            dwell: tuning.cooldown,
            settled: true,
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

    /// Drops the ledger's receipts and keeps its count and head, for a run
    /// whose own record rebuilds them (packet MEM-5). No decision reads them.
    pub fn drop_receipts(&mut self) {
        self.ledger.receipts.clear();
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn chosen(&self) -> VariantId {
        self.candidates[self.chosen].variant
    }

    /// Steps after the last switch during which no further switch is made.
    pub fn dwell(&self) -> u32 {
        self.dwell
    }

    /// Sorted by variant id.
    pub fn candidates(&self) -> &[Candidate] {
        &self.candidates
    }

    /// The controller's current belief of a candidate's cost, in nanoseconds
    /// per row: the mean of its window, or its seed cost before its first
    /// run. `None` for a variant that is no candidate or has neither.
    pub fn belief(&self, variant: VariantId) -> Option<u64> {
        let i = self.candidates.iter().position(|c| c.variant == variant)?;
        self.beliefs[i].mean()
    }

    fn stale(&self, i: usize) -> bool {
        match self.beliefs[i].measured_at {
            None => true,
            Some(at) => self.step - at > u64::from(self.tuning.stale_after),
        }
    }

    /// Fresh, and resting on a full window of consecutive runs.
    fn confirmed(&self, i: usize) -> bool {
        !self.stale(i) && self.beliefs[i].window.len() >= usize::from(self.tuning.window)
    }

    /// The leading candidate: among the others whose highest recent cost is
    /// below the chosen variant's lowest by more than the hysteresis, the
    /// one with the lowest such cost. Equal costs go to the lower variant
    /// id, and the answer says so.
    fn leader(&self) -> Option<(usize, Tie)> {
        let floor = self.beliefs[self.chosen].low()?;
        let keep = u128::from(ExplorationShare::DENOM - u32::from(self.tuning.hysteresis));
        let leads = |high: u64| {
            u128::from(high) * u128::from(ExplorationShare::DENOM) < u128::from(floor) * keep
        };
        let mut leading = (0..self.beliefs.len())
            .filter(|&i| i != self.chosen)
            .filter_map(|i| self.beliefs[i].high().map(|high| (high, i)))
            .filter(|&(high, _)| leads(high));
        let first = leading.next()?;
        let mut best = first;
        let mut tie = Tie::None;
        for other in leading {
            // Candidates are in variant-id order, so on an equal cost the
            // earlier one, the lower id, stays.
            if other.0 < best.0 {
                best = other;
                tie = Tie::None;
            } else if other.0 == best.0 {
                tie = Tie::LeadersByLowerId;
            }
        }
        Some((best.1, tie))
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
        // Past `stale_after` a width that never ran is as unmeasured as one
        // with no seed (module text, rule 1).
        let due = self.ledger.header.vocabulary == Vocabulary::Width
            && self.step > u64::from(self.tuning.stale_after);
        let unmeasured = (0..self.beliefs.len()).find(|&i| {
            let b = &self.beliefs[i];
            b.mean().is_none() || (due && b.measured_at.is_none())
        });
        let (index, reason, tie) = if let Some(i) = unmeasured {
            (i, Reason::Unmeasured, Tie::None)
        } else if let Some((i, tie)) = self.leader().filter(|&(i, _)| !self.confirmed(i)) {
            (i, Reason::Confirm, tie)
        } else if self.candidates.len() > 1
            && self.rng.bernoulli(self.tuning.exploration.thousandths())
        {
            let r = self.rng.range(self.candidates.len() - 1);
            (
                if r >= self.chosen { r + 1 } else { r },
                Reason::Explore,
                Tie::None,
            )
        } else {
            (self.chosen, Reason::Exploit, Tie::None)
        };
        self.pending = Some((index, reason, tie));
        Ok(Decision {
            variant: self.candidates[index].variant,
            reason,
        })
    }

    /// Record the measured cost of the step `decide` last answered, in
    /// nanoseconds per row, re-select, and write the receipt. The prediction
    /// in the receipt is the controller's own belief before the step.
    ///
    /// Refused by name: no decision pending, a measured cost of zero or
    /// above [`MAX_COST`].
    pub fn record(&mut self, measured: u64) -> Result<SelectionReceipt, OmError> {
        let Some((index, reason, mut tie)) = self.pending else {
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
        if measured > MAX_COST {
            return Err(OmError::Refused(format!(
                "selection.controller.record: a cost above the largest cost the ledger holds \
                 ({}, step={}, measured={measured}, max={MAX_COST})",
                self.site, self.step
            )));
        }
        let predicted = self.beliefs[index].mean();
        // The chosen variant runs on most steps; its window slides across
        // the steps another candidate took, unless it went stale. Any other
        // window holds consecutive runs only: a sample is never set beside a
        // value from another time.
        let consecutive = self.step > 0 && self.beliefs[index].measured_at == Some(self.step - 1);
        let keep = if index == self.chosen {
            !self.stale(index)
        } else {
            consecutive
        };
        let belief = &mut self.beliefs[index];
        if !keep {
            belief.window.clear();
        }
        if belief.window.len() >= usize::from(self.tuning.window) {
            belief.window.pop_front();
        }
        belief.window.push_back(measured);
        belief.measured_at = Some(self.step);

        let held = self.switched_at.map(|at| self.step - at);
        let cooled = held.is_none_or(|held| held >= u64::from(self.dwell));
        // A switch compares two full, fresh windows of this run's present
        // regime.
        if cooled && self.confirmed(self.chosen) {
            if let Some((i, at_switch)) = self.leader().filter(|&(i, _)| self.confirmed(i)) {
                self.chosen = i;
                self.switched_at = Some(self.step);
                tie = tie.max(at_switch);
                // A choice left before it held twice its dwell was no
                // regime: the next one must hold twice as long. Two choices
                // in a row that held give half of that back, down to the
                // cool-down.
                if let Some(held) = held {
                    let regime = held >= 2 * u64::from(self.dwell);
                    if !regime {
                        self.dwell = self
                            .dwell
                            .saturating_mul(2)
                            .min(self.tuning.dwell_ceiling());
                    } else if self.settled {
                        self.dwell = (self.dwell / 2).max(self.tuning.cooldown);
                    }
                    self.settled = regime;
                }
            }
        }
        // Both are at most `MAX_COST`, so the difference fits.
        let error = match predicted {
            Some(p) => measured as i64 - p as i64,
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
            tie,
            dwell: self.dwell,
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
    use crate::ir::regulator::{Bases, Calibration, Mode, PolicyVersion, ThrottleRule, Weights};
    use om_ir::q32::Q32_31;

    fn policy(version: u32) -> Policy {
        let weights = Weights::new(Q32_31(1 << 20), Q32_31(0), Q32_31(0), Q32_31(0)).unwrap();
        Policy::new(
            PolicyVersion(version),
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

    fn ran(steps: u64) -> Controller {
        let site = Site {
            operation: Operation::ALL[0].id(),
            band: Band::of(om_engine_ir::ids::Phase::Decode, 4, 1024)
                .unwrap()
                .id(),
        };
        let candidates = KernelVariant::ALL[..2]
            .iter()
            .map(|v| Candidate {
                variant: v.id(),
                receipt: LosslessReceipt::FamilyDefinition,
                seed_cost: None,
            })
            .collect();
        let tuning = Tuning::new(ExplorationShare::new(100).unwrap(), 50, 4, 16, 2).unwrap();
        let mut c = Controller::new(&policy(1), site, candidates, tuning, 9, None).unwrap();
        let first = c.candidates()[0].variant;
        for step in 0..steps {
            let d = c.decide(step).unwrap();
            // The first candidate is dear until step 40, then cheap.
            let dear = (d.variant == first) == (step < 40);
            c.record(if dear { 2_000 } else { 1_000 }).unwrap();
        }
        c
    }

    #[test]
    fn shares_and_tuning_refuse_what_they_state() {
        assert!(ExplorationShare::new(1_001).is_err());
        assert!(ExplorationShare::new(1_000).is_ok());
        let none = ExplorationShare::NONE;
        assert!(Tuning::new(none, 50, 4, 16, 8).is_ok());
        for (tuning, what) in [
            (Tuning::new(none, 0, 4, 16, 8), "hysteresis of zero"),
            (
                Tuning::new(none, 1_000, 4, 16, 8),
                "hysteresis of 1 or more",
            ),
            (Tuning::new(none, 50, 0, 16, 8), "cool-down of zero"),
            (Tuning::new(none, 50, 4, 16, 1), "window below 2"),
            (
                Tuning::new(none, 50, 4, 7, 8),
                "stale_after is below the window",
            ),
        ] {
            let e = tuning.unwrap_err().to_string();
            assert!(e.contains(what), "{e}");
            assert!(e.contains("window="), "{e}");
        }
        assert!(Tuning::new(none, 999, 1, 2, 2).is_ok());
        assert!(Tuning::new(none, 1, 1, 8, 8).is_ok());
    }

    #[test]
    fn a_ledger_replays_and_a_changed_one_does_not() {
        let c = ran(120);
        let ledger = c.ledger().clone();
        assert!(ledger
            .receipts()
            .iter()
            .any(|r| r.body().chosen != ledger.header().initial));
        ledger.replay(&policy(1)).unwrap();

        // Another policy: the header is not the one this policy writes.
        let e = ledger.replay(&policy(2)).unwrap_err().to_string();
        assert!(e.contains("the header is not the one"), "{e}");

        // Reseal one receipt with another field, keeping the chain whole.
        let reseal = |change: &dyn Fn(&mut SelectionReceiptBody)| {
            let mut forged = SelectionLedger::new(ledger.header.clone());
            for (seq, r) in ledger.receipts.iter().enumerate() {
                let mut body = r.body;
                if seq == 60 {
                    change(&mut body);
                }
                forged.seal_and_append(body);
            }
            forged
        };
        reseal(&|_| {}).replay(&policy(1)).unwrap();
        for change in [
            (&|b: &mut SelectionReceiptBody| b.chosen = VariantId(b.chosen.0 ^ 1))
                as &dyn Fn(&mut SelectionReceiptBody),
            &|b| b.reason = Reason::Unmeasured,
            &|b| b.predicted = b.predicted.map(|p| p + 1),
            &|b| b.error += 1,
            &|b| b.dwell += 1,
            &|b| b.tie = Tie::LeadersByLowerId,
            &|b| b.measured += 700,
        ] {
            let e = reseal(change).replay(&policy(1)).unwrap_err().to_string();
            assert!(e.contains("a receipt differs from the replayed one"), "{e}");
            assert!(e.contains("seq=60,"), "{e}");
        }

        // A changed header: another rng seed, another first choice.
        let mut other = ledger.clone();
        other.header.rng_seed += 1;
        assert!(other.replay(&policy(1)).is_err());
        let mut other = ledger.clone();
        other.header.initial_rule = InitialRule::LowestSeed;
        let e = other.replay(&policy(1)).unwrap_err().to_string();
        assert!(e.contains("the header is not the one"), "{e}");

        // A head that is not the last receipt's digest.
        let mut other = ledger.clone();
        other.head = Digest32::ZERO;
        let e = other.replay(&policy(1)).unwrap_err().to_string();
        assert!(
            e.contains("the head is not the last receipt's digest"),
            "{e}"
        );
    }

    #[test]
    fn the_first_receipt_is_chained_to_the_header() {
        let c = ran(1);
        let ledger = c.ledger();
        assert_eq!(ledger.receipts()[0].body().prev, ledger.header().digest());
        let mut other = ledger.header().clone();
        other.rng_seed += 1;
        assert_ne!(other.digest(), ledger.header().digest());
        let mut other = ledger.header().clone();
        other.tuning.window += 1;
        assert_ne!(other.digest(), ledger.header().digest());
    }
}
