//! Typed regulator IR: the conviction state, observation sources, decisions,
//! verdicts, policy and receipt bodies (ONE_MIND.md §3.6, packet P1-06).
//!
//! Plain data and its canonical byte encoding. Nothing here hashes: this
//! module defines the bytes, and [`crate::receipt`] hashes them. The digest
//! type is [`om_ir::digest::Digest32`].
//!
//! Provenance: ours, written against `evidence/intake/regulator/AUDIT.txt`
//! (I3 contract). The source of the conviction law
//! (`sandbox/regulator/src/rt/predict/` at `e2ef7dc524`) carried tags as
//! strings, state with public fields, a receipt that bound a measured
//! duration and no chain. No code was carried over except the state fields
//! (`z`, `step`, `dev_scale`, `mu`) and the rails, which are the law's own.
//!
//! # What is checked when
//!
//! Every type with a rule has private fields and a checked constructor, and
//! the decoder builds each value through that constructor, so a value that
//! broke a rule cannot exist and cannot be decoded:
//!
//! - [`ConvState`] and [`SpecState`]: `z` is finite and strictly inside the
//!   open interval ([`Z_LOWER`], [`Z_UPPER`]); the scale is finite and not
//!   negative; the level is finite and in `[0, 1]` (audit L1, O5);
//! - [`EngineTelemetry`]: drafted in `1..=16`, accepted at most drafted, and a
//!   receipt digest that is not zero. Zero drafted is a skip and cannot be
//!   built as an observation. [`VerifierReceipt`] likewise needs a non-zero
//!   digest. There is no constructor that takes a bare float or a model's
//!   self-report;
//! - [`Bases`], [`Weights`], [`Policy`], [`PlanOption`], [`Decision`],
//!   [`Verdict`], [`DecideBody`]: see each constructor.
//!
//! A refusal has the shape `<site>: <what is wrong> (<key>=<value>, ...)`;
//! decoding names the byte offset.
//!
//! # The canonical encoding
//!
//! Integers are fixed width little-endian; an `f64` is its IEEE-754 bits as
//! `u64`; a `digest` is 32 raw bytes; an enum is one tag byte and tag 0 is
//! never used; an option is `0x01` (absent) or `0x02` followed by the value.
//!
//! ```text
//! receipt  = "om-regulator-receipt" (20 bytes)
//!            version:u16 (=2; 3 or 4 for a decide with beta; 1 is still read)
//!            kind:u8  conv_def:u8  obs_def:u8  op_def:u8  kappa_def:u8
//!            policy:digest  prev:digest  seq:u64  payload
//! kind     = 0x01 admit | 0x02 observe | 0x03 skip | 0x04 release | 0x05 decide
//!          | 0x06 propose | 0x07 outcome | 0x08 scored
//!          | 0x09 chance | 0x0a settled
//! admit    = seq:u64  count:u8 (1..=8)  key:digest*          (strictly ascending)
//! observe  = seq:u64  key:digest  source  state  q:u64  mu_prev:opt<u64>
//!            e:opt<u64>  law:opt<w:u64 dir:u8 z_prev:u64>  reading  surprise
//! surprise = (version 1: the field is absent, and is not a zero)
//!          | 0x01 why:u8 (0x01 first observation | 0x02 scale was zero)
//!          | 0x02 p:i64  p_prime:i64                         (Q32.31)
//! skip     = seq:u64  key:digest  why:u8  drafted:u32  accepted:u32  state
//!            l_cap:u8  lanes_cap:u8
//! release  = seq:u64  count:u8 (1..=8)  key:digest*          (strictly ascending)
//! propose  = seq:u64  key:digest
//!            pkind:u8 (0x01 lookup | 0x02 prefill | 0x03 recall)
//!            model:digest  prefix:digest  prefix_len:u32  ppolicy:digest
//!            made_at_step:u64  expires_after_steps:u64  len:u8 (1..=16)
//!            proposal:digest
//!            at_model:digest  at_prefix:digest  at_prefix_len:u32  at_step:u64
//!            verdict:u8 (0x01 admitted | 0x02 model | 0x03 prefix
//!                        | 0x04 policy | 0x05 expired)
//!            (packet B1-LANE: the proposal's header, the state it was used
//!            in, and the admission rule's verdict; added under version 2,
//!            which a reader before it refuses as an unknown kind)
//! scored   = point:u8 (0x03 page residency)  block:digest
//!            hits_bucket:u8 (0..=64)  age_bucket:u8 (0..=64)
//!            happened:u8 (0x01 not asked again | 0x02 asked again)
//!            count:u8 (1..=2)  (predictor:u8 (0x01 laplace | 0x02 cells;
//!            strictly ascending)  predicted:i64 (Q32.31, 0..=1)  nats)*
//!            nats = 0x01 why:u8 (0x03 out of range) | 0x02 raw:i64
//!            (packet SC-1c: one settled eviction scored under every
//!            candidate predictor; read under version 2 only, as kind 7)
//! outcome  = point:u8 (0x03 page residency)  block:digest
//!            hits_bucket:u8 (0..=64)  age_bucket:u8 (0..=64)
//!            predicted:i64 (Q32.31, 0..=1)
//!            happened:u8 (0x01 not asked again | 0x02 asked again)
//!            nats: 0x01 why:u8 (0x03 out of range) | 0x02 raw:i64 (Q32.31)
//!            (packet SC-1b: the settled outcome of one eviction, its
//!            predicted probability of being asked again and the surprise of
//!            what happened, -ln p; added under version 2 as kind 6 was,
//!            refused in any other version, and a reader before it refuses
//!            it as an unknown kind)
//! chance   = seq:u64  key:digest  held  mode:u8 (shadow|acting)
//!            leak:u8 (0x01 none | 0x02 1/2048 | 0x03 1/512 | 0x04 1/128
//!                     | 0x05 1/32 | 0x06 1/8)
//!            count:u8 (1..=4)  (length:u8 (1..=16, strictly descending)
//!            price:u32 (hundredths of a plain step)  says:i64)*
//!            default:u8  proposed:u8  returned:u8
//!            (packet POOLS: one place a stored draft could go, the steps the
//!            pool of its kind says each length saves, in 1/256 hundredths,
//!            and the length chosen; read under version 2 only, as kind 7)
//! settled  = seq:u64  key:digest  chance:u64 (that receipt's seq)  held
//!            most:u8  right:u8 (<= most)
//!            (packet POOLS: how many of the chance's first `most` tokens the
//!            sequence went on to produce, drafted or not)
//! held     = matched:u8 (0x01 3 | 0x02 4 to 5 | 0x03 6 to 8 | 0x04 9 to 16
//!                        | 0x05 more)
//!            votes:u8 (0x01 one | 0x02 split | 0x03 same)
//! decide   = mode:u8 (shadow|acting)  point:u8  subject  count:u8 (1..=16)
//!            (action cost)*  default:u8  returned:u8  proposed:opt<u8>
//!            (admissible:u8 surprise:i64 tokens:i64 micros:i64 pages:i64 total:i64)*
//!            throttle:opt<state reading rule:u8 caps caps caps caps>
//! decide v2 (receipt version 3; version 2 is the production above and still
//!            replays). Each cost gains info_gain: 0x01 absent | 0x02 raw:i64.
//!            After proposed: beta 0x01 raw:i64 (uncalibrated), acceptance
//!            0x01 absent | 0x02 raw:i64. Each term is admissible, cost:i64,
//!            info_gain:i64, numer:i128, denom:i128. Absent info_gain is null,
//!            not zero.
//! decide v2 with E[N] (receipt version 4, packet J-10f): the version-3
//!            production, and each cost gains expected_accepted after
//!            info_gain. Written only when an option carries it; a version-4
//!            body whose options carry none is refused as non-canonical.
//! source   = 0x01 drafted:u8 accepted:u8 engine_receipt:digest
//!          | 0x02 receipt:digest verdict:u8
//! state    = z:u64  step:u64  dev_scale:u64  mu:opt<u64>
//! reading  = z_q:i64  kappa_q:i64  status:u8  l_cap:u8  lanes_cap:u8
//! subject  = 0x01 engine | 0x02 seq:u64 key:digest
//! action   = 0x01 requests:u16 | 0x02 tokens:u32 | 0x03 keep:u32 spill:u32
//!          | 0x04 draft_len:u8 lanes:u8
//!          | 0x05 rule:u8 (0x01 default order | 0x02 reuse order
//!                       | 0x03 laplace order, packet SC-1c) count:u32
//!          | 0x06 reset:u8 (0x01 no | 0x02 yes) | 0x07 count:u16
//!          | 0x08 nudge:u8 (0x01 no | 0x02 yes) | 0x09 permille:u16
//!            (0x05 is packet SC-1b, 0x06 to 0x08 packet GOV, 0x09 packet
//!            GOV-ACT: read in versions 2, 3 and 4, refused in a version-1
//!            body; a reader before a tag refuses it by name)
//! cost     = tokens:u64  micros:u64  pages:u32  predicted_error:i64
//!            (version 3 and 4) info_gain: 0x01 absent | 0x02 raw:i64
//!            (version 4 only) expected_accepted: 0x01 absent | 0x02 raw:i64
//! caps     = draft:u8 lanes:u8
//!
//! policy   = "om-regulator-policy" (19 bytes) version:u16 (=1)
//!            policy_version:u32  l_base:u8 lanes_base:u8  mode:u8  rule:u8
//!            max_entries:u32 (1..=1_000_000)
//!            rho:   0x01 value:i64                        (uncalibrated)
//!            weights: 0x01 weights_version:u8 (=1) surprise:i64 per_token:i64
//!                     per_micro:i64 per_page:i64         (uncalibrated)
//! ```
//!
//! No measured duration and no clock value appears anywhere in a body. A
//! decoder refuses another kind at offset 0, an unknown version, input that
//! ends inside a field, an unknown tag, a count above its limit, a broken
//! rule of a checked constructor, and bytes after the last field, each with
//! the offset of the field. `decode(encode(x)) == x` and
//! `encode(decode(b)) == b` for every accepted `b`.

use crate::ir::chance::{ChanceBody, Held, Price, SettledBody, MAX_LENGTHS};
use crate::ir::proposal::{
    ProposalBinding, ProposalFields, ProposalHeader, ProposalKind, ProposalVerdict,
};
use om_engine_ir::substrate::Backend;
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_ir::OmError;
use std::fmt;

/// First bytes of a receipt body encoding.
pub const RECEIPT_MAGIC: &[u8] = b"om-regulator-receipt";
/// The receipt body encoding version this build writes for a version-1
/// decision. Version 1 is still read: its observe payload has no surprise
/// field. A version-2 decision (the signed objective) is receipt version 3.
pub const RECEIPT_VERSION: u16 = 2;
/// Receipt version of a DecideBody v2: cost and information gain are signed
/// fields, and `g` is the rational in the body.
pub const RECEIPT_VERSION_V3: u16 = 3;
/// Receipt version of a DecideBody v2 whose options carry the posterior
/// expected accepted count (packet J-10f). Version 3 is still written when
/// no option carries it, so its bytes do not change.
pub const RECEIPT_VERSION_V4: u16 = 4;
/// The receipt body encoding that predates the surprise field.
pub const RECEIPT_VERSION_V1: u16 = 1;
/// First bytes of a policy encoding.
pub const POLICY_MAGIC: &[u8] = b"om-regulator-policy";
/// The policy encoding version this build writes and reads.
pub const POLICY_VERSION: u16 = 1;
/// Largest draft chain one verify step may carry, and the largest lane count.
pub const MAX_DRAFTS: u8 = 16;
/// Most keys one sequence may be admitted with.
pub const MAX_KEYS_PER_SEQ: usize = 8;
/// Most options in one decision.
pub const MAX_OPTIONS: usize = 16;
/// Most live (sequence, key) entries a policy may allow.
pub const MAX_ENTRIES_LIMIT: u32 = 1_000_000;
/// The longest receipt body a log may hold (the largest written is a decision
/// of 16 options, under 2 KB).
pub const MAX_BODY_BYTES: usize = 2048;
/// Lower open bound of `z`: `-ASYM_Z_MAX` (`law.rs:17` of the source).
pub const Z_LOWER: f64 = -3.0;
/// Upper open bound of `z`: `ASYM_Z_MAX / PHI^2` (`tests.rs:11` of the source
/// writes it as this literal).
pub const Z_UPPER: f64 = 1.145_898_033_750_315_5;

fn refuse(site: &str, what: &str, detail: impl fmt::Display) -> OmError {
    OmError::Refused(format!("{site}: {what} ({detail})"))
}

// ------------------------------------------------------------------ sinks

/// Where an encoder writes. A `Vec<u8>` is one; `om-regulator` implements it
/// for a hasher and for a stack buffer so that encoding allocates nothing.
pub trait ByteSink {
    fn put(&mut self, bytes: &[u8]);
}

impl ByteSink for Vec<u8> {
    fn put(&mut self, bytes: &[u8]) {
        self.extend_from_slice(bytes);
    }
}

fn p8<S: ByteSink + ?Sized>(s: &mut S, v: u8) {
    s.put(&[v]);
}
fn p16<S: ByteSink + ?Sized>(s: &mut S, v: u16) {
    s.put(&v.to_le_bytes());
}
fn p32<S: ByteSink + ?Sized>(s: &mut S, v: u32) {
    s.put(&v.to_le_bytes());
}
fn p64<S: ByteSink + ?Sized>(s: &mut S, v: u64) {
    s.put(&v.to_le_bytes());
}
fn pi64<S: ByteSink + ?Sized>(s: &mut S, v: i64) {
    s.put(&v.to_le_bytes());
}
fn pdig<S: ByteSink + ?Sized>(s: &mut S, d: &Digest32) {
    s.put(&d.0);
}
fn popt<S: ByteSink + ?Sized>(s: &mut S, v: Option<u64>) {
    match v {
        None => p8(s, 0x01),
        Some(x) => {
            p8(s, 0x02);
            p64(s, x);
        }
    }
}

// ------------------------------------------------------------ tagged enums

macro_rules! tagged {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $var:ident = $tag:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum $name { $($(#[$vm])* $var),+ }
        impl $name {
            /// The encoding tag. Never 0.
            pub const fn tag(self) -> u8 {
                match self { $(Self::$var => $tag),+ }
            }
            fn from_tag(tag: u8) -> Option<Self> {
                match tag { $($tag => Some(Self::$var),)+ _ => None }
            }
        }
    };
}

tagged! {
    /// The conviction law's definition tag. One variant: the frozen
    /// `asym_logodds_v1`. A changed constant is a new variant by amendment.
    ConvDef { AsymLogOddsV1 = 1 }
}
tagged! {
    /// The observation adapter's definition tag (Amendment A1.1).
    ObsDef { SpecAcceptDevV2 = 1 }
}
tagged! {
    /// The composition rules' definition tag.
    OpDef { PredOpV2 = 1 }
}
tagged! {
    /// Which kappa instrument a value is (audit V3, Amendment A1.6). Only
    /// `Conv` is ever a control input; a receipt that names another is
    /// refused.
    KappaDef {
        Conv = 1,
        /// The text kappa (`lex2`). Never a control input.
        Text = 2,
        /// The PAMI/PFAR seam kappa. Never a control input.
        Seam = 3,
    }
}
tagged! {
    /// Direction of one observation.
    Dir { Strain = 1, Recover = 2 }
}
tagged! {
    /// Regulator status, a function of `z` only.
    Status { Strained = 1, Holding = 2, Charged = 3 }
}
tagged! {
    /// How the regulator is allowed to act (gate G-REG-5).
    Mode {
        /// Returns the caller's default, writes no decision receipt.
        Off = 1,
        /// Computes everything, writes the receipt, returns the default.
        Shadow = 2,
        /// Returns its own choice.
        Acting = 3,
    }
}
tagged! {
    /// Which rule maps kappa to the caps (Question Q19).
    ThrottleRule {
        /// Amendment A1.5 as written: caps are cut only when the status is
        /// Strained, by the source's `caps_for`.
        StrainedBand = 1,
        /// The source's rule: `caps_for` always, in proportion below 1/2.
        Proportional = 2,
    }
}
tagged! {
    /// Why a step produced no observation. The state is unchanged.
    SkipReason {
        /// Nothing was drafted.
        NoDrafts = 1,
        /// Counts or a receipt outside the contract.
        EngineError = 2,
        Cancelled = 3,
        RollbackFailure = 4,
        /// An external verifier gave no usable verdict.
        NoVerdict = 5,
    }
}
tagged! {
    /// What an external verifier decided.
    VerifierVerdict { Pass = 1, Fail = 2 }
}
tagged! {
    /// What a decision is about: the four engine points of ONE_MIND.md §5.0
    /// item 1, then the agent loop's points (packets GOV and GOV-ACT).
    DecisionPoint {
        /// Which requests to admit.
        Admission = 1,
        /// The step budget.
        StepBudget = 2,
        /// Which pages to keep or spill.
        PageResidency = 3,
        /// How far to speculate.
        Speculation = 4,
        /// Packet GOV (One governor, ONE_MIND.md §8.4.51): reset the agent's
        /// context or continue, at the plan's context trigger.
        ContextReset = 5,
        /// Packet GOV: how many memories the agent loop recalls.
        RecallCount = 6,
        /// Packet GOV: nudge a worker or wait, in the coordinator's monitor.
        Nudge = 7,
        /// Packet GOV-ACT: at what size of the next request the agent loop
        /// resets, chosen once at the start of a run.
        ResetTrigger = 8,
    }
}
tagged! {
    /// The version of the free-energy weights' meaning.
    WeightsVersion { V1 = 1 }
}
tagged! {
    /// Packet SC-1b. Which rule ranks the eviction candidates of a
    /// page-residency option ([`PlanAction::Evict`]). The rule is named in
    /// the receipt so two options that evict the same number of pages in
    /// different orders are two actions.
    VictimRule {
        /// The scheduler's default order, least recently used first
        /// (`fcfs-lazy-lru`).
        DefaultOrder = 1,
        /// The calibrated-cells order, lowest learned probability of being
        /// asked again first (`fcfs-reuse` version 2's order).
        ReuseOrder = 2,
        /// Packet SC-1c. Laplace's rule order, lowest
        /// `(hits + 1) / (hits + age + 2)` first (`fcfs-reuse` versions 1
        /// and 3).
        LaplaceOrder = 3,
    }
}
tagged! {
    /// Packet SC-1c. A candidate predictor of whether an evicted block is
    /// asked again inside its window. The tag order is the tie order: a
    /// tie in accumulated surprise goes to the lower tag.
    Predictor {
        /// Laplace's rule, `(hits + 1) / (hits + age + 2)`.
        Laplace = 1,
        /// The calibrated cells, `(r + 1) / (e + 2)`.
        Cells = 2,
    }
}
tagged! {
    /// Packet SC-1b. What happened to an evicted block before its window
    /// closed.
    Happened {
        /// The window closed and the block was not asked again.
        NotAskedAgain = 1,
        /// The block was asked again inside the window.
        AskedAgain = 2,
    }
}
tagged! {
    /// Packet POOLS. How long the longest stored match is, in tokens.
    Matched { Three = 1, FourToFive = 2, SixToEight = 3, NineToSixteen = 4, More = 5 }
}
tagged! {
    /// Packet POOLS. How the matches of that length vote on the next token.
    Votes {
        /// There is one match.
        One = 1,
        /// Some hold another next token than the one proposed.
        Split = 2,
        /// All hold the one proposed.
        Same = 3,
    }
}
tagged! {
    /// Packet POOLS. The share of what a pool holds that each chance drains.
    Leak { None = 1, Per2048 = 2, Per512 = 3, Per128 = 4, Per32 = 5, Per8 = 6 }
}

/// The kind of one event, and of one receipt.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EventKind {
    Admit,
    Observe,
    Skip,
    Release,
    Decide,
    Propose,
    /// Packet SC-1b. The settled outcome of one eviction.
    Outcome,
    /// Packet SC-1c. One settled eviction scored under every candidate
    /// predictor.
    Scored,
    /// Packet POOLS. One place a stored draft could go, and what was chosen.
    Chance,
    /// Packet POOLS. What the sequence went on to produce there.
    Settled,
}

impl EventKind {
    pub const fn tag(self) -> u8 {
        match self {
            EventKind::Admit => 1,
            EventKind::Observe => 2,
            EventKind::Skip => 3,
            EventKind::Release => 4,
            EventKind::Decide => 5,
            EventKind::Propose => 6,
            EventKind::Outcome => 7,
            EventKind::Scored => 8,
            EventKind::Chance => 9,
            EventKind::Settled => 10,
        }
    }
}

// --------------------------------------------------------------- primitives

/// A sequence identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SeqId(pub u64);

/// A proposer key: 32 bytes, equal to the key the engine uses for its
/// proposer statistics.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProposerKey(pub [u8; 32]);

impl fmt::Debug for ProposerKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ProposerKey({})", Digest32(self.0))
    }
}

/// The version of a policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PolicyVersion(pub u32);

/// A parameter and what is known about it. There is no `Measured` variant
/// yet: nothing measures these, so nothing can read one as measured
/// (Amendment A1.4, PR-REG-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Calibration<T> {
    /// Inherited or chosen, never calibrated for this domain.
    Uncalibrated { value: T },
}

impl<T: Copy> Calibration<T> {
    /// The value, under its label: the name says what it is.
    pub fn value_uncalibrated(&self) -> T {
        match self {
            Calibration::Uncalibrated { value } => *value,
        }
    }
}

// ------------------------------------------------------------ conviction state

/// The state of the conviction law for one key. The fields are private: the
/// only ways to get one are [`ConvState::FRESH`], [`ConvState::new`] and
/// decoding, and `new` refuses a `z` outside the open interval, so kappa's
/// open interval is a property of the type (audit L1, gate G-REG-1).
///
/// ```compile_fail,E0451
/// use om_regulator::ir::regulator::ConvState;
/// fn planted() -> ConvState {
///     ConvState { z: 50.0, step: 0, dev_scale: 0.0 }
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ConvState {
    z: f64,
    step: u64,
    dev_scale: f64,
}

impl ConvState {
    /// Fresh neutral state (`z = 0`, nothing observed).
    pub const FRESH: ConvState = ConvState {
        z: 0.0,
        step: 0,
        dev_scale: 0.0,
    };

    /// Refuses a non-finite `z`, a `z` not strictly inside
    /// ([`Z_LOWER`], [`Z_UPPER`]), and a scale that is not finite or is
    /// negative.
    pub fn new(z: f64, step: u64, dev_scale: f64) -> Result<ConvState, OmError> {
        if !z.is_finite() || z <= Z_LOWER || z >= Z_UPPER {
            return Err(refuse(
                "regulator.state",
                "z is not strictly inside the open interval",
                format!(
                    "z_bits={:#018x}, lower={Z_LOWER}, upper={Z_UPPER}",
                    z.to_bits()
                ),
            ));
        }
        if !dev_scale.is_finite() || dev_scale.is_sign_negative() {
            return Err(refuse(
                "regulator.state",
                "the deviation scale is not a finite non-negative number",
                format!("dev_scale_bits={:#018x}", dev_scale.to_bits()),
            ));
        }
        Ok(ConvState { z, step, dev_scale })
    }

    pub fn z(&self) -> f64 {
        self.z
    }
    /// Law steps taken (the first observation of a key takes none).
    pub fn step(&self) -> u64 {
        self.step
    }
    /// The Wilder mean of `|e|` (the source calls it `atr`).
    pub fn dev_scale(&self) -> f64 {
        self.dev_scale
    }
}

impl PartialEq for ConvState {
    fn eq(&self, other: &Self) -> bool {
        self.z.to_bits() == other.z.to_bits()
            && self.step == other.step
            && self.dev_scale.to_bits() == other.dev_scale.to_bits()
    }
}
impl Eq for ConvState {}

/// The state of one (sequence, key): the law's state and the Wilder level of
/// the acceptance rate (`None` before the first observation).
///
/// ```compile_fail,E0451
/// use om_regulator::ir::regulator::{ConvState, SpecState};
/// fn planted() -> SpecState {
///     SpecState { conv: ConvState::FRESH, mu: Some(7.0) }
/// }
/// ```
#[derive(Clone, Copy, Debug)]
pub struct SpecState {
    conv: ConvState,
    mu: Option<f64>,
}

impl SpecState {
    /// State at admission.
    pub const FRESH: SpecState = SpecState {
        conv: ConvState::FRESH,
        mu: None,
    };

    /// Refuses a level that is not finite or not in `[0, 1]`.
    pub fn new(conv: ConvState, mu: Option<f64>) -> Result<SpecState, OmError> {
        if let Some(m) = mu {
            if !m.is_finite() || !(0.0..=1.0).contains(&m) {
                return Err(refuse(
                    "regulator.state",
                    "the acceptance level is not a finite number in [0, 1]",
                    format!("mu_bits={:#018x}", m.to_bits()),
                ));
            }
        }
        Ok(SpecState { conv, mu })
    }

    pub fn conv(&self) -> &ConvState {
        &self.conv
    }
    pub fn mu(&self) -> Option<f64> {
        self.mu
    }
}

impl PartialEq for SpecState {
    fn eq(&self, other: &Self) -> bool {
        self.conv == other.conv && self.mu.map(f64::to_bits) == other.mu.map(f64::to_bits)
    }
}
impl Eq for SpecState {}

/// What one law step used: the weight, direction and prior `z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LawStep {
    pub w: f64,
    pub dir: Dir,
    pub z_prev: f64,
}

/// The integer projection of a state: what control reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reading {
    pub z_q: Q32_31,
    pub kappa_q: Q32_31,
    pub status: Status,
    pub l_cap: u8,
    pub lanes_cap: u8,
}

/// A pair of small counts: caps, throttles or widenings of draft length and
/// lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    pub draft: u8,
    pub lanes: u8,
}

// ------------------------------------------------------------ observation source

/// Why an observation source could not be built. Each maps to a skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceError {
    /// `drafted == 0`: nothing was drafted.
    NoDrafts,
    /// Counts outside `0 <= accepted <= drafted <= 16`.
    InvalidCounts,
    /// The receipt digest is zero: the reading names no receipt.
    NoReceipt,
}

impl SourceError {
    pub const fn skip_reason(self) -> SkipReason {
        match self {
            SourceError::NoDrafts => SkipReason::NoDrafts,
            SourceError::InvalidCounts | SourceError::NoReceipt => SkipReason::EngineError,
        }
    }
}

/// Engine telemetry of one decode step: counts as integers and the digest of
/// the engine receipt they were read from. The checks are the source's
/// (`observe.rs:96-101`) in the same order.
///
/// There is no way to build one from a bare ratio or a float: the fields are
/// private, so only [`EngineTelemetry::new`] (integers and a receipt digest,
/// checked) makes one (gate G-REG-4).
///
/// ```compile_fail,E0451
/// use om_ir::digest::Digest32;
/// use om_regulator::ir::regulator::EngineTelemetry;
/// let _ = EngineTelemetry { drafted: 4, accepted: 2, engine_receipt: Digest32([1; 32]) };
/// ```
///
/// ```compile_fail,E0308
/// use om_ir::digest::Digest32;
/// use om_regulator::ir::regulator::EngineTelemetry;
/// // A self-reported acceptance rate is not a count.
/// let _ = EngineTelemetry::new(4, 0.5, Digest32([1; 32]));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineTelemetry {
    drafted: u8,
    accepted: u8,
    engine_receipt: Digest32,
}

impl EngineTelemetry {
    pub fn new(
        drafted: u32,
        accepted: u32,
        engine_receipt: Digest32,
    ) -> Result<EngineTelemetry, SourceError> {
        if drafted > u32::from(MAX_DRAFTS) || accepted > drafted {
            return Err(SourceError::InvalidCounts);
        }
        if drafted == 0 {
            return Err(SourceError::NoDrafts);
        }
        if engine_receipt == Digest32::ZERO {
            return Err(SourceError::NoReceipt);
        }
        Ok(EngineTelemetry {
            drafted: drafted as u8,
            accepted: accepted as u8,
            engine_receipt,
        })
    }
    pub fn drafted(&self) -> u8 {
        self.drafted
    }
    pub fn accepted(&self) -> u8 {
        self.accepted
    }
    pub fn engine_receipt(&self) -> Digest32 {
        self.engine_receipt
    }
}

/// An external verifier's receipt: its digest and a typed verdict.
///
/// ```compile_fail,E0451
/// use om_ir::digest::Digest32;
/// use om_regulator::ir::regulator::{VerifierReceipt, VerifierVerdict};
/// let _ = VerifierReceipt { receipt: Digest32([1; 32]), verdict: VerifierVerdict::Pass };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifierReceipt {
    receipt: Digest32,
    verdict: VerifierVerdict,
}

impl VerifierReceipt {
    pub fn new(
        receipt: Digest32,
        verdict: VerifierVerdict,
    ) -> Result<VerifierReceipt, SourceError> {
        if receipt == Digest32::ZERO {
            return Err(SourceError::NoReceipt);
        }
        Ok(VerifierReceipt { receipt, verdict })
    }
    pub fn receipt(&self) -> Digest32 {
        self.receipt
    }
    pub fn verdict(&self) -> VerifierVerdict {
        self.verdict
    }
}

/// Where an observation came from (gate G-REG-4). Closed: nothing else can
/// change confidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationSource {
    EngineTelemetry(EngineTelemetry),
    VerifierReceipt(VerifierReceipt),
}

impl ObservationSource {
    /// The `(drafted, accepted)` pair the law reads. A verifier verdict is
    /// one verified trial: Pass is `(1, 1)` and Fail is `(1, 0)`. That
    /// mapping is this crate's, not the source's or the amendment's, and is
    /// uncalibrated.
    pub fn counts(&self) -> (u8, u8) {
        match self {
            ObservationSource::EngineTelemetry(t) => (t.drafted, t.accepted),
            ObservationSource::VerifierReceipt(v) => match v.verdict {
                VerifierVerdict::Pass => (1, 1),
                VerifierVerdict::Fail => (1, 0),
            },
        }
    }
}

// ----------------------------------------------------------------- policy

/// Frozen per policy version: no high-water ratchet (audit Q4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bases {
    l_base: u8,
    lanes_base: u8,
}

impl Bases {
    /// `l_base` in `1..=16` (the source's rule, and law L2 needs at least 1)
    /// and `lanes_base` in `0..=16`.
    pub fn new(l_base: u8, lanes_base: u8) -> Result<Bases, OmError> {
        if l_base == 0 || l_base > MAX_DRAFTS {
            return Err(refuse(
                "regulator.bases",
                "l_base is outside 1..=16",
                format!("l_base={l_base}"),
            ));
        }
        if lanes_base > MAX_DRAFTS {
            return Err(refuse(
                "regulator.bases",
                "lanes_base is above 16",
                format!("lanes_base={lanes_base}"),
            ));
        }
        Ok(Bases { l_base, lanes_base })
    }
    pub fn l_base(&self) -> u8 {
        self.l_base
    }
    pub fn lanes_base(&self) -> u8 {
        self.lanes_base
    }
}

/// The weights of F, in Q32.31 per unit: the value of one unit of each term.
/// Named, versioned and uncalibrated: no measurement produced them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights {
    version: WeightsVersion,
    surprise: Q32_31,
    per_token: Q32_31,
    per_micro: Q32_31,
    per_page: Q32_31,
}

impl Weights {
    /// Every weight must be at least zero.
    pub fn new(
        surprise: Q32_31,
        per_token: Q32_31,
        per_micro: Q32_31,
        per_page: Q32_31,
    ) -> Result<Weights, OmError> {
        for (name, w) in [
            ("surprise", surprise),
            ("per_token", per_token),
            ("per_micro", per_micro),
            ("per_page", per_page),
        ] {
            if w.0 < 0 {
                return Err(refuse(
                    "regulator.weights",
                    "a weight is negative",
                    format!("weight={name}, raw={}", w.0),
                ));
            }
        }
        Ok(Weights {
            version: WeightsVersion::V1,
            surprise,
            per_token,
            per_micro,
            per_page,
        })
    }
    pub fn version(&self) -> WeightsVersion {
        self.version
    }
    pub fn surprise(&self) -> Q32_31 {
        self.surprise
    }
    pub fn per_token(&self) -> Q32_31 {
        self.per_token
    }
    pub fn per_micro(&self) -> Q32_31 {
        self.per_micro
    }
    pub fn per_page(&self) -> Q32_31 {
        self.per_page
    }
}

/// Everything the regulator is configured with. There is no default: the
/// caller states every value, and the weights and rho carry their
/// [`Calibration`] state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    version: PolicyVersion,
    bases: Bases,
    mode: Mode,
    rule: ThrottleRule,
    max_entries: u32,
    rho: Calibration<Q32_31>,
    weights: Calibration<Weights>,
}

impl Policy {
    /// Refuses `max_entries` outside `1..=1_000_000` and a rho outside the
    /// open interval (0, 1). Rho is recorded, never read by the law: the
    /// frozen constant is the law's (PR-REG-1).
    pub fn new(
        version: PolicyVersion,
        bases: Bases,
        mode: Mode,
        rule: ThrottleRule,
        max_entries: u32,
        rho: Calibration<Q32_31>,
        weights: Calibration<Weights>,
    ) -> Result<Policy, OmError> {
        if max_entries == 0 || max_entries > MAX_ENTRIES_LIMIT {
            return Err(refuse(
                "regulator.policy",
                "max_entries is outside 1..=1000000",
                format!("max_entries={max_entries}"),
            ));
        }
        let r = rho.value_uncalibrated();
        if r.0 <= 0 || r.0 >= Q32_31::ONE.0 {
            return Err(refuse(
                "regulator.policy",
                "rho is not strictly between 0 and 1",
                format!("rho_raw={}", r.0),
            ));
        }
        Ok(Policy {
            version,
            bases,
            mode,
            rule,
            max_entries,
            rho,
            weights,
        })
    }
    pub fn version(&self) -> PolicyVersion {
        self.version
    }
    pub fn bases(&self) -> Bases {
        self.bases
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn rule(&self) -> ThrottleRule {
        self.rule
    }
    pub fn max_entries(&self) -> u32 {
        self.max_entries
    }
    pub fn rho(&self) -> Calibration<Q32_31> {
        self.rho
    }
    pub fn weights(&self) -> Calibration<Weights> {
        self.weights
    }

    /// The canonical encoding (the `policy` production above).
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(POLICY_MAGIC);
        p16(s, POLICY_VERSION);
        p32(s, self.version.0);
        p8(s, self.bases.l_base);
        p8(s, self.bases.lanes_base);
        p8(s, self.mode.tag());
        p8(s, self.rule.tag());
        p32(s, self.max_entries);
        let Calibration::Uncalibrated { value: rho } = self.rho;
        p8(s, 0x01);
        pi64(s, rho.0);
        let Calibration::Uncalibrated { value: w } = self.weights;
        p8(s, 0x01);
        p8(s, w.version.tag());
        pi64(s, w.surprise.0);
        pi64(s, w.per_token.0);
        pi64(s, w.per_micro.0);
        pi64(s, w.per_page.0);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    /// Reads a policy back through [`Policy::new`]. `base` is the offset of
    /// `bytes[0]` in the stream that holds it.
    pub fn decode(bytes: &[u8], base: usize) -> Result<Policy, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(POLICY_MAGIC, POLICY_VERSION, "policy")?;
        let version = PolicyVersion(r.u32("policy version")?);
        let l_base = r.u8("l_base")?;
        let lanes_base = r.u8("lanes_base")?;
        let at = r.at();
        let bases = Bases::new(l_base, lanes_base).map_err(|e| r.wrap(at, e))?;
        let mode = r.tagged::<Mode>("mode")?;
        let rule = r.tagged::<ThrottleRule>("throttle rule")?;
        let at = r.at();
        let max_entries = r.u32("max_entries")?;
        let rho_at = r.at();
        r.expect_tag(0x01, "rho calibration")?;
        let rho = Calibration::Uncalibrated {
            value: Q32_31(r.i64("rho")?),
        };
        r.expect_tag(0x01, "weights calibration")?;
        let wv = r.tagged::<WeightsVersion>("weights version")?;
        let wat = r.at();
        let weights = Weights::new(
            Q32_31(r.i64("surprise weight")?),
            Q32_31(r.i64("token weight")?),
            Q32_31(r.i64("microsecond weight")?),
            Q32_31(r.i64("page weight")?),
        )
        .map_err(|e| r.wrap(wat, e))?;
        debug_assert_eq!(wv, weights.version);
        r.finish("policy")?;
        let _ = rho_at;
        Policy::new(
            version,
            bases,
            mode,
            rule,
            max_entries,
            rho,
            Calibration::Uncalibrated { value: weights },
        )
        .map_err(|e| r.wrap(at, e))
    }
}

// ------------------------------------------------------------ decisions

/// What one option does. Each variant belongs to exactly one
/// [`DecisionPoint`]; every one is offered as an exact plan (ONE_MIND.md
/// §5.0 item 1), and an acting engine is held to that by
/// [`acting_lossless`]: only when every option of a decision is in its
/// point's lossless set on the run's executor is a choice among them taken.
/// The agent loop's actions are outside that class; an acting
/// [`crate::Regulator`] decides only the reset trigger among them
/// ([`PlanAction::may_act_in_loop`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanAction {
    /// Admit this many waiting requests.
    Admit { requests: u16 },
    /// Give the step this many tokens.
    StepBudget { tokens: u32 },
    /// Keep this many pages resident and spill that many.
    Pages { keep: u32, spill: u32 },
    /// Speculate this many draft tokens on this many lanes. Both at most 16.
    Speculate { draft_len: u8, lanes: u8 },
    /// Packet SC-1b. Evict this many pages, the first `count` of the
    /// candidates in the order `rule` names. A page-residency action.
    Evict { rule: VictimRule, count: u32 },
    /// Packet GOV. Reset the agent's context (`true`) or continue. A loop
    /// action: shadow only, never acted on ([`acting_lossless`] refuses it).
    Reset { reset: bool },
    /// Packet GOV. Recall this many memories. A loop action.
    Recall { count: u16 },
    /// Packet GOV. Nudge the worker (`true`) or wait. A loop action.
    Nudge { nudge: bool },
    /// Packet GOV-ACT. Reset once the next request passes this many
    /// thousandths of the window. A loop action, and the one an acting
    /// regulator takes ([`PlanAction::may_act_in_loop`]).
    Trigger { permille: u16 },
}

impl PlanAction {
    pub const fn point(&self) -> DecisionPoint {
        match self {
            PlanAction::Admit { .. } => DecisionPoint::Admission,
            PlanAction::StepBudget { .. } => DecisionPoint::StepBudget,
            PlanAction::Pages { .. } | PlanAction::Evict { .. } => DecisionPoint::PageResidency,
            PlanAction::Speculate { .. } => DecisionPoint::Speculation,
            PlanAction::Reset { .. } => DecisionPoint::ContextReset,
            PlanAction::Recall { .. } => DecisionPoint::RecallCount,
            PlanAction::Nudge { .. } => DecisionPoint::Nudge,
            PlanAction::Trigger { .. } => DecisionPoint::ResetTrigger,
        }
    }

    /// Packet GOV: an action of the agent loop, not of the engine. Its
    /// choices can change a run's output, so it sits outside the lossless
    /// class (Q12): never the engine's to act on ([`acting_lossless`]).
    pub const fn is_loop(&self) -> bool {
        matches!(
            self,
            PlanAction::Reset { .. }
                | PlanAction::Recall { .. }
                | PlanAction::Nudge { .. }
                | PlanAction::Trigger { .. }
        )
    }

    /// Packet GOV-ACT (the owner's word of 2026-12-25): the loop action an
    /// acting regulator decides. Only the reset trigger, whose options are
    /// priced from past runs. The rest are priced by tokens alone, which
    /// would never nudge and never recall, so they stay in shadow.
    pub const fn may_act_in_loop(&self) -> bool {
        matches!(self, PlanAction::Trigger { .. })
    }

    fn check(&self) -> Result<(), OmError> {
        if let PlanAction::Speculate { draft_len, lanes } = self {
            if *draft_len > MAX_DRAFTS || *lanes > MAX_DRAFTS {
                return Err(refuse(
                    "regulator.option",
                    "a speculation option is above 16 draft tokens or 16 lanes",
                    format!("draft_len={draft_len}, lanes={lanes}"),
                ));
            }
        }
        Ok(())
    }
}

/// Typed integer cost terms of one option, supplied by the caller from
/// measurement. Nothing here is a clock reading of the regulator's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanCost {
    pub expected_tokens: u64,
    pub expected_micros: u64,
    pub pages: u32,
    /// Expected surprise, Q32.31, not negative. The version-1 term.
    pub predicted_error: Q32_31,
    /// Information gain in Q32.31 nats. `None` is null and is not zero.
    /// A version-1 decision leaves it `None` and does not write the field.
    pub info_gain: Option<Q32_31>,
    /// Packet J-10f. The posterior expected accepted count `E[N] = Σ E[a^i]`
    /// of this option under the caller's belief, Q32.31. `None`: the
    /// objective reads the plug-in `Σ â^i` from the decision's acceptance.
    /// Only a version-2 decision may carry it (receipt version 4).
    pub expected_accepted: Option<Q32_31>,
}

/// One option of a decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanOption {
    action: PlanAction,
    cost: PlanCost,
}

impl PlanOption {
    /// Refuses a speculation option above 16 draft tokens or 16 lanes, a
    /// negative predicted error, and an expected accepted count outside 0 to
    /// the draft length (0 for an action that drafts nothing).
    pub fn new(action: PlanAction, cost: PlanCost) -> Result<PlanOption, OmError> {
        action.check()?;
        if cost.predicted_error.0 < 0 {
            return Err(refuse(
                "regulator.option",
                "the predicted error is negative",
                format!("predicted_error_raw={}", cost.predicted_error.0),
            ));
        }
        if let Some(e) = cost.expected_accepted {
            let draft = match action {
                PlanAction::Speculate { draft_len, .. } => i64::from(draft_len),
                _ => 0,
            };
            if e.0 < 0 || e.0 > draft * Q32_31::ONE.0 {
                return Err(refuse(
                    "regulator.option",
                    "the expected accepted count is outside 0 to the draft length",
                    format!("expected_raw={}, draft_len={draft}", e.0),
                ));
            }
        }
        Ok(PlanOption { action, cost })
    }
    pub fn action(&self) -> PlanAction {
        self.action
    }
    pub fn cost(&self) -> PlanCost {
        self.cost
    }
}

/// A decision point, a non-empty bounded list of enumerated options that
/// belong to it, and the index of the caller's default. Fields are private;
/// the only constructors are [`Decision::new`] and decoding.
#[derive(Clone, Copy, Debug)]
pub struct Decision {
    point: DecisionPoint,
    len: u8,
    default: u8,
    options: [PlanOption; MAX_OPTIONS],
    /// `None` is a version-1 decision: F is the old sum and the bytes do not
    /// change. `Some` is the β of `g`, carried with its calibration.
    beta: Option<Calibration<Q32_31>>,
    /// The holding governor's acceptance, read for `E[N]`. `None` is null.
    acceptance: Option<Q32_31>,
}

impl Decision {
    /// Refuses no option, more than 16, an option of another point, two equal
    /// actions, and a default index past the end.
    pub fn new(
        point: DecisionPoint,
        options: &[PlanOption],
        default: usize,
    ) -> Result<Decision, OmError> {
        if options.is_empty() || options.len() > MAX_OPTIONS {
            return Err(refuse(
                "regulator.decision",
                "a decision needs 1 to 16 options",
                format!("count={}, max={MAX_OPTIONS}", options.len()),
            ));
        }
        for (i, o) in options.iter().enumerate() {
            if o.action.point() != point {
                return Err(refuse(
                    "regulator.decision",
                    "an option belongs to another decision point",
                    format!(
                        "option={i}, point={point:?}, option_point={:?}",
                        o.action.point()
                    ),
                ));
            }
            if options[..i].iter().any(|p| p.action == o.action) {
                return Err(refuse(
                    "regulator.decision",
                    "two options have the same action",
                    format!("option={i}"),
                ));
            }
        }
        if default >= options.len() {
            return Err(refuse(
                "regulator.decision",
                "the default index is past the options",
                format!("default={default}, count={}", options.len()),
            ));
        }
        let mut arr = [options[0]; MAX_OPTIONS];
        arr[..options.len()].copy_from_slice(options);
        Ok(Decision {
            point,
            len: options.len() as u8,
            default: default as u8,
            options: arr,
            beta: None,
            acceptance: None,
        })
    }

    /// A version-2 decision: `g = (β·c̄ − I) / (1 + E[N])`. `beta` is required
    /// and carries its calibration. `acceptance` is the holding governor's
    /// level, or null. Neither value is invented here.
    pub fn objective(
        point: DecisionPoint,
        options: &[PlanOption],
        default: usize,
        beta: Calibration<Q32_31>,
        acceptance: Option<Q32_31>,
    ) -> Result<Decision, OmError> {
        let mut decision = Decision::new(point, options, default)?;
        decision.beta = Some(beta);
        decision.acceptance = acceptance;
        Ok(decision)
    }
    pub fn point(&self) -> DecisionPoint {
        self.point
    }
    pub fn options(&self) -> &[PlanOption] {
        &self.options[..self.len as usize]
    }
    pub fn default_index(&self) -> usize {
        self.default as usize
    }
    pub fn beta(&self) -> Option<Calibration<Q32_31>> {
        self.beta
    }
    pub fn acceptance(&self) -> Option<Q32_31> {
        self.acceptance
    }
    /// Packet J-10f. Whether any option carries the posterior `E[N]`.
    pub fn carries_expected(&self) -> bool {
        self.options()
            .iter()
            .any(|o| o.cost().expected_accepted.is_some())
    }
}

impl PartialEq for Decision {
    fn eq(&self, other: &Self) -> bool {
        self.point == other.point
            && self.default == other.default
            && self.options() == other.options()
            && self.beta == other.beta
            && self.acceptance == other.acceptance
    }
}
impl Eq for Decision {}

/// F of one option, in Q32.31 raw units, by term. There is no kappa field:
/// kappa is state, never a term of F (Amendment A1.2), so the sum cannot
/// include it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FreeEnergyTerms {
    /// Weighted expected surprise. The version-1 term.
    pub surprise: i64,
    /// Weighted expected tokens.
    pub tokens: i64,
    /// Weighted expected microseconds.
    pub micros: i64,
    /// Weighted pages.
    pub pages: i64,
    /// The sum of the four, on a version-1 term.
    pub total: i64,
    /// Signed cost `β·c̄`, on a version-2 term. Zero on version 1.
    pub cost: i64,
    /// Signed information gain, on a version-2 term. Zero on version 1.
    pub info_gain: i64,
    /// Numerator of `g = (β·c̄ − I) / (1 + E[N])`. Zero on version 1.
    pub numer: i128,
    /// Denominator of `g`. Zero on version 1, so a version-1 term is not a rational.
    pub denom: i128,
}

impl FreeEnergyTerms {
    /// A version-2 term: `g` is the rational `numer/denom`, and `denom > 0`.
    pub fn is_objective(&self) -> bool {
        self.denom != 0
    }

    fn check(&self) -> Result<(), OmError> {
        if self.denom != 0 {
            if self.denom < 0 {
                return Err(refuse(
                    "regulator.terms",
                    "the denominator of g is not positive",
                    format!("denom={}", self.denom),
                ));
            }
            return Ok(());
        }
        let sum = self
            .surprise
            .checked_add(self.tokens)
            .and_then(|x| x.checked_add(self.micros))
            .and_then(|x| x.checked_add(self.pages));
        if sum != Some(self.total) {
            return Err(refuse(
                "regulator.terms",
                "the total is not the sum of the terms",
                format!("total={}", self.total),
            ));
        }
        Ok(())
    }
}

/// The terms of one option and whether the throttle admits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OptionTerms {
    pub admissible: bool,
    pub terms: FreeEnergyTerms,
}

const NO_TERMS: OptionTerms = OptionTerms {
    admissible: false,
    terms: FreeEnergyTerms {
        surprise: 0,
        tokens: 0,
        micros: 0,
        pages: 0,
        total: 0,
        cost: 0,
        info_gain: 0,
        numer: 0,
        denom: 0,
    },
};

/// What a decision returns. It can only name one of the options of the
/// decision it was built for, and its mode fixes what it may name: Off and
/// Shadow name the default, Acting names what the regulator proposed.
#[derive(Clone, Copy, Debug)]
pub struct Verdict {
    chosen: u8,
    proposed: Option<u8>,
    mode: Mode,
    len: u8,
    terms: [OptionTerms; MAX_OPTIONS],
}

impl Verdict {
    /// `chosen` is what the caller must use. `proposed` is the lowest-F
    /// admissible option (ties to the lowest index), `None` when no option is
    /// admissible or in Off, where nothing is computed. `terms` has one entry
    /// per option, or none in Off.
    pub fn new(
        decision: &Decision,
        mode: Mode,
        chosen: usize,
        proposed: Option<usize>,
        terms: &[OptionTerms],
    ) -> Result<Verdict, OmError> {
        let n = decision.options().len();
        let site = "regulator.verdict";
        if chosen >= n || proposed.is_some_and(|p| p >= n) {
            return Err(refuse(
                site,
                "the verdict names an option that the decision does not have",
                format!("chosen={chosen}, proposed={proposed:?}, count={n}"),
            ));
        }
        let want_terms = if mode == Mode::Off { 0 } else { n };
        if terms.len() != want_terms {
            return Err(refuse(
                site,
                "the verdict does not hold one term set per option",
                format!("terms={}, expected={want_terms}", terms.len()),
            ));
        }
        let objective = decision.beta().is_some();
        for (i, t) in terms.iter().enumerate() {
            t.terms.check()?;
            // The encoder writes each term by its own kind and the decoder
            // reads every term by the receipt version, so a term of the other
            // kind would encode to bytes that decode to something else.
            if t.terms.is_objective() != objective {
                return Err(refuse(
                    site,
                    "a term is not of the decision's version",
                    format!("option={i}, objective_decision={objective}"),
                ));
            }
        }
        if !objective {
            // A version-1 receipt has no info_gain field: a value here would
            // be dropped from the receipt without a trace.
            if let Some(i) = decision
                .options()
                .iter()
                .position(|o| o.cost().info_gain.is_some())
            {
                return Err(refuse(
                    site,
                    "a version-1 decision carries an information gain it cannot record",
                    format!("option={i}"),
                ));
            }
            if let Some(i) = decision
                .options()
                .iter()
                .position(|o| o.cost().expected_accepted.is_some())
            {
                return Err(refuse(
                    site,
                    "a version-1 decision carries an expected accepted count it cannot record",
                    format!("option={i}"),
                ));
            }
        }
        match mode {
            Mode::Off | Mode::Shadow => {
                if chosen != decision.default_index() {
                    return Err(refuse(
                        site,
                        "Off and Shadow must return the caller's default",
                        format!(
                            "mode={mode:?}, chosen={chosen}, default={}",
                            decision.default_index()
                        ),
                    ));
                }
                if mode == Mode::Off && proposed.is_some() {
                    return Err(refuse(
                        site,
                        "Off proposes nothing",
                        format!("proposed={proposed:?}"),
                    ));
                }
            }
            Mode::Acting => {
                if proposed != Some(chosen) {
                    return Err(refuse(
                        site,
                        "Acting must return what it proposed",
                        format!("chosen={chosen}, proposed={proposed:?}"),
                    ));
                }
                if !terms[chosen].admissible {
                    return Err(refuse(
                        site,
                        "Acting chose an option the throttle does not admit",
                        format!("chosen={chosen}"),
                    ));
                }
            }
        }
        let mut arr = [NO_TERMS; MAX_OPTIONS];
        arr[..terms.len()].copy_from_slice(terms);
        Ok(Verdict {
            chosen: chosen as u8,
            proposed: proposed.map(|p| p as u8),
            mode,
            len: terms.len() as u8,
            terms: arr,
        })
    }
    /// The option the caller must use.
    pub fn chosen(&self) -> usize {
        self.chosen as usize
    }
    /// What the regulator would choose.
    pub fn proposed(&self) -> Option<usize> {
        self.proposed.map(usize::from)
    }
    pub fn mode(&self) -> Mode {
        self.mode
    }
    pub fn terms(&self) -> &[OptionTerms] {
        &self.terms[..self.len as usize]
    }
}

impl PartialEq for Verdict {
    fn eq(&self, other: &Self) -> bool {
        self.chosen == other.chosen
            && self.proposed == other.proposed
            && self.mode == other.mode
            && self.terms() == other.terms()
    }
}
impl Eq for Verdict {}

// ---------------------------------------------------------------- bodies

/// A non-empty ascending list of at most 8 distinct keys.
#[derive(Clone, Copy, Debug)]
pub struct KeyList {
    len: u8,
    keys: [ProposerKey; MAX_KEYS_PER_SEQ],
}

impl KeyList {
    /// Refuses none, more than 8, and keys not strictly ascending: one set
    /// has one byte string.
    pub fn new(keys: &[ProposerKey]) -> Result<KeyList, OmError> {
        if keys.is_empty() || keys.len() > MAX_KEYS_PER_SEQ {
            return Err(refuse(
                "regulator.keys",
                "a sequence needs 1 to 8 keys",
                format!("count={}, max={MAX_KEYS_PER_SEQ}", keys.len()),
            ));
        }
        for i in 1..keys.len() {
            if keys[i] <= keys[i - 1] {
                return Err(refuse(
                    "regulator.keys",
                    "keys are not strictly ascending",
                    format!("index={i}"),
                ));
            }
        }
        let mut arr = [keys[0]; MAX_KEYS_PER_SEQ];
        arr[..keys.len()].copy_from_slice(keys);
        Ok(KeyList {
            len: keys.len() as u8,
            keys: arr,
        })
    }
    pub fn keys(&self) -> &[ProposerKey] {
        &self.keys[..self.len as usize]
    }
}

impl PartialEq for KeyList {
    fn eq(&self, other: &Self) -> bool {
        self.keys() == other.keys()
    }
}
impl Eq for KeyList {}

/// What a decision is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Subject {
    /// The engine as a whole.
    Engine,
    /// One stream: its kappa state is the throttle's input.
    Stream { seq: SeqId, key: ProposerKey },
}

/// What the throttle read and did in a speculation decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrottleRecord {
    pub state: SpecState,
    pub reading: Reading,
    pub rule: ThrottleRule,
    /// The caps of the rule "cut only on the Strained band".
    pub caps_band: Caps,
    /// The caps of the rule "in proportion below 1/2".
    pub caps_proportional: Caps,
    /// The caps after the rule in force and the widening.
    pub caps_used: Caps,
    /// The widening applied. Always zero while no drift estimator exists
    /// (`H-REGULATOR-01`).
    pub widening: Caps,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmitBody {
    pub seq: SeqId,
    pub keys: KeyList,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ObserveBody {
    pub seq: SeqId,
    pub key: ProposerKey,
    pub source: ObservationSource,
    /// The state after this observation.
    pub state: SpecState,
    /// The acceptance rate.
    pub q: f64,
    /// The level before; `None` on the first observation.
    pub mu_prev: Option<f64>,
    /// The prediction error; `None` on the first observation.
    pub e: Option<f64>,
    /// The law step taken; `None` on the first observation.
    pub law: Option<LawStep>,
    pub reading: Reading,
    /// Surprise retired by this observation. [`Surprise::Absent`] is what a
    /// version-1 body decodes to. It is not a retired value of zero.
    pub surprise: Surprise,
}

/// Packet SC-1b. The surprise an eviction outcome retired, `-ln p` of what
/// happened, in Q32.31 nats, or why there is none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutcomeSurprise {
    /// The probability of what happened is zero in Q32.31: `-ln 0` is not a
    /// number. Recorded by name; nothing is clamped.
    OutOfRange,
    /// `-ln p`, not negative.
    Nats(Q32_31),
}

/// Packet SC-1b. The settled outcome of one eviction: the block, the
/// calibration cell its prediction was read from, the probability it was
/// predicted to be asked again (Q32.31, `0..=1`), what happened, and the
/// surprise. Built only by [`OutcomeBody::new`] and decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OutcomeBody {
    point: DecisionPoint,
    block: Digest32,
    hits_bucket: u8,
    age_bucket: u8,
    predicted: Q32_31,
    happened: Happened,
    surprise: OutcomeSurprise,
}

/// Largest log2 bucket of a 64-bit count: its bit length.
pub const MAX_BUCKET: u8 = 64;

impl OutcomeBody {
    /// Refuses a point other than page residency, a bucket above 64, a
    /// predicted probability outside `0..=1`, and a surprise that is
    /// negative. The surprise is the caller's, computed with the regulator's
    /// arithmetic; a replay computes it again and compares receipts.
    pub fn new(
        point: DecisionPoint,
        block: Digest32,
        hits_bucket: u8,
        age_bucket: u8,
        predicted: Q32_31,
        happened: Happened,
        surprise: OutcomeSurprise,
    ) -> Result<OutcomeBody, OmError> {
        if point != DecisionPoint::PageResidency {
            return Err(refuse(
                "regulator.outcome",
                "only an eviction outcome is recorded",
                format!("point={point:?}"),
            ));
        }
        if hits_bucket > MAX_BUCKET || age_bucket > MAX_BUCKET {
            return Err(refuse(
                "regulator.outcome",
                "a bucket is above 64",
                format!("hits_bucket={hits_bucket}, age_bucket={age_bucket}"),
            ));
        }
        if predicted.0 < 0 || predicted.0 > Q32_31::ONE.0 {
            return Err(refuse(
                "regulator.outcome",
                "the predicted probability is outside 0..=1",
                format!("predicted_raw={}", predicted.0),
            ));
        }
        if let OutcomeSurprise::Nats(n) = surprise {
            if n.0 < 0 {
                return Err(refuse(
                    "regulator.outcome",
                    "the surprise is negative",
                    format!("nats_raw={}", n.0),
                ));
            }
        }
        Ok(OutcomeBody {
            point,
            block,
            hits_bucket,
            age_bucket,
            predicted,
            happened,
            surprise,
        })
    }
    pub fn point(&self) -> DecisionPoint {
        self.point
    }
    pub fn block(&self) -> Digest32 {
        self.block
    }
    pub fn buckets(&self) -> (u8, u8) {
        (self.hits_bucket, self.age_bucket)
    }
    pub fn predicted(&self) -> Q32_31 {
        self.predicted
    }
    pub fn happened(&self) -> Happened {
        self.happened
    }
    pub fn surprise(&self) -> OutcomeSurprise {
        self.surprise
    }
}

/// Packet SC-1c. Most candidate predictors one scored outcome carries.
pub const MAX_PREDICTORS: usize = 2;

/// Packet SC-1c. One predictor's line of a scored outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PredictorScore {
    pub predictor: Predictor,
    /// Probability, Q32.31, that the block would be asked again.
    pub predicted: Q32_31,
    /// `-ln p` of what happened under this predictor.
    pub surprise: OutcomeSurprise,
}

/// Packet SC-1c. One settled eviction scored under every candidate
/// predictor. Built only by [`ScoredBody::new`] and decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScoredBody {
    point: DecisionPoint,
    block: Digest32,
    hits_bucket: u8,
    age_bucket: u8,
    happened: Happened,
    len: u8,
    scores: [PredictorScore; MAX_PREDICTORS],
}

impl ScoredBody {
    /// Refuses what [`OutcomeBody::new`] refuses, no predictor or more
    /// than [`MAX_PREDICTORS`], and predictors that are not strictly
    /// ascending by tag.
    pub fn new(
        point: DecisionPoint,
        block: Digest32,
        buckets: (u8, u8),
        happened: Happened,
        scores: &[PredictorScore],
    ) -> Result<ScoredBody, OmError> {
        if scores.is_empty() || scores.len() > MAX_PREDICTORS {
            return Err(refuse(
                "regulator.scored",
                "a scored outcome needs 1 to 2 predictors",
                format!("count={}", scores.len()),
            ));
        }
        for (i, sc) in scores.iter().enumerate() {
            // The checks of one outcome, per predictor.
            OutcomeBody::new(
                point,
                block,
                buckets.0,
                buckets.1,
                sc.predicted,
                happened,
                sc.surprise,
            )
            .map_err(|e| {
                refuse(
                    "regulator.scored",
                    "a predictor's line breaks a rule",
                    format!("predictor={:?}, cause=\"{e}\"", sc.predictor),
                )
            })?;
            if i > 0 && scores[i - 1].predictor >= sc.predictor {
                return Err(refuse(
                    "regulator.scored",
                    "the predictors are not strictly ascending",
                    format!("at={i}"),
                ));
            }
        }
        let mut arr = [scores[0]; MAX_PREDICTORS];
        arr[..scores.len()].copy_from_slice(scores);
        Ok(ScoredBody {
            point,
            block,
            hits_bucket: buckets.0,
            age_bucket: buckets.1,
            happened,
            len: scores.len() as u8,
            scores: arr,
        })
    }
    pub fn point(&self) -> DecisionPoint {
        self.point
    }
    pub fn block(&self) -> Digest32 {
        self.block
    }
    pub fn buckets(&self) -> (u8, u8) {
        (self.hits_bucket, self.age_bucket)
    }
    pub fn happened(&self) -> Happened {
        self.happened
    }
    pub fn scores(&self) -> &[PredictorScore] {
        &self.scores[..self.len as usize]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkipBody {
    pub seq: SeqId,
    pub key: ProposerKey,
    pub why: SkipReason,
    pub drafted: u32,
    pub accepted: u32,
    /// The state, unchanged by the skip.
    pub state: SpecState,
    pub l_cap: u8,
    pub lanes_cap: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseBody {
    pub seq: SeqId,
    /// The keys that were removed.
    pub keys: KeyList,
}

/// One draft proposal put to the admission rule (packet B1-LANE): the
/// proposal's header, the state the sequence was in when it was to be
/// verified, and the verdict. The policy compared is the receipt's own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProposeBody {
    pub seq: SeqId,
    /// The lane that proposed.
    pub key: ProposerKey,
    pub header: ProposalHeader,
    pub at: ProposalBinding,
    pub verdict: ProposalVerdict,
}

/// One decision as recorded: the decision, what the verdict returned and
/// would have chosen, F by option, and the throttle's reading for a
/// speculation decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecideBody {
    subject: Subject,
    decision: Decision,
    verdict: Verdict,
    throttle: Option<ThrottleRecord>,
}

impl DecideBody {
    /// Refuses an Off verdict (Off writes no receipt), a verdict built for
    /// another decision size, a throttle record on a decision that is not a
    /// speculation one and the lack of one on a speculation decision, and a
    /// speculation decision about no stream.
    pub fn new(
        subject: Subject,
        decision: Decision,
        verdict: Verdict,
        throttle: Option<ThrottleRecord>,
    ) -> Result<DecideBody, OmError> {
        let site = "regulator.decide";
        if verdict.mode() == Mode::Off {
            return Err(refuse(site, "Off writes no decision receipt", "mode=Off"));
        }
        if verdict.terms().len() != decision.options().len() {
            return Err(refuse(
                site,
                "the verdict is not for this decision",
                format!(
                    "terms={}, options={}",
                    verdict.terms().len(),
                    decision.options().len()
                ),
            ));
        }
        if verdict.chosen() >= decision.options().len() {
            return Err(refuse(
                site,
                "the verdict names a missing option",
                format!("chosen={}", verdict.chosen()),
            ));
        }
        let speculation = decision.point() == DecisionPoint::Speculation;
        if speculation != throttle.is_some() {
            return Err(refuse(
                site,
                "a throttle record belongs to speculation decisions and only to them",
                format!(
                    "point={:?}, throttle={}",
                    decision.point(),
                    throttle.is_some()
                ),
            ));
        }
        if speculation && !matches!(subject, Subject::Stream { .. }) {
            return Err(refuse(
                site,
                "a speculation decision is about one stream",
                "subject=Engine",
            ));
        }
        Ok(DecideBody {
            subject,
            decision,
            verdict,
            throttle,
        })
    }
    pub fn subject(&self) -> Subject {
        self.subject
    }
    pub fn decision(&self) -> &Decision {
        &self.decision
    }
    pub fn verdict(&self) -> &Verdict {
        &self.verdict
    }
    pub fn throttle(&self) -> Option<&ThrottleRecord> {
        self.throttle.as_ref()
    }
}

/// The event a receipt records.
// Boxing the large variant would put the heap on the hot path of decide
// (gate G-REG-3): bodies are fixed-size values on purpose.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EventBody {
    Admit(AdmitBody),
    Observe(ObserveBody),
    Skip(SkipBody),
    Release(ReleaseBody),
    Decide(DecideBody),
    Propose(ProposeBody),
    /// Packet SC-1b.
    Outcome(OutcomeBody),
    /// Packet SC-1c.
    Scored(ScoredBody),
    /// Packet POOLS.
    Chance(ChanceBody),
    /// Packet POOLS.
    Settled(SettledBody),
}

impl EventBody {
    pub fn kind(&self) -> EventKind {
        match self {
            EventBody::Admit(_) => EventKind::Admit,
            EventBody::Observe(_) => EventKind::Observe,
            EventBody::Skip(_) => EventKind::Skip,
            EventBody::Release(_) => EventKind::Release,
            EventBody::Decide(_) => EventKind::Decide,
            EventBody::Propose(_) => EventKind::Propose,
            EventBody::Outcome(_) => EventKind::Outcome,
            EventBody::Scored(_) => EventKind::Scored,
            EventBody::Chance(_) => EventKind::Chance,
            EventBody::Settled(_) => EventKind::Settled,
        }
    }
}

/// Everything a receipt says. Plain data; the sealed `Receipt` that wraps it
/// in `om-regulator` is what only a regulator can mint. It holds the tags as
/// closed enums, the digest of the policy (so the bases, the weights and the
/// mode are bound), the previous receipt's digest and a sequence number. It
/// holds no measured duration and no clock value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReceiptBody {
    pub conv_def: ConvDef,
    pub obs_def: ObsDef,
    pub op_def: OpDef,
    pub kappa_def: KappaDef,
    /// The digest of the policy's canonical encoding.
    pub policy: Digest32,
    /// The digest of the previous receipt, zero for the first.
    pub prev: Digest32,
    /// 0 for the first receipt of a log, then consecutive.
    pub seq: u64,
    pub event: EventBody,
}

fn put_state<S: ByteSink + ?Sized>(s: &mut S, st: &SpecState) {
    p64(s, st.conv.z.to_bits());
    p64(s, st.conv.step);
    p64(s, st.conv.dev_scale.to_bits());
    popt(s, st.mu.map(f64::to_bits));
}

fn put_reading<S: ByteSink + ?Sized>(s: &mut S, r: &Reading) {
    pi64(s, r.z_q.0);
    pi64(s, r.kappa_q.0);
    p8(s, r.status.tag());
    p8(s, r.l_cap);
    p8(s, r.lanes_cap);
}

fn put_caps<S: ByteSink + ?Sized>(s: &mut S, c: &Caps) {
    p8(s, c.draft);
    p8(s, c.lanes);
}

fn put_outcome_surprise<S: ByteSink + ?Sized>(s: &mut S, x: OutcomeSurprise) {
    match x {
        OutcomeSurprise::OutOfRange => {
            p8(s, 0x01);
            p8(s, 0x03);
        }
        OutcomeSurprise::Nats(n) => {
            p8(s, 0x02);
            pi64(s, n.0);
        }
    }
}

fn put_held<S: ByteSink + ?Sized>(s: &mut S, h: Held) {
    p8(s, h.matched.tag());
    p8(s, h.votes.tag());
}

fn put_keys<S: ByteSink + ?Sized>(s: &mut S, k: &KeyList) {
    p8(s, k.len);
    for key in k.keys() {
        s.put(&key.0);
    }
}

fn put_source<S: ByteSink + ?Sized>(s: &mut S, src: &ObservationSource) {
    match src {
        ObservationSource::EngineTelemetry(t) => {
            p8(s, 0x01);
            p8(s, t.drafted);
            p8(s, t.accepted);
            pdig(s, &t.engine_receipt);
        }
        ObservationSource::VerifierReceipt(v) => {
            p8(s, 0x02);
            pdig(s, &v.receipt);
            p8(s, v.verdict.tag());
        }
    }
}

impl ReceiptBody {
    /// The canonical encoding (the `receipt` production above). Writes into
    /// any sink and allocates nothing itself.
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(RECEIPT_MAGIC);
        let version = match &self.event {
            EventBody::Decide(b) if b.decision().beta().is_some() => {
                if b.decision().carries_expected() {
                    RECEIPT_VERSION_V4
                } else {
                    RECEIPT_VERSION_V3
                }
            }
            _ => RECEIPT_VERSION,
        };
        p16(s, version);
        p8(s, self.event.kind().tag());
        p8(s, self.conv_def.tag());
        p8(s, self.obs_def.tag());
        p8(s, self.op_def.tag());
        p8(s, self.kappa_def.tag());
        pdig(s, &self.policy);
        pdig(s, &self.prev);
        p64(s, self.seq);
        match &self.event {
            EventBody::Admit(b) => {
                p64(s, b.seq.0);
                put_keys(s, &b.keys);
            }
            EventBody::Observe(b) => {
                p64(s, b.seq.0);
                s.put(&b.key.0);
                put_source(s, &b.source);
                put_state(s, &b.state);
                p64(s, b.q.to_bits());
                popt(s, b.mu_prev.map(f64::to_bits));
                popt(s, b.e.map(f64::to_bits));
                match &b.law {
                    None => p8(s, 0x01),
                    Some(l) => {
                        p8(s, 0x02);
                        p64(s, l.w.to_bits());
                        p8(s, l.dir.tag());
                        p64(s, l.z_prev.to_bits());
                    }
                }
                put_reading(s, &b.reading);
                match b.surprise {
                    Surprise::Absent => {}
                    Surprise::None(NoSurprise::First) => {
                        p8(s, 0x01);
                        p8(s, 0x01);
                    }
                    Surprise::None(NoSurprise::ScaleZero) => {
                        p8(s, 0x01);
                        p8(s, 0x02);
                    }
                    Surprise::None(NoSurprise::OutOfRange) => {
                        p8(s, 0x01);
                        p8(s, 0x03);
                    }
                    Surprise::Ratio { before, after } => {
                        p8(s, 0x02);
                        pi64(s, before.0);
                        pi64(s, after.0);
                    }
                }
            }
            EventBody::Skip(b) => {
                p64(s, b.seq.0);
                s.put(&b.key.0);
                p8(s, b.why.tag());
                p32(s, b.drafted);
                p32(s, b.accepted);
                put_state(s, &b.state);
                p8(s, b.l_cap);
                p8(s, b.lanes_cap);
            }
            EventBody::Release(b) => {
                p64(s, b.seq.0);
                put_keys(s, &b.keys);
            }
            EventBody::Propose(b) => {
                let f = b.header.fields();
                p64(s, b.seq.0);
                s.put(&b.key.0);
                p8(s, f.kind.tag());
                pdig(s, &f.model);
                pdig(s, &f.prefix);
                p32(s, f.prefix_len);
                pdig(s, &f.policy);
                p64(s, f.made_at_step);
                p64(s, f.expires_after_steps);
                p8(s, b.header.len());
                pdig(s, &b.header.digest());
                pdig(s, &b.at.model);
                pdig(s, &b.at.prefix);
                p32(s, b.at.prefix_len);
                p64(s, b.at.step);
                p8(s, b.verdict.tag());
            }
            EventBody::Scored(b) => {
                p8(s, b.point.tag());
                pdig(s, &b.block);
                p8(s, b.hits_bucket);
                p8(s, b.age_bucket);
                p8(s, b.happened.tag());
                p8(s, b.len);
                for sc in b.scores() {
                    p8(s, sc.predictor.tag());
                    pi64(s, sc.predicted.0);
                    put_outcome_surprise(s, sc.surprise);
                }
            }
            EventBody::Chance(b) => {
                p64(s, b.seq().0);
                s.put(&b.key().0);
                put_held(s, b.held());
                p8(s, b.mode().tag());
                p8(s, b.leak().tag());
                p8(s, b.prices().len() as u8);
                for (price, says) in b.prices().iter().zip(b.says()) {
                    p8(s, price.length);
                    p32(s, price.hundredths);
                    pi64(s, *says);
                }
                p8(s, b.default());
                p8(s, b.proposed());
                p8(s, b.chosen());
            }
            EventBody::Settled(b) => {
                p64(s, b.seq().0);
                s.put(&b.key().0);
                p64(s, b.chance());
                put_held(s, b.held());
                p8(s, b.most());
                p8(s, b.right());
            }
            EventBody::Outcome(b) => {
                p8(s, b.point.tag());
                pdig(s, &b.block);
                p8(s, b.hits_bucket);
                p8(s, b.age_bucket);
                pi64(s, b.predicted.0);
                p8(s, b.happened.tag());
                match b.surprise {
                    OutcomeSurprise::OutOfRange => {
                        p8(s, 0x01);
                        p8(s, 0x03);
                    }
                    OutcomeSurprise::Nats(n) => {
                        p8(s, 0x02);
                        pi64(s, n.0);
                    }
                }
            }
            EventBody::Decide(b) => {
                p8(s, b.verdict.mode().tag());
                p8(s, b.decision.point().tag());
                match b.subject {
                    Subject::Engine => p8(s, 0x01),
                    Subject::Stream { seq, key } => {
                        p8(s, 0x02);
                        p64(s, seq.0);
                        s.put(&key.0);
                    }
                }
                p8(s, b.decision.len);
                for o in b.decision.options() {
                    match o.action {
                        PlanAction::Admit { requests } => {
                            p8(s, 0x01);
                            p16(s, requests);
                        }
                        PlanAction::StepBudget { tokens } => {
                            p8(s, 0x02);
                            p32(s, tokens);
                        }
                        PlanAction::Pages { keep, spill } => {
                            p8(s, 0x03);
                            p32(s, keep);
                            p32(s, spill);
                        }
                        PlanAction::Speculate { draft_len, lanes } => {
                            p8(s, 0x04);
                            p8(s, draft_len);
                            p8(s, lanes);
                        }
                        PlanAction::Evict { rule, count } => {
                            p8(s, 0x05);
                            p8(s, rule.tag());
                            p32(s, count);
                        }
                        PlanAction::Reset { reset } => {
                            p8(s, 0x06);
                            p8(s, 0x01 + u8::from(reset));
                        }
                        PlanAction::Recall { count } => {
                            p8(s, 0x07);
                            p16(s, count);
                        }
                        PlanAction::Nudge { nudge } => {
                            p8(s, 0x08);
                            p8(s, 0x01 + u8::from(nudge));
                        }
                        PlanAction::Trigger { permille } => {
                            p8(s, 0x09);
                            p16(s, permille);
                        }
                    }
                    p64(s, o.cost.expected_tokens);
                    p64(s, o.cost.expected_micros);
                    p32(s, o.cost.pages);
                    pi64(s, o.cost.predicted_error.0);
                    if b.decision().beta().is_some() {
                        match o.cost.info_gain {
                            None => p8(s, 0x01),
                            Some(g) => {
                                p8(s, 0x02);
                                pi64(s, g.0);
                            }
                        }
                        if b.decision().carries_expected() {
                            match o.cost.expected_accepted {
                                None => p8(s, 0x01),
                                Some(e) => {
                                    p8(s, 0x02);
                                    pi64(s, e.0);
                                }
                            }
                        }
                    }
                }
                p8(s, b.decision.default);
                p8(s, b.verdict.chosen);
                match b.verdict.proposed {
                    None => p8(s, 0x01),
                    Some(p) => {
                        p8(s, 0x02);
                        p8(s, p);
                    }
                }
                if let Some(beta) = b.decision().beta() {
                    let Calibration::Uncalibrated { value } = beta;
                    p8(s, 0x01);
                    pi64(s, value.0);
                    match b.decision().acceptance() {
                        None => p8(s, 0x01),
                        Some(a) => {
                            p8(s, 0x02);
                            pi64(s, a.0);
                        }
                    }
                }
                for t in b.verdict.terms() {
                    p8(s, if t.admissible { 0x02 } else { 0x01 });
                    if t.terms.is_objective() {
                        pi64(s, t.terms.cost);
                        pi64(s, t.terms.info_gain);
                        s.put(&t.terms.numer.to_le_bytes());
                        s.put(&t.terms.denom.to_le_bytes());
                    } else {
                        pi64(s, t.terms.surprise);
                        pi64(s, t.terms.tokens);
                        pi64(s, t.terms.micros);
                        pi64(s, t.terms.pages);
                        pi64(s, t.terms.total);
                    }
                }
                match &b.throttle {
                    None => p8(s, 0x01),
                    Some(t) => {
                        p8(s, 0x02);
                        put_state(s, &t.state);
                        put_reading(s, &t.reading);
                        p8(s, t.rule.tag());
                        put_caps(s, &t.caps_band);
                        put_caps(s, &t.caps_proportional);
                        put_caps(s, &t.caps_used);
                        put_caps(s, &t.widening);
                    }
                }
            }
        }
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    /// Reads a receipt body back through the same checked constructors the
    /// regulator uses. `base` is the offset of `bytes[0]` in the stream that
    /// holds it, added to every offset a refusal reports.
    pub fn decode(bytes: &[u8], base: usize) -> Result<ReceiptBody, OmError> {
        let mut r = Reader::new(bytes, base);
        let version_at = r.at() + RECEIPT_MAGIC.len();
        let version = r.header_one_of(
            RECEIPT_MAGIC,
            &[
                RECEIPT_VERSION_V1,
                RECEIPT_VERSION,
                RECEIPT_VERSION_V3,
                RECEIPT_VERSION_V4,
            ],
            "receipt",
        )?;
        let kind_at = r.at();
        let kind = r.u8("kind")?;
        let conv_def = r.tagged::<ConvDef>("conviction definition")?;
        let obs_def = r.tagged::<ObsDef>("observation definition")?;
        let op_def = r.tagged::<OpDef>("operator definition")?;
        let kappa_at = r.at();
        let kappa_def = r.tagged::<KappaDef>("kappa definition")?;
        if kappa_def != KappaDef::Conv {
            return Err(r.refuse_at(
                kappa_at,
                "only the conviction kappa is a control input",
                format!("kappa_def={kappa_def:?}"),
            ));
        }
        let policy = r.digest("policy digest")?;
        let prev = r.digest("previous receipt digest")?;
        let seq = r.u64("sequence number")?;
        let event = match kind {
            1 => {
                let seq = SeqId(r.u64("sequence")?);
                let keys = r.keys()?;
                EventBody::Admit(AdmitBody { seq, keys })
            }
            2 => {
                let seq = SeqId(r.u64("sequence")?);
                let key = ProposerKey(r.digest("key")?.0);
                let source = r.source()?;
                let state = r.state()?;
                let q = f64::from_bits(r.u64("q")?);
                let mu_prev = r.opt_f64("mu_prev")?;
                let e = r.opt_f64("e")?;
                let at = r.at();
                let law = match r.u8("law step flag")? {
                    0x01 => None,
                    0x02 => Some(LawStep {
                        w: f64::from_bits(r.u64("w")?),
                        dir: r.tagged::<Dir>("direction")?,
                        z_prev: f64::from_bits(r.u64("z_prev")?),
                    }),
                    tag => return Err(r.unknown_tag("law step flag", at, tag)),
                };
                let reading = r.reading()?;
                let surprise = if version == RECEIPT_VERSION_V1 {
                    Surprise::Absent
                } else {
                    let at = r.at();
                    match r.u8("surprise tag")? {
                        0x01 => match r.u8("no-surprise reason")? {
                            0x01 => Surprise::None(NoSurprise::First),
                            0x02 => Surprise::None(NoSurprise::ScaleZero),
                            0x03 => Surprise::None(NoSurprise::OutOfRange),
                            tag => {
                                return Err(r.unknown_tag("no-surprise reason", r.at() - 1, tag))
                            }
                        },
                        0x02 => Surprise::Ratio {
                            before: Q32_31(r.i64("p")?),
                            after: Q32_31(r.i64("p prime")?),
                        },
                        tag => return Err(r.unknown_tag("surprise tag", at, tag)),
                    }
                };
                EventBody::Observe(ObserveBody {
                    seq,
                    key,
                    source,
                    state,
                    q,
                    mu_prev,
                    e,
                    law,
                    reading,
                    surprise,
                })
            }
            3 => {
                let seq = SeqId(r.u64("sequence")?);
                let key = ProposerKey(r.digest("key")?.0);
                let why = r.tagged::<SkipReason>("skip reason")?;
                let drafted = r.u32("drafted")?;
                let accepted = r.u32("accepted")?;
                let state = r.state()?;
                let l_cap = r.u8("l_cap")?;
                let lanes_cap = r.u8("lanes_cap")?;
                EventBody::Skip(SkipBody {
                    seq,
                    key,
                    why,
                    drafted,
                    accepted,
                    state,
                    l_cap,
                    lanes_cap,
                })
            }
            4 => {
                let seq = SeqId(r.u64("sequence")?);
                let keys = r.keys()?;
                EventBody::Release(ReleaseBody { seq, keys })
            }
            5 => EventBody::Decide(r.decide(version)?),
            6 if version != RECEIPT_VERSION_V1 => {
                let seq = SeqId(r.u64("sequence")?);
                let key = ProposerKey(r.digest("key")?.0);
                let at = r.at();
                let ktag = r.u8("proposal kind")?;
                let kind = ProposalKind::from_tag(ktag)
                    .ok_or_else(|| r.unknown_tag("proposal kind", at, ktag))?;
                let model = r.digest("proposal model")?;
                let prefix = r.digest("proposal prefix")?;
                let prefix_len = r.u32("proposal prefix length")?;
                let policy = r.digest("proposal policy")?;
                let made_at_step = r.u64("made at step")?;
                let expires_after_steps = r.u64("expires after steps")?;
                let len_at = r.at();
                let len = r.u8("proposal length")?;
                let digest = r.digest("proposal digest")?;
                let fields = ProposalFields {
                    kind,
                    model,
                    prefix,
                    prefix_len,
                    policy,
                    made_at_step,
                    expires_after_steps,
                };
                let header = ProposalHeader::new(fields, len, digest).map_err(|e| {
                    r.refuse_at(len_at, "a proposal header its constructor refuses", e)
                })?;
                let at = ProposalBinding {
                    model: r.digest("model at use")?,
                    prefix: r.digest("prefix at use")?,
                    prefix_len: r.u32("prefix length at use")?,
                    step: r.u64("step at use")?,
                };
                let vat = r.at();
                let vtag = r.u8("proposal verdict")?;
                let verdict = ProposalVerdict::from_tag(vtag)
                    .ok_or_else(|| r.unknown_tag("proposal verdict", vat, vtag))?;
                EventBody::Propose(ProposeBody {
                    seq,
                    key,
                    header,
                    at,
                    verdict,
                })
            }
            8 if version != RECEIPT_VERSION_V1 => {
                let at = r.at();
                let point = r.tagged::<DecisionPoint>("scored point")?;
                let block = r.digest("scored block")?;
                let hits_bucket = r.u8("hits bucket")?;
                let age_bucket = r.u8("age bucket")?;
                let happened = r.tagged::<Happened>("what happened")?;
                let nat = r.at();
                let n = r.u8("predictor count")? as usize;
                if n == 0 || n > MAX_PREDICTORS {
                    return Err(r.refuse_at(
                        nat,
                        "a scored outcome needs 1 to 2 predictors",
                        format!("count={n}"),
                    ));
                }
                let mut scores = Vec::with_capacity(n);
                for _ in 0..n {
                    let predictor = r.tagged::<Predictor>("predictor")?;
                    let predicted = Q32_31(r.i64("predicted probability")?);
                    let surprise = r.outcome_surprise()?;
                    scores.push(PredictorScore {
                        predictor,
                        predicted,
                        surprise,
                    });
                }
                EventBody::Scored(
                    ScoredBody::new(point, block, (hits_bucket, age_bucket), happened, &scores)
                        .map_err(|e| r.wrap(at, e))?,
                )
            }
            9 if version != RECEIPT_VERSION_V1 => {
                let at = r.at();
                let seq = SeqId(r.u64("sequence")?);
                let key = ProposerKey(r.digest("key")?.0);
                let held = r.held()?;
                let mode = r.tagged::<Mode>("chance mode")?;
                let leak = r.tagged::<Leak>("leak")?;
                let nat = r.at();
                let n = usize::from(r.u8("length count")?);
                if n > MAX_LENGTHS {
                    return Err(r.refuse_at(
                        nat,
                        "a chance has more lengths than a table prices",
                        format!("count={n}, max={MAX_LENGTHS}"),
                    ));
                }
                let mut prices = [Price::default(); MAX_LENGTHS];
                let mut says = [0i64; MAX_LENGTHS];
                for i in 0..n {
                    prices[i] = Price {
                        length: r.u8("priced length")?,
                        hundredths: r.u32("price")?,
                    };
                    says[i] = r.i64("what the pool says")?;
                }
                let default = r.u8("default length")?;
                let body = ChanceBody::new(
                    seq,
                    key,
                    held,
                    mode,
                    leak,
                    &prices[..n],
                    &says[..n],
                    default,
                )
                .map_err(|e| r.wrap(at, e))?;
                let cat = r.at();
                let read = (r.u8("proposed length")?, r.u8("returned length")?);
                if read != (body.proposed(), body.chosen()) {
                    return Err(r.refuse_at(
                        cat,
                        "the lengths are not the ones the rule takes",
                        format!(
                            "proposed={}, returned={}, rule_proposed={}, rule_returned={}",
                            read.0,
                            read.1,
                            body.proposed(),
                            body.chosen()
                        ),
                    ));
                }
                EventBody::Chance(body)
            }
            10 if version != RECEIPT_VERSION_V1 => {
                let at = r.at();
                let seq = SeqId(r.u64("sequence")?);
                let key = ProposerKey(r.digest("key")?.0);
                let chance = r.u64("chance receipt")?;
                let held = r.held()?;
                let most = r.u8("tokens compared")?;
                let right = r.u8("tokens right")?;
                EventBody::Settled(
                    SettledBody::new(seq, key, chance, held, most, right)
                        .map_err(|e| r.wrap(at, e))?,
                )
            }
            7 if version != RECEIPT_VERSION_V1 => {
                let at = r.at();
                let point = r.tagged::<DecisionPoint>("outcome point")?;
                let block = r.digest("outcome block")?;
                let hits_bucket = r.u8("hits bucket")?;
                let age_bucket = r.u8("age bucket")?;
                let predicted = Q32_31(r.i64("predicted probability")?);
                let happened = r.tagged::<Happened>("what happened")?;
                let sat = r.at();
                let surprise = match r.u8("outcome surprise tag")? {
                    0x01 => {
                        let wat = r.at();
                        match r.u8("why no surprise")? {
                            0x03 => OutcomeSurprise::OutOfRange,
                            tag => return Err(r.unknown_tag("why no surprise", wat, tag)),
                        }
                    }
                    0x02 => OutcomeSurprise::Nats(Q32_31(r.i64("surprise")?)),
                    tag => return Err(r.unknown_tag("outcome surprise tag", sat, tag)),
                };
                EventBody::Outcome(
                    OutcomeBody::new(
                        point,
                        block,
                        hits_bucket,
                        age_bucket,
                        predicted,
                        happened,
                        surprise,
                    )
                    .map_err(|e| r.wrap(at, e))?,
                )
            }
            tag => return Err(r.unknown_tag("event kind", kind_at, tag)),
        };
        if version >= RECEIPT_VERSION_V3 && !matches!(event, EventBody::Decide(_)) {
            // Versions 3 and 4 are written only for a decision that carries
            // beta; any other event's canonical bytes are version 2.
            return Err(r.refuse_at(
                version_at,
                "only a decision that carries beta is written at version 3 or 4",
                format!("version={version}, kind={kind}"),
            ));
        }
        r.finish("receipt")?;
        Ok(ReceiptBody {
            conv_def,
            obs_def,
            op_def,
            kappa_def,
            policy,
            prev,
            seq,
            event,
        })
    }
}

// --------------------------------------------------------- forward policy

/// First bytes of a forward-policy encoding.
pub const FORWARD_POLICY_MAGIC: &[u8] = b"om-forward-policy";
/// The forward-policy encoding version this build writes and reads.
pub const FORWARD_POLICY_VERSION: u16 = 1;
/// The most sequences one plan may step together: the row-invariant decode
/// limit of K-R2 ([`om_engine_ir::kernel::ROW_INVARIANT_MAX_ROWS`]).
pub const MAX_BATCH: u16 = om_engine_ir::kernel::ROW_INVARIANT_MAX_ROWS as u16;
/// The widest verify pass of one sequence: one row and [`MAX_DRAFTS`] drafts.
pub const MAX_VERIFY_ROWS: u8 = 1 + MAX_DRAFTS;

/// The lossless set of each field (ONE_MIND.md §3.6, packet S-7). A value
/// enters only on a PROVED or MEASURED fact; where the fact is OPEN the set
/// is the default alone. Widening one is a change to §3.6 and here together.
pub const LOSSLESS_DRAFT: &[u32] = &[0];
pub const LOSSLESS_WIDTH: &[u32] = &[0];
pub const LOSSLESS_LENGTH: &[u32] = &[0];
pub const LOSSLESS_VERIFY_ROWS: &[u32] = &[1];
/// PROVED (identity) for 1 only. R-020 gate 9 is not counted: it was shown
/// on an unlinked executor and on last-position logits only; 2 enters when
/// U-1 shows batch-equals-solo on the served executor (ONE_MIND.md §3.6).
pub const LOSSLESS_BATCH: &[u32] = &[1];
/// Depth is encoded as the layers cut from the full stack; 0 is full depth.
pub const LOSSLESS_DEPTH_CUT: &[u32] = &[0];

/// The draft, length and verify-band sets on the reference executor (audit
/// 2026-12-21, finding 1; ONE_MIND.md §3.6 S-7 table, reference column).
/// PROVED by construction: `native/rt/rt_reference_executor.cpp` (head
/// comment, lines 27 to 37) runs a step of one query token after context with
/// `D` drafts as `1 + D` rows of one pass in which row `j` is the row a solo
/// step of the query and drafts `1..j` would compute (q, k and v are functions
/// of token, position, layer, head and dim; each sequence reads only its own
/// pages and state), accepts draft `j + 1` iff it equals `y_j`, and restores
/// the K/V bytes and the recurrent state of every rejected row before it
/// returns. Every other shape with drafts is refused per sequence. Shown, not
/// only argued: `crates/om-drive/tests/lane.rs` (runs with the lane give every
/// request the tokens of the run without it, dense and gated-delta, drafts
/// accepted and rejected; one verify pass equals its solo steps in tokens,
/// kept page bytes and handed-on state, rejected rows restored bit for bit).
pub const REFERENCE_LOSSLESS_DRAFT: &[u32] = &[0, 1];
pub const REFERENCE_LOSSLESS_LENGTH: &[u32] =
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
pub const REFERENCE_LOSSLESS_VERIFY_ROWS: &[u32] =
    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
/// The executor file the reference sets are proved from.
pub const REFERENCE_EXECUTOR: &str = "native/rt/rt_reference_executor.cpp";

/// The fields of a [`ForwardPolicy`], in encoding order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ForwardField {
    Draft,
    Width,
    Length,
    VerifyRows,
    Batch,
    Depth,
}

/// How a field's lossless set is known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LosslessBasis {
    /// The set is the default alone; the default is `π₀` by definition.
    Proved,
    /// A measured ledger row puts the other values in.
    Measured { row: &'static str },
    /// PROVED from how the named executor computes: every option of the
    /// point leaves each sequence's numbers unchanged by construction
    /// ([`ScheduleField::lossless`]).
    Construction { executor: &'static str },
}

impl ForwardField {
    pub const ALL: &'static [ForwardField] = &[
        ForwardField::Draft,
        ForwardField::Width,
        ForwardField::Length,
        ForwardField::VerifyRows,
        ForwardField::Batch,
        ForwardField::Depth,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ForwardField::Draft => "draft",
            ForwardField::Width => "width",
            ForwardField::Length => "length",
            ForwardField::VerifyRows => "verify_rows",
            ForwardField::Batch => "batch",
            ForwardField::Depth => "depth_cut",
        }
    }

    /// The values (as `u32`; draft off is 0, on is 1) that keep the output
    /// byte-identical to the default plan.
    pub const fn lossless(self) -> &'static [u32] {
        match self {
            ForwardField::Draft => LOSSLESS_DRAFT,
            ForwardField::Width => LOSSLESS_WIDTH,
            ForwardField::Length => LOSSLESS_LENGTH,
            ForwardField::VerifyRows => LOSSLESS_VERIFY_ROWS,
            ForwardField::Batch => LOSSLESS_BATCH,
            ForwardField::Depth => LOSSLESS_DEPTH_CUT,
        }
    }

    /// The field's lossless set on `backend`. The served sets of
    /// [`ForwardField::lossless`] hold on every executor; on the reference
    /// executor draft, length and verify band are wider by construction
    /// ([`REFERENCE_LOSSLESS_DRAFT`]). Width, batch and depth are the same on
    /// both: a lane's rows are defined nowhere (the owner ruled on 2026-12-17
    /// that the checkpoint's MTP head is not a drafter lane, ONE_MIND.md
    /// §8.4.14), batch-equals-solo is a fact of a model executor, and the
    /// lossy class stays closed (Q12).
    pub const fn lossless_on(self, backend: Backend) -> &'static [u32] {
        match (backend, self) {
            (Backend::Reference, ForwardField::Draft) => REFERENCE_LOSSLESS_DRAFT,
            (Backend::Reference, ForwardField::Length) => REFERENCE_LOSSLESS_LENGTH,
            (Backend::Reference, ForwardField::VerifyRows) => REFERENCE_LOSSLESS_VERIFY_ROWS,
            _ => self.lossless(),
        }
    }

    /// How [`ForwardField::lossless_on`] is known.
    pub const fn basis_on(self, backend: Backend) -> LosslessBasis {
        match (backend, self) {
            (
                Backend::Reference,
                ForwardField::Draft | ForwardField::Length | ForwardField::VerifyRows,
            ) => LosslessBasis::Construction {
                executor: REFERENCE_EXECUTOR,
            },
            _ => self.basis(),
        }
    }

    pub const fn basis(self) -> LosslessBasis {
        // Every set is the default alone today (certifier ruling 2026-12-15,
        // ONE_MIND.md §3.6); `Measured` is for the first widening by a row.
        let _ = self;
        LosslessBasis::Proved
    }

    /// The open fact that keeps every value outside the set out.
    pub const fn hole(self) -> LosslessHole {
        match self {
            ForwardField::Draft | ForwardField::Length | ForwardField::VerifyRows => {
                LosslessHole::VerifyEqualsSolo
            }
            ForwardField::Width => LosslessHole::LaneRowsUndefined,
            ForwardField::Batch => LosslessHole::BatchWiderThanMeasured,
            ForwardField::Depth => LosslessHole::LossyClassClosed,
        }
    }

    /// The largest value the field can express at all.
    pub const fn max(self) -> u32 {
        match self {
            ForwardField::Draft => 1,
            ForwardField::Width | ForwardField::Length => MAX_DRAFTS as u32,
            ForwardField::VerifyRows => MAX_VERIFY_ROWS as u32,
            ForwardField::Batch => MAX_BATCH as u32,
            ForwardField::Depth => u16::MAX as u32,
        }
    }
}

/// An open fact that bounds a lossless set (ONE_MIND.md §3.6, the S-7 table).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LosslessHole {
    /// U-1 / G-INF-3: a verify pass of `1 + L` rows is not yet shown
    /// bit-identical to solo decode on the served executor, nor a rejected
    /// draft's rollback bitwise.
    VerifyEqualsSolo,
    /// A lane's rows are defined nowhere: no multi-token head in the model
    /// facts and no lane in the step plan.
    LaneRowsUndefined,
    /// U-1: batch-equals-solo is not yet shown on the served executor
    /// (R-020 gate 9 was an unlinked executor, last-position logits only).
    BatchWiderThanMeasured,
    /// Q12: the lossy class `Π_ε` (skipping layers) stays closed until
    /// PR-REG-2.
    LossyClassClosed,
    /// U-1: a prompt prefilled in chunks of another size is not yet shown to
    /// give, bit for bit, the K/V, the state and the tokens of the default
    /// chunking on the served executor.
    ChunkEqualsDefault,
    /// U-1: K/V and state computed again after an eviction or a preemption
    /// are not yet shown bit-identical to the ones kept, on the served
    /// executor.
    RecomputeEqualsKept,
}

impl LosslessHole {
    pub const fn code(self) -> &'static str {
        match self {
            LosslessHole::VerifyEqualsSolo => "U-1/G-INF-3 verify-equals-solo",
            LosslessHole::LaneRowsUndefined => "lane-rows-undefined",
            LosslessHole::BatchWiderThanMeasured => "U-1 batch-equals-solo on the served executor",
            LosslessHole::LossyClassClosed => "Q12 lossy class closed",
            LosslessHole::ChunkEqualsDefault => {
                "U-1 chunked-prefill-equals-default on the served executor"
            }
            LosslessHole::RecomputeEqualsKept => "U-1 recompute-equals-kept on the served executor",
        }
    }
}

/// Why a [`ForwardPolicy`] was refused. Every variant names the field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForwardRefusal {
    /// The value cannot be expressed by the field at all.
    OutOfDomain { field: ForwardField, value: u32 },
    /// The value is expressible but outside the lossless set; `hole` is the
    /// open fact that keeps it out.
    NotLossless {
        field: ForwardField,
        value: u32,
        hole: LosslessHole,
    },
    /// The value contradicts another field (draft off with a length, or a
    /// verify band that is not `1 + length`).
    Inconsistent {
        field: ForwardField,
        value: u32,
        with: ForwardField,
    },
}

impl ForwardRefusal {
    pub const fn field(self) -> ForwardField {
        match self {
            ForwardRefusal::OutOfDomain { field, .. }
            | ForwardRefusal::NotLossless { field, .. }
            | ForwardRefusal::Inconsistent { field, .. } => field,
        }
    }
}

impl fmt::Display for ForwardRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ForwardRefusal::OutOfDomain { field, value } => write!(
                f,
                "regulator.forward: value outside the field's domain (field={}, value={value}, max={})",
                field.name(),
                field.max()
            ),
            ForwardRefusal::NotLossless { field, value, hole } => write!(
                f,
                "regulator.forward: value outside the lossless set (field={}, value={value}, hole={})",
                field.name(),
                hole.code()
            ),
            ForwardRefusal::Inconsistent { field, value, with } => write!(
                f,
                "regulator.forward: value contradicts another field (field={}, value={value}, with={})",
                field.name(),
                with.name()
            ),
        }
    }
}

impl From<ForwardRefusal> for OmError {
    fn from(r: ForwardRefusal) -> OmError {
        OmError::Refused(r.to_string())
    }
}

/// What the regulator may set in the forward pass (ONE_MIND.md §3.6, S-7).
/// Plain data, no behaviour. Every value that can be built is in each
/// field's lossless set (the served sets, or with [`ForwardPolicy::new_on`]
/// that executor's), so G-REG-5 holds for any choice among them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardPolicy {
    draft: bool,
    width: u8,
    length: u8,
    verify_rows: u8,
    batch: u16,
    depth_cut: u16,
}

impl ForwardPolicy {
    /// The default plan `π₀`: no draft, solo verify band, one sequence, full
    /// depth.
    pub const DEFAULT: ForwardPolicy = ForwardPolicy {
        draft: false,
        width: 0,
        length: 0,
        verify_rows: 1,
        batch: 1,
        depth_cut: 0,
    };

    /// Checks each field's domain, then its lossless set, then the
    /// consistency rules, in field order; the first broken rule is returned.
    /// The sets are the served ones ([`ForwardField::lossless`]), which hold
    /// on every executor; [`ForwardPolicy::new_on`] reads one executor's.
    pub fn new(
        draft: bool,
        width: u8,
        length: u8,
        verify_rows: u8,
        batch: u16,
        depth_cut: u16,
    ) -> Result<ForwardPolicy, ForwardRefusal> {
        Self::checked(None, draft, width, length, verify_rows, batch, depth_cut)
    }

    /// [`ForwardPolicy::new`] against `backend`'s sets
    /// ([`ForwardField::lossless_on`]). Only acting on one run's executor
    /// reads it; a record decoded from bytes is checked against the served
    /// sets, whatever executor wrote it.
    pub fn new_on(
        backend: Backend,
        draft: bool,
        width: u8,
        length: u8,
        verify_rows: u8,
        batch: u16,
        depth_cut: u16,
    ) -> Result<ForwardPolicy, ForwardRefusal> {
        Self::checked(
            Some(backend),
            draft,
            width,
            length,
            verify_rows,
            batch,
            depth_cut,
        )
    }

    fn checked(
        backend: Option<Backend>,
        draft: bool,
        width: u8,
        length: u8,
        verify_rows: u8,
        batch: u16,
        depth_cut: u16,
    ) -> Result<ForwardPolicy, ForwardRefusal> {
        let values = [
            (ForwardField::Draft, u32::from(draft)),
            (ForwardField::Width, u32::from(width)),
            (ForwardField::Length, u32::from(length)),
            (ForwardField::VerifyRows, u32::from(verify_rows)),
            (ForwardField::Batch, u32::from(batch)),
            (ForwardField::Depth, u32::from(depth_cut)),
        ];
        for (field, value) in values {
            let floor = match field {
                ForwardField::VerifyRows | ForwardField::Batch => 1,
                _ => 0,
            };
            if value < floor || value > field.max() {
                return Err(ForwardRefusal::OutOfDomain { field, value });
            }
            let set = match backend {
                Some(b) => field.lossless_on(b),
                None => field.lossless(),
            };
            if !set.contains(&value) {
                return Err(ForwardRefusal::NotLossless {
                    field,
                    value,
                    hole: field.hole(),
                });
            }
        }
        forward_consistent(draft, width, length, verify_rows)?;
        Ok(ForwardPolicy {
            draft,
            width,
            length,
            verify_rows,
            batch,
            depth_cut,
        })
    }

    pub fn draft(&self) -> bool {
        self.draft
    }
    pub fn width(&self) -> u8 {
        self.width
    }
    pub fn length(&self) -> u8 {
        self.length
    }
    pub fn verify_rows(&self) -> u8 {
        self.verify_rows
    }
    pub fn batch(&self) -> u16 {
        self.batch
    }
    pub fn depth_cut(&self) -> u16 {
        self.depth_cut
    }

    /// The canonical encoding:
    ///
    /// ```text
    /// forward = "om-forward-policy" (17 bytes)  version:u16 (=1)
    ///           draft:u8 (0x01 off | 0x02 on)  width:u8  length:u8
    ///           verify_rows:u8  batch:u16  depth_cut:u16
    /// ```
    pub fn encode_into<S: ByteSink + ?Sized>(&self, s: &mut S) {
        s.put(FORWARD_POLICY_MAGIC);
        p16(s, FORWARD_POLICY_VERSION);
        p8(s, if self.draft { 0x02 } else { 0x01 });
        p8(s, self.width);
        p8(s, self.length);
        p8(s, self.verify_rows);
        p16(s, self.batch);
        p16(s, self.depth_cut);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.encode_into(&mut out);
        out
    }

    /// Reads a record back through [`ForwardPolicy::new`]. `base` is the
    /// offset of `bytes[0]` in the stream that holds it.
    pub fn decode(bytes: &[u8], base: usize) -> Result<ForwardPolicy, OmError> {
        let mut r = Reader::new(bytes, base);
        r.header(
            FORWARD_POLICY_MAGIC,
            FORWARD_POLICY_VERSION,
            "forward policy",
        )?;
        let at = r.at();
        let draft = match r.u8("draft")? {
            0x01 => false,
            0x02 => true,
            tag => return Err(r.unknown_tag("draft", at, tag)),
        };
        let width = r.u8("width")?;
        let length = r.u8("length")?;
        let verify_rows = r.u8("verify_rows")?;
        let batch = r.u16("batch")?;
        let depth_cut = r.u16("depth_cut")?;
        r.finish("forward policy")?;
        ForwardPolicy::new(draft, width, length, verify_rows, batch, depth_cut)
            .map_err(|e| r.wrap(at, e.into()))
    }
}

/// The rules across fields: draft off has no width and no length, draft on
/// has a length, and one sequence's verify band is `1 + length`. Checked
/// after the lossless sets; today those sets make it unreachable, and it
/// holds the moment a set widens.
fn forward_consistent(
    draft: bool,
    width: u8,
    length: u8,
    verify_rows: u8,
) -> Result<(), ForwardRefusal> {
    if !draft && length != 0 {
        return Err(ForwardRefusal::Inconsistent {
            field: ForwardField::Length,
            value: u32::from(length),
            with: ForwardField::Draft,
        });
    }
    if !draft && width != 0 {
        return Err(ForwardRefusal::Inconsistent {
            field: ForwardField::Width,
            value: u32::from(width),
            with: ForwardField::Draft,
        });
    }
    if draft && length == 0 {
        return Err(ForwardRefusal::Inconsistent {
            field: ForwardField::Length,
            value: 0,
            with: ForwardField::Draft,
        });
    }
    if u32::from(verify_rows) != 1 + u32::from(length) {
        return Err(ForwardRefusal::Inconsistent {
            field: ForwardField::VerifyRows,
            value: u32::from(verify_rows),
            with: ForwardField::Length,
        });
    }
    Ok(())
}

impl ForwardPolicy {
    /// The forward-pass policy of one speculation option of a sequence:
    /// draft on exactly when `draft_len > 0`, `lanes` as the width,
    /// `draft_len` as the length, and the verify band `1 + draft_len`. An
    /// option sets only these; batch and depth are not its to set and are
    /// read at `π₀`'s value, as `om_regulator::hold::ServedGate` reads them.
    pub fn speculation(draft_len: u8, lanes: u8) -> Result<ForwardPolicy, ForwardRefusal> {
        ForwardPolicy::new(
            draft_len > 0,
            lanes,
            draft_len,
            draft_len.saturating_add(1),
            1,
            0,
        )
    }

    /// [`ForwardPolicy::speculation`] against `backend`'s sets.
    pub fn speculation_on(
        backend: Backend,
        draft_len: u8,
        lanes: u8,
    ) -> Result<ForwardPolicy, ForwardRefusal> {
        ForwardPolicy::new_on(
            backend,
            draft_len > 0,
            lanes,
            draft_len,
            draft_len.saturating_add(1),
            1,
            0,
        )
    }
}

// ------------------------------------- acting on a decision (packet T-A)

/// The scheduler's three decision points of ONE_MIND.md §3.6 (admission,
/// step budget, page residency), each as the property of a plan its options
/// change. Packet T-A.
///
/// An option of these points never changes a sequence's forward pass: its
/// [`ForwardPolicy`] stays [`ForwardPolicy::DEFAULT`]. What it changes is
/// which sequences share a plan (admission), how a prompt is cut into
/// prefill chunks (step budget), and whether a past position's K/V and state
/// are kept or computed again (page residency, for eviction and preemption).
/// Every option of a point is lossless (G-REG-5: the bytes of every reply
/// are those of the default) exactly when the executor's numbers for a
/// sequence do not depend on that property. That is a fact of the executor,
/// so the set is read per [`Backend`] ([`ScheduleField::lossless`]).
///
/// # The sets, and the proof obligation of each
///
/// | Point | Reference executor | MLX executor (the served one) |
/// |---|---|---|
/// | admission | every option | the default alone: [`LosslessHole::BatchWiderThanMeasured`] |
/// | step budget | every option | the default alone: [`LosslessHole::ChunkEqualsDefault`] |
/// | page residency | every option | the default alone: [`LosslessHole::RecomputeEqualsKept`] |
///
/// *Reference executor, PROVED by construction*
/// ([`LosslessBasis::Construction`]). `native/rt/rt_reference_executor.cpp`
/// computes every q, k and v value as a hash of (token, position, layer,
/// head, dim); a sequence's attention reads only its own pages, keys in
/// ascending position; its recurrence updates only its own state, one token
/// at a time in order; its logits are accumulated in a fixed order from
/// those. So, for every sequence: (admission) its numbers do not depend on
/// which other sequences share its plan; (step budget) a position's k and v
/// depend on its token and position only and a row's attention on the keys
/// at or before it, so the chunk a position falls in changes no number;
/// (page residency) K/V computed again after an eviction or a preemption is
/// the same hash of the same token and position as the K/V kept, and state
/// computed again is the same recurrence in the same order. Sampling seeds
/// are a function of the request's seed, its id and the index of the token
/// generated (`om_sched::determinism::derive_seed`; the executor adds the
/// sequence id and the position), none of which an option of these points
/// changes. The check that would catch a break of any of this is the
/// byte comparison of every reply in Off, Shadow and Acting
/// (`crates/om-drive/tests/greg5.rs`, `crates/om-drive/tests/acting.rs`).
///
/// *MLX executor, OPEN.* Nothing in this build shows, on the served
/// executor, a sequence's tokens unchanged by the plan's other rows beyond
/// one sequence (the open fact of [`LOSSLESS_BATCH`]), by the chunking of
/// its prompt, or by recomputing its K/V and state. The set is the default
/// alone. A set widens only on a new PROVED or MEASURED fact, here and in
/// ONE_MIND.md §3.6 together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScheduleField {
    Admission,
    StepBudget,
    PageResidency,
}

/// The lossless set of a scheduler decision point on one executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScheduleSet {
    /// Every option the caller enumerates for the point.
    Every { basis: LosslessBasis },
    /// The caller's default alone; `hole` is the open fact that keeps every
    /// other option out.
    DefaultOnly { hole: LosslessHole },
}

impl ScheduleField {
    pub const ALL: &'static [ScheduleField] = &[
        ScheduleField::Admission,
        ScheduleField::StepBudget,
        ScheduleField::PageResidency,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ScheduleField::Admission => "admission",
            ScheduleField::StepBudget => "step_budget",
            ScheduleField::PageResidency => "page_residency",
        }
    }

    /// The field of a decision point; `None` for speculation, whose options
    /// are read against the [`ForwardPolicy`] sets instead, and for the
    /// agent loop's points (packet GOV), which are no field of the engine.
    pub const fn of(point: DecisionPoint) -> Option<ScheduleField> {
        match point {
            DecisionPoint::Admission => Some(ScheduleField::Admission),
            DecisionPoint::StepBudget => Some(ScheduleField::StepBudget),
            DecisionPoint::PageResidency => Some(ScheduleField::PageResidency),
            DecisionPoint::Speculation
            | DecisionPoint::ContextReset
            | DecisionPoint::RecallCount
            | DecisionPoint::Nudge
            | DecisionPoint::ResetTrigger => None,
        }
    }

    /// The open fact that keeps the served executor's set at the default.
    pub const fn hole(self) -> LosslessHole {
        match self {
            ScheduleField::Admission => LosslessHole::BatchWiderThanMeasured,
            ScheduleField::StepBudget => LosslessHole::ChunkEqualsDefault,
            ScheduleField::PageResidency => LosslessHole::RecomputeEqualsKept,
        }
    }

    /// The point's lossless set on `backend` (see the table above).
    pub const fn lossless(self, backend: Backend) -> ScheduleSet {
        match backend {
            Backend::Reference => ScheduleSet::Every {
                basis: LosslessBasis::Construction {
                    executor: "native/rt/rt_reference_executor.cpp",
                },
            },
            Backend::Mlx => ScheduleSet::DefaultOnly { hole: self.hole() },
        }
    }
}

/// Why a decision may not be acted on. Every variant names the option and,
/// where one applies, the field and the open fact that keeps it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActingRefusal {
    /// The default index is past the options.
    NoDefault { default: usize, count: usize },
    /// A speculation option outside the [`ForwardPolicy`] sets.
    Forward {
        option: usize,
        refusal: ForwardRefusal,
    },
    /// An option of a scheduler point, other than the default, on an
    /// executor whose set for the point is the default alone.
    Schedule {
        option: usize,
        field: ScheduleField,
        backend: Backend,
        hole: LosslessHole,
    },
    /// Packet GOV: an option of the agent loop. Its choices can change a
    /// run's output, so it is decided in shadow only until a frozen
    /// preregistration opens it (Q12).
    Loop { option: usize },
}

impl fmt::Display for ActingRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ActingRefusal::NoDefault { default, count } => write!(
                f,
                "regulator.acting: the default index is past the options (default={default}, count={count})"
            ),
            ActingRefusal::Loop { option } => write!(
                f,
                "regulator.acting: acting is refused, the option is an agent-loop action, decided in shadow only until a frozen preregistration opens it (option={option}, rule=Q12)"
            ),
            ActingRefusal::Forward { option, refusal } => write!(
                f,
                "regulator.acting: acting is refused, an option is outside the forward-pass lossless sets (option={option}; {refusal})"
            ),
            ActingRefusal::Schedule {
                option,
                field,
                backend,
                hole,
            } => write!(
                f,
                "regulator.acting: acting is refused, an option other than the default is outside the lossless set (option={option}, field={}, executor={}, hole={})",
                field.name(),
                backend.name(),
                hole.code()
            ),
        }
    }
}

impl From<ActingRefusal> for OmError {
    fn from(r: ActingRefusal) -> OmError {
        OmError::Refused(r.to_string())
    }
}

/// Whether the regulator may act on a decision of `actions` with the
/// caller's default at `default`, on an engine run by `backend`: `Ok` only if
/// every option, the default included, is in its point's lossless set, so
/// that whatever the regulator chooses the bytes of every reply are the
/// default's (G-REG-5). The first option outside is refused by name.
///
/// A speculation option must build a [`ForwardPolicy`] against `backend`'s
/// sets ([`ForwardPolicy::speculation_on`]); the reference executor's admit a
/// draft, the served executor's do not. An agent-loop option is always
/// refused here.
/// An option of a scheduler point other than the default must be in
/// [`ScheduleField::lossless`] for `backend`.
pub fn acting_lossless(
    backend: Backend,
    actions: &[PlanAction],
    default: usize,
) -> Result<(), ActingRefusal> {
    if default >= actions.len() {
        return Err(ActingRefusal::NoDefault {
            default,
            count: actions.len(),
        });
    }
    for (option, action) in actions.iter().enumerate() {
        let field = match *action {
            PlanAction::Speculate { draft_len, lanes } => {
                ForwardPolicy::speculation_on(backend, draft_len, lanes)
                    .map_err(|refusal| ActingRefusal::Forward { option, refusal })?;
                continue;
            }
            PlanAction::Admit { .. } => ScheduleField::Admission,
            PlanAction::StepBudget { .. } => ScheduleField::StepBudget,
            PlanAction::Pages { .. } | PlanAction::Evict { .. } => ScheduleField::PageResidency,
            PlanAction::Reset { .. }
            | PlanAction::Recall { .. }
            | PlanAction::Nudge { .. }
            | PlanAction::Trigger { .. } => return Err(ActingRefusal::Loop { option }),
        };
        if option == default {
            continue;
        }
        if let ScheduleSet::DefaultOnly { hole } = field.lossless(backend) {
            return Err(ActingRefusal::Schedule {
                option,
                field,
                backend,
                hole,
            });
        }
    }
    Ok(())
}

// -------------------------------------------------------------------- read

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Self {
        Reader {
            bytes,
            pos: 0,
            base,
        }
    }

    fn at(&self) -> usize {
        self.base + self.pos
    }

    fn refuse_at(&self, offset: usize, what: &str, detail: impl fmt::Display) -> OmError {
        refuse(
            "regulator.decode",
            what,
            format!("offset={offset}, {detail}"),
        )
    }

    /// Re-words a constructor's refusal with the offset of the field.
    fn wrap(&self, offset: usize, cause: OmError) -> OmError {
        self.refuse_at(
            offset,
            "a value breaks a rule",
            format!("cause=\"{cause}\""),
        )
    }

    fn unknown_tag(&self, field: &str, offset: usize, tag: u8) -> OmError {
        self.refuse_at(
            offset,
            &format!("unknown {field} tag"),
            format!("tag={tag:#04x}"),
        )
    }

    fn take(&mut self, n: usize, field: &str) -> Result<&'a [u8], OmError> {
        let available = self.bytes.len() - self.pos;
        match self
            .pos
            .checked_add(n)
            .and_then(|end| self.bytes.get(self.pos..end))
        {
            Some(slice) => {
                self.pos += n;
                Ok(slice)
            }
            None => Err(self.refuse_at(
                self.at(),
                "input ends inside a field",
                format!("field={field}, needed={n}, available={available}"),
            )),
        }
    }

    fn u8(&mut self, field: &str) -> Result<u8, OmError> {
        Ok(self.take(1, field)?[0])
    }
    /// Packet GOV: a yes/no byte, `0x01` no or `0x02` yes; any other is
    /// refused.
    fn flag(&mut self, field: &str) -> Result<bool, OmError> {
        let at = self.at();
        match self.u8(field)? {
            0x01 => Ok(false),
            0x02 => Ok(true),
            tag => Err(self.unknown_tag(field, at, tag)),
        }
    }
    fn u16(&mut self, field: &str) -> Result<u16, OmError> {
        let b = self.take(2, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self, field: &str) -> Result<u32, OmError> {
        let b = self.take(4, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self, field: &str) -> Result<u64, OmError> {
        let b = self.take(8, field)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    fn i64(&mut self, field: &str) -> Result<i64, OmError> {
        Ok(self.u64(field)? as i64)
    }
    fn i128(&mut self, field: &str) -> Result<i128, OmError> {
        let b = self.take(16, field)?;
        let mut a = [0u8; 16];
        a.copy_from_slice(b);
        Ok(i128::from_le_bytes(a))
    }
    fn digest(&mut self, field: &str) -> Result<Digest32, OmError> {
        let b = self.take(32, field)?;
        let mut a = [0u8; 32];
        a.copy_from_slice(b);
        Ok(Digest32(a))
    }

    fn tagged<T: FromTag>(&mut self, field: &str) -> Result<T, OmError> {
        let at = self.at();
        let tag = self.u8(field)?;
        T::from(tag).ok_or_else(|| self.unknown_tag(field, at, tag))
    }

    fn expect_tag(&mut self, want: u8, field: &str) -> Result<(), OmError> {
        let at = self.at();
        let tag = self.u8(field)?;
        if tag == want {
            Ok(())
        } else {
            Err(self.unknown_tag(field, at, tag))
        }
    }

    fn opt_f64(&mut self, field: &str) -> Result<Option<f64>, OmError> {
        let at = self.at();
        match self.u8(field)? {
            0x01 => Ok(None),
            0x02 => Ok(Some(f64::from_bits(self.u64(field)?))),
            tag => Err(self.unknown_tag(field, at, tag)),
        }
    }

    fn header(&mut self, magic: &'static [u8], version: u16, kind: &str) -> Result<(), OmError> {
        self.header_one_of(magic, &[version], kind).map(|_| ())
    }

    fn header_one_of(
        &mut self,
        magic: &'static [u8],
        versions: &[u16],
        kind: &str,
    ) -> Result<u16, OmError> {
        let at = self.at();
        if self.take(magic.len(), "kind tag")? != magic {
            return Err(self.refuse_at(
                at,
                &format!("the input is not a {kind} encoding"),
                format!("expected={}", String::from_utf8_lossy(magic)),
            ));
        }
        let at = self.at();
        let found = self.u16("version")?;
        if versions.contains(&found) {
            Ok(found)
        } else {
            Err(self.refuse_at(
                at,
                &format!("unknown {kind} encoding version"),
                format!("version={found}, supported={versions:?}"),
            ))
        }
    }

    fn finish(&self, kind: &str) -> Result<(), OmError> {
        let extra = self.bytes.len() - self.pos;
        if extra == 0 {
            Ok(())
        } else {
            Err(self.refuse_at(
                self.at(),
                &format!("bytes follow the end of the {kind}"),
                format!("extra={extra}"),
            ))
        }
    }

    fn keys(&mut self) -> Result<KeyList, OmError> {
        let at = self.at();
        let n = self.u8("key count")? as usize;
        if n == 0 || n > MAX_KEYS_PER_SEQ {
            return Err(self.refuse_at(
                at,
                "a key list needs 1 to 8 keys",
                format!("count={n}, max={MAX_KEYS_PER_SEQ}"),
            ));
        }
        let mut keys = [ProposerKey([0; 32]); MAX_KEYS_PER_SEQ];
        for slot in keys.iter_mut().take(n) {
            *slot = ProposerKey(self.digest("key")?.0);
        }
        KeyList::new(&keys[..n]).map_err(|e| self.wrap(at, e))
    }

    fn held(&mut self) -> Result<Held, OmError> {
        Ok(Held {
            matched: self.tagged::<Matched>("match length")?,
            votes: self.tagged::<Votes>("votes")?,
        })
    }

    fn state(&mut self) -> Result<SpecState, OmError> {
        let at = self.at();
        let z = f64::from_bits(self.u64("z")?);
        let step = self.u64("step")?;
        let dev = f64::from_bits(self.u64("dev_scale")?);
        let mu = self.opt_f64("mu")?;
        let conv = ConvState::new(z, step, dev).map_err(|e| self.wrap(at, e))?;
        SpecState::new(conv, mu).map_err(|e| self.wrap(at, e))
    }

    fn reading(&mut self) -> Result<Reading, OmError> {
        Ok(Reading {
            z_q: Q32_31(self.i64("z_q")?),
            kappa_q: Q32_31(self.i64("kappa_q")?),
            status: self.tagged::<Status>("status")?,
            l_cap: self.u8("l_cap")?,
            lanes_cap: self.u8("lanes_cap")?,
        })
    }

    fn caps(&mut self) -> Result<Caps, OmError> {
        Ok(Caps {
            draft: self.u8("draft")?,
            lanes: self.u8("lanes")?,
        })
    }

    fn source(&mut self) -> Result<ObservationSource, OmError> {
        let at = self.at();
        match self.u8("source tag")? {
            0x01 => {
                let drafted = self.u8("drafted")?;
                let accepted = self.u8("accepted")?;
                let receipt = self.digest("engine receipt")?;
                EngineTelemetry::new(u32::from(drafted), u32::from(accepted), receipt)
                    .map(ObservationSource::EngineTelemetry)
                    .map_err(|e| {
                        self.refuse_at(at, "engine telemetry breaks a rule", format!("error={e:?}"))
                    })
            }
            0x02 => {
                let receipt = self.digest("verifier receipt")?;
                let verdict = self.tagged::<VerifierVerdict>("verifier verdict")?;
                VerifierReceipt::new(receipt, verdict)
                    .map(ObservationSource::VerifierReceipt)
                    .map_err(|e| {
                        self.refuse_at(
                            at,
                            "a verifier receipt breaks a rule",
                            format!("error={e:?}"),
                        )
                    })
            }
            tag => Err(self.unknown_tag("source", at, tag)),
        }
    }

    /// Packet SC-1c. The `nats` production of a scored outcome.
    fn outcome_surprise(&mut self) -> Result<OutcomeSurprise, OmError> {
        let sat = self.at();
        match self.u8("outcome surprise tag")? {
            0x01 => {
                let wat = self.at();
                match self.u8("why no surprise")? {
                    0x03 => Ok(OutcomeSurprise::OutOfRange),
                    tag => Err(self.unknown_tag("why no surprise", wat, tag)),
                }
            }
            0x02 => Ok(OutcomeSurprise::Nats(Q32_31(self.i64("surprise")?))),
            tag => Err(self.unknown_tag("outcome surprise tag", sat, tag)),
        }
    }

    fn decide(&mut self, version: u16) -> Result<DecideBody, OmError> {
        let mode_at = self.at();
        let mode = self.tagged::<Mode>("mode")?;
        if mode == Mode::Off {
            return Err(self.refuse_at(mode_at, "Off writes no decision receipt", "mode=Off"));
        }
        let point = self.tagged::<DecisionPoint>("decision point")?;
        let at = self.at();
        let subject = match self.u8("subject tag")? {
            0x01 => Subject::Engine,
            0x02 => Subject::Stream {
                seq: SeqId(self.u64("sequence")?),
                key: ProposerKey(self.digest("key")?.0),
            },
            tag => return Err(self.unknown_tag("subject", at, tag)),
        };
        let at = self.at();
        let n = self.u8("option count")? as usize;
        if n == 0 || n > MAX_OPTIONS {
            return Err(self.refuse_at(
                at,
                "a decision needs 1 to 16 options",
                format!("count={n}, max={MAX_OPTIONS}"),
            ));
        }
        let mut options: Vec<PlanOption> = Vec::with_capacity(n);
        for _ in 0..n {
            let at = self.at();
            let action = match self.u8("action tag")? {
                0x01 => PlanAction::Admit {
                    requests: self.u16("requests")?,
                },
                0x02 => PlanAction::StepBudget {
                    tokens: self.u32("tokens")?,
                },
                0x03 => PlanAction::Pages {
                    keep: self.u32("keep")?,
                    spill: self.u32("spill")?,
                },
                0x04 => PlanAction::Speculate {
                    draft_len: self.u8("draft_len")?,
                    lanes: self.u8("lanes")?,
                },
                0x05 if version != RECEIPT_VERSION_V1 => PlanAction::Evict {
                    rule: self.tagged::<VictimRule>("victim rule")?,
                    count: self.u32("count")?,
                },
                // Packet GOV: the loop actions. New tags, so no receipt
                // written before them changes meaning.
                0x06 if version != RECEIPT_VERSION_V1 => PlanAction::Reset {
                    reset: self.flag("reset")?,
                },
                0x07 if version != RECEIPT_VERSION_V1 => PlanAction::Recall {
                    count: self.u16("count")?,
                },
                0x08 if version != RECEIPT_VERSION_V1 => PlanAction::Nudge {
                    nudge: self.flag("nudge")?,
                },
                // Packet GOV-ACT.
                0x09 if version != RECEIPT_VERSION_V1 => PlanAction::Trigger {
                    permille: self.u16("trigger permille")?,
                },
                tag => return Err(self.unknown_tag("action", at, tag)),
            };
            let expected_tokens = self.u64("expected tokens")?;
            let expected_micros = self.u64("expected microseconds")?;
            let pages = self.u32("pages")?;
            let predicted_error = Q32_31(self.i64("predicted error")?);
            let info_gain = if version >= RECEIPT_VERSION_V3 {
                let at = self.at();
                match self.u8("info_gain tag")? {
                    0x01 => None,
                    0x02 => Some(Q32_31(self.i64("info_gain")?)),
                    tag => return Err(self.unknown_tag("info_gain tag", at, tag)),
                }
            } else {
                None
            };
            let expected_accepted = if version == RECEIPT_VERSION_V4 {
                let at = self.at();
                match self.u8("expected accepted tag")? {
                    0x01 => None,
                    0x02 => Some(Q32_31(self.i64("expected accepted")?)),
                    tag => return Err(self.unknown_tag("expected accepted tag", at, tag)),
                }
            } else {
                None
            };
            let cost = PlanCost {
                expected_tokens,
                expected_micros,
                pages,
                predicted_error,
                info_gain,
                expected_accepted,
            };
            options.push(PlanOption::new(action, cost).map_err(|e| self.wrap(at, e))?);
        }
        let default = self.u8("default")? as usize;
        let chosen = self.u8("returned")? as usize;
        let at = self.at();
        let proposed = match self.u8("proposed flag")? {
            0x01 => None,
            0x02 => Some(self.u8("proposed")? as usize),
            tag => return Err(self.unknown_tag("proposed flag", at, tag)),
        };
        if version == RECEIPT_VERSION_V4
            && !options.iter().any(|o| o.cost().expected_accepted.is_some())
        {
            // Version 4 is written only when an option carries the count;
            // without one the canonical bytes are version 3.
            return Err(self.refuse_at(
                at,
                "a version-4 decision carries no expected accepted count",
                format!("options={n}"),
            ));
        }
        let (beta, acceptance) = if version >= RECEIPT_VERSION_V3 {
            let at = self.at();
            let beta = match self.u8("beta calibration")? {
                0x01 => Calibration::Uncalibrated {
                    value: Q32_31(self.i64("beta")?),
                },
                tag => return Err(self.unknown_tag("beta calibration", at, tag)),
            };
            let at = self.at();
            let acceptance = match self.u8("acceptance tag")? {
                0x01 => None,
                0x02 => Some(Q32_31(self.i64("acceptance")?)),
                tag => return Err(self.unknown_tag("acceptance tag", at, tag)),
            };
            (Some(beta), acceptance)
        } else {
            (None, None)
        };
        let decision = match beta {
            None => Decision::new(point, &options, default),
            Some(beta) => Decision::objective(point, &options, default, beta, acceptance),
        }
        .map_err(|e| self.wrap(at, e))?;
        let mut terms = Vec::with_capacity(n);
        for _ in 0..n {
            let at = self.at();
            let admissible = match self.u8("admissible")? {
                0x01 => false,
                0x02 => true,
                tag => return Err(self.unknown_tag("admissible", at, tag)),
            };
            let decoded = if version >= RECEIPT_VERSION_V3 {
                FreeEnergyTerms {
                    surprise: 0,
                    tokens: 0,
                    micros: 0,
                    pages: 0,
                    total: 0,
                    cost: self.i64("cost")?,
                    info_gain: self.i64("info_gain term")?,
                    numer: self.i128("numer")?,
                    denom: self.i128("denom")?,
                }
            } else {
                FreeEnergyTerms {
                    surprise: self.i64("surprise term")?,
                    tokens: self.i64("token term")?,
                    micros: self.i64("microsecond term")?,
                    pages: self.i64("page term")?,
                    total: self.i64("total")?,
                    cost: 0,
                    info_gain: 0,
                    numer: 0,
                    denom: 0,
                }
            };
            terms.push(OptionTerms {
                admissible,
                terms: decoded,
            });
        }
        let at = self.at();
        let verdict = Verdict::new(&decision, mode, chosen, proposed, &terms)
            .map_err(|e| self.wrap(at, e))?;
        let at = self.at();
        let throttle = match self.u8("throttle flag")? {
            0x01 => None,
            0x02 => Some(ThrottleRecord {
                state: self.state()?,
                reading: self.reading()?,
                rule: self.tagged::<ThrottleRule>("throttle rule")?,
                caps_band: self.caps()?,
                caps_proportional: self.caps()?,
                caps_used: self.caps()?,
                widening: self.caps()?,
            }),
            tag => return Err(self.unknown_tag("throttle flag", at, tag)),
        };
        DecideBody::new(subject, decision, verdict, throttle).map_err(|e| self.wrap(mode_at, e))
    }
}

trait FromTag: Sized {
    fn from(tag: u8) -> Option<Self>;
}

macro_rules! from_tag {
    ($($t:ty),+) => { $(impl FromTag for $t { fn from(tag: u8) -> Option<Self> { <$t>::from_tag(tag) } })+ };
}
from_tag!(
    ConvDef,
    ObsDef,
    OpDef,
    KappaDef,
    Dir,
    Status,
    Mode,
    ThrottleRule,
    SkipReason,
    VerifierVerdict,
    DecisionPoint,
    WeightsVersion,
    VictimRule,
    Happened,
    Predictor,
    Matched,
    Votes,
    Leak
);

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    fn cost(t: u64) -> PlanCost {
        PlanCost {
            expected_tokens: t,
            expected_micros: 2 * t,
            pages: 1,
            predicted_error: Q32_31(1 << 20),
            info_gain: None,
            expected_accepted: None,
        }
    }

    fn spec_option(draft: u8, lanes: u8) -> PlanOption {
        PlanOption::new(
            PlanAction::Speculate {
                draft_len: draft,
                lanes,
            },
            cost(u64::from(draft)),
        )
        .unwrap()
    }

    fn weights() -> Weights {
        Weights::new(Q32_31(5), Q32_31(1), Q32_31(2), Q32_31(3)).unwrap()
    }

    fn policy() -> Policy {
        Policy::new(
            PolicyVersion(7),
            Bases::new(16, 4).unwrap(),
            Mode::Shadow,
            ThrottleRule::StrainedBand,
            100,
            Calibration::Uncalibrated {
                value: Q32_31(214_748_365),
            },
            Calibration::Uncalibrated { value: weights() },
        )
        .unwrap()
    }

    fn terms(total: i64, admissible: bool) -> OptionTerms {
        OptionTerms {
            admissible,
            terms: FreeEnergyTerms {
                surprise: total,
                tokens: 0,
                micros: 0,
                pages: 0,
                total,
                cost: 0,
                info_gain: 0,
                numer: 0,
                denom: 0,
            },
        }
    }

    fn state() -> SpecState {
        SpecState::new(ConvState::new(-0.3, 4, 0.2).unwrap(), Some(0.5)).unwrap()
    }

    fn reading() -> Reading {
        Reading {
            z_q: Q32_31(-644_245_094),
            kappa_q: Q32_31(914_000_000),
            status: Status::Holding,
            l_cap: 16,
            lanes_cap: 4,
        }
    }

    fn header(event: EventBody, seq: u64) -> ReceiptBody {
        ReceiptBody {
            conv_def: ConvDef::AsymLogOddsV1,
            obs_def: ObsDef::SpecAcceptDevV2,
            op_def: OpDef::PredOpV2,
            kappa_def: KappaDef::Conv,
            policy: d(9),
            prev: d(8),
            seq,
            event,
        }
    }

    fn decide_body() -> ReceiptBody {
        let decision = Decision::new(
            DecisionPoint::Speculation,
            &[spec_option(2, 1), spec_option(8, 2), spec_option(16, 4)],
            1,
        )
        .unwrap();
        let t = [terms(30, true), terms(10, true), terms(10, false)];
        let verdict = Verdict::new(&decision, Mode::Shadow, 1, Some(1), &t).unwrap();
        let throttle = ThrottleRecord {
            state: state(),
            reading: reading(),
            rule: ThrottleRule::StrainedBand,
            caps_band: Caps {
                draft: 16,
                lanes: 4,
            },
            caps_proportional: Caps {
                draft: 14,
                lanes: 4,
            },
            caps_used: Caps {
                draft: 16,
                lanes: 4,
            },
            widening: Caps { draft: 0, lanes: 0 },
        };
        let stream = Subject::Stream {
            seq: SeqId(3),
            key: ProposerKey([4; 32]),
        };
        header(
            EventBody::Decide(DecideBody::new(stream, decision, verdict, Some(throttle)).unwrap()),
            5,
        )
    }

    fn all_bodies() -> Vec<ReceiptBody> {
        let keys = KeyList::new(&[ProposerKey([1; 32]), ProposerKey([2; 32])]).unwrap();
        vec![
            header(
                EventBody::Admit(AdmitBody {
                    seq: SeqId(3),
                    keys,
                }),
                0,
            ),
            header(
                EventBody::Observe(ObserveBody {
                    seq: SeqId(3),
                    key: ProposerKey([1; 32]),
                    source: ObservationSource::EngineTelemetry(
                        EngineTelemetry::new(4, 3, d(5)).unwrap(),
                    ),
                    state: state(),
                    q: 0.75,
                    mu_prev: Some(0.5),
                    e: Some(0.25),
                    law: Some(LawStep {
                        w: 0.5,
                        dir: Dir::Recover,
                        z_prev: -0.2,
                    }),
                    reading: reading(),
                    surprise: Surprise::Ratio {
                        before: Q32_31(1 << 28),
                        after: Q32_31(1 << 29),
                    },
                }),
                1,
            ),
            header(
                EventBody::Observe(ObserveBody {
                    seq: SeqId(3),
                    key: ProposerKey([1; 32]),
                    source: ObservationSource::VerifierReceipt(
                        VerifierReceipt::new(d(6), VerifierVerdict::Fail).unwrap(),
                    ),
                    state: SpecState::new(ConvState::FRESH, Some(0.0)).unwrap(),
                    q: 0.0,
                    mu_prev: None,
                    e: None,
                    law: None,
                    reading: reading(),
                    surprise: Surprise::None(NoSurprise::First),
                }),
                2,
            ),
            header(
                EventBody::Skip(SkipBody {
                    seq: SeqId(3),
                    key: ProposerKey([2; 32]),
                    why: SkipReason::NoDrafts,
                    drafted: 0,
                    accepted: 0,
                    state: SpecState::FRESH,
                    l_cap: 16,
                    lanes_cap: 4,
                }),
                3,
            ),
            header(
                EventBody::Release(ReleaseBody {
                    seq: SeqId(3),
                    keys,
                }),
                4,
            ),
            decide_body(),
            header(EventBody::Chance(chance_body()), 6),
            header(
                EventBody::Settled(
                    SettledBody::new(
                        SeqId(3),
                        ProposerKey([4; 32]),
                        6,
                        chance_body().held(),
                        3,
                        2,
                    )
                    .unwrap(),
                ),
                7,
            ),
        ]
    }

    fn chance_body() -> ChanceBody {
        let price = |length, hundredths| Price { length, hundredths };
        ChanceBody::new(
            SeqId(3),
            ProposerKey([4; 32]),
            Held {
                matched: Matched::SixToEight,
                votes: Votes::Split,
            },
            Mode::Shadow,
            Leak::Per512,
            &[price(3, 216), price(1, 163)],
            &[-900, 1200],
            9,
        )
        .unwrap()
    }

    #[test]
    fn a_chance_whose_lengths_are_not_the_rules_is_refused() {
        let body = chance_body();
        assert_eq!((body.proposed(), body.chosen()), (1, 9));
        let bytes = header(EventBody::Chance(body), 6).encode();
        for back in [1, 2] {
            let mut bad = bytes.clone();
            let at = bad.len() - back;
            bad[at] = 3;
            let text = message(ReceiptBody::decode(&bad, 0).unwrap_err());
            assert!(text.contains("not the ones the rule takes"), "{text}");
        }
        // The two kinds are version 2's: a version-1 reader does not know them.
        let mut old = bytes;
        old[20] = 1;
        assert!(message(ReceiptBody::decode(&old, 0).unwrap_err()).contains("offset=22"));
    }

    fn message(e: OmError) -> String {
        match e {
            OmError::Refused(t) => t,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_version_1_observe_decodes_with_the_field_absent() {
        let mut body = all_bodies()[1];
        if let EventBody::Observe(b) = &mut body.event {
            b.surprise = Surprise::Absent;
        }
        let mut bytes = body.encode();
        bytes[20..22].copy_from_slice(&RECEIPT_VERSION_V1.to_le_bytes());
        let back = ReceiptBody::decode(&bytes, 0).unwrap();
        match back.event {
            EventBody::Observe(b) => assert_eq!(b.surprise, Surprise::Absent),
            other => panic!("observe, got {other:?}"),
        }
    }

    #[test]
    fn every_body_round_trips_to_the_same_value_and_the_same_bytes() {
        for body in all_bodies() {
            let bytes = body.encode();
            assert!(bytes.len() <= MAX_BODY_BYTES);
            let back = ReceiptBody::decode(&bytes, 0).unwrap();
            assert_eq!(back, body);
            assert_eq!(back.encode(), bytes);
        }
    }

    #[test]
    fn the_header_is_the_documented_bytes() {
        let bytes = all_bodies()[0].encode();
        assert_eq!(&bytes[..20], b"om-regulator-receipt");
        assert_eq!(&bytes[20..22], &RECEIPT_VERSION.to_le_bytes());
        assert_eq!(&bytes[22..27], &[1, 1, 1, 1, 1]);
        assert_eq!(&bytes[27..59], &[9u8; 32]);
        assert_eq!(&bytes[59..91], &[8u8; 32]);
        assert_eq!(&bytes[91..99], &0u64.to_le_bytes());
    }

    #[test]
    fn the_largest_decision_fits_the_body_limit() {
        let options: Vec<PlanOption> = (1..=16).map(|i| spec_option(i, i.min(4))).collect();
        let decision = Decision::new(DecisionPoint::Speculation, &options, 0).unwrap();
        let t: Vec<OptionTerms> = (0..16).map(|i| terms(i, true)).collect();
        let verdict = Verdict::new(&decision, Mode::Acting, 0, Some(0), &t).unwrap();
        let throttle = ThrottleRecord {
            state: state(),
            reading: reading(),
            rule: ThrottleRule::Proportional,
            caps_band: Caps { draft: 1, lanes: 1 },
            caps_proportional: Caps { draft: 1, lanes: 1 },
            caps_used: Caps { draft: 1, lanes: 1 },
            widening: Caps { draft: 0, lanes: 0 },
        };
        let body = header(
            EventBody::Decide(
                DecideBody::new(
                    Subject::Stream {
                        seq: SeqId(1),
                        key: ProposerKey([1; 32]),
                    },
                    decision,
                    verdict,
                    Some(throttle),
                )
                .unwrap(),
            ),
            0,
        );
        let n = body.encode().len();
        assert!(n < MAX_BODY_BYTES, "{n}");
    }

    #[test]
    fn decoding_refuses_every_truncation_and_every_extra_byte() {
        for body in all_bodies() {
            let bytes = body.encode();
            for cut in 0..bytes.len() {
                assert!(ReceiptBody::decode(&bytes[..cut], 0).is_err(), "cut={cut}");
            }
            let mut more = bytes.clone();
            more.push(0);
            let text = message(ReceiptBody::decode(&more, 0).unwrap_err());
            assert!(text.contains(&format!("offset={}", bytes.len())), "{text}");
        }
    }

    #[test]
    fn decoding_refuses_a_foreign_kind_a_version_and_an_unknown_kind() {
        let bytes = all_bodies()[0].encode();
        let mut bad = bytes.clone();
        bad[0] = b'x';
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err()).contains("offset=0"));
        let mut bad = bytes.clone();
        // 3 and 4 are decision versions only; 5 is not a version.
        for v in [3u8, 4, 5] {
            bad[20] = v;
            assert!(
                message(ReceiptBody::decode(&bad, 0).unwrap_err()).contains("offset=20"),
                "version {v} on a non-decision"
            );
        }
        let mut bad = bytes.clone();
        bad[22] = 11;
        assert!(message(ReceiptBody::decode(&bad, 0).unwrap_err()).contains("offset=22"));
        let mut bad = bytes;
        bad[26] = 2;
        let text = message(ReceiptBody::decode(&bad, 0).unwrap_err());
        assert!(
            text.contains("only the conviction kappa") && text.contains("offset=26"),
            "{text}"
        );
    }

    #[test]
    fn decoding_refuses_a_state_outside_the_open_interval() {
        let body = all_bodies()[1];
        let mut bytes = body.encode();
        // observe payload: after the 99-byte header: seq 8, key 32, source 1+1+1+32.
        let state_at = 99 + 8 + 32 + 35;
        bytes[state_at..state_at + 8].copy_from_slice(&50.0f64.to_bits().to_le_bytes());
        let text = message(ReceiptBody::decode(&bytes, 0).unwrap_err());
        assert!(
            text.contains("z is not strictly inside the open interval"),
            "{text}"
        );
    }

    #[test]
    fn a_state_needs_z_strictly_inside_and_a_sane_scale_and_level() {
        assert!(ConvState::new(Z_UPPER, 0, 0.0).is_err());
        assert!(ConvState::new(Z_LOWER, 0, 0.0).is_err());
        assert!(ConvState::new(f64::NAN, 0, 0.0).is_err());
        assert!(ConvState::new(0.0, 0, f64::INFINITY).is_err());
        assert!(ConvState::new(0.0, 0, -0.0).is_err());
        assert!(ConvState::new(0.0, 0, -1.0).is_err());
        assert!(ConvState::new(-2.999_999_999_999_997_3, 9, 1e-300).is_ok());
        let c = ConvState::FRESH;
        assert!(SpecState::new(c, Some(1.0 + f64::EPSILON)).is_err());
        assert!(SpecState::new(c, Some(f64::NAN)).is_err());
        assert!(SpecState::new(c, Some(1.0)).is_ok());
    }

    #[test]
    fn state_equality_is_by_bits() {
        let a = ConvState::new(0.0, 1, 0.0).unwrap();
        let b = ConvState::new(-0.0, 1, 0.0).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn telemetry_refuses_zero_drafted_bad_counts_and_a_missing_receipt() {
        assert_eq!(EngineTelemetry::new(0, 0, d(1)), Err(SourceError::NoDrafts));
        assert_eq!(
            EngineTelemetry::new(3, 4, d(1)),
            Err(SourceError::InvalidCounts)
        );
        assert_eq!(
            EngineTelemetry::new(17, 1, d(1)),
            Err(SourceError::InvalidCounts)
        );
        assert_eq!(
            EngineTelemetry::new(0, 1, d(1)),
            Err(SourceError::InvalidCounts)
        );
        assert_eq!(
            EngineTelemetry::new(4, 2, Digest32::ZERO),
            Err(SourceError::NoReceipt)
        );
        assert!(EngineTelemetry::new(16, 16, d(1)).is_ok());
        assert_eq!(SourceError::NoDrafts.skip_reason(), SkipReason::NoDrafts);
        assert_eq!(
            SourceError::InvalidCounts.skip_reason(),
            SkipReason::EngineError
        );
        assert_eq!(
            VerifierReceipt::new(Digest32::ZERO, VerifierVerdict::Pass),
            Err(SourceError::NoReceipt)
        );
    }

    #[test]
    fn a_verifier_verdict_is_one_verified_trial() {
        let pass = ObservationSource::VerifierReceipt(
            VerifierReceipt::new(d(1), VerifierVerdict::Pass).unwrap(),
        );
        let fail = ObservationSource::VerifierReceipt(
            VerifierReceipt::new(d(1), VerifierVerdict::Fail).unwrap(),
        );
        assert_eq!(pass.counts(), (1, 1));
        assert_eq!(fail.counts(), (1, 0));
    }

    #[test]
    fn a_decision_refuses_each_rule_it_states() {
        let site = "regulator.decision";
        let a = spec_option(2, 1);
        let text = message(Decision::new(DecisionPoint::Speculation, &[], 0).unwrap_err());
        assert!(text.starts_with(site) && text.contains("count=0"), "{text}");
        let many = vec![a; 17];
        assert!(Decision::new(DecisionPoint::Speculation, &many, 0).is_err());
        let text = message(Decision::new(DecisionPoint::Admission, &[a], 0).unwrap_err());
        assert!(text.contains("another decision point"), "{text}");
        let text = message(Decision::new(DecisionPoint::Speculation, &[a, a], 0).unwrap_err());
        assert!(text.contains("same action"), "{text}");
        let text = message(Decision::new(DecisionPoint::Speculation, &[a], 1).unwrap_err());
        assert!(text.contains("default=1"), "{text}");
        assert!(PlanOption::new(
            PlanAction::Speculate {
                draft_len: 17,
                lanes: 1
            },
            cost(1)
        )
        .is_err());
        let mut neg = cost(1);
        neg.predicted_error = Q32_31(-1);
        assert!(PlanOption::new(PlanAction::StepBudget { tokens: 1 }, neg).is_err());
    }

    #[test]
    fn a_verdict_can_only_name_an_option_and_its_mode_fixes_which() {
        let decision = Decision::new(
            DecisionPoint::Speculation,
            &[spec_option(2, 1), spec_option(8, 2)],
            0,
        )
        .unwrap();
        let t = [terms(5, true), terms(1, true)];
        assert!(Verdict::new(&decision, Mode::Shadow, 2, Some(1), &t).is_err());
        assert!(Verdict::new(&decision, Mode::Shadow, 0, Some(2), &t).is_err());
        assert!(
            Verdict::new(&decision, Mode::Shadow, 1, Some(1), &t).is_err(),
            "shadow must return the default"
        );
        assert!(Verdict::new(&decision, Mode::Shadow, 0, Some(1), &t).is_ok());
        assert!(Verdict::new(&decision, Mode::Off, 1, None, &[]).is_err());
        assert!(Verdict::new(&decision, Mode::Off, 0, Some(1), &[]).is_err());
        assert!(Verdict::new(&decision, Mode::Off, 0, None, &[]).is_ok());
        assert!(Verdict::new(&decision, Mode::Acting, 0, Some(1), &t).is_err());
        assert!(Verdict::new(&decision, Mode::Acting, 1, Some(1), &t).is_ok());
        let none = [terms(5, false), terms(1, false)];
        assert!(Verdict::new(&decision, Mode::Acting, 1, Some(1), &none).is_err());
        assert!(Verdict::new(&decision, Mode::Shadow, 0, Some(1), &t[..1]).is_err());
        let bad_sum = OptionTerms {
            admissible: true,
            terms: FreeEnergyTerms {
                surprise: 1,
                tokens: 1,
                micros: 0,
                pages: 0,
                total: 3,
                cost: 0,
                info_gain: 0,
                numer: 0,
                denom: 0,
            },
        };
        assert!(Verdict::new(&decision, Mode::Shadow, 0, Some(1), &[bad_sum, t[1]]).is_err());
    }

    #[test]
    fn a_decide_body_refuses_off_and_a_misplaced_throttle() {
        let decision = Decision::new(DecisionPoint::Speculation, &[spec_option(2, 1)], 0).unwrap();
        let off = Verdict::new(&decision, Mode::Off, 0, None, &[]).unwrap();
        let stream = Subject::Stream {
            seq: SeqId(1),
            key: ProposerKey([1; 32]),
        };
        assert!(DecideBody::new(stream, decision, off, None).is_err());
        let shadow = Verdict::new(&decision, Mode::Shadow, 0, Some(0), &[terms(1, true)]).unwrap();
        assert!(
            DecideBody::new(stream, decision, shadow, None).is_err(),
            "speculation needs a throttle record"
        );
        let adm = Decision::new(
            DecisionPoint::Admission,
            &[PlanOption::new(PlanAction::Admit { requests: 1 }, cost(1)).unwrap()],
            0,
        )
        .unwrap();
        let v = Verdict::new(&adm, Mode::Shadow, 0, Some(0), &[terms(1, true)]).unwrap();
        assert!(DecideBody::new(Subject::Engine, adm, v, None).is_ok());
    }

    #[test]
    fn a_key_list_is_ascending_and_bounded() {
        let k = |n: u8| ProposerKey([n; 32]);
        assert!(KeyList::new(&[]).is_err());
        assert!(KeyList::new(&[k(2), k(1)]).is_err());
        assert!(KeyList::new(&[k(1), k(1)]).is_err());
        let nine: Vec<ProposerKey> = (1..=9).map(k).collect();
        assert!(KeyList::new(&nine).is_err());
        assert!(KeyList::new(&nine[..8]).is_ok());
    }

    #[test]
    fn a_policy_round_trips_and_refuses_what_it_states() {
        let p = policy();
        let bytes = p.encode();
        assert_eq!(&bytes[..19], b"om-regulator-policy");
        assert_eq!(Policy::decode(&bytes, 0).unwrap(), p);
        assert_eq!(Policy::decode(&bytes, 0).unwrap().encode(), bytes);
        for cut in 0..bytes.len() {
            assert!(Policy::decode(&bytes[..cut], 0).is_err());
        }
        assert!(Bases::new(0, 1).is_err());
        assert!(Bases::new(17, 1).is_err());
        assert!(Bases::new(16, 17).is_err());
        assert!(Bases::new(16, 0).is_ok());
        assert!(Weights::new(Q32_31(-1), Q32_31(0), Q32_31(0), Q32_31(0)).is_err());
        let rho = |r: i64| Calibration::Uncalibrated { value: Q32_31(r) };
        let w = Calibration::Uncalibrated { value: weights() };
        let b = Bases::new(4, 2).unwrap();
        let mk = |max, r| {
            Policy::new(
                PolicyVersion(1),
                b,
                Mode::Off,
                ThrottleRule::Proportional,
                max,
                rho(r),
                w,
            )
        };
        assert!(mk(0, 5).is_err());
        assert!(mk(MAX_ENTRIES_LIMIT + 1, 5).is_err());
        assert!(mk(1, 0).is_err());
        assert!(mk(1, Q32_31::ONE.0).is_err());
        assert!(mk(1, 5).is_ok());
    }

    #[test]
    fn calibration_is_labelled_and_has_no_measured_state() {
        let c = Calibration::Uncalibrated { value: Q32_31(7) };
        assert_eq!(c.value_uncalibrated(), Q32_31(7));
        let Calibration::Uncalibrated { value } = c;
        assert_eq!(value, Q32_31(7));
    }

    #[test]
    fn every_tag_is_nonzero_and_unique_within_its_enum() {
        fn check(tags: &[u8]) {
            let mut seen = std::collections::BTreeSet::new();
            for t in tags {
                assert_ne!(*t, 0);
                assert!(seen.insert(*t));
            }
        }
        check(&[Mode::Off.tag(), Mode::Shadow.tag(), Mode::Acting.tag()]);
        check(&[
            Status::Strained.tag(),
            Status::Holding.tag(),
            Status::Charged.tag(),
        ]);
        check(&[Dir::Strain.tag(), Dir::Recover.tag()]);
        check(&[
            KappaDef::Conv.tag(),
            KappaDef::Text.tag(),
            KappaDef::Seam.tag(),
        ]);
        check(&[
            DecisionPoint::Admission.tag(),
            DecisionPoint::StepBudget.tag(),
            DecisionPoint::PageResidency.tag(),
            DecisionPoint::Speculation.tag(),
        ]);
        check(&[
            EventKind::Admit.tag(),
            EventKind::Observe.tag(),
            EventKind::Skip.tag(),
            EventKind::Release.tag(),
            EventKind::Decide.tag(),
        ]);
        assert_eq!(Mode::from_tag(0), None);
        assert_eq!(Mode::from_tag(4), None);
    }

    #[test]
    fn the_decode_offset_is_shifted_by_the_base() {
        let bytes = all_bodies()[0].encode();
        let text = message(ReceiptBody::decode(&bytes[..10], 100).unwrap_err());
        assert!(text.contains("offset=100"), "{text}");
    }

    // ------------------------------------------------- forward policy (S-7)

    /// A policy with one field set to `value` and the rest at the default.
    fn forward_with(field: ForwardField, value: u32) -> Result<ForwardPolicy, ForwardRefusal> {
        let p = ForwardPolicy::DEFAULT;
        let (mut dr, mut w, mut l, mut v, mut b, mut c) = (
            p.draft(),
            p.width(),
            p.length(),
            p.verify_rows(),
            p.batch(),
            p.depth_cut(),
        );
        match field {
            ForwardField::Draft => dr = value != 0,
            ForwardField::Width => w = value as u8,
            ForwardField::Length => l = value as u8,
            ForwardField::VerifyRows => v = value as u8,
            ForwardField::Batch => b = value as u16,
            ForwardField::Depth => c = value as u16,
        }
        ForwardPolicy::new(dr, w, l, v, b, c)
    }

    #[test]
    fn forward_default_is_in_every_lossless_set_and_builds() {
        let p = ForwardPolicy::DEFAULT;
        assert_eq!(
            ForwardPolicy::new(false, 0, 0, 1, 1, 0).unwrap(),
            p,
            "the default is pi_0"
        );
        let vals = [
            u32::from(p.draft()),
            u32::from(p.width()),
            u32::from(p.length()),
            u32::from(p.verify_rows()),
            u32::from(p.batch()),
            u32::from(p.depth_cut()),
        ];
        for (f, v) in ForwardField::ALL.iter().zip(vals) {
            assert!(f.lossless().contains(&v), "{f:?}");
            assert!(!f.lossless().is_empty());
        }
    }

    #[test]
    fn forward_every_lossless_value_builds_alone() {
        for &f in ForwardField::ALL {
            for &v in f.lossless() {
                assert!(forward_with(f, v).is_ok(), "{f:?}={v}");
            }
        }
    }

    #[test]
    fn forward_every_value_outside_each_lossless_set_is_refused_naming_field_and_hole() {
        for &f in ForwardField::ALL {
            let floor = u32::from(matches!(f, ForwardField::VerifyRows | ForwardField::Batch));
            // Every expressible value of the small fields, and a sample of depth.
            let top = f.max().min(64);
            for v in floor..=top {
                if f.lossless().contains(&v) {
                    continue;
                }
                let e = forward_with(f, v).unwrap_err();
                assert_eq!(
                    e,
                    ForwardRefusal::NotLossless {
                        field: f,
                        value: v,
                        hole: f.hole()
                    },
                    "{f:?}={v}"
                );
                let text = OmError::from(e).to_string();
                assert!(text.contains(&format!("field={}", f.name())), "{text}");
                assert!(text.contains(f.hole().code()), "{text}");
            }
        }
        let e = forward_with(ForwardField::Depth, u32::from(u16::MAX)).unwrap_err();
        assert_eq!(e.field(), ForwardField::Depth);
    }

    #[test]
    fn forward_named_holes_and_bases() {
        assert_eq!(ForwardField::Draft.hole(), LosslessHole::VerifyEqualsSolo);
        assert_eq!(ForwardField::Length.hole(), LosslessHole::VerifyEqualsSolo);
        assert_eq!(
            ForwardField::VerifyRows.hole(),
            LosslessHole::VerifyEqualsSolo
        );
        assert_eq!(ForwardField::Width.hole(), LosslessHole::LaneRowsUndefined);
        assert_eq!(
            ForwardField::Batch.hole(),
            LosslessHole::BatchWiderThanMeasured
        );
        assert_eq!(ForwardField::Depth.hole(), LosslessHole::LossyClassClosed);
        assert_eq!(ForwardField::Batch.basis(), LosslessBasis::Proved);
        assert_eq!(LOSSLESS_BATCH, &[1]);
        for &f in ForwardField::ALL {
            if f != ForwardField::Batch {
                assert_eq!(f.basis(), LosslessBasis::Proved);
                assert_eq!(
                    f.lossless().len(),
                    1,
                    "an OPEN fact leaves the default alone"
                );
            }
        }
    }

    #[test]
    fn forward_out_of_domain_values_are_refused() {
        assert_eq!(
            forward_with(ForwardField::Batch, 0).unwrap_err(),
            ForwardRefusal::OutOfDomain {
                field: ForwardField::Batch,
                value: 0
            }
        );
        assert_eq!(
            forward_with(ForwardField::Batch, 33).unwrap_err(),
            ForwardRefusal::OutOfDomain {
                field: ForwardField::Batch,
                value: 33
            }
        );
        assert_eq!(
            forward_with(ForwardField::VerifyRows, 0)
                .unwrap_err()
                .field(),
            ForwardField::VerifyRows
        );
        assert_eq!(
            forward_with(ForwardField::Length, 17).unwrap_err(),
            ForwardRefusal::OutOfDomain {
                field: ForwardField::Length,
                value: 17
            }
        );
        assert_eq!(
            forward_with(ForwardField::Width, 200).unwrap_err().field(),
            ForwardField::Width
        );
    }

    #[test]
    fn forward_batch_two_is_refused_until_u1() {
        let e = ForwardPolicy::new(false, 0, 0, 1, 2, 0).unwrap_err();
        let t = message(e.into());
        assert!(t.contains("field=batch") && t.contains("U-1"), "{t}");
    }

    #[test]
    fn forward_encoding_is_canonical() {
        let b = ForwardPolicy::DEFAULT.encode();
        let mut want = b"om-forward-policy".to_vec();
        want.extend_from_slice(&[1, 0, 0x01, 0, 0, 1, 1, 0, 0, 0]);
        assert_eq!(b, want);
        assert_eq!(
            ForwardPolicy::decode(&b, 0).unwrap(),
            ForwardPolicy::DEFAULT
        );
    }

    #[test]
    fn forward_decode_refuses_out_of_set_bytes_and_bad_framing() {
        let good = ForwardPolicy::DEFAULT.encode();
        let n = FORWARD_POLICY_MAGIC.len() + 2;
        // draft on, length 1, verify 2: outside the lossless sets.
        let mut on = good.clone();
        on[n] = 0x02;
        on[n + 2] = 1;
        on[n + 3] = 2;
        let t = message(ForwardPolicy::decode(&on, 0).unwrap_err());
        assert!(t.contains("field=draft") && t.contains("U-1"), "{t}");
        // batch 3.
        let mut b3 = good.clone();
        b3[n + 4] = 3;
        let t = message(ForwardPolicy::decode(&b3, 0).unwrap_err());
        assert!(
            t.contains("field=batch") && t.contains("U-1 batch-equals-solo"),
            "{t}"
        );
        // depth cut 1.
        let mut d1 = good.clone();
        d1[n + 6] = 1;
        let t = message(ForwardPolicy::decode(&d1, 0).unwrap_err());
        assert!(t.contains("field=depth_cut") && t.contains("Q12"), "{t}");
        // draft tag 0 is never used.
        let mut z = good.clone();
        z[n] = 0;
        assert!(message(ForwardPolicy::decode(&z, 0).unwrap_err()).contains("unknown draft tag"));
        // truncated, trailing, wrong version, wrong magic.
        assert!(ForwardPolicy::decode(&good[..good.len() - 1], 0).is_err());
        let mut long = good.clone();
        long.push(0);
        assert!(ForwardPolicy::decode(&long, 0).is_err());
        let mut v2 = good.clone();
        v2[n - 2] = 2;
        assert!(ForwardPolicy::decode(&v2, 0).is_err());
        assert!(ForwardPolicy::decode(&Policy::encode(&policy()), 0).is_err());
    }

    #[test]
    fn forward_inconsistent_fields_are_refused() {
        assert!(forward_consistent(false, 0, 0, 1).is_ok());
        assert!(forward_consistent(true, 0, 3, 4).is_ok());
        let e = forward_consistent(false, 0, 2, 3).unwrap_err();
        assert_eq!(
            e,
            ForwardRefusal::Inconsistent {
                field: ForwardField::Length,
                value: 2,
                with: ForwardField::Draft
            }
        );
        let e = forward_consistent(false, 1, 0, 1).unwrap_err();
        assert_eq!(e.field(), ForwardField::Width);
        let e = forward_consistent(true, 0, 0, 1).unwrap_err();
        assert_eq!(
            e,
            ForwardRefusal::Inconsistent {
                field: ForwardField::Length,
                value: 0,
                with: ForwardField::Draft
            }
        );
        let e = forward_consistent(true, 0, 2, 2).unwrap_err();
        assert_eq!(
            e,
            ForwardRefusal::Inconsistent {
                field: ForwardField::VerifyRows,
                value: 2,
                with: ForwardField::Length
            }
        );
        assert!(OmError::from(e).to_string().contains("with=length"));
    }

    // ------------------------------------------------- acting (packet T-A)

    fn draft(draft_len: u8, lanes: u8) -> PlanAction {
        PlanAction::Speculate { draft_len, lanes }
    }

    /// Two options of each scheduler point, the default first.
    fn schedule_pairs() -> [(ScheduleField, [PlanAction; 2]); 3] {
        [
            (
                ScheduleField::Admission,
                [
                    PlanAction::Admit { requests: 1 },
                    PlanAction::Admit { requests: 0 },
                ],
            ),
            (
                ScheduleField::StepBudget,
                [
                    PlanAction::StepBudget { tokens: 8 },
                    PlanAction::StepBudget { tokens: 4 },
                ],
            ),
            (
                ScheduleField::PageResidency,
                [
                    PlanAction::Pages { keep: 0, spill: 2 },
                    PlanAction::Pages { keep: 1, spill: 1 },
                ],
            ),
        ]
    }

    #[test]
    fn schedule_sets_are_every_option_on_the_reference_and_the_default_on_mlx() {
        for &f in ScheduleField::ALL {
            assert_eq!(
                f.lossless(Backend::Reference),
                ScheduleSet::Every {
                    basis: LosslessBasis::Construction {
                        executor: "native/rt/rt_reference_executor.cpp"
                    }
                },
                "{f:?}"
            );
            assert_eq!(
                f.lossless(Backend::Mlx),
                ScheduleSet::DefaultOnly { hole: f.hole() },
                "{f:?}"
            );
        }
        assert_eq!(
            ScheduleField::Admission.hole(),
            LosslessHole::BatchWiderThanMeasured,
            "the open fact of LOSSLESS_BATCH"
        );
        assert_eq!(
            ScheduleField::StepBudget.hole(),
            LosslessHole::ChunkEqualsDefault
        );
        assert_eq!(
            ScheduleField::PageResidency.hole(),
            LosslessHole::RecomputeEqualsKept
        );
        assert_eq!(ScheduleField::of(DecisionPoint::Speculation), None);
        for (f, pair) in schedule_pairs() {
            assert_eq!(ScheduleField::of(pair[0].point()), Some(f));
        }
    }

    #[test]
    fn acting_on_the_reference_takes_every_scheduler_option() {
        for (f, pair) in schedule_pairs() {
            assert_eq!(
                acting_lossless(Backend::Reference, &pair, 0),
                Ok(()),
                "{f:?}"
            );
            assert_eq!(
                acting_lossless(Backend::Reference, &pair, 1),
                Ok(()),
                "{f:?}"
            );
        }
    }

    #[test]
    fn no_action_of_the_agent_loop_is_the_engine_s_to_act_on() {
        for action in [
            PlanAction::Reset { reset: true },
            PlanAction::Recall { count: 1 },
            PlanAction::Nudge { nudge: true },
            PlanAction::Trigger { permille: 400 },
        ] {
            for backend in [Backend::Reference, Backend::Mlx] {
                assert_eq!(
                    acting_lossless(backend, &[action], 0),
                    Err(ActingRefusal::Loop { option: 0 }),
                    "{action:?}"
                );
            }
        }
    }

    #[test]
    fn acting_on_mlx_refuses_every_scheduler_option_but_the_default_by_name() {
        for (f, pair) in schedule_pairs() {
            // The default alone is no choice and passes, wherever it stands.
            assert_eq!(acting_lossless(Backend::Mlx, &pair[..1], 0), Ok(()));
            for default in [0, 1] {
                let other = 1 - default;
                let e = acting_lossless(Backend::Mlx, &pair, default).unwrap_err();
                assert_eq!(
                    e,
                    ActingRefusal::Schedule {
                        option: other,
                        field: f,
                        backend: Backend::Mlx,
                        hole: f.hole()
                    },
                    "{f:?}"
                );
                let t = message(e.into());
                assert!(t.contains(&format!("option={other}")), "{t}");
                assert!(t.contains(&format!("field={}", f.name())), "{t}");
                assert!(t.contains("executor=mlx"), "{t}");
                assert!(t.contains(f.hole().code()), "{t}");
            }
        }
    }

    #[test]
    fn acting_on_a_speculation_option_reads_the_forward_sets_on_every_backend() {
        // Reference: every draft length 0..=16 on no lane, by construction
        // (audit 2026-12-21 finding 1), the default included.
        for d in 0..=MAX_DRAFTS {
            assert_eq!(
                acting_lossless(Backend::Reference, &[draft(0, 0), draft(d, 0)], 0),
                Ok(())
            );
            assert_eq!(
                acting_lossless(Backend::Reference, &[draft(d, 0), draft(0, 0)], 0),
                Ok(())
            );
        }
        assert!(matches!(
            acting_lossless(Backend::Reference, &[draft(0, 0), draft(17, 0)], 0),
            Err(ActingRefusal::Forward {
                option: 1,
                refusal: ForwardRefusal::OutOfDomain { .. }
            })
        ));
        for f in [
            ForwardField::Draft,
            ForwardField::Length,
            ForwardField::VerifyRows,
        ] {
            assert_eq!(
                f.basis_on(Backend::Reference),
                LosslessBasis::Construction {
                    executor: REFERENCE_EXECUTOR
                }
            );
            assert_eq!(f.lossless_on(Backend::Mlx), f.lossless());
            assert_eq!(f.basis_on(Backend::Mlx), f.basis());
        }
        for f in [
            ForwardField::Width,
            ForwardField::Batch,
            ForwardField::Depth,
        ] {
            assert_eq!(f.lossless_on(Backend::Reference), f.lossless());
        }
        // A record built without an executor stays at the served sets.
        assert!(ForwardPolicy::speculation(3, 0).is_err());
        assert!(ForwardPolicy::speculation_on(Backend::Reference, 3, 0).is_ok());
        for backend in [Backend::Reference, Backend::Mlx] {
            assert_eq!(acting_lossless(backend, &[draft(0, 0)], 0), Ok(()));
            if backend == Backend::Reference {
                // A lane is refused on both executors (below); a draft only
                // on MLX.
                let e = acting_lossless(backend, &[draft(0, 0), draft(0, 2)], 0).unwrap_err();
                assert!(matches!(
                    e,
                    ActingRefusal::Forward {
                        option: 1,
                        refusal: ForwardRefusal::NotLossless {
                            field: ForwardField::Width,
                            hole: LosslessHole::LaneRowsUndefined,
                            ..
                        }
                    }
                ));
                continue;
            }
            // A draft: field draft is the first one outside its set.
            let e = acting_lossless(backend, &[draft(0, 0), draft(3, 0)], 0).unwrap_err();
            assert_eq!(
                e,
                ActingRefusal::Forward {
                    option: 1,
                    refusal: ForwardRefusal::NotLossless {
                        field: ForwardField::Draft,
                        value: 1,
                        hole: LosslessHole::VerifyEqualsSolo
                    }
                }
            );
            let t = message(e.into());
            assert!(t.contains("option=1") && t.contains("field=draft"), "{t}");
            assert!(t.contains(LosslessHole::VerifyEqualsSolo.code()), "{t}");
            // A lane: field width.
            let e = acting_lossless(backend, &[draft(0, 0), draft(0, 2)], 0).unwrap_err();
            assert_eq!(
                e,
                ActingRefusal::Forward {
                    option: 1,
                    refusal: ForwardRefusal::NotLossless {
                        field: ForwardField::Width,
                        value: 2,
                        hole: LosslessHole::LaneRowsUndefined
                    }
                }
            );
            // The default is checked too: a draft named the default is refused.
            let e = acting_lossless(backend, &[draft(2, 0), draft(0, 0)], 0).unwrap_err();
            assert!(
                matches!(e, ActingRefusal::Forward { option: 0, .. }),
                "{e:?}"
            );
        }
        assert_eq!(
            ForwardPolicy::speculation(0, 0).unwrap(),
            ForwardPolicy::DEFAULT
        );
    }

    #[test]
    fn acting_refuses_a_default_past_the_options() {
        let pair = schedule_pairs()[0].1;
        assert_eq!(
            acting_lossless(Backend::Reference, &pair, 2),
            Err(ActingRefusal::NoDefault {
                default: 2,
                count: 2
            })
        );
        assert_eq!(
            acting_lossless(Backend::Reference, &[], 0),
            Err(ActingRefusal::NoDefault {
                default: 0,
                count: 0
            })
        );
    }
}
