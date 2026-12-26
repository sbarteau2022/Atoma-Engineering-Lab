//! The hold state machine of the MTP and speculative loop (ONE_MIND.md
//! §3.7.8 "Step rule", packet J-9).
//!
//! Provenance: ours, written from the state machine of
//! `evidence/intake/owner-papers/superpositionholding.md` §3 (phases 1 to 4,
//! cited as SP), as §3.7.8 takes it. No code was ported: the runtime's
//! `superposition.rs` is not in this repository. The governor it consumes is
//! [`crate::holding`] (packet J-8); the forward plan it must fit is
//! [`crate::ir::regulator::ForwardPolicy`] (packet S-7).
//!
//! # States
//!
//! Four, and no retry state: [`Emitting`], [`Holding`], [`Collapsed`],
//! [`FailedClosed`] (the [`State`] tags). Each is its own type ([`Ready`] is a
//! hold whose option awaits the verifier) and every transition consumes the
//! value it leaves. None is `Clone`, so no state can be kept as an old copy
//! and stepped again. [`Collapsed`] and [`FailedClosed`] have no method
//! that yields an [`Emitting`] except [`Collapsed::next_request`] and
//! [`FailedClosed::next_request`], which take a strictly greater request id:
//! no path returns to Emit within a request. A hold round whose held set is
//! byte-identical to the round before is refused ([`Refusal::RepeatedRound`]),
//! so an identical retry cannot be expressed either.
//!
//! # Triggers (§3.7.8, each a formula over a recorded field of [`StepInput`])
//!
//! With `F_(1) <= F_(2)` the two least totals among `options` (the
//! `OptionTerms.terms.total` of the regulator's verdict, admissible options
//! only), `x` the request's emitted tokens followed by `verified`:
//!
//! - `NoContinuation`: `stored == Some(0)`;
//! - `Cycle { period: p }`: the least `p` in `1..=cycle_period` with
//!   `x[n-p..n] == x[n-2p..n-p]`;
//! - `Ambiguous`: `|options| >= 2` and `F_(2) - F_(1) < margin`;
//! - `OverLine`: `|options| >= 1` and `F_(1) > line`.
//!
//! Checked in that order; the first that fires is the one recorded. With no
//! trigger the verified token is emitted. All decisions are integer
//! comparisons of raw Q32.31 values.
//!
//! # The governor and the forward plan
//!
//! On a trigger the hold's length is `H' = throttle.apply(h_max)` from
//! [`Governor::throttle`] and its width `M' = m_max` (0 when `H' = 0`). The
//! governor's acceptance estimate is recorded in the receipt, not used: the
//! gain equation (PR-SPEC-1 amendment) is not built here. A hold of width
//! `M'` and length `H'` needs the plan `draft on, width M', length H',
//! verify_rows 1 + H'`, which the [`LosslessGate`] must admit. The only
//! implementation in a normal build, [`ServedGate`], is [`ForwardPolicy::new`]
//! itself. A governor with no measured threshold refuses first
//! ([`Refusal::Governor`]). **With a threshold, while the served lossless sets
//! are the default alone, the plan is refused (`NotLossless`, field `draft`,
//! hole U-1/G-INF-3).** Either way every trigger ends in [`FailedClosed`] with
//! the refusal named: the machine emits exactly the verified tokens up to the
//! first trigger and stops, and never requests a value outside a lossless set.
//! No served path runs this machine.
//!
//! # Stated limits
//!
//! - It never picks which tokens stand: the emitted run of a collapse is the
//!   held option's tokens cut at the count the verifier accepted (§3.7.8
//!   limit 1, G-INF-3).
//! - The store write of a collapse is recorded in the receipt, not performed.
//! - SP's geodesic, frame and holonomy terms of F and its statutory gates are
//!   not here (§3.7.8, "Not carried").

use crate::holding::{Governor, HoldingRefusal};
use crate::ir::regulator::{ForwardField, ForwardPolicy, ForwardRefusal, MAX_DRAFTS};
use om_ir::q32::Q32_31;
use sha2::{Digest, Sha256};

/// First bytes of a hold receipt.
pub const HOLD_RECEIPT_MAGIC: &[u8] = b"om-hold-receipt";
/// The hold-receipt encoding version this build writes and reads.
pub const HOLD_RECEIPT_VERSION: u16 = 1;

/// The four states, as tags. There is no fifth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Emit,
    Hold,
    Collapse,
    FailClosed,
}

impl State {
    pub const ALL: [State; 4] = [State::Emit, State::Hold, State::Collapse, State::FailClosed];
}

/// The policy parameters of PR-HOLD-1. No value is fixed in code: they are
/// the preregistration's parameters, stated before any run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HoldParams {
    m_max: u8,
    h_max: u8,
    rounds: u8,
    margin: Q32_31,
    line: Q32_31,
    cycle_period: u8,
}

impl HoldParams {
    /// `m_max` (width M) and `h_max` (length H) in `1..=MAX_DRAFTS`, `rounds`
    /// (K) at least 1, `margin` positive, `cycle_period` at least 1.
    pub fn new(
        m_max: u8,
        h_max: u8,
        rounds: u8,
        margin: Q32_31,
        line: Q32_31,
        cycle_period: u8,
    ) -> Result<HoldParams, Refusal> {
        let bad = |name: &'static str, raw: i64| Err(Refusal::ParamOutOfRange { name, raw });
        if m_max == 0 || m_max > MAX_DRAFTS {
            return bad("m_max", i64::from(m_max));
        }
        if h_max == 0 || h_max > MAX_DRAFTS {
            return bad("h_max", i64::from(h_max));
        }
        if rounds == 0 {
            return bad("rounds", 0);
        }
        if margin.0 <= 0 {
            return bad("margin", margin.0);
        }
        if cycle_period == 0 {
            return bad("cycle_period", 0);
        }
        Ok(HoldParams {
            m_max,
            h_max,
            rounds,
            margin,
            line,
            cycle_period,
        })
    }
}

/// Which trigger fired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trigger {
    NoContinuation,
    Cycle { period: u8 },
    Ambiguous { gap: i64 },
    OverLine { least: i64 },
}

/// Why a hold failed closed. Every variant names its hole or its rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A parameter is out of its range.
    ParamOutOfRange { name: &'static str, raw: i64 },
    /// The governor answered no throttle (e.g. `H-REGULATOR-01`).
    Governor(HoldingRefusal),
    /// The governor stopped drafting: nothing can be held.
    DraftingStopped,
    /// The plan the hold needs is outside a lossless set.
    Forward(ForwardRefusal),
    /// A round held more options than `M'` or a longer run than `H'`, or an
    /// empty option.
    RoundOutOfPlan { width: usize, length: usize },
    /// A round repeated the previous round's held set byte for byte.
    RepeatedRound { round: u8 },
    /// No option at or below the line after K rounds (SP phase 4).
    NoAdmissibleAfterK { rounds: u8 },
    /// The verifier reported more accepted tokens than the option holds.
    AcceptedOverHeld { accepted: u8, held: u8 },
    /// The verifier accepted none of the chosen option.
    NothingAccepted,
    /// A new request id is not greater than the last.
    StaleRequest { last: u64, next: u64 },
}

impl Refusal {
    fn tag(&self) -> u8 {
        match self {
            Refusal::ParamOutOfRange { .. } => 1,
            Refusal::Governor(_) => 2,
            Refusal::DraftingStopped => 3,
            Refusal::Forward(_) => 4,
            Refusal::RoundOutOfPlan { .. } => 5,
            Refusal::RepeatedRound { .. } => 6,
            Refusal::NoAdmissibleAfterK { .. } => 7,
            Refusal::AcceptedOverHeld { .. } => 8,
            Refusal::NothingAccepted => 9,
            Refusal::StaleRequest { .. } => 10,
        }
    }

    /// The text that names the hole or the rule.
    pub fn named(&self) -> String {
        let site = "regulator.hold";
        match self {
            Refusal::ParamOutOfRange { name, raw } => {
                format!("{site}: parameter {name} raw {raw} out of range")
            }
            Refusal::Governor(g) => format!("{site}: governor refused: {g}"),
            Refusal::DraftingStopped => format!("{site}: the governor stopped drafting"),
            Refusal::Forward(f) => format!("{site}: {f}"),
            Refusal::RoundOutOfPlan { width, length } => {
                format!("{site}: round outside the plan (width {width}, length {length})")
            }
            Refusal::RepeatedRound { round } => {
                format!("{site}: round {round} repeats the previous held set")
            }
            Refusal::NoAdmissibleAfterK { rounds } => {
                format!("{site}: no option at or below the line after {rounds} rounds")
            }
            Refusal::AcceptedOverHeld { accepted, held } => {
                format!("{site}: accepted {accepted} is over held {held}")
            }
            Refusal::NothingAccepted => format!("{site}: the verifier accepted nothing"),
            Refusal::StaleRequest { last, next } => {
                format!("{site}: request {next} is not after {last}")
            }
        }
    }
}

mod sealed {
    /// The private supertrait: only this crate can name it, so only this
    /// crate can implement [`super::LosslessGate`].
    pub trait Sealed {}
}

/// Admits or refuses the plan a hold needs. Sealed: in a normal build the
/// only implementation is [`ServedGate`], so no caller can supply a gate that
/// admits a plan outside the lossless sets.
pub trait LosslessGate: sealed::Sealed {
    /// `Ok` only if `draft on, width, length, verify_rows 1 + length` is in
    /// every field's lossless set.
    fn admit(&self, width: u8, length: u8) -> Result<(), ForwardRefusal>;
}

/// The served gate: [`ForwardPolicy::new`], batch 1, full depth.
#[derive(Clone, Copy, Debug, Default)]
pub struct ServedGate;

impl sealed::Sealed for ServedGate {}

impl LosslessGate for ServedGate {
    fn admit(&self, width: u8, length: u8) -> Result<(), ForwardRefusal> {
        let rows = 1u8.saturating_add(length);
        ForwardPolicy::new(true, width, length, rows, 1, 0).map(|_| ())
    }
}

/// A gate that admits every plan: it stands for a future measured widening
/// of the lossless sets, so the Hold and Collapse paths can be tested. Only
/// with the off-by-default `test-seam` feature, which only this crate's own
/// tests turn on (self dev-dependency in `Cargo.toml`).
#[cfg(feature = "test-seam")]
#[derive(Clone, Copy, Debug, Default)]
pub struct AssumedWidening;

#[cfg(feature = "test-seam")]
impl sealed::Sealed for AssumedWidening {}

#[cfg(feature = "test-seam")]
impl LosslessGate for AssumedWidening {
    fn admit(&self, _width: u8, _length: u8) -> Result<(), ForwardRefusal> {
        Ok(())
    }
}

/// The recorded quantities of one decode step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepInput {
    /// The target's verified token (the verify step).
    pub verified: u32,
    /// Stored continuations found by recall (§3.7.7); `None` when the store
    /// was not consulted this step.
    pub stored: Option<u16>,
    /// `OptionTerms.terms.total` of every admissible option of the
    /// regulator's verdict; empty when none was computed (mode Off).
    pub options: Vec<i64>,
}

/// One held option: its free energy and its rolled-forward tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Held {
    /// The option's F, raw Q32.31.
    pub f: i64,
    pub tokens: Vec<u32>,
}

/// How a hold ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ending {
    /// Collapsed onto `chosen`; the verifier accepted `accepted` tokens.
    Collapsed { chosen: u8, accepted: u8 },
    /// Refused, by name.
    Refused(Refusal),
}

/// The receipt of one hold: what was held, and why it collapsed or refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldReceipt {
    pub request: u64,
    pub step: u64,
    pub trigger: Trigger,
    /// The governor's acceptance estimate at the trigger (null is not zero).
    pub acceptance: Option<Q32_31>,
    /// `M'` and `H'` granted (0 when refused before a plan).
    pub width: u8,
    pub length: u8,
    /// Every round's held set, in order.
    pub rounds: Vec<Vec<Held>>,
    pub ending: Ending,
}

fn put_trigger(out: &mut Vec<u8>, t: &Trigger) {
    match *t {
        Trigger::NoContinuation => out.push(1),
        Trigger::Cycle { period } => {
            out.push(2);
            out.push(period);
        }
        Trigger::Ambiguous { gap } => {
            out.push(3);
            out.extend_from_slice(&gap.to_be_bytes());
        }
        Trigger::OverLine { least } => {
            out.push(4);
            out.extend_from_slice(&least.to_be_bytes());
        }
    }
}

impl HoldReceipt {
    /// The canonical encoding, big-endian:
    ///
    /// ```text
    /// receipt = "om-hold-receipt" version:u16 (=1) request:u64 step:u64
    ///           trigger (1 | 2 period:u8 | 3 gap:i64 | 4 least:i64)
    ///           acceptance (0 | 1 raw:i64)  width:u8  length:u8
    ///           rounds:u8 (count:u8 (f:i64 len:u8 token:u32*)*)*
    ///           ending (1 chosen:u8 accepted:u8 | 2 refusal_tag:u8 text_len:u16 text)
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(HOLD_RECEIPT_MAGIC);
        out.extend_from_slice(&HOLD_RECEIPT_VERSION.to_be_bytes());
        out.extend_from_slice(&self.request.to_be_bytes());
        out.extend_from_slice(&self.step.to_be_bytes());
        put_trigger(&mut out, &self.trigger);
        match self.acceptance {
            None => out.push(0),
            Some(a) => {
                out.push(1);
                out.extend_from_slice(&a.0.to_be_bytes());
            }
        }
        out.push(self.width);
        out.push(self.length);
        out.push(self.rounds.len() as u8);
        for round in &self.rounds {
            out.push(round.len() as u8);
            for h in round {
                out.extend_from_slice(&h.f.to_be_bytes());
                out.push(h.tokens.len() as u8);
                for t in &h.tokens {
                    out.extend_from_slice(&t.to_be_bytes());
                }
            }
        }
        match &self.ending {
            Ending::Collapsed { chosen, accepted } => {
                out.push(1);
                out.push(*chosen);
                out.push(*accepted);
            }
            Ending::Refused(r) => {
                out.push(2);
                out.push(r.tag());
                let text = r.named();
                out.extend_from_slice(&(text.len() as u16).to_be_bytes());
                out.extend_from_slice(text.as_bytes());
            }
        }
        out
    }

    /// SHA-256 of [`HoldReceipt::encode`].
    pub fn digest(&self) -> [u8; 32] {
        Sha256::digest(self.encode()).into()
    }

    /// Reads the encoding's fields back. Refused: a wrong magic or version,
    /// an unknown tag, truncation and trailing bytes. The refusal of an ending
    /// is answered as its tag and text, not as a [`Refusal`].
    pub fn decode(bytes: &[u8]) -> Result<DecodedReceipt, String> {
        let mut r = Rd { b: bytes, at: 0 };
        if r.take(HOLD_RECEIPT_MAGIC.len())? != HOLD_RECEIPT_MAGIC {
            return Err("hold receipt: bad magic at 0".into());
        }
        let v = u16::from_be_bytes(r.arr()?);
        if v != HOLD_RECEIPT_VERSION {
            return Err(format!(
                "hold receipt: version {v} is not {HOLD_RECEIPT_VERSION}"
            ));
        }
        let request = u64::from_be_bytes(r.arr()?);
        let step = u64::from_be_bytes(r.arr()?);
        let at = r.at;
        let trigger = match r.u8()? {
            1 => Trigger::NoContinuation,
            2 => Trigger::Cycle { period: r.u8()? },
            3 => Trigger::Ambiguous {
                gap: i64::from_be_bytes(r.arr()?),
            },
            4 => Trigger::OverLine {
                least: i64::from_be_bytes(r.arr()?),
            },
            t => return Err(format!("hold receipt: unknown trigger tag {t} at {at}")),
        };
        let at = r.at;
        let acceptance = match r.u8()? {
            0 => None,
            1 => Some(Q32_31(i64::from_be_bytes(r.arr()?))),
            t => return Err(format!("hold receipt: unknown acceptance tag {t} at {at}")),
        };
        let width = r.u8()?;
        let length = r.u8()?;
        let n = r.u8()?;
        let mut rounds = Vec::with_capacity(usize::from(n));
        for _ in 0..n {
            let m = r.u8()?;
            let mut round = Vec::with_capacity(usize::from(m));
            for _ in 0..m {
                let f = i64::from_be_bytes(r.arr()?);
                let len = r.u8()?;
                let mut tokens = Vec::with_capacity(usize::from(len));
                for _ in 0..len {
                    tokens.push(u32::from_be_bytes(r.arr()?));
                }
                round.push(Held { f, tokens });
            }
            rounds.push(round);
        }
        let at = r.at;
        let ending = match r.u8()? {
            1 => DecodedEnding::Collapsed {
                chosen: r.u8()?,
                accepted: r.u8()?,
            },
            2 => {
                let tag = r.u8()?;
                let len = u16::from_be_bytes(r.arr()?);
                let text = String::from_utf8(r.take(usize::from(len))?.to_vec())
                    .map_err(|_| format!("hold receipt: refusal text is not UTF-8 at {at}"))?;
                DecodedEnding::Refused { tag, text }
            }
            t => return Err(format!("hold receipt: unknown ending tag {t} at {at}")),
        };
        if r.at != bytes.len() {
            return Err(format!(
                "hold receipt: {} trailing bytes",
                bytes.len() - r.at
            ));
        }
        Ok(DecodedReceipt {
            request,
            step,
            trigger,
            acceptance,
            width,
            length,
            rounds,
            ending,
        })
    }
}

/// A receipt as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedReceipt {
    pub request: u64,
    pub step: u64,
    pub trigger: Trigger,
    pub acceptance: Option<Q32_31>,
    pub width: u8,
    pub length: u8,
    pub rounds: Vec<Vec<Held>>,
    pub ending: DecodedEnding,
}

/// An ending as read back.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodedEnding {
    Collapsed { chosen: u8, accepted: u8 },
    Refused { tag: u8, text: String },
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len());
        match end {
            Some(e) => {
                let s = &self.b[self.at..e];
                self.at = e;
                Ok(s)
            }
            None => Err(format!("hold receipt: truncated at {}", self.at)),
        }
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }
}

/// The Emit state of one request. Not `Clone`: a copy kept back could be
/// stepped again after the other went on to a hold, a return to Emit within
/// the request.
#[derive(Debug)]
pub struct Emitting {
    params: HoldParams,
    request: u64,
    step: u64,
    emitted: Vec<u32>,
}

/// What one Emit step led to.
#[derive(Debug)]
pub enum StepOutcome {
    /// The verified token was emitted.
    Emitted(Emitting),
    /// A trigger fired and the plan was admitted.
    Held(Holding),
    /// A trigger fired and the hold was refused.
    Failed(FailedClosed),
}

/// The first trigger that fires on `input` after `emitted`, if any.
pub fn trigger(params: &HoldParams, emitted: &[u32], input: &StepInput) -> Option<Trigger> {
    if input.stored == Some(0) {
        return Some(Trigger::NoContinuation);
    }
    let mut x: Vec<u32> = emitted.to_vec();
    x.push(input.verified);
    let n = x.len();
    for p in 1..=usize::from(params.cycle_period) {
        if 2 * p <= n && x[n - p..] == x[n - 2 * p..n - p] {
            return Some(Trigger::Cycle { period: p as u8 });
        }
    }
    let mut f = input.options.clone();
    f.sort_unstable();
    if f.len() >= 2 {
        let gap = f[1].saturating_sub(f[0]);
        if gap < params.margin.0 {
            return Some(Trigger::Ambiguous { gap });
        }
    }
    if let Some(&least) = f.first() {
        if least > params.line.0 {
            return Some(Trigger::OverLine { least });
        }
    }
    None
}

impl Emitting {
    /// The Emit state at the start of request `request`.
    pub fn new(params: HoldParams, request: u64) -> Emitting {
        Emitting {
            params,
            request,
            step: 0,
            emitted: Vec::new(),
        }
    }

    pub fn emitted(&self) -> &[u32] {
        &self.emitted
    }
    pub fn request(&self) -> u64 {
        self.request
    }

    /// One step: emit the verified token, or hold, or fail closed.
    pub fn step<G: LosslessGate>(
        mut self,
        input: &StepInput,
        governor: &Governor,
        gate: &G,
    ) -> StepOutcome {
        let Some(trig) = trigger(&self.params, &self.emitted, input) else {
            self.emitted.push(input.verified);
            self.step += 1;
            return StepOutcome::Emitted(self);
        };
        let mut receipt = HoldReceipt {
            request: self.request,
            step: self.step,
            trigger: trig,
            acceptance: governor.acceptance(),
            width: 0,
            length: 0,
            rounds: Vec::new(),
            ending: Ending::Refused(Refusal::DraftingStopped),
        };
        let fail = |mut receipt: HoldReceipt, why: Refusal, e: Emitting| {
            receipt.ending = Ending::Refused(why);
            StepOutcome::Failed(FailedClosed {
                request: e.request,
                emitted: e.emitted,
                receipt,
            })
        };
        let throttle = match governor.throttle() {
            Ok(t) => t,
            Err(g) => return fail(receipt, Refusal::Governor(g), self),
        };
        let length = throttle.apply(self.params.h_max);
        if length == 0 {
            return fail(receipt, Refusal::DraftingStopped, self);
        }
        let width = self.params.m_max;
        if let Err(f) = gate.admit(width, length) {
            return fail(receipt, Refusal::Forward(f), self);
        }
        receipt.width = width;
        receipt.length = length;
        StepOutcome::Held(Holding {
            params: self.params,
            request: self.request,
            emitted: self.emitted,
            receipt,
        })
    }
}

/// The Hold state: nothing is emitted while it lasts.
#[derive(Debug)]
pub struct Holding {
    params: HoldParams,
    request: u64,
    emitted: Vec<u32>,
    receipt: HoldReceipt,
}

/// What one hold round led to.
#[derive(Debug)]
pub enum RoundOutcome {
    /// Still holding; another round may follow.
    Continue(Holding),
    /// An option is chosen and awaits the verifier.
    Ready(Ready),
    /// Refused.
    Failed(FailedClosed),
}

/// The least-F option at or below the line, ties to the lowest index.
fn least(held: &[Held], line: i64) -> Option<usize> {
    held.iter()
        .enumerate()
        .filter(|(_, h)| h.f <= line)
        .min_by_key(|(i, h)| (h.f, *i))
        .map(|(i, _)| i)
}

impl Holding {
    pub fn width(&self) -> u8 {
        self.receipt.width
    }
    pub fn length(&self) -> u8 {
        self.receipt.length
    }
    pub fn round(&self) -> u8 {
        self.receipt.rounds.len() as u8
    }

    fn fail(mut self, why: Refusal) -> RoundOutcome {
        self.receipt.ending = Ending::Refused(why);
        RoundOutcome::Failed(FailedClosed {
            request: self.request,
            emitted: self.emitted,
            receipt: self.receipt,
        })
    }

    /// One round (SP phase 3): the held options, each rolled forward. Prune
    /// on F alone: the least F at or below the line is chosen once it leads
    /// the next by `margin`, or at round K; with none at round K, refuse.
    pub fn hold_round(mut self, held: Vec<Held>) -> RoundOutcome {
        let (w, l) = (self.receipt.width, self.receipt.length);
        if held.is_empty()
            || held.len() > usize::from(w)
            || held
                .iter()
                .any(|h| h.tokens.is_empty() || h.tokens.len() > usize::from(l))
        {
            return self.fail(Refusal::RoundOutOfPlan {
                width: held.len(),
                length: held.iter().map(|h| h.tokens.len()).max().unwrap_or(0),
            });
        }
        let round = self.round() + 1;
        if self.receipt.rounds.last() == Some(&held) {
            return self.fail(Refusal::RepeatedRound { round });
        }
        self.receipt.rounds.push(held);
        let held = self.receipt.rounds.last().map(Vec::as_slice).unwrap_or(&[]);
        let pick = least(held, self.params.line.0);
        let clear = pick.is_some_and(|i| {
            held.iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .all(|(_, h)| h.f.saturating_sub(held[i].f) >= self.params.margin.0)
        });
        match pick {
            Some(i) if clear || round >= self.params.rounds => {
                // `i < held.len() <= width <= u8::MAX`, checked above; the
                // conversion still refuses rather than wrap.
                let Ok(chosen) = u8::try_from(i) else {
                    let length = held.iter().map(|h| h.tokens.len()).max().unwrap_or(0);
                    let width = held.len();
                    return self.fail(Refusal::RoundOutOfPlan { width, length });
                };
                RoundOutcome::Ready(Ready { chosen, hold: self })
            }
            None if round >= self.params.rounds => {
                self.fail(Refusal::NoAdmissibleAfterK { rounds: round })
            }
            _ => RoundOutcome::Continue(self),
        }
    }
}

/// A chosen option awaiting the verifier.
#[derive(Debug)]
pub struct Ready {
    chosen: u8,
    hold: Holding,
}

impl Ready {
    pub fn chosen(&self) -> u8 {
        self.chosen
    }
    /// The tokens put to verification.
    pub fn draft(&self) -> &[u32] {
        let r = self
            .hold
            .receipt
            .rounds
            .last()
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        &r[usize::from(self.chosen)].tokens
    }

    /// The verifier's count of accepted tokens of [`Ready::draft`]. Collapse
    /// emits exactly that prefix; none, or more than held, fails closed.
    pub fn verify(self, accepted: u8) -> Verified {
        let held = self.draft().len() as u8;
        let why = if accepted > held {
            Some(Refusal::AcceptedOverHeld { accepted, held })
        } else if accepted == 0 {
            Some(Refusal::NothingAccepted)
        } else {
            None
        };
        let mut hold = self.hold;
        if let Some(why) = why {
            hold.receipt.ending = Ending::Refused(why);
            return Verified::Failed(FailedClosed {
                request: hold.request,
                emitted: hold.emitted,
                receipt: hold.receipt,
            });
        }
        let rounds = &hold.receipt.rounds;
        let run = rounds[rounds.len() - 1][usize::from(self.chosen)].tokens
            [..usize::from(accepted)]
            .to_vec();
        hold.emitted.extend_from_slice(&run);
        hold.receipt.ending = Ending::Collapsed {
            chosen: self.chosen,
            accepted,
        };
        Verified::Collapsed(Collapsed {
            request: hold.request,
            emitted: hold.emitted,
            run,
            receipt: hold.receipt,
        })
    }
}

/// What the verifier's count led to.
#[derive(Debug)]
pub enum Verified {
    Collapsed(Collapsed),
    Failed(FailedClosed),
}

impl Verified {
    /// The collapse, or the refusal.
    pub fn collapsed(self) -> Result<Collapsed, Box<FailedClosed>> {
        match self {
            Verified::Collapsed(c) => Ok(c),
            Verified::Failed(f) => Err(Box::new(f)),
        }
    }
}

/// The Collapse state: terminal for the request.
#[derive(Debug)]
pub struct Collapsed {
    request: u64,
    emitted: Vec<u32>,
    run: Vec<u32>,
    receipt: HoldReceipt,
}

/// The FailClosed state: terminal for the request.
#[derive(Debug)]
pub struct FailedClosed {
    request: u64,
    emitted: Vec<u32>,
    receipt: HoldReceipt,
}

fn next(params: HoldParams, last: u64, next: u64) -> Result<Emitting, Refusal> {
    if next <= last {
        return Err(Refusal::StaleRequest { last, next });
    }
    Ok(Emitting::new(params, next))
}

impl Collapsed {
    /// Everything emitted in the request, the verified run last.
    pub fn emitted(&self) -> &[u32] {
        &self.emitted
    }
    /// The verified run, as the store write would record it.
    pub fn run(&self) -> &[u32] {
        &self.run
    }
    pub fn receipt(&self) -> &HoldReceipt {
        &self.receipt
    }
    /// Emit again only in a new request with a greater id.
    pub fn next_request(self, params: HoldParams, request: u64) -> Result<Emitting, Refusal> {
        next(params, self.request, request)
    }
}

impl FailedClosed {
    pub fn emitted(&self) -> &[u32] {
        &self.emitted
    }
    pub fn receipt(&self) -> &HoldReceipt {
        &self.receipt
    }
    pub fn refusal(&self) -> Option<Refusal> {
        match self.receipt.ending {
            Ending::Refused(r) => Some(r),
            Ending::Collapsed { .. } => None,
        }
    }
    /// Emit again only in a new request with a greater id.
    pub fn next_request(self, params: HoldParams, request: u64) -> Result<Emitting, Refusal> {
        next(params, self.request, request)
    }
}

/// The field a refused plan names, if the refusal is a forward one.
pub fn refused_field(r: &Refusal) -> Option<ForwardField> {
    match r {
        Refusal::Forward(f) => Some(f.field()),
        _ => None,
    }
}
