//! The benefit term of a draft option in Shadow (ONE_MIND.md §3.6, "The
//! benefit of a draft, derived", packet J-5), and the objective `g` of a
//! decision that carries `β` (packet J-10a, [`objective`]).
//!
//! Provenance: ours, written in this repository from the derivation in
//! §3.6. No code was ported.
//!
//! F of an option (`free_energy.rs`) is the cost of one step. Every option
//! is in `Π_exact`, so every option emits the same tokens (G-REG-5): what
//! differs is how many steps the request takes. By the renewal-reward
//! theorem the expected F of the whole request, per emitted token, is
//! `F / E[T]`, where `T = 1 + N` is the tokens one step emits (the target's
//! own token plus `N` accepted drafts). The quantity to compare is therefore
//!
//! ```text
//! E[N]   = a + a^2 + ... + a^L                  (draft length L, acceptance a)
//! F_tok  = floor(F * 2^31 / (2^31 + E[N]))      (Q32.31 raw, integer only)
//! B      = F - F_tok = F * E[N] / (1 + E[N])    (the benefit)
//! ```
//!
//! `L = 0` (no draft) and `a = 0` both give `E[N] = 0` and `B = 0`; `B` is
//! non-decreasing in `E[N]`, and `E[N]` is non-decreasing in `a` and in `L`
//! (each power is a floored product of non-negative values). The term is
//! source-blind: [`score`] takes one acceptance per option and no source, so
//! options of equal F and equal acceptance from any number of sources score
//! the same and all survive.
//!
//! # Stated limits
//!
//! - **Shadow only.** [`crate::Regulator::score_drafts`] is a read-only
//!   report: it writes no receipt and changes no state, and
//!   `Regulator::decide` does not read it, so no receipt recorded before
//!   this packet changes a byte. A decision without `β` is still chosen on F
//!   alone; one with `β` is chosen on [`objective`]'s `g`.
//! - **POSTULATE G (geometric acceptance):** each drafted position is
//!   accepted independently with one probability `a`, given the ones before
//!   it were. Not forced; it is what makes `E[N]` a closed sum.
//! - **POSTULATE M (plug-in):** `a` is the stream's Wilder level `mu` of the
//!   accepted share, quantised with `from_f64`. Not forced; the share is a
//!   biased estimate of `a` under POSTULATE G when drafts are cut short.
//! - **POSTULATE S (stationarity):** `a` and the step's F do not change over
//!   the horizon the comparison is made for. The holding governor (§3.7.8)
//!   tracks the drift this assumption ignores.
//! - **Lanes are refused.** A lane's rows are defined nowhere (§3.6, S-7
//!   width lossless set `{0}`); a draft with `lanes > 0` has no `E[N]` here.
//! - **The default loses only when the measured cost of a verify pass is
//!   sublinear in its rows.** `E[N] <= L`, so an option whose F is
//!   `(1 + L)` times the default's never wins (PROVED in §3.6).

use crate::ir::regulator::{
    FreeEnergyTerms, PlanAction, PlanCost, Weights, MAX_DRAFTS, MAX_OPTIONS,
};
use om_fixed::cordic::mul;
use om_ir::q32::Q32_31;
use om_ir::OmError;
use std::fmt;

/// Why a benefit was not computed. Each variant names the cause and value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenefitRefusal {
    /// The acceptance is outside [0, 1].
    AcceptanceOutOfRange { raw: i64 },
    /// The draft is longer than `MAX_DRAFTS`.
    DraftTooLong { draft_len: u8 },
    /// A draft on lanes: a lane's rows are not defined.
    LanesUndefined { option: usize, lanes: u8 },
    /// An option of another decision point than speculation.
    NotSpeculation { option: usize },
    /// An expected accepted count outside `[0, MAX_DRAFTS]`.
    ExpectedOutOfRange { raw: i64 },
    /// No option, or more than `MAX_OPTIONS`, or the default past the end.
    BadCount { options: usize, default: usize },
    /// The stream has no acceptance level yet: not looked is not zero.
    NoAcceptanceEstimate,
    /// The objective's information gain is null. Not scored as zero.
    InformationGainNull,
    /// A draft needs the holding governor's acceptance, and none was given.
    AcceptanceNull,
    /// `I` is below zero. Information gain is a mutual information and is
    /// not negative; a negative value is refused, not clamped.
    InformationGainNegative { raw: i64 },
    /// `β` is below zero, which would reward cost (POSTULATE C needs `β ≥ 0`).
    BetaNegative { raw: i64 },
    /// Mode Off computes nothing.
    ModeOff,
    /// A sum left its range.
    Overflow { what: &'static str },
    /// A refusal of F itself or of the regulator's state, passed through.
    Refused(OmError),
}

impl fmt::Display for BenefitRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = "regulator.benefit";
        match self {
            Self::AcceptanceOutOfRange { raw } => {
                write!(f, "{s}: the acceptance is outside [0, 1] (raw={raw})")
            }
            Self::DraftTooLong { draft_len } => write!(
                f,
                "{s}: the draft is longer than {MAX_DRAFTS} (draft_len={draft_len})"
            ),
            Self::LanesUndefined { option, lanes } => write!(
                f,
                "{s}: a lane's rows are not defined (option={option}, lanes={lanes})"
            ),
            Self::NotSpeculation { option } => {
                write!(f, "{s}: the option is not a speculation (option={option})")
            }
            Self::ExpectedOutOfRange { raw } => write!(
                f,
                "{s}: the expected accepted count is outside [0, {MAX_DRAFTS}] (raw={raw})"
            ),
            Self::BadCount { options, default } => write!(
                f,
                "{s}: the options are not 1 to {MAX_OPTIONS} with the default inside \
                 (options={options}, default={default})"
            ),
            Self::NoAcceptanceEstimate => {
                write!(f, "{s}: the stream has no acceptance level yet")
            }
            Self::InformationGainNull => {
                write!(f, "{s}: information gain is null")
            }
            Self::AcceptanceNull => {
                write!(f, "{s}: acceptance is null")
            }
            Self::InformationGainNegative { raw } => {
                write!(f, "{s}: information gain is negative (raw={raw})")
            }
            Self::BetaNegative { raw } => write!(f, "{s}: beta is negative (raw={raw})"),
            Self::ModeOff => write!(f, "{s}: mode Off computes nothing"),
            Self::Overflow { what } => write!(f, "{s}: {what} overflows"),
            Self::Refused(e) => write!(f, "{s}: {e}"),
        }
    }
}

impl From<BenefitRefusal> for OmError {
    fn from(r: BenefitRefusal) -> OmError {
        match r {
            BenefitRefusal::Refused(e) => e,
            other => OmError::Refused(other.to_string()),
        }
    }
}

/// `E[N] = a + a^2 + ... + a^L` in Q32.31 (POSTULATE G). Each power is the
/// floored product of the one before and `a`.
pub fn expected_accepted(a: Q32_31, draft_len: u8) -> Result<Q32_31, BenefitRefusal> {
    if a.0 < 0 || a.0 > Q32_31::ONE.0 {
        return Err(BenefitRefusal::AcceptanceOutOfRange { raw: a.0 });
    }
    if draft_len > MAX_DRAFTS {
        return Err(BenefitRefusal::DraftTooLong { draft_len });
    }
    let mut sum: i64 = 0;
    let mut power = a;
    for _ in 0..draft_len {
        sum = sum.checked_add(power.0).ok_or(BenefitRefusal::Overflow {
            what: "the expected accepted count",
        })?;
        power = mul(power, a);
    }
    Ok(Q32_31(sum))
}

/// F per emitted token, `floor(F * 2^31 / (2^31 + E[N]))`.
/// A negative F is a value, not a refusal: with `−I` in the objective, `g`
/// can be negative (packet J-10a). Overflow is still a refusal.
pub fn per_token(f_total: i64, expected: Q32_31) -> Result<i64, BenefitRefusal> {
    let max = i64::from(MAX_DRAFTS) * Q32_31::ONE.0;
    if expected.0 < 0 || expected.0 > max {
        return Err(BenefitRefusal::ExpectedOutOfRange { raw: expected.0 });
    }
    let g = i128::from(Q32_31::ONE.0) + i128::from(expected.0);
    // Floor, as documented: `/` truncates toward zero, which differs for the
    // negative F that J-10a admits. `g > 0`, so `div_euclid` is the floor.
    let q = (i128::from(f_total) << 31).div_euclid(g);
    i64::try_from(q).map_err(|_| BenefitRefusal::Overflow {
        what: "F per token",
    })
}

/// `g = (β·c̄ − I) / (1 + E[N])` as an unreduced signed rational
/// (packet J-10a, §3.6.2 (5)).
///
/// `c̄` counts rows, microseconds and pages. It does not add the tokens the
/// step emits. `I` null is refused. `E[N]` is the option's own
/// `expected_accepted` when it carries one (the posterior of the caller's
/// belief, packet J-10f); otherwise the plug-in from `acceptance`, and a
/// draft of length at least 1 refuses a null level. `β` is the caller's value, with no default.
pub fn objective(
    weights: &Weights,
    beta: Q32_31,
    action: PlanAction,
    cost: &PlanCost,
    acceptance: Option<Q32_31>,
) -> Result<FreeEnergyTerms, BenefitRefusal> {
    let draft_len = match action {
        PlanAction::Speculate { draft_len, lanes } => {
            if lanes > 0 {
                return Err(BenefitRefusal::LanesUndefined { option: 0, lanes });
            }
            draft_len
        }
        _ => 0,
    };
    let info = cost.info_gain.ok_or(BenefitRefusal::InformationGainNull)?;
    if info.0 < 0 {
        return Err(BenefitRefusal::InformationGainNegative { raw: info.0 });
    }
    if beta.0 < 0 {
        return Err(BenefitRefusal::BetaNegative { raw: beta.0 });
    }
    // Packet J-10f: the caller's posterior `E[N] = Σ E[a^i]` when the option
    // carries it (checked against the draft length by `PlanOption::new`);
    // otherwise the plug-in `Σ â^i` from the decision's level.
    let expected = match cost.expected_accepted {
        Some(e) => e,
        None => {
            let level = if draft_len == 0 {
                Q32_31::ZERO
            } else {
                acceptance.ok_or(BenefitRefusal::AcceptanceNull)?
            };
            expected_accepted(level, draft_len)?
        }
    };
    let part = |w: Q32_31, n: u64| -> Result<i128, BenefitRefusal> {
        let n = i128::from(n);
        i128::from(w.0)
            .checked_mul(n)
            .ok_or(BenefitRefusal::Overflow {
                what: "a weighted cost",
            })
    };
    let rows = part(weights.per_token(), cost.expected_tokens)?;
    let micros = part(weights.per_micro(), cost.expected_micros)?;
    let pages = part(weights.per_page(), u64::from(cost.pages))?;
    let cost_raw = rows
        .checked_add(micros)
        .and_then(|s| s.checked_add(pages))
        .ok_or(BenefitRefusal::Overflow { what: "the cost" })?;
    let cost_i =
        i64::try_from(cost_raw).map_err(|_| BenefitRefusal::Overflow { what: "the cost" })?;
    let beta_c = i128::from(beta.0)
        .checked_mul(cost_raw)
        .ok_or(BenefitRefusal::Overflow {
            what: "beta times cost",
        })?;
    let i_scaled = i128::from(info.0)
        .checked_shl(31)
        .ok_or(BenefitRefusal::Overflow {
            what: "the information gain",
        })?;
    let numer = beta_c
        .checked_sub(i_scaled)
        .ok_or(BenefitRefusal::Overflow { what: "g" })?;
    let denom = i128::from(Q32_31::ONE.0)
        .checked_mul(i128::from(Q32_31::ONE.0) + i128::from(expected.0))
        .ok_or(BenefitRefusal::Overflow {
            what: "the denominator of g",
        })?;
    Ok(FreeEnergyTerms {
        surprise: 0,
        tokens: 0,
        micros: 0,
        pages: 0,
        total: 0,
        cost: cost_i,
        info_gain: info.0,
        numer,
        denom,
    })
}

/// The benefit `B = F - F_tok`. Zero when `E[N] = 0`.
pub fn benefit(f_total: i64, expected: Q32_31) -> Result<i64, BenefitRefusal> {
    let t = per_token(f_total, expected)?;
    f_total.checked_sub(t).ok_or(BenefitRefusal::Overflow {
        what: "the benefit",
    })
}

/// One option to score: its action and cost, the acceptance of the source
/// that drafts it, and whether the throttle admits it. There is no source
/// field: the term cannot see where a draft comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scored {
    pub action: PlanAction,
    pub cost: PlanCost,
    pub acceptance: Q32_31,
    pub admissible: bool,
}

/// The Shadow report: F, the benefit and F per token of each option, the
/// least-F-per-token admissible option (ties to the lowest index) and every
/// admissible option at that least value. Fixed arrays, no allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftScores {
    len: u8,
    default: u8,
    f: [i64; MAX_OPTIONS],
    benefit: [i64; MAX_OPTIONS],
    per_token: [i64; MAX_OPTIONS],
    admissible: [bool; MAX_OPTIONS],
    proposed: Option<u8>,
}

impl DraftScores {
    pub fn len(&self) -> usize {
        usize::from(self.len)
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn default_index(&self) -> usize {
        usize::from(self.default)
    }
    /// F, the benefit and F per token, in option order, raw Q32.31.
    pub fn f(&self) -> &[i64] {
        &self.f[..self.len()]
    }
    pub fn benefit(&self) -> &[i64] {
        &self.benefit[..self.len()]
    }
    pub fn per_token(&self) -> &[i64] {
        &self.per_token[..self.len()]
    }
    /// The option Shadow would propose. `None` when none is admissible.
    pub fn proposed(&self) -> Option<usize> {
        self.proposed.map(usize::from)
    }
    /// Whether the proposal is an option other than the default.
    pub fn default_loses(&self) -> bool {
        self.proposed.is_some_and(|p| p != self.default)
    }
    /// Bit `i` set when option `i` is admissible and at the least F per
    /// token: the options pruning on F keeps.
    pub fn survivors(&self) -> u32 {
        let Some(p) = self.proposed else { return 0 };
        let least = self.per_token[usize::from(p)];
        (0..self.len()).fold(0, |m, i| {
            if self.admissible[i] && self.per_token[i] == least {
                m | (1 << i)
            } else {
                m
            }
        })
    }
}

/// Scores speculation options by F per emitted token. `default` is the
/// caller's default index; it is reported, never chosen over the least.
pub fn score(
    weights: &Weights,
    items: &[Scored],
    default: usize,
) -> Result<DraftScores, BenefitRefusal> {
    if items.is_empty() || items.len() > MAX_OPTIONS || default >= items.len() {
        return Err(BenefitRefusal::BadCount {
            options: items.len(),
            default,
        });
    }
    let mut out = DraftScores {
        len: items.len() as u8,
        default: default as u8,
        f: [0; MAX_OPTIONS],
        benefit: [0; MAX_OPTIONS],
        per_token: [0; MAX_OPTIONS],
        admissible: [false; MAX_OPTIONS],
        proposed: None,
    };
    for (i, it) in items.iter().enumerate() {
        let PlanAction::Speculate { draft_len, lanes } = it.action else {
            return Err(BenefitRefusal::NotSpeculation { option: i });
        };
        if lanes > 0 {
            return Err(BenefitRefusal::LanesUndefined { option: i, lanes });
        }
        let f = crate::free_energy::terms_of(weights, &it.cost)
            .map_err(BenefitRefusal::Refused)?
            .total;
        let e = expected_accepted(it.acceptance, draft_len)?;
        out.f[i] = f;
        out.per_token[i] = per_token(f, e)?;
        out.benefit[i] = benefit(f, e)?;
        out.admissible[i] = it.admissible;
        let better = match out.proposed {
            None => true,
            Some(p) => out.per_token[i] < out.per_token[usize::from(p)],
        };
        if it.admissible && better {
            out.proposed = Some(i as u8);
        }
    }
    Ok(out)
}
