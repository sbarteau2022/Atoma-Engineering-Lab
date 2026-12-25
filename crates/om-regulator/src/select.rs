//! Provenance: ours, written from the text of the bounded resource policy,
//! `evidence/intake/owner-papers/ACTIVE-INFERENCE-RESOURCE-POLICY-DESIGN.md`
//! (preregistered 2026-11-02), as ONE_MIND.md §3.7.7 takes it (packet J-7).
//! No code was ported; the paper's figures decide nothing here.
//!
//! The bounded selector. One call declares one [`ResourceUnit`], a remaining
//! allocation and a quality floor. Each [`Candidate`] carries a stable id, an
//! upper-bound cost in a unit, an information-gain estimate, a lower-bound
//! quality and whether it is reversible. The rule:
//!
//! 1. Refuse the call when an input breaks a stated range: a candidate in
//!    another unit, a cost or budget below zero, a quality, information gain
//!    or floor outside [0, 1], two candidates with one id
//!    ([`SelectRefusal`]).
//! 2. Filter to the admissible set: quality lower bound at or above the
//!    floor, cost within the remaining allocation, reversible when the
//!    request asks for it.
//! 3. Take the least [`SelectKey`], the lexicographic tuple
//!    `(cost, -information_gain, -quality_lower_bound, id)` in raw Q32.31
//!    integers. Ids are unique, so keys are unique and the least is one
//!    candidate: the rule is total and replays.
//! 4. An empty admissible set is the typed refusal
//!    [`SelectRefusal::EmptyAdmissible`], never a raised budget, an invented
//!    quality or a model call.
//!
//! No float enters selection: every comparison is on `i64` raw values.
//!
//! # Stated limits
//!
//! - **The bounds are the caller's.** This module cannot tell a calibrated
//!   bound from an invented one. The rule is a live controller only when the
//!   bounds come from receipted calibration, the executor meters the same
//!   unit and an overrun cancels the work (§3.7.7, J-4); none of that is here.
//! - **The regulator's options do not carry these fields yet.**
//!   [`crate::free_energy::argmin`], which `Regulator::decide` calls for a
//!   version-1 decision, still breaks a tie in F by the lowest index, so every receipt already recorded
//!   verifies unchanged. [`crate::free_energy::argmin_bounded`] is the least-F
//!   choice with this selector as its tie-break, for a caller that holds the
//!   bounds of each option.

use om_ir::q32::Q32_31;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::fmt;

/// The one resource a call is denominated in: the cost denominations of a
/// regulator option (`crate::ir::regulator::PlanCost`). Two units are never
/// compared or added.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceUnit {
    Tokens,
    Micros,
    Pages,
}

/// The stable id of a candidate. The last key of the order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CandidateId(pub u64);

impl fmt::Display for CandidateId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// One candidate, with the caller's bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub id: CandidateId,
    /// The unit `cost` is in. Must equal the request's.
    pub unit: ResourceUnit,
    /// Upper bound of the cost, Q32.31, not negative.
    pub cost: Q32_31,
    /// Information-gain estimate, Q32.31, in [0, 1].
    pub information_gain: Q32_31,
    /// Lower bound of the judged quality, Q32.31, in [0, 1].
    pub quality_lower_bound: Q32_31,
    pub reversible: bool,
}

/// What one call allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub unit: ResourceUnit,
    /// Remaining allocation in `unit`, Q32.31, not negative.
    pub remaining: Q32_31,
    /// Quality floor, Q32.31, in [0, 1].
    pub quality_floor: Q32_31,
    pub require_reversible: bool,
}

/// The key a candidate is ordered by. The derived order is lexicographic in
/// field order, which is the order of the rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct SelectKey {
    pub cost: i64,
    pub neg_information_gain: i64,
    pub neg_quality_lower_bound: i64,
    pub id: CandidateId,
}

/// A field whose negation does not fit in Q32.31.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyField {
    InformationGain,
    QualityLowerBound,
}

/// Why a selection was refused. Each variant names the cause and the value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectRefusal {
    /// No candidate is admissible. The counts say how many were offered and
    /// how many each filter removed (a candidate can fail more than one).
    EmptyAdmissible {
        candidates: usize,
        throttled: usize,
        below_floor: usize,
        over_budget: usize,
        irreversible: usize,
    },
    /// A candidate is denominated in another unit than the request.
    WrongUnit {
        id: CandidateId,
        expected: ResourceUnit,
        found: ResourceUnit,
    },
    /// A candidate's cost bound is below zero.
    NegativeCost { id: CandidateId, raw: i64 },
    /// A candidate's quality lower bound is outside [0, 1].
    QualityOutOfRange { id: CandidateId, raw: i64 },
    /// A candidate's information gain is outside [0, 1].
    InformationGainOutOfRange { id: CandidateId, raw: i64 },
    /// Two candidates share an id.
    DuplicateId { id: CandidateId },
    /// The remaining allocation is below zero.
    NegativeBudget { raw: i64 },
    /// The quality floor is outside [0, 1].
    FloorOutOfRange { raw: i64 },
    /// A key field cannot be negated inside i64.
    Overflow { id: CandidateId, field: KeyField },
    /// The bounds do not describe the options one to one.
    CountMismatch { options: usize, candidates: usize },
}

impl fmt::Display for SelectRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let site = "regulator.select";
        match *self {
            SelectRefusal::EmptyAdmissible {
                candidates,
                throttled,
                below_floor,
                over_budget,
                irreversible,
            } => write!(
                f,
                "{site}: no candidate is admissible (candidates={candidates}, \
                 throttled={throttled}, below_floor={below_floor}, \
                 over_budget={over_budget}, irreversible={irreversible})"
            ),
            SelectRefusal::WrongUnit {
                id,
                expected,
                found,
            } => write!(
                f,
                "{site}: a candidate is in another unit (id={id}, \
                 expected={expected:?}, found={found:?})"
            ),
            SelectRefusal::NegativeCost { id, raw } => {
                write!(f, "{site}: a cost bound is negative (id={id}, raw={raw})")
            }
            SelectRefusal::QualityOutOfRange { id, raw } => write!(
                f,
                "{site}: a quality lower bound is outside [0, 1] (id={id}, raw={raw})"
            ),
            SelectRefusal::InformationGainOutOfRange { id, raw } => write!(
                f,
                "{site}: an information gain is outside [0, 1] (id={id}, raw={raw})"
            ),
            SelectRefusal::DuplicateId { id } => {
                write!(f, "{site}: two candidates share an id (id={id})")
            }
            SelectRefusal::NegativeBudget { raw } => {
                write!(
                    f,
                    "{site}: the remaining allocation is negative (raw={raw})"
                )
            }
            SelectRefusal::FloorOutOfRange { raw } => {
                write!(f, "{site}: the quality floor is outside [0, 1] (raw={raw})")
            }
            SelectRefusal::Overflow { id, field } => write!(
                f,
                "{site}: a key field does not negate inside i64 (id={id}, field={field:?})"
            ),
            SelectRefusal::CountMismatch {
                options,
                candidates,
            } => write!(
                f,
                "{site}: the bounds do not match the options one to one \
                 (options={options}, candidates={candidates})"
            ),
        }
    }
}

impl From<SelectRefusal> for OmError {
    fn from(r: SelectRefusal) -> OmError {
        OmError::Refused(r.to_string())
    }
}

fn in_unit_interval(q: Q32_31) -> bool {
    q.0 >= 0 && q.0 <= Q32_31::ONE.0
}

/// Checks the request and every candidate against the stated ranges, in
/// order: the request, then each candidate in slice order (unit, cost,
/// information gain, quality, id). The first break is the refusal.
pub fn validate(request: &Request, candidates: &[Candidate]) -> Result<(), SelectRefusal> {
    if request.remaining.0 < 0 {
        return Err(SelectRefusal::NegativeBudget {
            raw: request.remaining.0,
        });
    }
    if !in_unit_interval(request.quality_floor) {
        return Err(SelectRefusal::FloorOutOfRange {
            raw: request.quality_floor.0,
        });
    }
    let mut seen = BTreeSet::new();
    for c in candidates {
        if c.unit != request.unit {
            return Err(SelectRefusal::WrongUnit {
                id: c.id,
                expected: request.unit,
                found: c.unit,
            });
        }
        if c.cost.0 < 0 {
            return Err(SelectRefusal::NegativeCost {
                id: c.id,
                raw: c.cost.0,
            });
        }
        if !in_unit_interval(c.information_gain) {
            return Err(SelectRefusal::InformationGainOutOfRange {
                id: c.id,
                raw: c.information_gain.0,
            });
        }
        if !in_unit_interval(c.quality_lower_bound) {
            return Err(SelectRefusal::QualityOutOfRange {
                id: c.id,
                raw: c.quality_lower_bound.0,
            });
        }
        if !seen.insert(c.id) {
            return Err(SelectRefusal::DuplicateId { id: c.id });
        }
    }
    Ok(())
}

/// Why one candidate is outside the admissible set, by filter.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Misses {
    below_floor: bool,
    over_budget: bool,
    irreversible: bool,
}

impl Misses {
    fn of(request: &Request, c: &Candidate) -> Misses {
        Misses {
            below_floor: c.quality_lower_bound.0 < request.quality_floor.0,
            over_budget: c.cost.0 > request.remaining.0,
            irreversible: request.require_reversible && !c.reversible,
        }
    }
    fn none(self) -> bool {
        !(self.below_floor || self.over_budget || self.irreversible)
    }
}

/// Whether a candidate passes the three filters and is in the request's
/// unit. Read on validated input; it does not refuse.
pub fn admissible(request: &Request, c: &Candidate) -> bool {
    c.unit == request.unit && Misses::of(request, c).none()
}

/// The key of one candidate. Refuses a field whose negation leaves i64 (only
/// `i64::MIN`); [`validate`] already refuses every such value as out of range.
pub fn key(c: &Candidate) -> Result<SelectKey, SelectRefusal> {
    let neg = |q: Q32_31, field| {
        q.0.checked_neg()
            .ok_or(SelectRefusal::Overflow { id: c.id, field })
    };
    Ok(SelectKey {
        cost: c.cost.0,
        neg_information_gain: neg(c.information_gain, KeyField::InformationGain)?,
        neg_quality_lower_bound: neg(c.quality_lower_bound, KeyField::QualityLowerBound)?,
        id: c.id,
    })
}

/// The empty-set refusal for `candidates`, with the filter counts.
/// `throttled` counts the candidates an outer rule removed before these
/// filters.
pub(crate) fn empty(
    request: &Request,
    candidates: &[Candidate],
    throttled: usize,
) -> SelectRefusal {
    let mut below_floor = 0;
    let mut over_budget = 0;
    let mut irreversible = 0;
    for c in candidates {
        let m = Misses::of(request, c);
        below_floor += usize::from(m.below_floor);
        over_budget += usize::from(m.over_budget);
        irreversible += usize::from(m.irreversible);
    }
    SelectRefusal::EmptyAdmissible {
        candidates: candidates.len(),
        throttled,
        below_floor,
        over_budget,
        irreversible,
    }
}

/// The index of the least key among the candidates `eligible` accepts, or
/// `None` when it accepts none. Read on validated input.
pub(crate) fn least_by_key(
    candidates: &[Candidate],
    mut eligible: impl FnMut(usize) -> bool,
) -> Result<Option<usize>, SelectRefusal> {
    let mut best: Option<(SelectKey, usize)> = None;
    for (i, c) in candidates.iter().enumerate() {
        if !eligible(i) {
            continue;
        }
        let k = key(c)?;
        match best {
            Some((b, _)) if b <= k => {}
            _ => best = Some((k, i)),
        }
    }
    Ok(best.map(|(_, i)| i))
}

/// The bounded selector: validate, filter, take the least key. Returns the
/// index into `candidates` of the one selected.
pub fn select(request: &Request, candidates: &[Candidate]) -> Result<usize, SelectRefusal> {
    validate(request, candidates)?;
    least_by_key(candidates, |i| admissible(request, &candidates[i]))?
        .ok_or_else(|| empty(request, candidates, 0))
}
