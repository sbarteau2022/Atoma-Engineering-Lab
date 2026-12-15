//! Free energy F of one plan option and the choice among options.
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.6). The
//! source (record IR-C-REG-01, audit `evidence/intake/regulator/AUDIT.txt`)
//! had no receipts, verdict, F, modes, replay or drift types; the conviction
//! law it does have is carried in `law.rs`, `fixed.rs`, `observe.rs` and
//! `operator.rs`. No source file is carried.
//!
//! F is expected surprise plus expected cost (Question Q18, the assumed
//! ruling), in Q32.31 raw units, in integer arithmetic only:
//!
//! ```text
//! surprise = (w.surprise * predicted_error) >> 31        (Q32.31 times Q32.31)
//! tokens   = w.per_token * expected_tokens
//! micros   = w.per_micro * expected_micros
//! pages    = w.per_page  * pages
//! total    = surprise + tokens + micros + pages
//! ```
//!
//! The weights are the policy's [`Weights`], named, versioned and
//! uncalibrated. [`FreeEnergyTerms`] has no kappa field: kappa is state, and
//! acts only as a throttle on the admissible set (`drift.rs`). Every step is
//! checked: an overflow is a refusal naming the term, never a wrap. The costs
//! are the caller's measurements; this crate cannot tell a measured figure
//! from an invented one.

use crate::select::{self, Candidate, Request, SelectRefusal};
use om_ir::regulator::{FreeEnergyTerms, OptionTerms, PlanCost, Weights};
use om_ir::OmError;

fn refuse(term: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!(
        "regulator.free_energy: the {term} term overflows ({detail})"
    ))
}

fn fit(term: &str, v: i128) -> Result<i64, OmError> {
    i64::try_from(v).map_err(|_| refuse(term, format!("value={v}")))
}

/// F of one option, by term.
pub fn terms_of(w: &Weights, cost: &PlanCost) -> Result<FreeEnergyTerms, OmError> {
    let surprise = fit(
        "surprise",
        (i128::from(w.surprise().0) * i128::from(cost.predicted_error.0)) >> 31,
    )?;
    let tokens = fit(
        "tokens",
        i128::from(w.per_token().0) * i128::from(cost.expected_tokens),
    )?;
    let micros = fit(
        "micros",
        i128::from(w.per_micro().0) * i128::from(cost.expected_micros),
    )?;
    let pages = fit("pages", i128::from(w.per_page().0) * i128::from(cost.pages))?;
    let total = surprise
        .checked_add(tokens)
        .and_then(|x| x.checked_add(micros))
        .and_then(|x| x.checked_add(pages))
        .ok_or_else(|| refuse("total", "the four terms do not sum inside i64"))?;
    Ok(FreeEnergyTerms {
        surprise,
        tokens,
        micros,
        pages,
        total,
        cost: 0,
        info_gain: 0,
        numer: 0,
        denom: 0,
    })
}

/// The admissible option with the least F. Ties break to the lowest index.
/// `None` when no option is admissible.
///
/// This is what `Regulator::decide` calls. Its options carry no cost bound,
/// information gain or quality, so it keeps the lowest index and every
/// receipt already recorded verifies unchanged; [`argmin_bounded`] is the
/// tie-break of §3.7.7 for a caller that holds those bounds.
/// The admissible option with the least `g`, ties to the lowest index.
/// Every term is a version-2 rational. A product that does not fit is a refusal.
pub fn argmin_g(terms: &[OptionTerms]) -> Result<Option<usize>, OmError> {
    let mut best: Option<usize> = None;
    for (i, t) in terms.iter().enumerate() {
        if !t.admissible {
            continue;
        }
        if !t.terms.is_objective() {
            return Err(OmError::Refused(format!(
                "regulator.free_energy: a version-1 term is in an objective decision (option={i})"
            )));
        }
        let replace = match best {
            None => true,
            Some(b) => {
                let left = t
                    .terms
                    .numer
                    .checked_mul(terms[b].terms.denom)
                    .ok_or_else(|| {
                        OmError::Refused(format!("regulator.free_energy: g overflows (option={i})"))
                    })?;
                let right = terms[b]
                    .terms
                    .numer
                    .checked_mul(t.terms.denom)
                    .ok_or_else(|| {
                        OmError::Refused(format!("regulator.free_energy: g overflows (option={i})"))
                    })?;
                left < right
            }
        };
        if replace {
            best = Some(i);
        }
    }
    Ok(best)
}

/// The admissible option with the least F. Ties break to the lowest index.
/// `None` when no option is admissible. Version-1 decisions only.
pub fn argmin(terms: &[OptionTerms]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, t) in terms.iter().enumerate() {
        if !t.admissible {
            continue;
        }
        match best {
            Some(b) if terms[b].terms.total <= t.terms.total => {}
            _ => best = Some(i),
        }
    }
    best
}

/// The least-F choice with the bounded selector as its tie-break (ONE_MIND.md
/// §3.7.7, packet J-7). `candidates[i]` holds the caller's bounds of option
/// `i`. An option is admissible when the throttle admits it
/// (`terms[i].admissible`) and the selector's filters do; among the
/// admissible options with the least F total, the least
/// `(cost, -information_gain, -quality_lower_bound, id)` is chosen. Returns
/// the option's index.
///
/// Refuses a count mismatch, every range break of [`select::validate`], and
/// an empty admissible set. Integer comparison only.
pub fn argmin_bounded(
    terms: &[OptionTerms],
    request: &Request,
    candidates: &[Candidate],
) -> Result<usize, SelectRefusal> {
    if terms.len() != candidates.len() {
        return Err(SelectRefusal::CountMismatch {
            options: terms.len(),
            candidates: candidates.len(),
        });
    }
    select::validate(request, candidates)?;
    let ok = |i: usize| terms[i].admissible && select::admissible(request, &candidates[i]);
    let least_f = (0..terms.len())
        .filter(|&i| ok(i))
        .map(|i| terms[i].terms.total)
        .min();
    let throttled = terms.iter().filter(|t| !t.admissible).count();
    let Some(least_f) = least_f else {
        return Err(select::empty(request, candidates, throttled));
    };
    // The option that gave `least_f` is eligible, so the `None` arm is not
    // reached; it stays the typed empty-set refusal rather than a panic.
    select::least_by_key(candidates, |i| ok(i) && terms[i].terms.total == least_f)?
        .ok_or_else(|| select::empty(request, candidates, throttled))
}
