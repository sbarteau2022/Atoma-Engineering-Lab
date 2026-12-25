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

use crate::ir::regulator::{FreeEnergyTerms, OptionTerms, PlanCost, Weights};
use crate::select::{self, Candidate, Request, SelectRefusal};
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

/// `|x|·|y|` as a 256-bit magnitude `(hi, lo)`, exact.
fn mul_u256(x: u128, y: u128) -> (u128, u128) {
    let mask = u128::from(u64::MAX);
    let (x0, x1) = (x & mask, x >> 64);
    let (y0, y1) = (y & mask, y >> 64);
    let p00 = x0 * y0;
    let p01 = x0 * y1;
    let p10 = x1 * y0;
    let p11 = x1 * y1;
    let mid = (p00 >> 64) + (p01 & mask) + (p10 & mask);
    let lo = (p00 & mask) | (mid << 64);
    let hi = p11 + (p01 >> 64) + (p10 >> 64) + (mid >> 64);
    (hi, lo)
}

/// `a·b < c·d` exactly, for `b > 0` and `d > 0`. No rounding, no overflow.
fn wide_lt(a: i128, b: i128, c: i128, d: i128) -> bool {
    let left = mul_u256(a.unsigned_abs(), b.unsigned_abs());
    let right = mul_u256(c.unsigned_abs(), d.unsigned_abs());
    match (a < 0, c < 0) {
        (true, false) => left != (0, 0) || right != (0, 0),
        (false, true) => false,
        (false, false) => left < right,
        (true, true) => left > right,
    }
}

/// The admissible option with the least `g`, ties to the lowest index; `None`
/// when no option is admissible. `Regulator::decide` calls it for a decision
/// that carries `β`. Every admissible term must be an objective rational
/// (version 2 or later): a version-1 term is refused, and so is a denominator
/// that is not positive when two terms are compared. The comparison is exact
/// in 256 bits.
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
                if t.terms.denom <= 0 || terms[b].terms.denom <= 0 {
                    return Err(OmError::Refused(format!(
                        "regulator.free_energy: g has a denominator that is not positive (option={i})"
                    )));
                }
                // g_i < g_b  ⇔  numer_i · denom_b < numer_b · denom_i, both
                // denominators positive. The products are formed exactly in
                // 256 bits: β·c̄ is already at 2^62 and the denominators at
                // 2^62, so an i128 product overflows on any real cost.
                wide_lt(
                    t.terms.numer,
                    terms[b].terms.denom,
                    terms[b].terms.numer,
                    t.terms.denom,
                )
            }
        };
        if replace {
            best = Some(i);
        }
    }
    Ok(best)
}

/// The admissible option with the least F. Ties break to the lowest index.
/// `None` when no option is admissible.
///
/// This is what `Regulator::decide` calls for a version-1 decision (no `β`).
/// Its options carry no cost bound, information gain or quality, so it keeps
/// the lowest index and every receipt already recorded verifies unchanged;
/// [`argmin_bounded`] is the tie-break of §3.7.7 for a caller that holds those
/// bounds.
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

#[cfg(test)]
mod wide_tests {
    use super::wide_lt;

    #[test]
    fn the_wide_compare_is_exact_where_i128_overflows() {
        let big = 1i128 << 110;
        // big·(2^62 + 1) < (big + 1)·2^62 is false: left exceeds right by big − 2^62.
        assert!(!wide_lt(big, (1 << 62) + 1, big + 1, 1 << 62));
        assert!(wide_lt(big + 1, 1 << 62, big, (1 << 62) + 1));
        assert!(wide_lt(-big, 1 << 62, big, 1 << 62));
        assert!(!wide_lt(big, 1 << 62, -big, 1 << 62));
        assert!(wide_lt(-big, 1 << 62, -(big - 1), 1 << 62));
        assert!(!wide_lt(0, 5, 0, 7));
        // Equal products are not less, at every sign (ties go to the lowest
        // index in argmin_g; night review 2026-12-22).
        assert!(!wide_lt(big, 1 << 62, big, 1 << 62));
        assert!(!wide_lt(-big, 1 << 62, -big, 1 << 62));
        assert!(!wide_lt(-big, 1 << 62, -(big * 2), 1 << 61));
        assert!(wide_lt(-1, 5, 0, 7));
        assert!(!wide_lt(0, 5, -1, 7));
        // Against i128 where it fits.
        for (a, b, c, d) in [(3i128, 7i128, 5i128, 4i128), (-3, 7, -5, 4), (9, 2, -9, 2)] {
            assert_eq!(wide_lt(a, b, c, d), a * b < c * d);
        }
    }
}
