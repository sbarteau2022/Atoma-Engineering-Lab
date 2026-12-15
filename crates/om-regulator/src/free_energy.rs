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
    })
}

/// The admissible option with the least F. Ties break to the lowest index.
/// `None` when no option is admissible.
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
