//! The ledger's feed from a regulator receipt (packet P7-01).
//!
//! Provenance: written in this repository (packet P7-01, ONE_MIND.md §3.7.1).
//! No source file is carried.
//!
//! This is the only caller of the receipt's surprise field. The gain of one
//! committed outcome is `p' / p`, computed with [`om_fixed::cordic::div`].
//! A receipt that names no probability does not step the ledger. An old
//! receipt that has no field is refused by name and is not read as zero.

use om_fixed::cordic::div;
use om_ir::regulator::Surprise;
use om_ir::OmError;

use crate::ledger::{LedgerQ, Refuse};

/// `p' / p` when the receipt carries both, `None` when it names a step with
/// no probability, and a refusal when the field is absent.
pub fn gain(surprise: Surprise) -> Result<Option<om_ir::regulator::Q32_31>, OmError> {
    match surprise {
        Surprise::Absent => Err(OmError::Refused(
            "regulator.feed: the receipt has no surprise field (event=observe)".into(),
        )),
        Surprise::None(_) => Ok(None),
        Surprise::Ratio { before, after } => {
            if before.0 <= 0 || after.0 <= 0 {
                return Err(OmError::Refused(format!(
                    "regulator.feed: a probability is zero in Q32.31 (p_raw={}, p_prime_raw={})",
                    before.0, after.0
                )));
            }
            let ratio = div(after, before);
            if ratio.0 <= 0 {
                return Err(OmError::Refused(format!(
                    "regulator.feed: the ratio p'/p is zero in Q32.31 (p_raw={}, p_prime_raw={})",
                    before.0, after.0
                )));
            }
            Ok(Some(ratio))
        }
    }
}

/// One `LedgerQ::step(p' / p)`. `Ok(false)` leaves the balance as it was:
/// the receipt named a step with no probability.
pub fn step(ledger: &mut LedgerQ, surprise: Surprise) -> Result<bool, OmError> {
    let Some(ratio) = gain(surprise)? else {
        return Ok(false);
    };
    ledger.step(ratio.to_f64()).map_err(|cause| match cause {
        Refuse::Gain => OmError::Refused(format!(
            "regulator.feed: the ledger refused the gain (ratio_raw={})",
            ratio.0
        )),
        other => OmError::Refused(format!(
            "regulator.feed: the ledger refused the step ({other:?})"
        )),
    })?;
    Ok(true)
}
