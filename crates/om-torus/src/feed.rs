//! The ledger's feed from a regulator receipt (packets P7-01, K-2).
//!
//! Provenance: written in this repository (packets P7-01 and K-2, ONE_MIND.md
//! §3.7.1). No source file is carried.
//!
//! This is where the ledger reads the receipt's surprise field
//! ([`crate::flux`] reads the same field for the clock). The gain of one
//! committed outcome is `p' / p`, computed with [`om_fixed::cordic::div`].
//! A receipt that names no probability ([`Surprise::None`], for any of its
//! three reasons) multiplies nothing into the ledger: the balance stays as
//! the last ratio left it, the step is counted, and the reason is kept in
//! the feed's receipt (§3.7.1, K-2). An old receipt that has no field is
//! refused by name and is not read as zero.

use om_fixed::cordic::div;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_ir::OmError;

use crate::ledger::{LedgerQ, Refuse};

/// `p' / p` when the receipt carries both, `None` when it names a step with
/// no probability, and a refusal when the field is absent.
pub fn gain(surprise: Surprise) -> Result<Option<Q32_31>, OmError> {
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

/// One `LedgerQ::step(p' / p)` on a bare ledger, uncounted. `Ok(false)`
/// leaves the balance as it was: the receipt named a step with no
/// probability. [`step`] is the counted form with a receipt.
pub fn apply(ledger: &mut LedgerQ, surprise: Surprise) -> Result<bool, OmError> {
    Ok(stepped(ledger, surprise)?.is_some())
}

/// [`apply`], handing back the ratio it stepped by.
fn stepped(ledger: &mut LedgerQ, surprise: Surprise) -> Result<Option<Q32_31>, OmError> {
    let Some(ratio) = gain(surprise)? else {
        return Ok(None);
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
    Ok(Some(ratio))
}

/// What one counted step did to the ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Taken {
    /// `LedgerQ::step(p' / p)` with this ratio.
    Ratio(Q32_31),
    /// No multiplication. The reason the receipt gave is kept.
    Held(NoSurprise),
}

/// The feed's receipt of one committed outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FeedReceipt {
    /// 1 for the first step the feed counted.
    pub index: u64,
    pub taken: Taken,
    /// The ledger's raw amplitude after the step.
    pub raw: Q32_31,
    pub crossings: u64,
}

/// A ledger with a step count: every committed outcome is one step, whether
/// or not it carried a ratio.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Feed {
    ledger: LedgerQ,
    steps: u64,
}

impl Feed {
    pub fn new(ledger: LedgerQ) -> Self {
        Self { ledger, steps: 0 }
    }

    pub fn ledger(&self) -> &LedgerQ {
        &self.ledger
    }

    /// Steps counted, held ones included.
    pub fn steps(&self) -> u64 {
        self.steps
    }
}

/// One committed outcome. A ratio steps the ledger by `p' / p`. Each of the
/// three [`NoSurprise`] reasons (first observation, scale zero, out of
/// range) multiplies nothing, leaves the balance and crossing count as they
/// were, and is counted with its reason in the receipt. An absent field, a
/// zero probability or a ledger refusal is refused by name, and then the
/// feed, its count included, is the one before the call.
pub fn step(feed: &mut Feed, surprise: Surprise) -> Result<FeedReceipt, OmError> {
    let index = feed.steps.checked_add(1).ok_or_else(|| {
        OmError::Refused(format!(
            "regulator.feed: the step count is full (steps={})",
            feed.steps
        ))
    })?;
    let taken = match surprise {
        Surprise::None(reason) => Taken::Held(reason),
        other => {
            let mut ledger = feed.ledger;
            let ratio = stepped(&mut ledger, other)?.ok_or_else(|| {
                OmError::Refused("regulator.feed: a ratio step carried no ratio".into())
            })?;
            feed.ledger = ledger;
            Taken::Ratio(ratio)
        }
    };
    feed.steps = index;
    Ok(FeedReceipt {
        index,
        taken,
        raw: feed.ledger.raw(),
        crossings: feed.ledger.crossings(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ratio(before: f64, after: f64) -> Surprise {
        Surprise::Ratio {
            before: om_fixed::cordic::from_f64(before),
            after: om_fixed::cordic::from_f64(after),
        }
    }

    /// A feed that has taken one ratio, so the balance is not its start.
    fn fed() -> (Feed, FeedReceipt) {
        let mut f = Feed::new(LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap());
        let r = step(&mut f, ratio(0.25, 0.5)).unwrap();
        assert_eq!(r.taken, Taken::Ratio(om_fixed::cordic::from_f64(2.0)));
        assert_ne!(r.raw, LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap().raw());
        (f, r)
    }

    fn holds(reason: NoSurprise) {
        let (mut f, last) = fed();
        let r = step(&mut f, Surprise::None(reason)).unwrap();
        assert_eq!(r.taken, Taken::Held(reason));
        assert_eq!(r.index, 2);
        assert_eq!(f.steps(), 2);
        assert_eq!(r.raw, last.raw);
        assert_eq!(f.ledger().raw(), last.raw);
        assert_eq!(r.crossings, last.crossings);
    }

    #[test]
    fn the_first_observation_is_counted_and_multiplies_nothing() {
        holds(NoSurprise::First);
    }

    #[test]
    fn a_zero_scale_is_counted_and_multiplies_nothing() {
        holds(NoSurprise::ScaleZero);
    }

    #[test]
    fn out_of_range_is_counted_and_multiplies_nothing() {
        holds(NoSurprise::OutOfRange);
    }

    #[test]
    fn a_ratio_step_is_counted_and_equals_the_bare_ledger_step() {
        let mut bare = LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap();
        assert!(apply(&mut bare, ratio(0.25, 0.5)).unwrap());
        let (f, r) = fed();
        assert_eq!(f.steps(), 1);
        assert_eq!(r.index, 1);
        assert_eq!(f.ledger().raw(), bare.raw());
    }

    #[test]
    fn a_refused_step_is_not_counted_and_leaves_the_feed() {
        let (mut f, _) = fed();
        let before = f;
        let err = step(&mut f, Surprise::Absent).unwrap_err();
        assert!(err.to_string().contains("no surprise field"));
        let err = step(&mut f, ratio(0.0, 0.5)).unwrap_err();
        assert!(err.to_string().contains("p_raw=0"));
        assert_eq!(f, before);
    }

    #[test]
    fn a_stream_of_held_steps_advances_every_step_and_keeps_the_balance() {
        let (mut f, last) = fed();
        let reasons = [
            NoSurprise::First,
            NoSurprise::ScaleZero,
            NoSurprise::OutOfRange,
        ];
        for i in 0..200u64 {
            let reason = reasons[(i % 3) as usize];
            let r = step(&mut f, Surprise::None(reason)).unwrap();
            assert_eq!(r.index, i + 2);
            assert_eq!(r.taken, Taken::Held(reason));
            assert_eq!(r.raw, last.raw);
        }
        assert_eq!(f.steps(), 201);
    }
}
