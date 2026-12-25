//! The two directions of the admissible set (Amendment A1.5, gate G-REG-2).
//!
//! Provenance: written in this repository (2026-12-13, ONE_MIND.md §3.6). The
//! source (record IR-C-REG-01, audit `evidence/intake/regulator/AUDIT.txt`)
//! had no receipts, verdict, F, modes, replay or drift types; the conviction
//! law it does have is carried in `law.rs`, `fixed.rs`, `observe.rs` and
//! `operator.rs`. No source file is carried.
//!
//! > "WO-E's leaky drift estimator widens when drift falls (more headroom).
//! > kappa throttles when status is `Strained`. They can never push the same
//! > direction, so they cannot argue."
//!
//! The law is built as types. A [`Throttle`] is an amount removed from the
//! caps and a [`Widening`] an amount given back; neither has a negative
//! form, and [`compose`] is monotone in each: it never rises with a larger
//! throttle and never falls with a larger widening, stays at or below the
//! base (de-risk only, source law L1) and at or above 1 where the base is at
//! least 1 (L2). Kappa produces
//! only a [`Throttle`] ([`Throttle::from_caps`]); the drift estimator
//! produces only a [`Widening`].
//!
//! # The estimator (packet J-10c): `H-REGULATOR-01` is the unmeasured θ
//!
//! The formula is the owner's (Elle `holding.ts` @ `7cd7236`, §3.6.2 (6)).
//! `W` is the throttle κ just removed, and only when ρ̂ is estimated and both
//! valve losses are at most θ. Otherwise `W` is none. That ρ̂ has persisted
//! for three non-null windows is the caller's to hold
//! ([`crate::holding::RhoPersistence`]); the estimator does not count. θ is measured by PR-SPEC-1 and is not in this crate, so a call
//! without θ refuses under [`HoleId::Regulator01`] and the regulator records
//! a widening of zero. The monotonicity law is proven over the type: a
//! widening is never larger than the throttle it gives back.

use crate::holding::RhoEstimate;
use crate::ir::regulator::Caps;
use om_ir::q32::Q32_31;
use om_ir::{HoleId, OmError};

/// An amount removed from the caps: what kappa may do, and all it may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Throttle {
    /// Tokens of draft length taken from the base.
    pub draft: u8,
    /// Verifier lanes taken from the base.
    pub lanes: u8,
}

impl Throttle {
    pub const NONE: Throttle = Throttle { draft: 0, lanes: 0 };

    /// The throttle that takes `base` down to `cap`. A cap above the base is
    /// no throttle (never a negative one).
    pub fn from_caps(base: Caps, cap: Caps) -> Throttle {
        Throttle {
            draft: base.draft.saturating_sub(cap.draft),
            lanes: base.lanes.saturating_sub(cap.lanes),
        }
    }
}

/// An amount given back to the caps: what the drift estimator may do, and all
/// it may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Widening {
    pub draft: u8,
    pub lanes: u8,
}

impl Widening {
    pub const NONE: Widening = Widening { draft: 0, lanes: 0 };

    pub const fn caps(self) -> Caps {
        Caps {
            draft: self.draft,
            lanes: self.lanes,
        }
    }
}

fn axis(base: u8, throttle: u8, widening: u8) -> u8 {
    let floor = base.min(1);
    let raw = i16::from(base) - i16::from(throttle) + i16::from(widening);
    raw.clamp(i16::from(floor), i16::from(base)) as u8
}

/// The caps after the throttle and the widening: `base - throttle + widening`
/// kept in `[min(1, base), base]`.
pub fn compose(base: Caps, throttle: Throttle, widening: Widening) -> Caps {
    Caps {
        draft: axis(base.draft, throttle.draft, widening.draft),
        lanes: axis(base.lanes, throttle.lanes, widening.lanes),
    }
}

/// What [`DriftEstimator::estimate`] reads when θ has been supplied.
/// Every field is required. A null ρ̂ is [`RhoEstimate::NotYetEstimable`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriftReading {
    pub rho: RhoEstimate,
    pub slow_loss: Q32_31,
    pub fast_loss: Q32_31,
    pub throttle: Throttle,
}

/// The drift estimator of Amendment A1.5, with the formula of packet J-10c.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriftEstimator;

impl DriftEstimator {
    /// `W = Throttle_κ` when ρ̂ is [`RhoEstimate::Estimated`] and both losses
    /// are `≤ theta`. Otherwise `W` is [`Widening::NONE`]. `theta == None`
    /// refuses under `H-REGULATOR-01` and does not invent an amount.
    pub fn estimate(
        &self,
        theta: Option<Q32_31>,
        reading: Option<DriftReading>,
    ) -> Result<Widening, OmError> {
        let Some(theta) = theta else {
            return Err(OmError::hole(HoleId::Regulator01));
        };
        let Some(reading) = reading else {
            return Ok(Widening::NONE);
        };
        if !matches!(reading.rho, RhoEstimate::Estimated(_)) {
            return Ok(Widening::NONE);
        }
        if reading.slow_loss.0 <= theta.0 && reading.fast_loss.0 <= theta.0 {
            Ok(Widening {
                draft: reading.throttle.draft,
                lanes: reading.throttle.lanes,
            })
        } else {
            Ok(Widening::NONE)
        }
    }
}
