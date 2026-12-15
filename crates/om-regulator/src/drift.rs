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
//! base (de-risk only, source law L1) and at or above 1 (L2). Kappa produces
//! only a [`Throttle`] ([`Throttle::from_caps`]); the drift estimator
//! produces only a [`Widening`].
//!
//! # The estimator is not built: `H-REGULATOR-01`
//!
//! Which sentence would determine its formula, and why none does. A1.3 gives
//! the form of a leaky accumulator, `x <- (1 - rho) x + input`, for
//! superposition-holding, with "rho derived from drift-to-noise"; A1.4 gives
//! the estimator of that rho (`sigma_v^2 = -Cov(d_k, d_{k+1})`, `sigma_w^2 =
//! Var(d_k) - 2 sigma_v^2`, a Bartlett floor, `rho* ~ sigma_w / sigma_v`) and
//! says it has never been run on this domain; A1.5 gives only a direction.
//! Left open by every available text: (1) the input of the drift accumulator
//! (A1.5 names it only as "WO-E's", a work order that is in no file of the
//! repository or of the project files); (2) its rho, which A1.3 says is
//! derived from data that PR-REG-1 has not collected, so there is no value to
//! start from; (3) what "drift falls" means as a threshold; (4) the map from
//! a fall to an amount of headroom, in tokens and lanes. Any formula written
//! here would be an invented one. So [`DriftEstimator::estimate`] refuses with
//! the hole, the regulator records a widening of zero in every decision
//! receipt, and the monotonicity law is proven over the type.

use om_ir::regulator::Caps;
use om_ir::{HoleId, OmError};

/// An amount removed from the caps: what kappa may do, and all it may do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Throttle {
    pub draft: u8,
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

/// The drift estimator of Amendment A1.5. Not built; see the module
/// documentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DriftEstimator;

impl DriftEstimator {
    /// Refuses with `H-REGULATOR-01`: the text that would define the
    /// estimator is not available. Never answers a made-up widening.
    pub fn estimate(&self) -> Result<Widening, OmError> {
        Err(OmError::hole(HoleId::Regulator01))
    }
}
