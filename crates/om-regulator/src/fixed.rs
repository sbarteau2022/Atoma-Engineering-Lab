//! Q32.31 control projection of the conviction law (design section 5.4 of the
//! source). The control path may branch only on these values (source law L9),
//! never on f64 kappa.
//!
//! Provenance: `sandbox/regulator/src/rt/predict/fixed.rs` at `e2ef7dc524`:
//! [`STRAINED_Z_Q`] `:8`, [`CHARGED_Z_Q`] `:10`, [`z_q`] `:14`, [`kappa_q`]
//! `:19`, [`status_q`] `:31`. Bodies unchanged; the arithmetic they call is in
//! `om_fixed::cordic`, re-exported by [`crate::cordic`].

use crate::law::Status;
use om_fixed::cordic::{div, exp_neg, from_f64, saturating_add};
use om_ir::q32::Q32_31;

/// `round(-1.5 * 2^31)` with the repo's `Q32_31::from_f64`.
pub const STRAINED_Z_Q: Q32_31 = Q32_31(-3_221_225_472);
/// `round(0.5729490168751578 * 2^31)` with the repo's `Q32_31::from_f64`.
pub const CHARGED_Z_Q: Q32_31 = Q32_31(1_230_398_645);

/// Quantise `z` with `Q32_31::from_f64` (round half away from zero on the scaled value).
#[inline]
pub fn z_q(z: f64) -> Q32_31 {
    from_f64(z)
}

/// Logistic in Q32.31 via hyperbolic CORDIC `exp_neg(|z|)`: integer arithmetic only.
pub fn kappa_q(zq: Q32_31) -> Q32_31 {
    let e = exp_neg(Q32_31(zq.0.saturating_abs()));
    let one_plus = saturating_add(Q32_31::ONE, e);
    if zq.0 >= 0 {
        div(Q32_31::ONE, one_plus)
    } else {
        div(e, one_plus)
    }
}

/// Status from the quantised `z`.
#[inline]
pub fn status_q(zq: Q32_31) -> Status {
    if zq.0 < STRAINED_Z_Q.0 {
        Status::Strained
    } else if zq.0 > CHARGED_Z_Q.0 {
        Status::Charged
    } else {
        Status::Holding
    }
}
