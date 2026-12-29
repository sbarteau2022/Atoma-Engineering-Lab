//! The checked Q32.31 steps that more than one module takes. Each module says
//! by its own name what a `None` means.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use om_ir::q32::Q32_31;

/// `x` in Q32.31. `None` where [`om_fixed::cordic::from_f64`] would cut it
/// down to the end of the range or read no number as zero.
pub(crate) fn q(x: f64) -> Option<Q32_31> {
    if !x.is_finite() || x.abs() >= 4_294_967_296.0 {
        return None;
    }
    Some(om_fixed::cordic::from_f64(x))
}

pub(crate) fn add(a: Q32_31, b: Q32_31) -> Option<Q32_31> {
    a.0.checked_add(b.0).map(Q32_31)
}

pub(crate) fn mul(a: Q32_31, b: Q32_31) -> Option<Q32_31> {
    let wide = (i128::from(a.0) * i128::from(b.0)) >> 31;
    i64::try_from(wide).ok().map(Q32_31)
}
