//! Re-export of the Q32.31 CORDIC that moved to [`om_fixed`] (packet P6-01).
//! The bodies are unchanged. The tests below are the source anchors and stay
//! in this crate so its test count does not change.
//!
//! Provenance: the two source anchors below, `q32_31_exp_neg_matches_f64` and
//! the cosh and sinh half of
//! `q32_31_hyperbolic_cordic_and_lorentz_stay_on_hyperboloid`, are tests of
//! `src/cordic.rs` in `sbarteau2022/Rust-TS-Tokio-Inference-Engine` at
//! `e2ef7dc524` (the file's functions are the source's, as `om-fixed`
//! records); the re-export is written in this repository (packet P6-01).

pub use om_fixed::cordic::{
    cosh_sinh, div, exp_neg, from_f64, saturating_add, ATANH, HYP_GAIN_60, LN2_60,
};

#[cfg(test)]
mod tests {
    use super::*;

    // Source test `q32_31_exp_neg_matches_f64`, `src/cordic.rs` tests module.
    #[test]
    fn q32_31_exp_neg_matches_f64() {
        for u in [0.0, 0.25, 1.0, 5.0, 10.0, 15.0] {
            let got = exp_neg(from_f64(u)).to_f64();
            let want = (-u).exp();
            assert!(
                (got - want).abs() < 1e-8,
                "exp(-{u}): got={got} want={want}"
            );
        }
    }

    // Source test `q32_31_hyperbolic_cordic_and_lorentz_stay_on_hyperboloid`,
    // the cosh and sinh half (the Lorentz half is not carried).
    #[test]
    fn q32_31_cosh_sinh_match_f64() {
        for r in [0.0, 0.1, 0.5, 1.0, 3.5, 7.0, 10.0, 11.0] {
            let (ch, sh) = cosh_sinh(from_f64(r));
            assert!(
                (ch.to_f64() - r.cosh()).abs() <= r.cosh() * 1e-8 + 1e-8,
                "cosh({r})"
            );
            assert!(
                (sh.to_f64() - r.sinh()).abs() <= r.sinh() * 1e-8 + 1e-8,
                "sinh({r})"
            );
        }
    }

    #[test]
    fn the_table_and_constants_are_the_sources() {
        assert_eq!(ATANH.len(), 48);
        assert_eq!(ATANH[0], 0);
        assert_eq!(ATANH[1], 633306866415404363);
        assert_eq!(ATANH[47], 8192);
        assert_eq!(HYP_GAIN_60, 1_392_149_336_173_756_979);
        assert_eq!(LN2_60, 799_144_290_325_165_979);
    }
}
