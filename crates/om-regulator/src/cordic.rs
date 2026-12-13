//! The integer Q32.31 arithmetic the conviction projection needs, carried
//! unchanged from the source's `src/cordic.rs` (intake P1-01 owns that file
//! and a shared fixed-point crate will replace this subset when it lands; the
//! tests below check this copy against the source's own anchors).
//!
//! Provenance (all at commit `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine`): the constants are
//! `src/cordic.rs:9-12` and `src/cordic_tables.rs:52` (the `ATANH` table);
//! [`from_f64`] is `src/cordic.rs:38`, [`saturating_add`] `:53`, [`div`] `:66`,
//! `sat_i64` `:75`, [`cosh_sinh`] `:198`, [`exp_neg`] `:232`. Bodies are
//! character for character the source's, with the methods of `Q32_31` made
//! free functions over `om_ir::regulator::Q32_31` (the type is data in
//! `om-ir`). Only the functions `fixed.rs` reaches are carried.

use om_ir::regulator::Q32_31;

const LIFT: i128 = 1i128 << 29;
const HYP_GAIN_60: i128 = 1_392_149_336_173_756_979;
const LN2_60: i128 = 799_144_290_325_165_979;

const ATANH: [i64; 48] = [
    0,
    633306866415404363,
    294470923372008553,
    144872904391515885,
    72151639547927245,
    36040532019738386,
    18015864739771506,
    9007382513390133,
    4503622534072458,
    2251802677003332,
    1125900264756770,
    562949998160561,
    281474982303061,
    140737489054378,
    70368744265045,
    35184372099754,
    17592186045781,
    8796093022378,
    4398046511125,
    2199023255554,
    1099511627776,
    549755813888,
    274877906944,
    137438953472,
    68719476736,
    34359738368,
    17179869184,
    8589934592,
    4294967296,
    2147483648,
    1073741824,
    536870912,
    268435456,
    134217728,
    67108864,
    33554432,
    16777216,
    8388608,
    4194304,
    2097152,
    1048576,
    524288,
    262144,
    131072,
    65536,
    32768,
    16384,
    8192,
];

/// `Q32_31::from_f64`, `src/cordic.rs:38`: round half away from zero on the
/// scaled value, saturating.
pub fn from_f64(v: f64) -> Q32_31 {
    let scaled = (v * 2_147_483_648.0).round();
    if scaled >= i64::MAX as f64 {
        Q32_31(i64::MAX)
    } else if scaled <= i64::MIN as f64 {
        Q32_31(i64::MIN)
    } else {
        Q32_31(scaled as i64)
    }
}

/// `Q32_31::saturating_add`, `src/cordic.rs:53`.
pub fn saturating_add(a: Q32_31, rhs: Q32_31) -> Q32_31 {
    Q32_31(a.0.saturating_add(rhs.0))
}

/// `Q32_31::div`, `src/cordic.rs:66`.
pub fn div(a: Q32_31, rhs: Q32_31) -> Q32_31 {
    if rhs.0 == 0 {
        return if a.0 >= 0 {
            Q32_31(i64::MAX)
        } else {
            Q32_31(i64::MIN)
        };
    }
    let q = ((a.0 as i128) << 31) / (rhs.0 as i128);
    Q32_31(q.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// `sat_i64`, `src/cordic.rs:75`.
fn sat_i64(x: i128) -> Q32_31 {
    Q32_31(x.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Hyperbolic CORDIC with `ln(2)` range reduction: returns `(cosh(u), sinh(u))`
/// (`src/cordic.rs:198`).
pub fn cosh_sinh(u: Q32_31) -> (Q32_31, Q32_31) {
    if u.0 == 0 {
        return (Q32_31::ONE, Q32_31::ZERO);
    }
    let neg = u.0 < 0;
    let abs_u60 = ((u.0 as i128).abs()) * LIFT;
    let k = ((abs_u60 + LN2_60 / 2) / LN2_60).min(31) as u32;
    let mut z = abs_u60 - (k as i128) * LN2_60;
    let (mut x, mut y) = (HYP_GAIN_60, 0i128);
    for (i, &step) in ATANH.iter().enumerate().skip(1) {
        let rep = if i == 4 || i == 13 || i == 40 { 2 } else { 1 };
        for _ in 0..rep {
            let (xs, ys) = (x >> i, y >> i);
            if z >= 0 {
                x += ys;
                y += xs;
                z -= step as i128;
            } else {
                x -= ys;
                y -= xs;
                z += step as i128;
            }
        }
    }
    let er = x + y;
    let emr = x - y;
    let ep = er << k;
    let em = emr >> k;
    let ch = (ep + em) >> 30;
    let sh = (ep - em) >> 30;
    (sat_i64(ch), sat_i64(if neg { -sh } else { sh }))
}

/// Hyperbolic CORDIC `exp(-u)` for `u >= 0` (`src/cordic.rs:232`).
pub fn exp_neg(u: Q32_31) -> Q32_31 {
    if u.0 <= 0 {
        let (ch, sh) = cosh_sinh(Q32_31(-u.0));
        return saturating_add(ch, sh);
    }
    let abs_u60 = (u.0 as i128) * LIFT;
    let k = (abs_u60 + LN2_60 / 2) / LN2_60;
    if k >= 60 {
        return Q32_31::ZERO;
    }
    let mut z = abs_u60 - k * LN2_60;
    let (mut x, mut y) = (HYP_GAIN_60, 0i128);
    for (i, &step) in ATANH.iter().enumerate().skip(1) {
        let rep = if i == 4 || i == 13 || i == 40 { 2 } else { 1 };
        for _ in 0..rep {
            let (xs, ys) = (x >> i, y >> i);
            if z >= 0 {
                x += ys;
                y += xs;
                z -= step as i128;
            } else {
                x -= ys;
                y -= xs;
                z += step as i128;
            }
        }
    }
    let emr = x - y;
    sat_i64((emr >> (k as u32)) >> 29)
}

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
