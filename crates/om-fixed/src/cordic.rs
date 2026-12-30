//! The integer Q32.31 arithmetic the conviction projection needs, carried
//! unchanged from `om-regulator` (packet P6-01). That copy was itself the
//! source's `src/cordic.rs` at commit `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine`.
//!
//! Provenance: the hyperbolic constants are `src/cordic.rs:9-12` and
//! `src/cordic_tables.rs` (the `ATANH` table); [`from_f64`] is
//! `src/cordic.rs:38`, [`saturating_add`] `:53`, [`mul`] `:61`, [`div`] `:66`,
//! `sat_i64` `:75`, [`cosh_sinh`] `:198`, [`exp_neg`] `:232`. Those bodies are
//! the source's, as free functions over `om_ir::q32::Q32_31`.
//! [`ln`] is not in the source: packet J-10b, `ln x = 2·atanh((x−1)/(x+1))`
//! on the same hyperbolic table.
//!
//! Circular [`sin_cos_pi`] and [`atan2_pi`] are the source's pi-unit CORDIC
//! (`sandbox/scheduler/src/cordic.rs` in this repo; the same [`ATAN_PI`] and
//! [`CIRCULAR_GAIN`] as its `cordic_tables.rs`). [`sin`], [`cos`] and [`atan2`] name them in
//! radians by dividing or multiplying by `from_f64(π)`. No constant of the
//! torus is stored here.

use om_ir::q32::Q32_31;

const LIFT: i128 = 1i128 << 29;
/// From this argument on, `cosh` is past the largest value a word holds
/// (`cosh(23)` is about 2^32.2), so [`cosh_sinh`] gives the range's end.
const SATURATES: u64 = 23 << 31;
/// 22.5 scaled by 2^60. Up to here the count of halvings stops at 31, as it
/// always has, so these results keep their bits; what is left of the argument
/// is then still in the rotation's range. Above it the nearest count is taken.
const COUNT_STOPS_AT_31: i128 = 45 << 59;
/// Reciprocal of the gain of the hyperbolic CORDIC iterations, scaled by
/// 2^60; the start value of [`cosh_sinh`] and [`exp_neg`].
pub const HYP_GAIN_60: i128 = 1_392_149_336_173_756_979;
/// `ln 2` scaled by 2^60, for the range reduction of the hyperbolic functions.
pub const LN2_60: i128 = 799_144_290_325_165_979;
const ONE_60: i128 = 1i128 << 60;
/// Source `cordic_tables.rs` `CIRCULAR_GAIN`, the circular CORDIC scale.
pub const CIRCULAR_GAIN: i128 = 700_114_967_507_363_238;

/// `atanh(2^-i)` scaled by 2^60, at index `i`. Index 0 is unused and zero.
pub const ATANH: [i64; 48] = [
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

/// Source `cordic_tables.rs` `ATAN_PI`: `atan(2^-i) / π` in the 60-bit scale.
pub const ATAN_PI: [i64; 48] = [
    288230376151711744,
    170152326516859148,
    89903816322610129,
    45636580940690243,
    22906848936661853,
    11464591286504527,
    5733694560339141,
    2867022240843861,
    1433532993509478,
    716769230984550,
    358384957273935,
    179192521359766,
    89596266020236,
    44798133677662,
    22399066922274,
    11199533471567,
    5599766737087,
    2799883368706,
    1399941684373,
    699970842189,
    349985421095,
    174992710547,
    87496355273,
    43748177636,
    21874088818,
    10937044409,
    5468522204,
    2734261102,
    1367130551,
    683565275,
    341782637,
    170891318,
    85445659,
    42722829,
    21361414,
    10680707,
    5340353,
    2670176,
    1335088,
    667544,
    333772,
    166886,
    83443,
    41721,
    20860,
    10430,
    5215,
    2607,
];

/// `Q32_31::from_f64`, `src/cordic.rs:38`: round half away from zero on the
/// scaled value, saturating. NaN gives zero, so a caller that can meet one
/// checks for it first. The float's bits are read as whole numbers, so no
/// float is computed with.
pub fn from_f64(v: f64) -> Q32_31 {
    if v.is_nan() {
        return Q32_31::ZERO;
    }
    let bits = v.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let mantissa = fraction | (u64::from(exponent != 0) << 52);
    // The word is the value times 2^31: mantissa * 2^shift. A subnormal is far
    // below half a unit, like every value whose shift is under -63.
    let shift = exponent - (1023 + 52 - 31);
    let magnitude = if shift >= 0 {
        i128::from(mantissa) << shift.min(64)
    } else {
        let down = (-shift).min(64);
        (i128::from(mantissa) + (1i128 << (down - 1))) >> down
    };
    sat_i64(if bits >> 63 == 0 {
        magnitude
    } else {
        -magnitude
    })
}

/// `Q32_31::saturating_add`, `src/cordic.rs:53`.
pub fn saturating_add(a: Q32_31, rhs: Q32_31) -> Q32_31 {
    Q32_31(a.0.saturating_add(rhs.0))
}

/// `Q32_31::div`, `src/cordic.rs:66`. The quotient is cut toward zero and held
/// into the range. Division by zero, `0 / 0` included, gives the range's end on
/// the side of `a`'s sign, zero counting as positive.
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

/// `Q32_31::mul`, source `src/cordic.rs:61`. The product is rounded down
/// (toward minus infinity, unlike [`div`]) and held into the range.
pub fn mul(a: Q32_31, rhs: Q32_31) -> Q32_31 {
    let p = ((a.0 as i128) * (rhs.0 as i128)) >> 31;
    sat_i64(p)
}

/// `sat_i64`, `src/cordic.rs:75`.
fn sat_i64(x: i128) -> Q32_31 {
    Q32_31(x.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Where the hyperbolic CORDIC takes a step: each index of [`ATANH`] from 1,
/// with 4, 13 and 40 taken twice so that the iterations converge.
fn hyp_steps() -> impl Iterator<Item = (usize, i128)> {
    ATANH.iter().enumerate().skip(1).flat_map(|(i, &step)| {
        let times = if i == 4 || i == 13 || i == 40 { 2 } else { 1 };
        std::iter::repeat_n((i, step as i128), times)
    })
}

/// Hyperbolic CORDIC rotation: `(cosh z, sinh z)` scaled by 2^60, for `z` (in
/// the same scale) of magnitude at most about 1.11.
fn rotate_hyp(mut z: i128) -> (i128, i128) {
    let (mut x, mut y) = (HYP_GAIN_60, 0i128);
    for (i, step) in hyp_steps() {
        let (xs, ys) = (x >> i, y >> i);
        if z >= 0 {
            x += ys;
            y += xs;
            z -= step;
        } else {
            x -= ys;
            y -= xs;
            z += step;
        }
    }
    (x, y)
}

/// Hyperbolic CORDIC with `ln(2)` range reduction: returns `(cosh(u), sinh(u))`
/// (`src/cordic.rs:198`). A result past the range is the range's end. Both are
/// within 1e-8 of the true value, relative, or 2 units of the last place.
pub fn cosh_sinh(u: Q32_31) -> (Q32_31, Q32_31) {
    if u.0 == 0 {
        return (Q32_31::ONE, Q32_31::ZERO);
    }
    let neg = u.0 < 0;
    if u.0.unsigned_abs() >= SATURATES {
        let sh = if neg { i64::MIN } else { i64::MAX };
        return (Q32_31(i64::MAX), Q32_31(sh));
    }
    let abs_u60 = ((u.0 as i128).abs()) * LIFT;
    let nearest = (abs_u60 + LN2_60 / 2) / LN2_60;
    let k = if abs_u60 <= COUNT_STOPS_AT_31 {
        nearest.min(31)
    } else {
        nearest
    } as u32;
    let (x, y) = rotate_hyp(abs_u60 - (k as i128) * LN2_60);
    let ep = (x + y) << k;
    let em = (x - y) >> k;
    let ch = (ep + em) >> 30;
    let sh = (ep - em) >> 30;
    (sat_i64(ch), sat_i64(if neg { -sh } else { sh }))
}

/// Why [`ln`] refused an input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LnRefusal {
    /// `x <= 0`, so the logarithm is undefined. Never read as zero.
    NonPositive { raw: i64 },
}

impl std::fmt::Display for LnRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            LnRefusal::NonPositive { raw } => {
                write!(f, "om-fixed.ln: x raw {raw} is not positive")
            }
        }
    }
}

impl std::error::Error for LnRefusal {}

/// Hyperbolic CORDIC vectoring: `atanh(y/x)` in the 60-bit scale of [`ATANH`].
/// The same steps as the rotation. `x` is positive
/// and `|y/x|` stays inside the convergence radius; the caller reduces first.
fn atanh_60(mut x: i128, mut y: i128) -> i128 {
    let mut z = 0i128;
    for (i, step) in hyp_steps() {
        let (xs, ys) = (x >> i, y >> i);
        // d = -sign(y). sign(0) is taken as +1, so a zero rotates once.
        if y < 0 {
            x += ys;
            y += xs;
            z -= step;
        } else {
            x -= ys;
            y -= xs;
            z += step;
        }
    }
    z
}

/// `value * 2^60` to Q32.31, half away from zero, saturating.
fn q60_to_q32(z: i128) -> Q32_31 {
    let neg = z < 0;
    let az = if neg { -z } else { z };
    let mag = (az + (1i128 << 28)) >> 29;
    sat_i64(if neg { -mag } else { mag })
}

/// `ln x = 2·atanh((x−1)/(x+1))` by hyperbolic CORDIC (ONE_MIND.md §3.6.2 (4),
/// packet J-10b), beside [`exp_neg`].
///
/// A power-of-two reduction writes `x = m·2^k` with `m ∈ [1, 2)`, so the
/// argument of `atanh` is in `[0, 1/3]` and inside the convergence radius.
/// `x <= 0` is refused by name and is not clamped. The result is within 3.6
/// units of the last place: the cut of the input to 31 bits, the cut of the
/// quotient and the last rounding.
pub fn ln(x: Q32_31) -> Result<Q32_31, LnRefusal> {
    if x.0 <= 0 {
        return Err(LnRefusal::NonPositive { raw: x.0 });
    }
    let raw = x.0 as u64;
    // floor(log2(raw)). `raw` is at least 1.
    let ilog = 63 - raw.leading_zeros();
    let k = ilog as i32 - 31;
    let m_raw = if ilog >= 31 {
        raw >> (ilog - 31)
    } else {
        raw << (31 - ilog)
    };
    let num = m_raw as i64 - Q32_31::ONE.0;
    let den = m_raw as i64 + Q32_31::ONE.0;
    let y = div(Q32_31(num), Q32_31(den));
    let z = atanh_60(ONE_60, (y.0 as i128) * LIFT) << 1;
    Ok(q60_to_q32(z + (k as i128) * LN2_60))
}

/// Hyperbolic CORDIC `exp(-u)` (`src/cordic.rs:232`). For `u <= 0` it is
/// `cosh + sinh` of `-u`, held into the range. For `u >= 0` the result is within
/// 1 unit of the last place.
pub fn exp_neg(u: Q32_31) -> Q32_31 {
    if u.0 <= 0 {
        let (ch, sh) = cosh_sinh(Q32_31(u.0.saturating_neg()));
        return saturating_add(ch, sh);
    }
    let abs_u60 = (u.0 as i128) * LIFT;
    let k = (abs_u60 + LN2_60 / 2) / LN2_60;
    if k >= 60 {
        return Q32_31::ZERO;
    }
    let (x, y) = rotate_hyp(abs_u60 - k * LN2_60);
    sat_i64(((x - y) >> (k as u32)) >> 29)
}

/// Wrap a pi-unit angle into `[-1, 1)` where `1` means π. Source `wrap_pi`.
pub fn wrap_pi(angle: Q32_31) -> Q32_31 {
    let turn = 1i64 << 32;
    let mut a = angle.0.rem_euclid(turn);
    if a >= Q32_31::ONE.0 {
        a -= turn;
    }
    Q32_31(a)
}

/// Pi-unit circular CORDIC: `(sin(π · angle), cos(π · angle))`. Source `sin_cos_pi`.
/// Both are within 1 unit of the last place, for every angle.
pub fn sin_cos_pi(angle: Q32_31) -> (Q32_31, Q32_31) {
    let a = wrap_pi(angle).0;
    if a == 0 {
        return (Q32_31::ZERO, Q32_31::ONE);
    }
    if a == -Q32_31::ONE.0 {
        return (Q32_31::ZERO, Q32_31(-Q32_31::ONE.0));
    }
    if a == (1i64 << 30) {
        return (Q32_31::ONE, Q32_31::ZERO);
    }
    if a == -(1i64 << 30) {
        return (Q32_31(-Q32_31::ONE.0), Q32_31::ZERO);
    }
    let mut z = (a as i128) * LIFT;
    let mut sign = 1i128;
    if z > ONE_60 / 2 {
        z -= ONE_60;
        sign = -1;
    } else if z < -ONE_60 / 2 {
        z += ONE_60;
        sign = -1;
    }
    let (mut x, mut y) = (CIRCULAR_GAIN, 0i128);
    for (i, &step) in ATAN_PI.iter().enumerate() {
        let (xs, ys) = (x >> i, y >> i);
        if z >= 0 {
            x -= ys;
            y += xs;
            z -= step as i128;
        } else {
            x += ys;
            y -= xs;
            z += step as i128;
        }
    }
    (sat_i64((sign * y) >> 29), sat_i64((sign * x) >> 29))
}

/// Pi-unit `atan2(y, x) / π` in `[-1, 1]`. Source `atan2_pi`.
/// On the branch cut (`y = 0`, `x < 0`) the source returns `-1` (that is, −π
/// once scaled back to radians). `f64::atan2` returns `+π` there; they are the
/// same angle. So does a `y` just above zero with a negative `x`, whose angle
/// is within a unit of π: the two ends of the range are one angle.
/// The result is within 1.001 units of the last place: it is cut downward, and
/// what the rotations leave of the angle stands below that.
pub fn atan2_pi(y_in: Q32_31, x_in: Q32_31) -> Q32_31 {
    if y_in.0 == 0 {
        return if x_in.0 < 0 {
            Q32_31(-Q32_31::ONE.0)
        } else {
            Q32_31::ZERO
        };
    }
    if x_in.0 == 0 {
        return if y_in.0 > 0 {
            Q32_31::HALF
        } else {
            Q32_31(-Q32_31::HALF.0)
        };
    }
    let mut x = x_in.0 as i128;
    let mut y = y_in.0 as i128;
    let mut z = 0i128;
    let m = x.abs().max(y.abs());
    let shift = (m.leading_zeros() as i32) - (ONE_60.leading_zeros() as i32) - 2;
    if shift > 0 {
        x <<= shift;
        y <<= shift;
    } else if shift < 0 {
        x >>= -shift;
        y >>= -shift;
    }
    if x < 0 {
        // Half a turn, either way round: the result is wrapped into one turn.
        z = ONE_60;
        x = -x;
        y = -y;
    }
    for (i, &step) in ATAN_PI.iter().enumerate() {
        let (xs, ys) = (x >> i, y >> i);
        if y > 0 {
            x += ys;
            y -= xs;
            z += step as i128;
        } else if y < 0 {
            x -= ys;
            y += xs;
            z -= step as i128;
        }
    }
    if z >= ONE_60 {
        z -= 2 * ONE_60;
    }
    sat_i64(z >> 29)
}

fn pi_q() -> Q32_31 {
    from_f64(core::f64::consts::PI)
}

/// Sine of a radian angle, via [`sin_cos_pi`].
///
/// The angle is divided by π rounded to a word, so the error grows with the
/// angle: at most `|radians| · 4e-11 + 2e-9`. Measured: 1.9e-9 up to one turn,
/// 3.7e-8 up to 1,000, 3.8e-5 up to 1,000,000 and 0.164 over the whole range.
pub fn sin(radians: Q32_31) -> Q32_31 {
    sin_cos_pi(div(radians, pi_q())).0
}

/// Cosine of a radian angle, via [`sin_cos_pi`]. The error is bounded as for
/// [`sin`].
pub fn cos(radians: Q32_31) -> Q32_31 {
    sin_cos_pi(div(radians, pi_q())).1
}

/// `atan2(y, x)` in radians, via [`atan2_pi`], within 5 units of the last
/// place: the product by π rounded to a word takes the error of the angle with
/// it and is cut downward again.
pub fn atan2(y: Q32_31, x: Q32_31) -> Q32_31 {
    mul(atan2_pi(y, x), pi_q())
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
        assert_eq!(ATAN_PI.len(), 48);
        assert_eq!(ATAN_PI[0], 288230376151711744);
        assert_eq!(ATAN_PI[47], 2607);
        assert_eq!(CIRCULAR_GAIN, 700_114_967_507_363_238);
    }

    // Source test `q32_31_circular_cordic_matches_f64_within_few_ulps`.
    #[test]
    fn q32_31_circular_cordic_matches_f64_within_few_ulps() {
        for k in -8..=8 {
            let pi_frac = (k as f64) * 0.125;
            let a = from_f64(pi_frac);
            let (s, c) = sin_cos_pi(a);
            let want_s = (pi_frac * core::f64::consts::PI).sin();
            let want_c = (pi_frac * core::f64::consts::PI).cos();
            assert!((s.to_f64() - want_s).abs() < 1e-8, "sin({pi_frac}*pi)");
            assert!((c.to_f64() - want_c).abs() < 1e-8, "cos({pi_frac}*pi)");
        }
    }

    /// Stated absolute error of [`sin`], [`cos`] and [`atan2`] against f64,
    /// one full turn and the turns on either side. The bound is the source
    /// circular test's `1e-8`. The worst error is printed.
    #[test]
    fn sin_cos_atan2_error_bound_over_the_circle() {
        const STEPS: i32 = 4096;
        const BOUND: f64 = 1e-8;
        let tau = core::f64::consts::TAU;
        let mut worst_sin = 0.0f64;
        let mut worst_cos = 0.0f64;
        let mut worst_atan2 = 0.0f64;
        for turn in -1..=1 {
            for k in 0..STEPS {
                let theta = (turn as f64) * tau + tau * (k as f64) / (STEPS as f64);
                let q = from_f64(theta);
                worst_sin = worst_sin.max((sin(q).to_f64() - theta.sin()).abs());
                worst_cos = worst_cos.max((cos(q).to_f64() - theta.cos()).abs());
                let y = from_f64(theta.sin());
                let x = from_f64(theta.cos());
                let got = atan2(y, x).to_f64();
                let want = theta.sin().atan2(theta.cos());
                let mut err = (got - want).abs();
                if err > core::f64::consts::PI {
                    err = tau - err;
                }
                worst_atan2 = worst_atan2.max(err);
            }
        }
        println!("sin worst abs error over the circle: {worst_sin} (bound {BOUND})");
        println!("cos worst abs error over the circle: {worst_cos} (bound {BOUND})");
        println!("atan2 worst abs error over the circle: {worst_atan2} (bound {BOUND})");
        assert!(worst_sin < BOUND, "sin worst {worst_sin} bound {BOUND}");
        assert!(worst_cos < BOUND, "cos worst {worst_cos} bound {BOUND}");
        assert!(
            worst_atan2 < BOUND,
            "atan2 worst {worst_atan2} bound {BOUND}"
        );
    }

    #[test]
    fn ln_normalizes_a_positive_fraction_below_one() {
        let half = ln(Q32_31::HALF).unwrap().0;
        let twice = ln(Q32_31(2 * Q32_31::ONE.0)).unwrap().0;
        assert!(half < 0);
        assert_eq!(half, -twice);
    }

    /// `x <= 0` is refused by name. One is exactly zero. Two calls match.
    #[test]
    fn ln_refuses_non_positive_and_is_exact_at_one() {
        for raw in [0, -1, i64::MIN] {
            let err = ln(Q32_31(raw)).unwrap_err();
            assert!(err.to_string().contains("not positive"), "raw {raw}: {err}");
        }
        assert_eq!(ln(Q32_31::ONE).unwrap().0, 0);
        let x = Q32_31(Q32_31::ONE.0 * 3);
        assert_eq!(ln(x).unwrap().0, ln(x).unwrap().0);
    }
}
