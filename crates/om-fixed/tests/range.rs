//! The stated limits over the whole range: past the largest value a word holds
//! the hyperbolic functions give that end, they take every word, and the radian
//! functions, the logarithm and the arctangent keep their bounds.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use om_fixed::cordic::{atan2, atan2_pi, cos, cosh_sinh, exp_neg, from_f64, ln, sin};
use om_ir::q32::Q32_31;

const MAX: Q32_31 = Q32_31(i64::MAX);
const MIN: Q32_31 = Q32_31(i64::MIN);

/// cosh(u) passes the largest word, about 2^32, at u = ln(2^33) = 22.87.
#[test]
fn cosh_sinh_saturates_past_the_range() {
    for u in [22.9, 23.0, 23.5, 30.0, 1_000.0, 4e9] {
        assert_eq!(cosh_sinh(from_f64(u)), (MAX, MAX), "cosh_sinh({u})");
        assert_eq!(cosh_sinh(from_f64(-u)), (MAX, MIN), "cosh_sinh(-{u})");
    }
    assert_eq!(cosh_sinh(MAX), (MAX, MAX));
    assert_eq!(cosh_sinh(MIN), (MAX, MIN));
}

/// Below the point of saturation the value is the true one, not a short one.
#[test]
fn cosh_sinh_holds_up_to_the_end_of_the_range() {
    for u in [21.9, 22.4, 22.5, 22.6, 22.7, 22.8, 22.86] {
        let (ch, sh) = cosh_sinh(from_f64(u));
        let want = from_f64(u).to_f64().cosh();
        assert!(
            (ch.to_f64() - want).abs() <= want * 1e-8,
            "cosh({u}) = {}",
            ch.to_f64()
        );
        assert!(
            (sh.to_f64() - want).abs() <= want * 1e-8,
            "sinh({u}) = {}",
            sh.to_f64()
        );
    }
}

/// exp(-u) of the most negative word is the largest word, like every other
/// exponent past the range.
#[test]
fn exp_neg_takes_every_word() {
    for u in [
        MIN,
        Q32_31(i64::MIN + 1),
        from_f64(-1_000.0),
        from_f64(-23.0),
    ] {
        assert_eq!(exp_neg(u), MAX, "exp_neg of word {}", u.0);
    }
    assert_eq!(exp_neg(MAX), Q32_31::ZERO);
}

/// The stated error of the radian sine and cosine, over every size of word.
#[test]
fn radian_sine_and_cosine_keep_the_stated_bound() {
    let mut worst = 0.0f64;
    let mut odd = 0x2545_f491_4f6c_dd1du64;
    for i in 0..200_000u32 {
        odd = odd.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
        // Every width from 1 to 63 bits, both signs, and the two ends.
        let word = (odd as i64) >> (i % 63);
        for raw in [word, i64::MAX - i64::from(i), i64::MIN + i64::from(i)] {
            let x = Q32_31(raw);
            let r = x.to_f64();
            let bound = r.abs() * 4e-11 + 2e-9;
            let error = (sin(x).to_f64() - r.sin())
                .abs()
                .max((cos(x).to_f64() - r.cos()).abs());
            assert!(error <= bound, "word {raw}: error {error}, bound {bound}");
            worst = worst.max(error);
        }
    }
    assert!(worst > 0.1, "the whole range was not reached: {worst}");
}

/// `from_f64` rounds the value times 2^31 half away from zero and holds it
/// into the range, as the float arithmetic it replaces did.
#[test]
fn from_f64_rounds_half_away_from_zero_and_saturates() {
    let unit = 1.0 / 2_147_483_648.0;
    for (value, word) in [
        (0.0, 0),
        (-0.0, 0),
        (f64::NAN, 0),
        (f64::from_bits(1), 0),
        (unit * 0.499_999_999_999_999_9, 0),
        (unit * 0.5, 1),
        (-unit * 0.5, -1),
        (unit * 1.5, 2),
        (unit * 2.5, 3),
        (-unit * 2.5, -3),
        (1.0, 1 << 31),
        (-1.5, -(3 << 30)),
        (4_294_967_295.999_999_5, i64::MAX - 1_023),
        (4_294_967_296.0, i64::MAX),
        (-4_294_967_296.0, i64::MIN),
        (1e300, i64::MAX),
        (-1e300, i64::MIN),
        (f64::INFINITY, i64::MAX),
        (f64::NEG_INFINITY, i64::MIN),
    ] {
        assert_eq!(from_f64(value).0, word, "from_f64({value:e})");
    }
}

/// The worst arguments an independent review found for the logarithm and the
/// arctangent, with the words they give and how far those are from the true
/// values, in units of the last place. A double holds these to under 1e-4 of
/// a unit.
#[test]
fn the_worst_known_arguments_of_ln_and_atan2_keep_the_stated_bounds() {
    let units = 2_147_483_648.0;
    for (raw, word) in [
        (4_719_612_387_578_821_462_i64, 46_193_867_380),
        (4_778_594_870_649_961_976, 46_220_538_844),
    ] {
        let got = ln(Q32_31(raw)).unwrap().0;
        assert_eq!(got, word, "ln of word {raw}");
        let error =
            (got as f64 - ((raw as f64).ln() - 31.0 * core::f64::consts::LN_2) * units).abs();
        assert!(error > 3.3 && error <= 3.6, "ln of word {raw}: {error}");
    }

    let (y, x) = (796_874_639_i64, -10_884_735_216_430_i64);
    let got = atan2(Q32_31(y), Q32_31(x)).0;
    assert_eq!(got, 6_746_361_630);
    let error = (got as f64 - (y as f64).atan2(x as f64) * units).abs();
    assert!(error > 4.3 && error <= 5.0, "atan2: {error}");

    let (y, x) = (8_193_i64, 4_234_915_542_180_833_512_i64);
    let got = atan2_pi(Q32_31(y), Q32_31(x)).0;
    assert_eq!(got, -1);
    let error = (got as f64 - (y as f64).atan2(x as f64) / core::f64::consts::PI * units).abs();
    assert!(error > 1.0 && error <= 1.001, "atan2_pi: {error}");
}
