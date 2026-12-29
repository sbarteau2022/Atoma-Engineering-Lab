//! The stated limits over the whole range: past the largest value a word holds
//! the hyperbolic functions give that end, they take every word, and the radian
//! functions keep their bound.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use om_fixed::cordic::{cos, cosh_sinh, exp_neg, from_f64, sin};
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
