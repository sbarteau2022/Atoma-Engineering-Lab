//! Integer-only Q32.31 CORDIC (`docs/RT_Q3231_BOUNDARY_RECONSIDER.md`).
//!
//! Representation: one 64-bit two's-complement word (`i64`, carried as `u64`
//! bits for canonical storage/transport), with `ONE = 1 << 31` (`2^31`) and
//! `i128` accumulators. Angles are in pi-units (`2^31 = pi`, full turn `2^32`).
pub mod q32_31 {
    use crate::cordic_tables::{ATANH, ATAN_PI, CIRCULAR_GAIN};

    const ONE_60: i128 = 1i128 << 60;
    const LIFT: i128 = 1i128 << 29;
    const HYP_GAIN_60: i128 = 1_392_149_336_173_756_979;
    const LN2_60: i128 = 799_144_290_325_165_979;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
    #[repr(transparent)]
    pub struct Q32_31(pub i64);

    impl Q32_31 {
        pub const ZERO: Self = Self(0);
        pub const ONE: Self = Self(1i64 << 31);
        pub const TWO: Self = Self(1i64 << 32);
        pub const HALF: Self = Self(1i64 << 30);
        /// Largest safe radius per point so `cosh(d)` fits one Q32.31 word (RC1).
        pub const MAX_RADIUS: Self = Self(11i64 << 31);

        pub const fn from_raw_u64(bits: u64) -> Self {
            Self(bits as i64)
        }

        pub const fn to_raw_u64(self) -> u64 {
            self.0 as u64
        }

        pub const fn from_i32(v: i32) -> Self {
            Self((v as i64) << 31)
        }

        pub fn from_f64(v: f64) -> Self {
            let scaled = (v * 2_147_483_648.0).round();
            if scaled >= i64::MAX as f64 {
                Self(i64::MAX)
            } else if scaled <= i64::MIN as f64 {
                Self(i64::MIN)
            } else {
                Self(scaled as i64)
            }
        }

        pub fn to_f64(self) -> f64 {
            (self.0 as f64) / 2_147_483_648.0
        }

        pub fn saturating_add(self, rhs: Self) -> Self {
            Self(self.0.saturating_add(rhs.0))
        }

        pub fn saturating_sub(self, rhs: Self) -> Self {
            Self(self.0.saturating_sub(rhs.0))
        }

        pub fn mul(self, rhs: Self) -> Self {
            let p = ((self.0 as i128) * (rhs.0 as i128)) >> 31;
            Self(p.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        }

        pub fn div(self, rhs: Self) -> Self {
            if rhs.0 == 0 {
                return if self.0 >= 0 { Self(i64::MAX) } else { Self(i64::MIN) };
            }
            let q = ((self.0 as i128) << 31) / (rhs.0 as i128);
            Self(q.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
        }
    }

    fn sat_i64(x: i128) -> Q32_31 {
        Q32_31(x.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
    }

    /// Integer square root in Q32.31 for non-negative `x`.
    pub fn sqrt(x: Q32_31) -> Q32_31 {
        if x.0 <= 0 {
            return Q32_31::ZERO;
        }
        let target = (x.0 as u128) << 31;
        let mut lo = 0u128;
        let mut hi = (1u128 << 48).min(target + 1);
        while lo < hi {
            let mid = lo + (hi - lo).div_ceil(2);
            if mid.saturating_mul(mid) <= target {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        sat_i64(lo as i128)
    }

    /// Wrap pi-unit angle into `[-pi, pi)` (`[-ONE, ONE)`).
    pub fn wrap_pi(angle: Q32_31) -> Q32_31 {
        let turn = 1i64 << 32;
        let mut a = angle.0.rem_euclid(turn);
        if a >= Q32_31::ONE.0 {
            a -= turn;
        }
        Q32_31(a)
    }

    /// Pi-unit circular CORDIC: returns `(sin(pi * angle), cos(pi * angle))`.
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
        let (mut x, mut y) = (CIRCULAR_GAIN as i128, 0i128);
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

    /// Pi-unit `atan2(y, x) / pi` in `[-1, 1]`.
    pub fn atan2_pi(y_in: Q32_31, x_in: Q32_31) -> Q32_31 {
        if y_in.0 == 0 {
            return if x_in.0 < 0 { Q32_31(-Q32_31::ONE.0) } else { Q32_31::ZERO };
        }
        if x_in.0 == 0 {
            return if y_in.0 > 0 { Q32_31::HALF } else { Q32_31(-Q32_31::HALF.0) };
        }
        let mut x = x_in.0 as i128;
        let mut y = y_in.0 as i128;
        let mut z = 0i128;
        // Scale (x, y) into [ONE_60/4, ONE_60/2] so shifts stay lossless.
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
            z = if y > 0 { ONE_60 } else { -ONE_60 };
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
        if z < -ONE_60 {
            z += 2 * ONE_60;
        }
        sat_i64(z >> 29)
    }

    /// Hyperbolic CORDIC with `ln(2)` range reduction: returns `(cosh(u), sinh(u))`.
    /// Safe without saturation for `|u| <= 22.18` (and clamped at `MAX_RADIUS = 11`
    /// for Lorentz inner-product safety per RC1).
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

    /// Hyperbolic CORDIC `exp(-u)` for `u >= 0`.
    pub fn exp_neg(u: Q32_31) -> Q32_31 {
        if u.0 <= 0 {
            let (ch, sh) = cosh_sinh(Q32_31(-u.0));
            return ch.saturating_add(sh);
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

    /// Lorentz point in H3 with signature `(+, -, -, -)` (RC1).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct LorentzVector(pub [Q32_31; 4]);

    impl LorentzVector {
        pub const ORIGIN: Self = Self([Q32_31::ONE, Q32_31::ZERO, Q32_31::ZERO, Q32_31::ZERO]);

        /// Build `(cosh r, sinh r * dir)` with `r` capped at `MAX_RADIUS` (11).
        pub fn from_radial(r: Q32_31, dir: [Q32_31; 3]) -> Self {
            let r_cap = if r.0 < 0 {
                Q32_31::ZERO
            } else if r.0 > Q32_31::MAX_RADIUS.0 {
                Q32_31::MAX_RADIUS
            } else {
                r
            };
            let (ch, sh) = cosh_sinh(r_cap);
            Self([ch, sh.mul(dir[0]), sh.mul(dir[1]), sh.mul(dir[2])])
        }

        /// Raw `i128` Minkowski inner product `<x, y> = x0*y0 - x1*y1 - x2*y2 - x3*y3`.
        /// Monotone with hyperbolic distance (`cosh(d) = <x, y> / 2^62`), so
        /// comparing raw `i128` values ranks distances without `acosh`.
        pub fn inner_product_wide(&self, other: &Self) -> i128 {
            let x = &self.0;
            let y = &other.0;
            (x[0].0 as i128) * (y[0].0 as i128)
                - (x[1].0 as i128) * (y[1].0 as i128)
                - (x[2].0 as i128) * (y[2].0 as i128)
                - (x[3].0 as i128) * (y[3].0 as i128)
        }

        pub fn to_f64(&self) -> [f64; 4] {
            [self.0[0].to_f64(), self.0[1].to_f64(), self.0[2].to_f64(), self.0[3].to_f64()]
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn q32_31_circular_cordic_matches_f64_within_few_ulps() {
            for k in -8..=8 {
                let pi_frac = (k as f64) * 0.125;
                let a = Q32_31::from_f64(pi_frac);
                let (s, c) = sin_cos_pi(a);
                let want_s = (pi_frac * std::f64::consts::PI).sin();
                let want_c = (pi_frac * std::f64::consts::PI).cos();
                assert!((s.to_f64() - want_s).abs() < 1e-8, "sin({pi_frac}*pi)");
                assert!((c.to_f64() - want_c).abs() < 1e-8, "cos({pi_frac}*pi)");
            }
        }

        #[test]
        fn q32_31_hyperbolic_cordic_and_lorentz_stay_on_hyperboloid() {
            for r in [0.0, 0.1, 0.5, 1.0, 3.5, 7.0, 10.0, 11.0] {
                let rq = Q32_31::from_f64(r);
                let (ch, sh) = cosh_sinh(rq);
                assert!((ch.to_f64() - r.cosh()).abs() <= r.cosh() * 1e-8 + 1e-8, "cosh({r})");
                assert!((sh.to_f64() - r.sinh()).abs() <= r.sinh() * 1e-8 + 1e-8, "sinh({r})");
                let lv = LorentzVector::from_radial(rq, [Q32_31::ONE, Q32_31::ZERO, Q32_31::ZERO]);
                let norm = lv.inner_product_wide(&lv);
                let one_sq = (Q32_31::ONE.0 as i128) * (Q32_31::ONE.0 as i128);
                let rel_err = ((norm - one_sq) as f64).abs() / (one_sq as f64);
                assert!(rel_err < 1e-4, "r={r} rel_err={rel_err}");
            }
        }

        #[test]
        fn q32_31_exp_neg_matches_f64() {
            for u in [0.0, 0.25, 1.0, 5.0, 10.0, 15.0] {
                let got = exp_neg(Q32_31::from_f64(u)).to_f64();
                let want = (-u).exp();
                assert!((got - want).abs() < 1e-8, "exp(-{u}): got={got} want={want}");
            }
        }
    }
}
