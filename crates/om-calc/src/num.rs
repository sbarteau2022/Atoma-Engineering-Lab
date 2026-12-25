//! Exact rational numbers on big integers, and the fixed-point working of
//! the functions that have no exact value.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). No
//! source file is carried. The semantics follow `crates/om-ple/bench/calc.py`
//! of PR 230 (exact fractions, functions worked to many digits), which this
//! crate replaces.
//!
//! Sums, differences, products, quotients and whole powers are exact: no
//! rounding happens between steps. `sqrt`, `exp`, `ln`, `sin`, `cos` and
//! broken powers are worked in fixed point with [`WORK`] decimal places, then
//! kept to [`KEEP`] significant digits. A number whose numerator or
//! denominator passes [`MAX_BITS`] is refused, never clamped.

use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use std::cmp::Ordering;
use std::fmt;

/// The largest numerator or denominator, in bits (about 2,466 digits).
pub const MAX_BITS: u64 = 8192;
/// Decimal places of the fixed-point working of the functions.
pub const WORK: u32 = 90;
/// Significant digits a value that is not exact keeps between steps.
pub const KEEP: u32 = 80;
/// The largest exponent of ten a decimal input may have.
const MAX_EXPONENT: i64 = 1000;

/// Why a computation has no value, in words for the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused(pub String);

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

pub fn refuse<T>(why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused(why.into()))
}

/// A rational number in lowest terms with a positive denominator.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rat {
    n: BigInt,
    d: BigInt,
}

fn ten(power: u32) -> BigInt {
    num_traits::pow(BigInt::from(10), power as usize)
}

impl Rat {
    pub fn new(n: BigInt, d: BigInt) -> Result<Rat, Refused> {
        if d.is_zero() {
            return refuse("division by zero");
        }
        let g = n.gcd(&d);
        let (mut n, mut d) = (n / &g, d / &g);
        if d.is_negative() {
            n = -n;
            d = -d;
        }
        if n.bits() > MAX_BITS || d.bits() > MAX_BITS {
            return refuse(format!(
                "a value of over {MAX_BITS} bits came out; the computation is outside any working range"
            ));
        }
        Ok(Rat { n, d })
    }

    pub fn int(v: i64) -> Rat {
        Rat {
            n: BigInt::from(v),
            d: BigInt::one(),
        }
    }

    pub fn ratio(n: i64, d: i64) -> Rat {
        Rat::new(BigInt::from(n), BigInt::from(d)).expect("a fixed ratio")
    }

    pub fn numer(&self) -> &BigInt {
        &self.n
    }

    pub fn denom(&self) -> &BigInt {
        &self.d
    }

    pub fn is_zero(&self) -> bool {
        self.n.is_zero()
    }

    pub fn is_negative(&self) -> bool {
        self.n.is_negative()
    }

    pub fn is_integer(&self) -> bool {
        self.d.is_one()
    }

    pub fn add(&self, o: &Rat) -> Result<Rat, Refused> {
        Rat::new(&self.n * &o.d + &o.n * &self.d, &self.d * &o.d)
    }

    pub fn sub(&self, o: &Rat) -> Result<Rat, Refused> {
        Rat::new(&self.n * &o.d - &o.n * &self.d, &self.d * &o.d)
    }

    pub fn mul(&self, o: &Rat) -> Result<Rat, Refused> {
        Rat::new(&self.n * &o.n, &self.d * &o.d)
    }

    pub fn div(&self, o: &Rat) -> Result<Rat, Refused> {
        Rat::new(&self.n * &o.d, &self.d * &o.n)
    }

    pub fn neg(&self) -> Rat {
        Rat {
            n: -&self.n,
            d: self.d.clone(),
        }
    }

    pub fn abs(&self) -> Rat {
        Rat {
            n: self.n.abs(),
            d: self.d.clone(),
        }
    }

    /// A whole power; the size is checked before the work is done.
    pub fn powi(&self, e: i64) -> Result<Rat, Refused> {
        let k = e.unsigned_abs();
        let bits = self.n.bits().max(self.d.bits());
        if bits.saturating_mul(k) > MAX_BITS + 64 {
            return refuse(format!(
                "the power {e} gives a value of over {MAX_BITS} bits"
            ));
        }
        let k = usize::try_from(k).map_err(|_| Refused("the power is too large".into()))?;
        let (n, d) = (
            num_traits::pow(self.n.clone(), k),
            num_traits::pow(self.d.clone(), k),
        );
        if e < 0 {
            Rat::new(d, n)
        } else {
            Rat::new(n, d)
        }
    }

    pub fn floor(&self) -> Rat {
        Rat {
            n: self.n.div_floor(&self.d),
            d: BigInt::one(),
        }
    }

    pub fn ceil(&self) -> Rat {
        Rat {
            n: -((-&self.n).div_floor(&self.d)),
            d: BigInt::one(),
        }
    }

    /// Reads a decimal as written: `-1,234.5`, `2.1e11`, `3/4`. Commas
    /// between digits are dropped.
    pub fn parse(text: &str) -> Result<Rat, Refused> {
        let bad = || Refused(format!("{text:?} is not a number"));
        let t: String = text
            .trim()
            .chars()
            .filter(|c| *c != ',' && *c != '_')
            .collect();
        if let Some((a, b)) = t.split_once('/') {
            return Rat::parse(a)?.div(&Rat::parse(b)?);
        }
        let (mantissa, exponent) = match t.find(['e', 'E']) {
            Some(i) => (&t[..i], t[i + 1..].parse::<i64>().map_err(|_| bad())?),
            None => (t.as_str(), 0),
        };
        if exponent.abs() > MAX_EXPONENT {
            return Err(bad());
        }
        let (sign, digits) = match mantissa.strip_prefix('-') {
            Some(rest) => (-1, rest),
            None => (1, mantissa.strip_prefix('+').unwrap_or(mantissa)),
        };
        let (whole, frac) = digits.split_once('.').unwrap_or((digits, ""));
        if whole.is_empty() && frac.is_empty()
            || !whole
                .chars()
                .chain(frac.chars())
                .all(|c| c.is_ascii_digit())
        {
            return Err(bad());
        }
        let n: BigInt = format!("{whole}{frac}").parse().map_err(|_| bad())?;
        let scale = exponent - frac.len() as i64;
        let n = n * sign;
        if scale >= 0 {
            Rat::new(n * ten(scale as u32), BigInt::one())
        } else {
            Rat::new(n, ten((-scale) as u32))
        }
    }

    /// The value times 10^`places`, rounded half to even.
    pub fn to_fixed(&self, places: u32) -> BigInt {
        round_div(&(&self.n * ten(places)), &self.d)
    }

    pub fn from_fixed(m: BigInt, places: u32) -> Result<Rat, Refused> {
        Rat::new(m, ten(places))
    }

    /// The power of ten of the leading digit: `e` with 10^e <= |x| < 10^(e+1).
    /// `None` for zero.
    pub fn exponent(&self) -> Option<i64> {
        if self.is_zero() {
            return None;
        }
        let n = self.n.abs();
        let digits = |x: &BigInt| x.to_string().len() as i64;
        let mut e = digits(&n) - digits(&self.d);
        // Settle e by comparing integers: 10^e * d <= n < 10^(e+1) * d.
        loop {
            let (lo, hi) = (scaled(&self.d, e), scaled(&self.d, e + 1));
            if lo.0 * &n < lo.1 {
                e -= 1;
            } else if hi.0 * &n >= hi.1 {
                e += 1;
            } else {
                return Some(e);
            }
        }
    }

    /// Kept to `digits` significant digits, rounded half to even.
    pub fn round_sig(&self, digits: u32) -> Result<Rat, Refused> {
        let Some(e) = self.exponent() else {
            return Ok(self.clone());
        };
        let places = i64::from(digits) - 1 - e;
        if places >= 0 {
            Rat::from_fixed(self.to_fixed(places as u32), places as u32)
        } else {
            let k = ten((-places) as u32);
            Rat::new(round_div(&self.n, &(&self.d * &k)) * k, BigInt::one())
        }
    }

    /// Whether the decimal expansion ends.
    pub fn terminates(&self) -> bool {
        let mut d = self.d.clone();
        for p in [2u32, 5] {
            let p = BigInt::from(p);
            while (&d % &p).is_zero() {
                d /= &p;
            }
        }
        d.is_one()
    }
}

/// (a, b) such that comparing a*n with b compares n with 10^e * d.
fn scaled(d: &BigInt, e: i64) -> (BigInt, BigInt) {
    if e >= 0 {
        (BigInt::one(), d * ten(e as u32))
    } else {
        (ten((-e) as u32), d.clone())
    }
}

/// n / d rounded half to even (d > 0).
pub fn round_div(n: &BigInt, d: &BigInt) -> BigInt {
    let (q, r) = n.div_mod_floor(d);
    match (BigInt::from(2) * r).cmp(d) {
        Ordering::Less => q,
        Ordering::Greater => q + 1,
        Ordering::Equal => {
            if q.is_even() {
                q
            } else {
                q + 1
            }
        }
    }
}

impl PartialOrd for Rat {
    fn partial_cmp(&self, o: &Rat) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl Ord for Rat {
    fn cmp(&self, o: &Rat) -> Ordering {
        (&self.n * &o.d).cmp(&(&o.n * &self.d))
    }
}

/// Fixed-point working at [`WORK`] places: integers m standing for m / S.
mod fx {
    use super::*;

    pub fn s() -> BigInt {
        ten(WORK)
    }

    /// exp of |x| <= 1/2 by its series.
    pub fn exp_small(x: &BigInt) -> BigInt {
        let s = s();
        let (mut sum, mut term, mut k) = (s.clone(), s.clone(), 1u32);
        loop {
            term = round_div(&(&term * x), &(&s * BigInt::from(k)));
            if term.is_zero() {
                return sum;
            }
            sum += &term;
            k += 1;
        }
    }

    /// atanh(z) for |z| <= 1/3: z + z^3/3 + z^5/5 + ...
    pub fn atanh(z: &BigInt) -> BigInt {
        let s = s();
        let z2 = round_div(&(z * z), &s);
        let (mut sum, mut power, mut k) = (z.clone(), z.clone(), 3u32);
        loop {
            power = round_div(&(&power * &z2), &s);
            let term = round_div(&power, &BigInt::from(k));
            if term.is_zero() {
                return sum;
            }
            sum += term;
            k += 2;
        }
    }

    /// atan(1/k) for a whole k > 1: 1/k - 1/(3k^3) + 1/(5k^5) - ...
    pub fn atan_inv(k: u32) -> BigInt {
        let k2 = BigInt::from(k) * BigInt::from(k);
        let (mut power, mut sum, mut i, mut sign) = (
            round_div(&s(), &BigInt::from(k)),
            BigInt::zero(),
            1u32,
            1i32,
        );
        loop {
            let term = round_div(&power, &BigInt::from(i));
            if term.is_zero() {
                return sum;
            }
            if sign > 0 {
                sum += term;
            } else {
                sum -= term;
            }
            power = round_div(&power, &k2);
            i += 2;
            sign = -sign;
        }
    }

    /// pi by Machin's formula, 16 atan(1/5) - 4 atan(1/239); worked once.
    pub fn pi() -> BigInt {
        static PI: std::sync::OnceLock<BigInt> = std::sync::OnceLock::new();
        PI.get_or_init(|| BigInt::from(16) * atan_inv(5) - BigInt::from(4) * atan_inv(239))
            .clone()
    }

    /// ln 2 = 2 atanh(1/3); worked once.
    pub fn ln2() -> BigInt {
        static LN2: std::sync::OnceLock<BigInt> = std::sync::OnceLock::new();
        LN2.get_or_init(|| BigInt::from(2) * atanh(&round_div(&s(), &BigInt::from(3))))
            .clone()
    }

    /// sin (odd) or cos of |x| <= 2 pi by its series.
    pub fn wave(x: &BigInt, odd: bool) -> BigInt {
        let s = s();
        let x2 = round_div(&(x * x), &s);
        let mut term = if odd { x.clone() } else { s.clone() };
        let mut sum = BigInt::zero();
        let mut n: u32 = if odd { 1 } else { 0 };
        loop {
            if term.is_zero() {
                return sum;
            }
            sum += &term;
            term = -round_div(&(&term * &x2), &(&s * BigInt::from((n + 1) * (n + 2))));
            n += 2;
        }
    }
}

/// A value that is not exact, kept to [`KEEP`] significant digits.
fn kept(m: BigInt) -> Result<Rat, Refused> {
    Rat::from_fixed(m, WORK)?.round_sig(KEEP)
}

/// pi to [`KEEP`] significant digits.
pub fn pi() -> Result<Rat, Refused> {
    kept(fx::pi())
}

/// The square root; exact when both terms are squares.
pub fn sqrt(x: &Rat) -> Result<(Rat, bool), Refused> {
    if x.is_negative() {
        return refuse("the square root of a number below zero");
    }
    let (rn, rd) = (x.n.sqrt(), x.d.sqrt());
    if &rn * &rn == x.n && &rd * &rd == x.d {
        return Ok((Rat::new(rn, rd)?, true));
    }
    // sqrt(n/d) = sqrt(n d) / d, worked with WORK more places.
    let m = (&x.n * &x.d * ten(2 * WORK)).sqrt();
    Ok((Rat::new(m, &x.d * ten(WORK))?.round_sig(KEEP)?, false))
}

/// exp(x), for |x| up to 2000.
pub fn exp(x: &Rat) -> Result<Rat, Refused> {
    if x.abs() > Rat::int(2000) {
        return refuse("exp of a number past 2000 in size is outside the working range");
    }
    if x.is_negative() {
        return Rat::int(1).div(&exp(&x.neg())?)?.round_sig(KEEP);
    }
    let (mut y, mut halvings) = (x.clone(), 0u32);
    let half = Rat::ratio(1, 2);
    while y > half {
        y = y.mul(&half)?;
        halvings += 1;
    }
    let s = fx::s();
    let mut m = fx::exp_small(&y.to_fixed(WORK));
    for _ in 0..halvings {
        m = round_div(&(&m * &m), &s);
    }
    kept(m)
}

/// The natural logarithm of x > 0.
pub fn ln(x: &Rat) -> Result<Rat, Refused> {
    if x.is_negative() || x.is_zero() {
        return refuse("ln of a number that is not above zero");
    }
    // x = y 2^k with y in [1/2, 2); ln x = k ln 2 + 2 atanh((y-1)/(y+1)).
    let k = x.n.bits() as i64 - x.d.bits() as i64;
    let y = if k >= 0 {
        Rat::new(x.n.clone(), &x.d << k as usize)?
    } else {
        Rat::new(&x.n << (-k) as usize, x.d.clone())?
    };
    let z = y.sub(&Rat::int(1))?.div(&y.add(&Rat::int(1))?)?;
    let m = BigInt::from(2) * fx::atanh(&z.to_fixed(WORK)) + BigInt::from(k) * fx::ln2();
    kept(m)
}

/// sin (odd) or cos of x radians.
pub fn wave(x: &Rat, odd: bool) -> Result<Rat, Refused> {
    if x.abs() > Rat::int(1_000_000) {
        return refuse("an angle past a million radians is outside the working range");
    }
    let two_pi = BigInt::from(2) * fx::pi();
    let xf = x.to_fixed(WORK);
    let r = xf.mod_floor(&two_pi);
    kept(fx::wave(&r, odd))
}

/// x^b for a broken power b: exp(b ln x); x must not be below zero.
pub fn pow_broken(x: &Rat, b: &Rat) -> Result<Rat, Refused> {
    if x.is_negative() {
        return refuse("a broken power of a number below zero");
    }
    if x.is_zero() {
        return if b.is_negative() {
            refuse("division by zero")
        } else {
            Ok(Rat::int(0))
        };
    }
    exp(&b.mul(&ln(x)?)?)
}

/// The decimal text of x: exact if it ends within 40 characters, else
/// `digits` significant figures, rounded half to even.
pub fn written(x: &Rat, digits: u32) -> String {
    if x.terminates() {
        let mut places = 0u32;
        while !(&x.n * ten(places) % &x.d).is_zero() {
            places += 1;
        }
        let text = fixed_text(&x.to_fixed(places), places);
        if text.len() < 40 {
            return text;
        }
    }
    let Some(e) = x.exponent() else {
        return "0".to_string();
    };
    let places = i64::from(digits) - 1 - e;
    if places >= 0 {
        fixed_text(&x.to_fixed(places as u32), places as u32)
    } else {
        let k = ten((-places) as u32);
        (round_div(&x.n, &(&x.d * &k)) * k).to_string()
    }
}

fn fixed_text(m: &BigInt, places: u32) -> String {
    let neg = m.sign() == Sign::Minus;
    let digits = m.abs().to_string();
    let p = places as usize;
    let body = if p == 0 {
        digits
    } else if digits.len() > p {
        format!(
            "{}.{}",
            &digits[..digits.len() - p],
            &digits[digits.len() - p..]
        )
    } else {
        format!("0.{}{}", "0".repeat(p - digits.len()), digits)
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(t: &str) -> Rat {
        Rat::parse(t).unwrap()
    }

    #[test]
    fn reads_decimals_exactly() {
        assert_eq!(r("0.1").add(&r("0.2")).unwrap(), r("0.3"));
        assert_eq!(r("2.1e11"), Rat::int(210_000_000_000));
        assert_eq!(r("-1,234.5"), Rat::ratio(-2469, 2));
        assert_eq!(r("3/4"), Rat::ratio(3, 4));
        assert_eq!(r(".5"), Rat::ratio(1, 2));
        for bad in ["", "1.2.3", "e5", "1e9999", "abc", "-"] {
            assert!(Rat::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn steel_stiffness_in_pascals_holds_with_no_loss() {
        // The case Q32.31 (max about 4.29e9) cannot hold.
        let e = r("200e9");
        let i = r("8.33e-6");
        let ei = e.mul(&i).unwrap();
        assert_eq!(ei, Rat::int(1_666_000));
        assert_eq!(written(&e, 12), "200000000000");
    }

    #[test]
    fn a_runaway_value_is_refused_not_clamped() {
        assert!(r("10").powi(100_000).is_err());
        assert!(r("1e1000")
            .mul(&r("1e1000"))
            .unwrap()
            .mul(&r("1e1000"))
            .is_err());
        assert!(Rat::int(1).div(&Rat::int(0)).is_err());
    }

    #[test]
    fn writes_exact_values_exactly_and_others_to_figures() {
        assert_eq!(written(&r("0.3048"), 12), "0.3048");
        assert_eq!(written(&Rat::ratio(1, 3), 12), "0.333333333333");
        assert_eq!(written(&Rat::ratio(-2, 3), 4), "-0.6667");
        assert_eq!(
            written(&Rat::ratio(2, 3).mul(&r("1e20")).unwrap(), 4),
            "66670000000000000000"
        );
        assert_eq!(written(&Rat::int(0), 12), "0");
        // Half to even.
        assert_eq!(r("2.5").to_fixed(0), BigInt::from(2));
        assert_eq!(r("3.5").to_fixed(0), BigInt::from(4));
        assert_eq!(r("-2.5").to_fixed(0), BigInt::from(-2));
        assert_eq!(
            written(
                &r("0.125")
                    .add(&Rat::ratio(1, 3_000_000_000_000_000))
                    .unwrap(),
                2
            ),
            "0.13"
        );
    }

    #[test]
    fn exponent_of_the_leading_digit() {
        assert_eq!(r("999").exponent(), Some(2));
        assert_eq!(r("1000").exponent(), Some(3));
        assert_eq!(r("0.001").exponent(), Some(-3));
        assert_eq!(r("-0.00099").exponent(), Some(-4));
        assert_eq!(Rat::ratio(1, 3).exponent(), Some(-1));
    }

    /// |a - b| <= 10^-places * max(1, |b|)
    fn near(a: &Rat, b: &Rat, places: u32) -> bool {
        let tol = Rat::new(BigInt::one(), ten(places)).unwrap();
        let scale = if b.abs() > Rat::int(1) {
            b.abs()
        } else {
            Rat::int(1)
        };
        a.sub(b).unwrap().abs() <= tol.mul(&scale).unwrap()
    }

    #[test]
    fn functions_agree_with_their_inverses_and_identities() {
        for t in ["2", "0.5", "1e-9", "123456.789", "2e11"] {
            let x = r(t);
            assert!(near(&exp(&ln(&x).unwrap()).unwrap(), &x, 70), "{t}");
            let (s, exact) = sqrt(&x).unwrap();
            assert!(!exact || x.is_integer());
            assert!(near(&s.mul(&s).unwrap(), &x, 70), "{t}");
        }
        assert_eq!(sqrt(&r("2.25")).unwrap(), (r("1.5"), true));
        for t in ["0", "0.3", "1", "-2.5", "100", "1000.25"] {
            let x = r(t);
            let (s, c) = (wave(&x, true).unwrap(), wave(&x, false).unwrap());
            let one = s.mul(&s).unwrap().add(&c.mul(&c).unwrap()).unwrap();
            assert!(near(&one, &Rat::int(1), 70), "{t}");
        }
        let p = pi().unwrap();
        assert!(near(&wave(&p, true).unwrap(), &Rat::int(0), 70));
        assert!(near(&wave(&p, false).unwrap(), &Rat::int(-1), 70));
        // e^(i pi) aside: ln(e) = 1 and exp(-x) exp(x) = 1.
        assert!(near(
            &ln(&exp(&Rat::int(1)).unwrap()).unwrap(),
            &Rat::int(1),
            70
        ));
        let x = r("37.5");
        assert!(near(
            &exp(&x.neg()).unwrap().mul(&exp(&x).unwrap()).unwrap(),
            &Rat::int(1),
            70
        ));
        // Broken powers: 8^(1/3) = 2, 2^0.5 = sqrt 2.
        assert!(near(
            &pow_broken(&Rat::int(8), &Rat::ratio(1, 3)).unwrap(),
            &Rat::int(2),
            70
        ));
        assert!(near(
            &pow_broken(&Rat::int(2), &r("0.5")).unwrap(),
            &sqrt(&Rat::int(2)).unwrap().0,
            70
        ));
    }

    #[test]
    fn functions_refuse_outside_their_domain() {
        assert!(ln(&Rat::int(0)).is_err());
        assert!(ln(&Rat::int(-1)).is_err());
        assert!(sqrt(&Rat::int(-4)).is_err());
        assert!(exp(&Rat::int(2001)).is_err());
        assert!(pow_broken(&Rat::int(-8), &Rat::ratio(1, 3)).is_err());
        assert!(pow_broken(&Rat::int(0), &Rat::ratio(-1, 2)).is_err());
    }
}
