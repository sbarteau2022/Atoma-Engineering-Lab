//! Exact rational numbers on big integers, and the fixed-point working of
//! the functions that have no exact value.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). No
//! source file is carried.
//!
//! Sums, differences, products, quotients and whole powers are exact: no
//! rounding happens between steps. The functions with no exact value are
//! worked here in fixed point, each to within [`slip`] of its true value;
//! [`crate::ball`] carries that and what was already not known. A number
//! whose numerator or denominator passes [`MAX_BITS`] is refused, never
//! clamped.

use num_bigint::{BigInt, Sign};
use num_integer::Integer;
use num_traits::{One, Signed, Zero};
use std::cmp::Ordering;
use std::fmt;

/// The largest numerator or denominator, in bits (about 2,466 digits).
pub const MAX_BITS: u64 = 8192;
/// Decimal places of the fixed-point working of the functions: enough for an
/// angle of a million radians; more are taken for a large broken power.
pub const WORK: u32 = 100;
/// Significant digits a value that is not exact keeps between steps.
pub const KEEP: u32 = 80;
/// The largest exponent of ten a decimal input may have.
const MAX_EXPONENT: i64 = 1000;

/// The longest number read, in characters: past [`MAX_BITS`] in any case, and
/// checked before a digit is read.
pub const MAX_NUMBER: usize = 4000;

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
    /// `n / d` in lowest terms. Refuses a zero denominator and a part over
    /// `MAX_BITS` bits.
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

    /// Largest whole number not above the value.
    pub fn floor(&self) -> Rat {
        Rat {
            n: self.n.div_floor(&self.d),
            d: BigInt::one(),
        }
    }

    /// Smallest whole number not below the value.
    pub fn ceil(&self) -> Rat {
        Rat {
            n: -((-&self.n).div_floor(&self.d)),
            d: BigInt::one(),
        }
    }

    /// Reads a decimal as written: `-1,234.5`, `2.1e11`, `3/4`. A comma is
    /// read only as a thousands separator: one to three digits, then groups
    /// of exactly three, before any point. Every other comma is refused, so a
    /// decimal comma (`1,5`) cannot pass as a whole number.
    pub fn parse(text: &str) -> Result<Rat, Refused> {
        if text.len() > MAX_NUMBER {
            return refuse(format!(
                "a number of over {MAX_NUMBER} characters is outside any working range"
            ));
        }
        let bad = || Refused(format!("{text:?} is not a number"));
        let t = text.trim();
        if let Some((a, b)) = t.split_once('/') {
            if b.contains('/') {
                return refuse(format!("{text:?}: write one fraction bar at most"));
            }
            return Rat::parse(a)?.div(&Rat::parse(b)?);
        }
        let t = Self::ungrouped(t)?;
        let (mantissa, exponent) = match t.find(['e', 'E']) {
            Some(i) => (&t[..i], t[i + 1..].parse::<i64>().map_err(|_| bad())?),
            None => (t.as_str(), 0),
        };
        if exponent.unsigned_abs() > MAX_EXPONENT as u64 {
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

    /// The text with its thousands separators taken out, or a refusal that
    /// names the comma it cannot read.
    fn ungrouped(t: &str) -> Result<String, Refused> {
        if !t.contains(',') {
            return Ok(t.replace('_', ""));
        }
        let body = t.trim_start_matches(['-', '+']);
        let whole = body.split(['.', 'e', 'E']).next().unwrap_or("");
        let groups: Vec<&str> = whole.split(',').collect();
        let grouped = !body[whole.len()..].contains(',')
            && (1..=3).contains(&groups[0].len())
            && groups[1..].iter().all(|g| g.len() == 3)
            && groups.iter().all(|g| g.chars().all(|c| c.is_ascii_digit()));
        if !grouped {
            return refuse(format!(
                "{t:?}: a comma is read only as a thousands separator (1,234,567.5); \
                 write a decimal comma as a point"
            ));
        }
        Ok(t.replace([',', '_'], ""))
    }

    /// The value times 10^`places`, rounded half to even.
    pub fn to_fixed(&self, places: u32) -> BigInt {
        round_div(&(&self.n * ten(places)), &self.d)
    }

    /// `m / 10^places`, the inverse of [`Rat::to_fixed`].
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
        // n/d is between 10^(e-1) and 10^(e+1): one comparison settles it.
        let (a, b) = scaled(&self.d, e);
        if a * &n < b {
            e -= 1;
        }
        Some(e)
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

    /// How many places after the point write the value in full; `None` when
    /// its decimal expansion does not end.
    pub fn places(&self) -> Option<u32> {
        let mut d = self.d.clone();
        let mut places = 0;
        for p in [2u32, 5] {
            let p = BigInt::from(p);
            let mut times = 0;
            while (&d % &p).is_zero() {
                d /= &p;
                times += 1;
            }
            places = places.max(times);
        }
        d.is_one().then_some(places)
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

/// Fixed-point working: integers m standing for m / s, s a power of ten.
mod fx {
    use super::*;
    use std::sync::OnceLock;

    /// exp of |x| <= 1/2 by its series.
    pub fn exp_small(x: &BigInt, s: &BigInt) -> BigInt {
        let (mut sum, mut term, mut k) = (s.clone(), s.clone(), 1u32);
        loop {
            term = round_div(&(&term * x), &(s * BigInt::from(k)));
            if term.is_zero() {
                return sum;
            }
            sum += &term;
            k += 1;
        }
    }

    /// atanh(z) for |z| <= 1/3: z + z^3/3 + z^5/5 + ...
    pub fn atanh(z: &BigInt, s: &BigInt) -> BigInt {
        let z2 = round_div(&(z * z), s);
        let (mut sum, mut power, mut k) = (z.clone(), z.clone(), 3u32);
        loop {
            power = round_div(&(&power * &z2), s);
            let term = round_div(&power, &BigInt::from(k));
            if term.is_zero() {
                return sum;
            }
            sum += term;
            k += 2;
        }
    }

    /// atan(1/k) for a whole k > 1: 1/k - 1/(3k^3) + 1/(5k^5) - ...
    pub fn atan_inv(k: u32, s: &BigInt) -> BigInt {
        let k2 = BigInt::from(k) * BigInt::from(k);
        let (mut power, mut sum, mut i, mut sign) =
            (round_div(s, &BigInt::from(k)), BigInt::zero(), 1u32, 1i32);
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

    /// Spare places a constant is worked with, so that what is given back is
    /// within one in the last place.
    const SPARE: u32 = 10;

    /// A constant at `places` places; the usual [`WORK`] ones are worked once.
    fn constant(
        places: u32,
        once: &'static OnceLock<BigInt>,
        work: fn(&BigInt) -> BigInt,
    ) -> BigInt {
        let at = |p: u32| round_div(&work(&ten(p + SPARE)), &ten(SPARE));
        if places == WORK {
            once.get_or_init(|| at(WORK)).clone()
        } else {
            at(places)
        }
    }

    /// pi by Machin's formula, 16 atan(1/5) - 4 atan(1/239).
    pub fn pi(places: u32) -> BigInt {
        static PI: OnceLock<BigInt> = OnceLock::new();
        constant(places, &PI, |s| {
            BigInt::from(16) * atan_inv(5, s) - BigInt::from(4) * atan_inv(239, s)
        })
    }

    /// ln 2 = 2 atanh(1/3).
    pub fn ln2(places: u32) -> BigInt {
        static LN2: OnceLock<BigInt> = OnceLock::new();
        constant(places, &LN2, |s| {
            BigInt::from(2) * atanh(&round_div(s, &BigInt::from(3)), s)
        })
    }

    /// atan(t) for 0 <= t <= 1: halved until at most 1/8, then its series.
    pub fn atan(t: &BigInt, s: &BigInt) -> BigInt {
        let eighth = round_div(s, &BigInt::from(8));
        let (mut t, mut halvings) = (t.clone(), 0u32);
        while t > eighth {
            // atan t = 2 atan(t / (1 + sqrt(1 + t^2)))
            let root = (s * s + &t * &t).sqrt();
            t = round_div(&(&t * s), &(s + root));
            halvings += 1;
        }
        let t2 = round_div(&(&t * &t), s);
        let (mut sum, mut power, mut k) = (t.clone(), t, 3u32);
        loop {
            power = -round_div(&(&power * &t2), s);
            let term = round_div(&power, &BigInt::from(k));
            if term.is_zero() {
                return sum << halvings as usize;
            }
            sum += term;
            k += 2;
        }
    }

    /// sin (odd) or cos of |x| <= 2 pi by its series.
    pub fn wave(x: &BigInt, odd: bool, s: &BigInt) -> BigInt {
        let x2 = round_div(&(x * x), s);
        let mut term = if odd { x.clone() } else { s.clone() };
        let mut sum = BigInt::zero();
        let mut n: u32 = if odd { 1 } else { 0 };
        loop {
            if term.is_zero() {
                return sum;
            }
            sum += &term;
            term = -round_div(&(&term * &x2), &(s * BigInt::from((n + 1) * (n + 2))));
            n += 2;
        }
    }
}

/// The places past which a result of this working is not counted on: each
/// function here is within 10^-(places - SPENT) of the true value (of a
/// root or an exponential, that part of it), the rounding of its steps and
/// the doubling of an argument's halvings counted.
const SPENT: u32 = 6;

/// How far a function worked at `places` places may be from the truth.
pub fn slip(places: u32) -> Rat {
    Rat::new(BigInt::one(), ten(places - SPENT)).expect("a fixed ratio")
}

/// pi.
pub fn pi_at(places: u32) -> Result<Rat, Refused> {
    Rat::from_fixed(fx::pi(places), places)
}

/// The square root of x >= 0, rounded down: exact when both terms are
/// squares, else `false` and within a part 10^-places of it.
pub fn sqrt_at(x: &Rat, places: u32) -> Result<(Rat, bool), Refused> {
    let (rn, rd) = (x.n.sqrt(), x.d.sqrt());
    if &rn * &rn == x.n && &rd * &rd == x.d {
        return Ok((Rat::new(rn, rd)?, true));
    }
    // sqrt(n/d) = sqrt(n d) / d, worked with `places` more places.
    let m = (&x.n * &x.d * ten(2 * places)).sqrt();
    Ok((Rat::new(m, &x.d * ten(places))?, false))
}

/// exp(x), for x from 0 to 2000, to a part of itself.
pub fn exp_at(x: &Rat, places: u32) -> Result<Rat, Refused> {
    let (mut halved, mut halvings) = (x.n.clone(), 0u32);
    while halved > (&x.d << halvings as usize) >> 1usize {
        halvings += 1;
    }
    halved = round_div(&(halved * ten(places)), &(&x.d << halvings as usize));
    let s = ten(places);
    let mut m = fx::exp_small(&halved, &s);
    for _ in 0..halvings {
        m = round_div(&(&m * &m), &s);
    }
    Rat::new(m, s)
}

/// The natural logarithm of x > 0.
pub fn ln_at(x: &Rat, places: u32) -> Result<Rat, Refused> {
    // x = y 2^k with y in [1/2, 2); ln x = k ln 2 + 2 atanh((y-1)/(y+1)).
    let k = x.n.bits() as i64 - x.d.bits() as i64;
    let (n, d) = if k >= 0 {
        (x.n.clone(), &x.d << k as usize)
    } else {
        (&x.n << (-k) as usize, x.d.clone())
    };
    let s = ten(places);
    let z = round_div(&((&n - &d) * &s), &(n + d));
    let m = BigInt::from(2) * fx::atanh(&z, &s) + BigInt::from(k) * fx::ln2(places);
    Rat::from_fixed(m, places)
}

/// sin (odd) or cos of x radians, |x| at most a million.
pub fn wave_at(x: &Rat, odd: bool, places: u32) -> Result<Rat, Refused> {
    let two_pi = BigInt::from(2) * fx::pi(places);
    let r = x.to_fixed(places).mod_floor(&two_pi);
    Rat::from_fixed(fx::wave(&r, odd, &ten(places)), places)
}

/// The angle in radians, between -pi/2 and pi/2, whose tangent is x.
pub fn atan_at(x: &Rat, places: u32) -> Result<Rat, Refused> {
    let s = ten(places);
    let (n, d) = (x.n.abs(), x.d.clone());
    let m = if n <= d {
        fx::atan(&round_div(&(n * &s), &d), &s)
    } else {
        round_div(&fx::pi(places), &BigInt::from(2)) - fx::atan(&round_div(&(d * &s), &n), &s)
    };
    Rat::from_fixed(if x.is_negative() { -m } else { m }, places)
}

/// The decimal text of x: exact if it has under 40 characters, else
/// `digits` significant figures, rounded half to even.
pub fn written(x: &Rat, digits: u32) -> String {
    // Forty places are forty characters at least.
    if let Some(places) = x.places().filter(|p| *p < 40) {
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
        // All 39 characters of a value stand, but not 40.
        let long = format!("1{}1", "0".repeat(37));
        assert_eq!(written(&r(&long), 12), long);
        let longer = format!("1{}1", "0".repeat(38));
        assert_eq!(written(&r(&longer), 12), format!("1{}", "0".repeat(39)));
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

    #[test]
    fn commas_are_thousands_separators_only() {
        assert_eq!(r("1,234,567.5"), Rat::ratio(2_469_135, 2));
        assert_eq!(r("-12,345"), Rat::int(-12_345));
        for bad in [
            "1,5", "0,25", "1,23,4", "1,2345", ",123", "1.234,5", "12,34e3",
        ] {
            let e = Rat::parse(bad).unwrap_err().0;
            assert!(e.contains("thousands separator"), "{bad}: {e}");
        }
    }

    #[test]
    fn long_or_deep_numbers_are_refused_before_reading() {
        let slashes = vec!["1"; 200_000].join("/");
        assert!(Rat::parse(&slashes).unwrap_err().0.contains("characters"));
        assert!(Rat::parse("1/2/3")
            .unwrap_err()
            .0
            .contains("one fraction bar"));
        let digits = "9".repeat(1_000_000);
        let t = std::time::Instant::now();
        assert!(Rat::parse(&digits).is_err());
        assert!(t.elapsed().as_millis() < 100);
        assert!(Rat::parse("1e-9223372036854775808").is_err());
        assert!(Rat::parse("1e9223372036854775807").is_err());
    }

    #[test]
    fn a_sign_is_read_once() {
        for text in ["+-5", "--5", "-+5", "++5"] {
            assert!(Rat::parse(text).is_err(), "{text}");
        }
    }

    #[test]
    fn a_working_is_good_to_six_places_short_of_its_own() {
        assert_eq!(slip(100), r("1e-94"));
        assert_eq!(slip(20), r("1e-14"));
    }

    #[test]
    fn a_number_is_exact_up_to_39_characters() {
        // 1 + 2^-37 ends in 37 places (39 characters), 1 + 2^-38 in 38.
        for (k, exact) in [(37, true), (38, false)] {
            let x = Rat::int(1).add(&Rat::int(2).powi(-k).unwrap()).unwrap();
            assert_eq!(written(&x, 12).len(), if exact { 39 } else { 13 }, "{k}");
        }
    }
}
