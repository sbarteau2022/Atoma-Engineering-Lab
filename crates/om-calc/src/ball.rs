//! A value and how far it may be from the truth: what every operation does
//! to both.
//!
//! Provenance: written in this repository (2026-12-29, crate audit of
//! om-calc). The rules are those of midpoint and radius arithmetic.
//!
//! The true value of a [`Ball`] is within `off` of `at`; `off` zero is an
//! exact value. `off` is rounded up to [`OFF_DIGITS`] digits, so it stays
//! small, and is never rounded down. Three things follow:
//!
//! - a ball that holds zero is zero as far as known: `at` is set to 0, the
//!   bound widened to still hold what it held, and dividing by it is refused;
//! - an edge (the end of a table, of a domain, a whole number) within the
//!   bound of a value is that edge;
//! - a value of which too few digits are known is not written ([`Ball::known`]).
//!
//! Each function adds its own working error ([`num::slip`]) to what the
//! argument's bound does, by the largest slope of the function over it.

use crate::num::{self, refuse, Rat, Refused, KEEP, WORK};
use num_bigint::BigInt;
use num_integer::Integer;

/// Digits a bound is held to.
pub const OFF_DIGITS: u32 = 3;
/// The widest bound under which a value is taken for a whole number.
const WHOLE: i64 = 12;
/// The widest bound under which a power is taken for the whole number at it.
const POWER: i64 = 30;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ball {
    pub at: Rat,
    /// Never below zero.
    pub off: Rat,
    /// Whether a function's working went into it: such a value is cut to
    /// [`KEEP`] digits between steps. The degree's scale alone is not one, so
    /// that angles in degrees add and divide back to whole numbers.
    pub worked: bool,
}

/// 10^e.
fn tens(e: i64) -> Result<Rat, Refused> {
    Rat::int(10).powi(e)
}

/// A bound rounded up to [`OFF_DIGITS`] significant digits.
fn up(x: &Rat) -> Result<Rat, Refused> {
    let Some(e) = x.exponent() else {
        return Ok(x.clone());
    };
    let step = tens(e + 1 - i64::from(OFF_DIGITS))?;
    let steps = x.div(&step)?;
    Rat::new(steps.numer().div_ceil(steps.denom()), BigInt::from(1))?.mul(&step)
}

/// A number not below the square root of x >= 0.
fn root_above(x: &Rat) -> Result<Rat, Refused> {
    let (root, exact) = num::sqrt_at(x, WORK)?;
    if exact {
        Ok(root)
    } else {
        root.mul(&Rat::int(1).add(&num::slip(WORK))?)
    }
}

impl Ball {
    pub fn exact(at: Rat) -> Ball {
        Ball {
            at,
            off: Rat::int(0),
            worked: false,
        }
    }

    pub fn int(v: i64) -> Ball {
        Ball::exact(Rat::int(v))
    }

    /// `at` within `off` (not below zero).
    pub fn new(at: Rat, off: Rat) -> Result<Ball, Refused> {
        let off = up(&off)?;
        if !off.is_zero() && at.abs() <= off {
            let off = up(&off.add(&at.abs())?)?;
            return Ok(Ball {
                at: Rat::int(0),
                off,
                worked: false,
            });
        }
        Ok(Ball {
            at,
            off,
            worked: false,
        })
    }

    /// This value, worked if it is already or `worked` says so.
    fn marked(mut self, worked: bool) -> Ball {
        self.worked |= worked;
        self
    }

    pub fn is_exact(&self) -> bool {
        self.off.is_zero()
    }

    /// A worked value cut to [`KEEP`] significant digits, the cut counted.
    pub fn keep(self) -> Result<Ball, Refused> {
        if !self.worked {
            return Ok(self);
        }
        let at = self.at.round_sig(KEEP)?;
        let cut = at.sub(&self.at)?.abs();
        Ok(Ball::new(at, self.off.add(&cut)?)?.marked(true))
    }

    /// Whether `digits` significant digits are known; of a zero, that many
    /// places after the point.
    pub fn known(&self, digits: u32) -> Result<bool, Refused> {
        let part = tens(-i64::from(digits))?;
        Ok(self.is_exact()
            || if self.at.is_zero() {
                self.off <= part
            } else {
                self.off <= self.at.abs().mul(&part)?
            })
    }

    pub fn neg(&self) -> Ball {
        Ball {
            at: self.at.neg(),
            ..self.clone()
        }
    }

    pub fn abs(&self) -> Ball {
        Ball {
            at: self.at.abs(),
            ..self.clone()
        }
    }

    pub fn add(&self, o: &Ball) -> Result<Ball, Refused> {
        let sum = Ball::new(self.at.add(&o.at)?, self.off.add(&o.off)?)?;
        Ok(sum.marked(self.worked || o.worked))
    }

    pub fn sub(&self, o: &Ball) -> Result<Ball, Refused> {
        self.add(&o.neg())
    }

    /// |a| eb + |b| ea + ea eb.
    pub fn mul(&self, o: &Ball) -> Result<Ball, Refused> {
        let off = up(&self.at.abs().mul(&o.off)?)?
            .add(&up(&o.at.abs().mul(&self.off)?)?)?
            .add(&up(&self.off.mul(&o.off)?)?)?;
        let product = Ball::new(self.at.mul(&o.at)?, off)?;
        Ok(product.marked(self.worked || o.worked))
    }

    /// (ea + |a/b| eb) / (|b| - eb); a divisor that holds zero is refused.
    pub fn div(&self, o: &Ball) -> Result<Ball, Refused> {
        if o.at.is_zero() {
            return refuse(if o.is_exact() {
                "division by zero"
            } else {
                "division by zero: the divisor is zero as far as it is known"
            });
        }
        let at = self.at.div(&o.at)?;
        let top = self.off.add(&up(&at.abs().mul(&o.off)?)?)?;
        let off = if top.is_zero() {
            top
        } else {
            top.div(&o.at.abs().sub(&o.off)?)?
        };
        Ok(Ball::new(at, off)?.marked(self.worked || o.worked))
    }

    /// A whole power: (1 + r)^n - 1 <= 2 n r while n r <= 1.
    pub fn powi(&self, n: i64) -> Result<Ball, Refused> {
        if self.is_exact() {
            return Ok(Ball::exact(self.at.powi(n)?));
        }
        if n == 0 {
            return Ok(Ball::int(1));
        }
        if n == 1 {
            return Ok(self.clone());
        }
        if n < 0 {
            let under = self.powi(n.checked_neg().ok_or_else(too_large)?)?;
            return Ball::int(1).div(&under);
        }
        if self.at.is_zero() {
            // Below one, a power is no further from zero than its base.
            let off = if self.off <= Rat::int(1) {
                self.off.clone()
            } else {
                self.off.powi(n)?
            };
            return Ok(Ball::new(Rat::int(0), off)?.marked(self.worked));
        }
        let at = self.at.powi(n)?;
        let spread = up(&self.off.div(&self.at.abs())?)?.mul(&Rat::int(n))?;
        if spread > Rat::int(1) {
            return unknown("the power");
        }
        let off = up(&at.abs())?.mul(&spread)?.mul(&Rat::int(2))?;
        Ok(Ball::new(at, off)?.marked(self.worked))
    }

    /// The whole number at or next to this one, when the bound is tight
    /// enough to take it for that.
    pub fn whole(&self) -> Result<Option<Rat>, Refused> {
        let near = self.at.add(&Rat::ratio(1, 2))?.floor();
        let taken = self.off <= tens(-POWER)? && near.sub(&self.at)?.abs() <= self.off;
        Ok(taken.then_some(near))
    }

    /// The floor (`up` false) or the ceiling. A whole number within the bound
    /// is the answer; more than one, or a bound too wide to say, is refused.
    pub fn round_to_whole(&self, ceil: bool) -> Result<Ball, Refused> {
        let plain = |x: &Rat| if ceil { x.ceil() } else { x.floor() };
        if self.is_exact() {
            return Ok(Ball::exact(plain(&self.at)));
        }
        let low = self.at.sub(&self.off)?.ceil();
        let high = self.at.add(&self.off)?.floor();
        if low > high {
            Ok(Ball::exact(plain(&self.at)))
        } else if low == high && self.off <= tens(-WHOLE)? {
            Ok(Ball::exact(low))
        } else {
            unknown(if ceil { "ceil" } else { "floor" })
        }
    }

    /// The larger (`larger`) or smaller of two. Where their bounds overlap,
    /// either may be it, so the wider bound stands.
    pub fn pick(self, o: Ball, larger: bool) -> Result<Ball, Refused> {
        let take = if larger {
            o.at > self.at
        } else {
            o.at < self.at
        };
        let (won, lost) = if take { (o, self) } else { (self, o) };
        let apart = won.at.sub(&lost.at)?.abs();
        if apart > won.off.add(&lost.off)? || won.off >= lost.off {
            return Ok(won);
        }
        Ok(Ball::new(won.at, lost.off)?.marked(won.worked))
    }

    pub fn pi() -> Result<Ball, Refused> {
        Ball::new(num::pi_at(WORK)?, num::slip(WORK))?
            .marked(true)
            .keep()
    }

    /// A function's result: its working value, the working's own error and
    /// what the argument's bound does to it.
    fn worked(value: Rat, work: Rat, argument: Rat) -> Result<Ball, Refused> {
        Ball::new(value, work.add(&argument)?)?.marked(true).keep()
    }

    /// As [`Ball::worked`], with an absolute working error. An exact argument
    /// whose result is nearly zero has fewer than [`KEEP`] digits in the
    /// working: refused, never passed on with digits it does not have.
    fn held(&self, value: Rat, argument: Rat) -> Result<Ball, Refused> {
        near_zero(self, &value)?;
        Ball::worked(value, num::slip(WORK), argument)
    }

    /// The square root; exact when the value is and both its terms are
    /// squares.
    pub fn sqrt(&self) -> Result<Ball, Refused> {
        if self.at.is_negative() {
            return refuse("the square root of a number below zero");
        }
        if self.at.is_zero() {
            return Ok(Ball::new(Rat::int(0), root_above(&self.off)?)?.marked(self.worked));
        }
        let (root, exact) = num::sqrt_at(&self.at, WORK)?;
        let work = if exact {
            Rat::int(0)
        } else {
            root.mul(&num::slip(WORK))?
        };
        // sqrt(a + d) - sqrt(a) = d / (sqrt(a + d) + sqrt(a)).
        let argument = if self.is_exact() {
            Rat::int(0)
        } else {
            self.off.div(&root.sub(&work)?)?
        };
        if exact {
            return Ball::new(root, argument)?.marked(self.worked).keep();
        }
        Ball::worked(root, work, argument)
    }

    pub fn exp(&self) -> Result<Ball, Refused> {
        if self.at.abs() > Rat::int(2000) {
            return refuse("exp of a number past 2000 in size is outside the working range");
        }
        if self.at.is_zero() && self.is_exact() {
            return Ok(Ball::int(1));
        }
        if self.off > Rat::ratio(1, 2) {
            return unknown("exp");
        }
        if self.at.is_negative() {
            return Ball::int(1).div(&self.neg().exp()?)?.keep();
        }
        let value = num::exp_at(&self.at, WORK)?;
        let work = value.mul(&num::slip(WORK))?;
        // exp(d) - 1 <= d + d^2 while d <= 1.
        let spread = self.off.add(&self.off.mul(&self.off)?)?;
        let argument = value.add(&work)?.mul(&spread)?;
        Ball::worked(value, work, argument)
    }

    /// The bound of ln over the argument's: its slope is at most 1/(a - e).
    fn ln_spread(&self) -> Result<Rat, Refused> {
        if self.at.is_negative() || self.at.is_zero() {
            return refuse("ln of a number that is not above zero");
        }
        if self.is_exact() {
            return Ok(Rat::int(0));
        }
        self.off.div(&self.at.sub(&self.off)?)
    }

    pub fn ln(&self) -> Result<Ball, Refused> {
        let spread = self.ln_spread()?;
        if self.at == Rat::int(1) && self.is_exact() {
            return Ok(Ball::int(0));
        }
        self.held(num::ln_at(&self.at, WORK)?, spread)
    }

    pub fn log10(&self) -> Result<Ball, Refused> {
        self.ln()?.div(&Ball::int(10).ln()?)?.keep()
    }

    /// sin (`odd`) or cos, in radians.
    pub fn wave(&self, odd: bool) -> Result<Ball, Refused> {
        if self.at.abs() > Rat::int(1_000_000) {
            return refuse("an angle past a million radians is outside the working range");
        }
        if self.at.is_zero() && self.is_exact() {
            return Ok(Ball::int(i64::from(!odd)));
        }
        // Neither has a slope above 1.
        self.held(num::wave_at(&self.at, odd, WORK)?, self.off.clone())
    }

    pub fn atan(&self) -> Result<Ball, Refused> {
        if self.at.is_zero() && self.is_exact() {
            return Ok(Ball::int(0));
        }
        // The slope is 1/(1 + x^2), at most 10^-2k where |x| >= 10^k > 1.
        let least = self.at.abs().sub(&self.off)?;
        let spread = match least.exponent() {
            Some(k) if least > Rat::int(1) => self.off.mul(&tens(-2 * k)?)?,
            _ => self.off.clone(),
        };
        self.held(num::atan_at(&self.at, WORK)?, spread)
    }

    /// Whether the argument of asin or acos is at an end of its domain, or
    /// within its bound of one; refused when it is past by more than that.
    fn at_end(&self, name: &str) -> Result<bool, Refused> {
        let size = self.at.abs();
        if size.sub(&self.off)? > Rat::int(1) {
            return refuse(format!("{name} of a number not between -1 and 1"));
        }
        Ok(size.add(&self.off)? >= Rat::int(1))
    }

    /// The spread of asin and acos: at an end, where the slope has no bound,
    /// by |angle| <= 3 sqrt(1 - |x|); else by the slope 1/sqrt(1 - x^2) at
    /// the far side of the argument's bound.
    fn arc_spread(&self, end: bool) -> Result<Rat, Refused> {
        if self.is_exact() {
            return Ok(Rat::int(0));
        }
        let one = Rat::int(1);
        if end {
            let gap = one.sub(&self.at.abs().sub(&self.off)?)?;
            return root_above(&gap)?.mul(&Rat::int(3));
        }
        let far = self.at.abs().add(&self.off)?;
        let (slope, _) = num::sqrt_at(&one.sub(&far.mul(&far)?)?, WORK)?;
        self.off.div(&slope)
    }

    pub fn asin(&self) -> Result<Ball, Refused> {
        let end = self.at_end("asin")?;
        if self.at.is_zero() && self.is_exact() {
            return Ok(Ball::int(0));
        }
        let spread = self.arc_spread(end)?;
        if end {
            let half = num::pi_at(WORK)?.mul(&Rat::ratio(1, 2))?;
            let value = if self.at.is_negative() {
                half.neg()
            } else {
                half
            };
            return Ball::worked(value, num::slip(WORK), spread);
        }
        // asin x = atan(x / sqrt(1 - x^2)).
        let one = Rat::int(1);
        let (side, _) = num::sqrt_at(&one.sub(&self.at.mul(&self.at)?)?, WORK)?;
        let slope = self.at.div(&side.round_sig(KEEP)?)?.round_sig(KEEP)?;
        let value = num::atan_at(&slope, WORK)?;
        near_zero(self, &value)?;
        let work = cuts(&value)?;
        Ball::worked(value, work, spread)
    }

    pub fn acos(&self) -> Result<Ball, Refused> {
        let end = self.at_end("acos")?;
        let one = Rat::int(1);
        if self.at == one && self.is_exact() {
            return Ok(Ball::int(0));
        }
        let spread = self.arc_spread(end)?;
        if self.at == one.neg() || (end && self.at.is_negative()) {
            return Ball::worked(num::pi_at(WORK)?, num::slip(WORK), spread);
        }
        if end {
            return Ok(Ball::new(Rat::int(0), spread)?.marked(true));
        }
        // acos x = 2 atan(sqrt((1 - x) / (1 + x))): no digits lost near 1.
        let (root, _) = num::sqrt_at(&one.sub(&self.at)?.div(&one.add(&self.at)?)?, WORK)?;
        let half = num::atan_at(&root.round_sig(KEEP)?, WORK)?;
        near_zero(self, &half)?;
        let half = half.round_sig(KEEP)?;
        let two = Rat::int(2);
        Ball::worked(half.mul(&two)?, cuts(&half)?.mul(&two)?, spread)
    }

    /// self^b for a broken power b: exp(b ln self).
    pub fn pow(&self, b: &Ball) -> Result<Ball, Refused> {
        if self.at.is_negative() {
            return refuse("a broken power of a number below zero");
        }
        if self.at.is_zero() {
            if b.at.is_negative() || b.at.is_zero() {
                return refuse("division by zero");
            }
            if self.is_exact() {
                return Ok(Ball::int(0));
            }
            // From 0 to e, the power is at most e to the least power, or to
            // the greatest where e is past one.
            let power = if self.off > Rat::int(1) {
                b.at.add(&b.off)?
            } else {
                b.at.sub(&b.off)?
            };
            let most = Ball::exact(self.off.clone()).pow(&Ball::exact(power))?;
            return Ok(Ball::new(Rat::int(0), most.at.add(&most.off)?)?.marked(true));
        }
        if self.at == Rat::int(1) && self.is_exact() {
            return Ok(Ball::int(1));
        }
        // The error of ln is multiplied by b: more places for a large one.
        let past = b.at.exponent().map_or(0, |e| e.max(6) - 6);
        let places = WORK + u32::try_from(past).map_err(|_| too_large())?;
        let spread = self.ln_spread()?;
        let ln = Ball::new(
            num::ln_at(&self.at, places)?,
            num::slip(places).add(&spread)?,
        )?;
        ln.mul(b)?.exp()
    }
}

/// The working error of an arc whose argument was cut to [`KEEP`] digits on
/// the way: its slope moves it by under one part in 10^79, each cut a half.
fn cuts(value: &Rat) -> Result<Rat, Refused> {
    num::slip(WORK).add(&value.abs().mul(&tens(1 - i64::from(KEEP))?)?)
}

/// An exact argument whose result is under 1e-8 has too few digits in the
/// working.
fn near_zero(argument: &Ball, value: &Rat) -> Result<(), Refused> {
    if argument.is_exact() && value.abs() < tens(-8)? {
        return refuse(format!(
            "the result is too close to zero to keep {KEEP} significant digits; \
             rewrite the formula so this is not worked near zero"
        ));
    }
    Ok(())
}

fn too_large() -> Refused {
    Refused("the power is too large".into())
}

fn unknown<T>(what: &str) -> Result<T, Refused> {
    refuse(format!(
        "{what}: its argument is not known well enough to say; rewrite the formula so it is \
         not a difference of nearly equal values"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(t: &str) -> Rat {
        Rat::parse(t).unwrap()
    }

    fn b(t: &str) -> Ball {
        Ball::exact(r(t))
    }

    /// |a - b| <= 10^-places * max(1, |b|)
    fn near(a: &Rat, b: &Rat, places: i64) -> bool {
        let scale = if b.abs() > Rat::int(1) {
            b.abs()
        } else {
            Rat::int(1)
        };
        a.sub(b).unwrap().abs() <= tens(-places).unwrap().mul(&scale).unwrap()
    }

    #[test]
    fn functions_agree_with_their_inverses_and_identities() {
        for t in ["2", "0.5", "1e-9", "123456.789", "2e11"] {
            let x = b(t);
            assert!(near(&x.ln().unwrap().exp().unwrap().at, &x.at, 70), "{t}");
            let s = x.sqrt().unwrap();
            assert!(!s.is_exact() || x.at.is_integer());
            assert!(near(&s.mul(&s).unwrap().at, &x.at, 70), "{t}");
        }
        assert_eq!(b("2.25").sqrt().unwrap(), b("1.5"));
        for t in ["0", "0.3", "1", "-2.5", "100", "1000.25"] {
            let x = b(t);
            let (s, c) = (x.wave(true).unwrap(), x.wave(false).unwrap());
            let one = s.mul(&s).unwrap().add(&c.mul(&c).unwrap()).unwrap();
            assert!(near(&one.at, &Rat::int(1), 70), "{t}");
        }
        let p = Ball::pi().unwrap();
        // sin of pi is zero as far as pi is known, and no further.
        let s = p.wave(true).unwrap();
        assert!(s.at.is_zero() && !s.is_exact() && s.off < r("1e-79"));
        assert!(near(&p.wave(false).unwrap().at, &Rat::int(-1), 70));
        // e^(i pi) aside: ln(e) = 1 and exp(-x) exp(x) = 1.
        let e = b("1").exp().unwrap();
        assert!(near(&e.ln().unwrap().at, &Rat::int(1), 70));
        let x = b("37.5");
        let both = x.neg().exp().unwrap().mul(&x.exp().unwrap()).unwrap();
        assert!(near(&both.at, &Rat::int(1), 70));
        // Broken powers: 8^(1/3) = 2, 2^0.5 = sqrt 2.
        let third = Ball::exact(Rat::ratio(1, 3));
        assert!(near(&b("8").pow(&third).unwrap().at, &Rat::int(2), 70));
        assert!(near(
            &b("2").pow(&b("0.5")).unwrap().at,
            &b("2").sqrt().unwrap().at,
            70
        ));
    }

    #[test]
    fn functions_refuse_outside_their_domain() {
        assert!(b("0").ln().is_err());
        assert!(b("-1").ln().is_err());
        assert!(b("-4").sqrt().is_err());
        assert!(b("2001").exp().is_err());
        let third = Ball::exact(Rat::ratio(1, 3));
        assert!(b("-8").pow(&third).is_err());
        assert!(b("0").pow(&b("-0.5")).is_err());
    }

    #[test]
    fn results_near_zero_are_refused_not_flattened() {
        let tiny = r("1e-100");
        assert!(Ball::exact(Rat::int(1).add(&tiny).unwrap()).ln().is_err());
        assert!(Ball::exact(tiny).wave(true).is_err());
        assert_eq!(b("1").ln().unwrap(), b("0"));
        assert_eq!(b("0").wave(true).unwrap(), b("0"));
        assert_eq!(b("0").wave(false).unwrap(), b("1"));
        // Small but well inside the working: still kept to 80 digits.
        let s = b("1e-5").wave(true).unwrap();
        assert!(near(
            &s.at,
            &r("9.99999999983333333333416666666666468253968254243827160493827e-6"),
            55
        ));
    }

    /// `at` within `off`.
    fn w(at: &str, off: &str) -> Ball {
        Ball::new(r(at), r(off)).unwrap()
    }

    fn refused(x: Result<Ball, Refused>, says: &str) {
        let why = x.unwrap_err().0;
        assert!(why.contains(says), "{says}: {why}");
    }

    /// Every ball the values at the ends and the middle of `a` and `b` can
    /// come to under `f` lies within `got`.
    fn holds(got: &Ball, a: &Ball, b: &Ball, f: impl Fn(&Rat, &Rat) -> Rat) {
        let points = |x: &Ball| {
            [
                x.at.sub(&x.off).unwrap(),
                x.at.clone(),
                x.at.add(&x.off).unwrap(),
            ]
        };
        for p in points(a) {
            for q in points(b) {
                let apart = f(&p, &q).sub(&got.at).unwrap().abs();
                assert!(apart <= got.off, "{p:?} {q:?}: {got:?}");
            }
        }
    }

    #[test]
    fn a_bound_is_rounded_up_and_a_value_within_it_is_zero() {
        assert_eq!(w("7", "1.2301").off, r("1.24"));
        assert_eq!(w("7", "1.23").off, r("1.23"));
        assert_eq!(w("1e9", "123401").off, r("124000"));
        assert_eq!(w("7", "0").off, r("0"));
        // At the bound and inside it: zero, the bound widened by the value.
        for (at, off) in [("2", "4"), ("-2", "4"), ("2", "5")] {
            let got = w(at, "2");
            assert_eq!(
                (got.at.clone(), got.off),
                (r("0"), r(off).min(r("4"))),
                "{at}"
            );
        }
        assert_eq!(w("2.01", "2").at, r("2.01"));
        assert_eq!(w("0", "0"), b("0"));
    }

    #[test]
    fn sums_products_and_quotients_hold_every_value_they_may_be() {
        let pairs = [
            (w("10", "0.5"), w("-3", "0.25")),
            (w("-4", "1"), w("8", "2")),
            (b("6"), w("1", "0.5")),
            (w("0", "0.5"), w("5", "1")),
        ];
        for (a, c) in &pairs {
            holds(&a.add(c).unwrap(), a, c, |p, q| p.add(q).unwrap());
            holds(&a.sub(c).unwrap(), a, c, |p, q| p.sub(q).unwrap());
            holds(&a.mul(c).unwrap(), a, c, |p, q| p.mul(q).unwrap());
            holds(&a.div(c).unwrap(), a, c, |p, q| p.div(q).unwrap());
        }
        // The rules themselves, so that no term of them is lost.
        assert_eq!(w("10", "1").add(&w("5", "2")).unwrap(), w("15", "3"));
        assert_eq!(w("10", "1").mul(&w("5", "2")).unwrap(), w("50", "27"));
        assert_eq!(w("12", "1").div(&w("4", "1")).unwrap(), w("3", "1.34"));
        assert_eq!(b("12").div(&b("4")).unwrap(), b("3"));
        assert_eq!(b("5").sub(&b("5")).unwrap(), b("0"));
        refused(b("1").div(&b("0")), "division by zero");
        let why = b("1").div(&w("1", "1")).unwrap_err().0;
        assert!(why.ends_with("as far as it is known"), "{why}");
        assert_eq!(w("-3", "1").abs(), w("3", "1"));
        assert_eq!(w("-3", "1").neg(), w("3", "1"));
    }

    #[test]
    fn whole_powers_hold_and_refuse_what_is_too_wide() {
        let a = w("10", "0.01");
        let got = a.powi(3).unwrap();
        holds(&got, &a, &b("0"), |p, _| p.powi(3).unwrap());
        assert_eq!(got.at, r("1000"));
        assert!(got.off < r("7"), "{got:?}");
        let inverse = a.powi(-2).unwrap();
        holds(&inverse, &a, &b("0"), |p, _| p.powi(-2).unwrap());
        assert_eq!(a.powi(0).unwrap(), b("1"));
        assert_eq!(a.powi(1).unwrap(), a);
        assert_eq!(b("3").powi(-1).unwrap(), Ball::exact(Rat::ratio(1, 3)));
        // n r = 1 is the widest the rule holds to.
        assert!(w("10", "1").powi(10).is_ok());
        refused(w("10", "1.01").powi(10), "not known well enough");
        // Zero with a bound: below one a power is no further off.
        assert_eq!(w("0", "0.5").powi(7).unwrap(), w("0", "0.5"));
        assert_eq!(w("0", "3").powi(2).unwrap(), w("0", "9"));
        assert_eq!(w("0", "1").powi(2).unwrap(), w("0", "1"));
        refused(w("0", "0.5").powi(-1), "division by zero");
        refused(a.powi(i64::MIN), "too large");
        refused(b("2").powi(i64::MIN), "bits");
    }

    #[test]
    fn a_whole_number_within_the_bound_is_the_floor_and_the_ceiling() {
        for (ball, floor, ceil) in [
            (b("2.5"), "2", "3"),
            (b("-2.5"), "-3", "-2"),
            (w("2.5", "0.1"), "2", "3"),
            (w("2.9999999999999999", "1e-12"), "3", "3"),
            (w("3.0000000000000001", "1e-12"), "3", "3"),
            (w("2.999999999999", "1e-12"), "3", "3"),
            (w("-3", "1e-12"), "-3", "-3"),
        ] {
            assert_eq!(ball.round_to_whole(false).unwrap(), b(floor), "{ball:?}");
            assert_eq!(ball.round_to_whole(true).unwrap(), b(ceil), "{ball:?}");
        }
        refused(w("3", "1.01e-12").round_to_whole(false), "floor:");
        refused(w("3.4", "0.7").round_to_whole(true), "ceil:");
        // The same as a power: within 1e-30 of a whole number.
        assert_eq!(w("3", "1e-30").whole().unwrap(), Some(r("3")));
        assert_eq!(
            w("2.999999999999999999999999999998", "1e-30")
                .whole()
                .unwrap(),
            None
        );
        assert_eq!(w("3", "1.01e-30").whole().unwrap(), None);
        assert_eq!(b("-4").whole().unwrap(), Some(r("-4")));
        assert_eq!(b("2.5").whole().unwrap(), None);
    }

    #[test]
    fn the_larger_of_two_that_overlap_has_the_wider_bound() {
        let (narrow, wide) = (w("10", "0.1"), w("9", "2"));
        for (larger, at, off) in [(true, "10", "2"), (false, "9", "2")] {
            for got in [
                narrow.clone().pick(wide.clone(), larger).unwrap(),
                wide.clone().pick(narrow.clone(), larger).unwrap(),
            ] {
                assert_eq!(got, w(at, off), "{larger}");
            }
        }
        // Apart: the winner's own bound.
        let far = w("100", "5");
        assert_eq!(narrow.clone().pick(far.clone(), true).unwrap(), far);
        assert_eq!(far.pick(narrow.clone(), false).unwrap(), narrow);
        // Just touching is overlapping.
        assert_eq!(w("10", "1").pick(w("8", "1"), true).unwrap(), w("10", "1"));
        assert_eq!(
            w("10", "0.5").pick(w("8", "1.5"), true).unwrap(),
            w("10", "1.5")
        );
        assert_eq!(
            w("10", "0.5").pick(w("8", "1.4"), true).unwrap(),
            w("10", "0.5")
        );
        // A winner inside the loser's bound of zero is zero as far as known.
        assert!(w("1", "0.1").pick(w("-1", "5"), true).unwrap().at.is_zero());
    }

    #[test]
    fn digits_are_known_to_the_bound_and_no_further() {
        assert!(w("2", "2e-12").known(12).unwrap());
        assert!(!w("2", "2.01e-12").known(12).unwrap());
        assert!(w("-2", "2e-12").known(12).unwrap());
        assert!(w("0", "1e-12").known(12).unwrap());
        assert!(!w("0", "1.01e-12").known(12).unwrap());
        assert!(b("0").known(12).unwrap());
    }

    #[test]
    fn what_is_not_known_of_an_argument_passes_to_the_result() {
        // Roots: exact of a square, and the slope 1/(2 sqrt) inside 1/sqrt.
        assert_eq!(w("4", "0.02").sqrt().unwrap(), w("2", "0.01"));
        let s = w("2", "0.02").sqrt().unwrap();
        assert!(s.off >= r("0.00709") && s.off < r("0.02"), "{s:?}");
        let zero = w("0", "1e-10").sqrt().unwrap();
        assert!(zero.at.is_zero() && zero.off >= r("1e-5") && zero.off < r("1.02e-5"));
        assert_eq!(b("0").sqrt().unwrap(), b("0"));
        // exp: up to half a unit of the argument.
        let e = w("1", "0.5").exp().unwrap();
        assert!(e.off >= r("1.77") && e.off < r("3"), "{e:?}");
        refused(w("1", "0.501").exp(), "exp: its argument is not known");
        assert!(b("2000").exp().is_ok() && b("-2000").exp().is_ok());
        refused(b("2000.001").exp(), "past 2000");
        refused(b("-2000.001").exp(), "past 2000");
        assert_eq!(b("0").exp().unwrap(), b("1"));
        // ln and log10: the slope at the near side.
        let l = w("10", "1").ln().unwrap();
        assert!(l.off >= r("0.111") && l.off <= r("0.113"), "{l:?}");
        let l = w("10", "1").log10().unwrap();
        assert!(l.off >= r("0.045") && l.off < r("0.12"), "{l:?}");
        let one = b("1").log10().unwrap();
        assert!(one.at.is_zero() && one.is_exact(), "{one:?}");
        refused(w("0", "1").ln(), "not above zero");
        refused(b("-1").log10(), "not above zero");
        // Waves: a slope of one at most.
        for odd in [true, false] {
            let got = w("1", "0.001").wave(odd).unwrap();
            assert!(got.off >= r("0.001") && got.off <= r("0.00102"), "{got:?}");
            assert!(b("1000000").wave(odd).is_ok() && b("-1000000").wave(odd).is_ok());
            refused(b("1000000.001").wave(odd), "million radians");
            refused(b("-1000000.001").wave(odd), "million radians");
        }
        // atan: the slope 1/(1 + x^2), taken as 10^-2k past 10^k.
        assert!(w("0.5", "0.001").atan().unwrap().off <= r("0.00102"));
        assert!(w("1.001", "0.001").atan().unwrap().off <= r("0.00102"));
        let two = w("2", "0.001").atan().unwrap();
        assert!(two.off >= r("0.001") && two.off <= r("0.00103"), "{two:?}");
        assert!(w("101", "0.001").atan().unwrap().off < r("1.1e-7"));
        assert_eq!(b("0").atan().unwrap(), b("0"));
    }

    #[test]
    fn the_ends_of_asin_and_acos_are_met_within_the_bound() {
        let half_pi = Ball::pi()
            .unwrap()
            .mul(&Ball::exact(Rat::ratio(1, 2)))
            .unwrap();
        for (x, asin, acos) in [
            ("1", "1.5707963267949", "0"),
            ("-1", "-1.5707963267949", "3.1415926535898"),
        ] {
            for x in [b(x), w(x, "1e-20")] {
                let near = |got: Ball, want: &str| {
                    assert!(got.at.sub(&r(want)).unwrap().abs() <= r("1e-12"), "{got:?}");
                    assert!(got.off <= r("5e-10"), "{got:?}");
                };
                near(x.asin().unwrap(), asin);
                near(x.acos().unwrap(), acos);
            }
        }
        assert!(half_pi.at.sub(&b("1").asin().unwrap().at).unwrap().abs() < r("1e-78"));
        // Inside the bound of an end from either side: the end.
        for x in ["0.999", "1.001"] {
            assert!(w(x, "0.002").acos().unwrap().at.is_zero(), "{x}");
            let a = w(x, "0.002").asin().unwrap();
            assert!(a.at.sub(&half_pi.at).unwrap().abs() < r("1e-78"), "{x}");
            // 3 sqrt(0.003 or 0.001): the angle may be that far off.
            assert!(a.off > r("0.09") && a.off < r("0.17"), "{a:?}");
        }
        // Past the end by the bound exactly is the end; past that, refused.
        assert!(w("1.5", "0.5").asin().is_ok());
        refused(w("1.5", "0.4").asin(), "asin of a number not between");
        refused(w("-1.5", "0.4").acos(), "acos of a number not between");
        refused(b("1.000001").acos(), "not between");
        // Inside: the slope at the far side of the bound, 1/sqrt(1 - x^2).
        for x in ["0.5", "-0.5"] {
            for got in [w(x, "0.1").asin().unwrap(), w(x, "0.1").acos().unwrap()] {
                assert!(
                    got.off >= r("0.125") && got.off <= r("0.127"),
                    "{x}: {got:?}"
                );
            }
        }
        assert_eq!(b("0").asin().unwrap(), b("0"));
        assert_eq!(b("1").acos().unwrap(), b("0"));
    }

    #[test]
    fn a_broken_power_of_nothing_and_of_a_large_exponent() {
        assert_eq!(b("0").pow(&b("0.5")).unwrap(), b("0"));
        refused(b("0").pow(&b("-0.5")), "division by zero");
        refused(b("0").pow(&w("0", "1")), "division by zero");
        refused(w("0", "1e-4").pow(&b("-0.5")), "division by zero");
        refused(w("-1", "0.5").pow(&b("0.5")), "below zero");
        // From 0 to e the power is at most e^b.
        let small = w("0", "1e-4").pow(&b("0.5")).unwrap();
        assert!(small.at.is_zero() && small.off >= r("0.01") && small.off < r("0.0102"));
        let wide = w("0", "4").pow(&w("1", "0.5")).unwrap();
        assert!(wide.at.is_zero() && wide.off >= r("8") && wide.off < r("8.1"));
        assert_eq!(b("1").pow(&b("0.5")).unwrap(), b("1"));
        // b ln x = 1999.5: held to the promise with a large b too.
        let x = r("1.00000000000000000001");
        let got = Ball::exact(x)
            .pow(&b("199950000000000000000000.5"))
            .unwrap();
        assert!(got.off <= got.at.mul(&r("2e-79")).unwrap(), "{got:?}");
    }

    #[test]
    fn an_exact_result_under_the_working_is_refused_and_an_inexact_one_is_bounded() {
        assert!(b("1.1e-8").wave(true).is_ok());
        refused(b("0.99e-8").wave(true), "too close to zero");
        refused(b("0.99e-8").atan(), "too close to zero");
        refused(b("0.99e-8").asin(), "too close to zero");
        refused(b("1.0000000099").ln(), "too close to zero");
        refused(b("1.0000000099").log10(), "too close to zero");
        refused(b("0.99999999999999999999").acos(), "too close to zero");
        let tiny = w("1e-9", "1e-20").wave(true).unwrap();
        assert!(!tiny.at.is_zero() && tiny.off >= r("1e-20"));
    }

    #[test]
    fn a_worked_value_stays_marked_through_sums_products_and_quotients() {
        let worked = b("2").marked(true);
        let plain = b("3");
        for (x, y) in [(&worked, &plain), (&plain, &worked)] {
            assert!(x.add(y).unwrap().worked);
            assert!(x.mul(y).unwrap().worked);
            assert!(x.div(y).unwrap().worked);
        }
        assert!(!plain.add(&plain).unwrap().worked);
        // Of two equal values the first stands.
        for larger in [true, false] {
            assert!(worked
                .clone()
                .pick(plain.clone().marked(false), larger)
                .is_ok());
            let same = b("2").pick(worked.clone(), larger).unwrap();
            assert!(!same.worked, "{larger}");
        }
    }

    #[test]
    fn what_is_near_the_end_below_is_taken_for_the_end() {
        let got = w("-0.99999999999999999999", "2e-20").acos().unwrap();
        assert!(
            got.at.sub(&r("3.14159265358979")).unwrap().abs() < r("1e-9"),
            "{got:?}"
        );
        assert!(w("0", "1e-10").atan().is_ok());
        assert!(near_zero(&b("1"), &r("1e-8")).is_ok());
        assert!(near_zero(&b("1"), &r("0.99999e-8")).is_err());
        assert!(near_zero(&w("1", "1e-20"), &r("0.99999e-8")).is_ok());
    }

    /// The logarithm is worked with more places for a large power, and the
    /// answer (mpmath) still holds.
    #[test]
    fn a_large_broken_power_keeps_its_digits() {
        let base = Ball::exact(Rat::ratio(16384, 16383));
        let got = base.pow(&b("10000000.5")).unwrap();
        let want = r("1.20342370808301550553458307666e+265");
        let off = got.at.sub(&want).unwrap().abs().div(&want).unwrap();
        assert!(off < r("1e-28"), "{got:?}");
    }
}
