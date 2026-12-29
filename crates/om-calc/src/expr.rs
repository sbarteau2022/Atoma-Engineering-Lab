//! Formulas: read, then worked over the workbook's lines.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). The
//! rules: a formula names earlier lines; the only bare numbers it may hold
//! are 0, 1, 2 and the whole number of a power; any other number is a given
//! with a source. `pi` is a name. `**` is the power, right to left; `^` is
//! refused, not read as `**`.

use crate::ball::Ball;
use crate::num::{refuse, Rat, Refused, MAX_BITS};
use crate::units::{Dims, Quantity};
use std::collections::HashMap;

/// A read formula. Two formulas are the same formula when their trees are
/// equal, whatever their spacing and brackets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Expr {
    Name(String),
    /// A whole number as written.
    Int(i64),
    Neg(Box<Expr>),
    Bin(char, Box<Expr>, Box<Expr>),
    Pow(Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Name(String),
    Num(String),
    Op(char),
    Pow,
    Open,
    Close,
    Comma,
}

fn tokens(text: &str) -> Result<Vec<Tok>, Refused> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            ' ' | '\t' | '\n' | '\r' => i += 1,
            '+' | '-' | '/' => {
                out.push(Tok::Op(c));
                i += 1;
            }
            '*' => {
                if chars.get(i + 1) == Some(&'*') {
                    out.push(Tok::Pow);
                    i += 2;
                } else {
                    out.push(Tok::Op('*'));
                    i += 1;
                }
            }
            '^' => return refuse("write a power as **, not ^"),
            '(' => {
                out.push(Tok::Open);
                i += 1;
            }
            ')' => {
                out.push(Tok::Close);
                i += 1;
            }
            ',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '.') {
                    // An exponent's sign belongs to the number: 2e-3.
                    i += 1;
                    if matches!(chars[i - 1], 'e' | 'E') && matches!(chars.get(i), Some('+' | '-'))
                    {
                        i += 1;
                    }
                }
                out.push(Tok::Num(chars[start..i].iter().collect()));
            }
            c if c.is_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                out.push(Tok::Name(chars[start..i].iter().collect()));
            }
            other => return refuse(format!("the formula cannot be read at {other:?}")),
        }
    }
    Ok(out)
}

/// The longest formula read, in characters. A longer one is refused, so the
/// tree that evaluation walks stays shallow.
pub const MAX_FORMULA: usize = 1000;

/// How deep brackets, signs, powers and calls may nest.
pub const MAX_DEPTH: usize = 64;

impl Expr {
    /// Whether the formula names `name`.
    pub fn reads(&self, name: &str) -> bool {
        match self {
            Expr::Name(n) => n == name,
            Expr::Int(_) => false,
            Expr::Neg(x) => x.reads(name),
            Expr::Bin(_, a, b) | Expr::Pow(a, b) => a.reads(name) || b.reads(name),
            Expr::Call(_, args) => args.iter().any(|a| a.reads(name)),
        }
    }
}

struct Reader {
    toks: Vec<Tok>,
    at: usize,
    depth: usize,
}

impl Reader {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }

    fn take(&mut self) -> Option<Tok> {
        let t = self.toks.get(self.at).cloned();
        self.at += 1;
        t
    }

    /// One level deeper; refused past [`MAX_DEPTH`].
    fn deeper(&mut self) -> Result<(), Refused> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return refuse(format!(
                "the formula nests more than {MAX_DEPTH} deep; split it into lines"
            ));
        }
        Ok(())
    }

    fn sum(&mut self) -> Result<Expr, Refused> {
        self.deeper()?;
        let e = self.sum_inner();
        self.depth -= 1;
        e
    }

    fn sum_inner(&mut self) -> Result<Expr, Refused> {
        let mut left = self.product()?;
        while let Some(Tok::Op(op @ ('+' | '-'))) = self.peek().cloned() {
            self.at += 1;
            left = Expr::Bin(op, Box::new(left), Box::new(self.product()?));
        }
        Ok(left)
    }

    fn product(&mut self) -> Result<Expr, Refused> {
        let mut left = self.unary(false)?;
        while let Some(Tok::Op(op @ ('*' | '/'))) = self.peek().cloned() {
            self.at += 1;
            left = Expr::Bin(op, Box::new(left), Box::new(self.unary(false)?));
        }
        Ok(left)
    }

    /// `-x`, or a power. In an exponent a whole number may stand bare.
    fn unary(&mut self, exponent: bool) -> Result<Expr, Refused> {
        self.deeper()?;
        let e = self.unary_inner(exponent);
        self.depth -= 1;
        e
    }

    fn unary_inner(&mut self, exponent: bool) -> Result<Expr, Refused> {
        if self.peek() == Some(&Tok::Op('-')) {
            self.at += 1;
            return Ok(Expr::Neg(Box::new(self.unary(exponent)?)));
        }
        if self.peek() == Some(&Tok::Op('+')) {
            self.at += 1;
            return self.unary(exponent);
        }
        let base = self.atom(exponent)?;
        if self.peek() == Some(&Tok::Pow) {
            self.at += 1;
            // Right to left, as Python: a**b**c is a**(b**c); -a**2 is -(a**2).
            let power = self.unary(true)?;
            return Ok(Expr::Pow(Box::new(base), Box::new(power)));
        }
        Ok(base)
    }

    fn atom(&mut self, exponent: bool) -> Result<Expr, Refused> {
        match self.take() {
            Some(Tok::Num(text)) => match text.parse::<i64>() {
                Ok(v) if (0..=2).contains(&v) || exponent => Ok(Expr::Int(v)),
                _ => refuse(format!(
                    "the bare number {text} needs a source: enter it as a given"
                )),
            },
            Some(Tok::Name(name)) => {
                if self.peek() != Some(&Tok::Open) {
                    return Ok(Expr::Name(name));
                }
                self.at += 1;
                let mut args = Vec::new();
                if self.peek() != Some(&Tok::Close) {
                    loop {
                        args.push(self.sum()?);
                        match self.take() {
                            Some(Tok::Comma) => continue,
                            Some(Tok::Close) => break,
                            _ => return refuse("a call is not closed"),
                        }
                    }
                } else {
                    self.at += 1;
                }
                Ok(Expr::Call(name, args))
            }
            Some(Tok::Open) => {
                // A bracketed whole number in an exponent stays a whole number.
                let inner = if exponent {
                    let save = self.at;
                    match (self.take(), self.take()) {
                        (Some(Tok::Num(t)), Some(Tok::Close)) if t.parse::<i64>().is_ok() => {
                            return Ok(Expr::Int(t.parse().expect("checked")));
                        }
                        _ => {
                            self.at = save;
                            self.sum()?
                        }
                    }
                } else {
                    self.sum()?
                };
                match self.take() {
                    Some(Tok::Close) => Ok(inner),
                    _ => refuse("a bracket is not closed"),
                }
            }
            Some(other) => refuse(format!("the formula cannot be read at {other:?}")),
            None => refuse("the formula ends too soon"),
        }
    }
}

/// Reads a formula.
pub fn parse(text: &str) -> Result<Expr, Refused> {
    if text.chars().count() > MAX_FORMULA {
        return refuse(format!(
            "a formula of over {MAX_FORMULA} characters; split it into lines"
        ));
    }
    let mut r = Reader {
        toks: tokens(text)?,
        at: 0,
        depth: 0,
    };
    let e = r.sum()?;
    if r.at != r.toks.len() {
        return refuse(format!(
            "the formula cannot be read past {:?}",
            r.toks[r.at]
        ));
    }
    Ok(e)
}

fn plain<'a>(name: &str, q: &'a Quantity) -> Result<&'a Rat, Refused> {
    if !q.dims.is_empty() {
        return refuse(format!(
            "{name} of a quantity with a unit: {}",
            crate::units::dims_text(&q.dims)
        ));
    }
    Ok(&q.si)
}

fn power(a: &Quantity, b: &Quantity) -> Result<Quantity, Refused> {
    if !b.dims.is_empty() {
        return refuse("a power has a unit");
    }
    // A power within its bound of a whole number is that whole number.
    if let Some(n) = b.ball().whole()? {
        // Nothing is known of such a power of what may be zero or a hair off
        // it: by the least error in the power it is 0, 1 or past any size.
        if !b.is_exact() && a.si.is_zero() && !a.is_exact() {
            return refuse(
                "a power that is not exact, of a value that is zero as far as it is known",
            );
        }
        let e = i64::try_from(n.numer()).map_err(|_| Refused("the power is too large".into()))?;
        let mut value = a.ball().powi(e)?;
        if !b.is_exact() {
            // |ln |a|| is under the bits a number may hold, so a power off
            // by d moves the value by under twice that times d.
            let each = Rat::int(2 * MAX_BITS as i64);
            let size = value.at.abs().add(&value.off)?;
            let off = value.off.add(&size.mul(&each)?.mul(&b.off)?)?;
            value = Ball {
                worked: value.worked || b.worked,
                ..Ball::new(value.at, off)?
            };
        }
        return Ok(Quantity::of(value, a.dims_pow(e, 1)?));
    }
    if b.si.is_integer() {
        return refuse("the power is not known well enough to say which whole number it is");
    }
    // A broken power p/q of a unit needs q to divide every power of it; a
    // number alone takes any power.
    let dims: Dims = if a.dims.is_empty() {
        Dims::new()
    } else {
        let fine = |_| Refused("the power is too fine".into());
        a.dims_pow(
            i64::try_from(b.si.numer()).map_err(fine)?,
            i64::try_from(b.si.denom()).map_err(fine)?,
        )?
    };
    let value = if b.si == Rat::ratio(1, 2) && b.is_exact() {
        a.ball().sqrt()?
    } else {
        a.ball().pow(&b.ball())?
    };
    Ok(Quantity::of(value, dims))
}

/// `interp(x, x0, y0, x1, y1)`: the value at x on the straight line between
/// two rows of a table. Never past them: a table says nothing there.
fn between(args: Vec<Quantity>) -> Result<Quantity, Refused> {
    let [x, x0, y0, x1, y1] = <[Quantity; 5]>::try_from(args)
        .map_err(|_| Refused("interp takes x, x0, y0, x1, y1".into()))?;
    x.like(&x0, "interp")?;
    x.like(&x1, "interp")?;
    y0.like(&y1, "interp")?;
    let width = x1.ball().sub(&x0.ball())?;
    if width.at.is_zero() {
        return refuse("the two rows of interp are at the same place");
    }
    let (low, high) = if x0.si < x1.si {
        (x0.ball(), x1.ball())
    } else {
        (x1.ball(), x0.ball())
    };
    let mut at = x.ball();
    // Past an end by no more than is known of both is the end.
    for (end, below) in [(low, true), (high, false)] {
        let past = if below {
            end.at.sub(&at.at)?
        } else {
            at.at.sub(&end.at)?
        };
        if past > at.off.add(&end.off)? {
            return refuse("the value is outside the two rows of interp");
        }
        if past > Rat::int(0) {
            at = Ball {
                worked: at.worked,
                ..Ball::new(end.at, at.off.add(&past)?)?
            };
        }
    }
    let part = at.sub(&x0.ball())?.div(&width)?;
    let rise = y1.ball().sub(&y0.ball())?;
    Ok(Quantity::of(y0.ball().add(&rise.mul(&part)?)?, y0.dims))
}

fn call(name: &str, args: Vec<Quantity>) -> Result<Quantity, Refused> {
    if matches!(name, "min" | "max") {
        if args.len() < 2 {
            return refuse(format!("{name} takes two or more values"));
        }
        for q in &args[1..] {
            args[0].like(q, name)?;
        }
        let dims = args[0].dims.clone();
        let mut rest = args.iter().map(Quantity::ball);
        let mut pick = rest.next().expect("two or more");
        for other in rest {
            pick = pick.pick(other, name == "max")?;
        }
        return Ok(Quantity::of(pick, dims));
    }
    if name == "interp" {
        return between(args);
    }
    let [q] =
        <[Quantity; 1]>::try_from(args).map_err(|_| Refused(format!("{name} takes one value")))?;
    let value = match name {
        "abs" => return Ok(Quantity::of(q.ball().abs(), q.dims)),
        "sqrt" => return power(&q, &Quantity::plain(Rat::ratio(1, 2))),
        "ceil" | "floor" | "exp" | "ln" | "log10" | "sin" | "cos" | "tan" | "atan" | "asin"
        | "acos" => {
            plain(name, &q)?;
            let x = q.ball();
            match name {
                "ceil" | "floor" => x.round_to_whole(name == "ceil")?,
                "exp" => x.exp()?,
                "ln" => x.ln()?,
                "log10" => x.log10()?,
                "sin" | "cos" => x.wave(name == "sin")?,
                "tan" => x.wave(true)?.div(&x.wave(false)?)?,
                "atan" => x.atan()?,
                "asin" => x.asin()?,
                _ => x.acos()?,
            }
        }
        _ => return refuse(format!("no function {name}")),
    };
    Ok(Quantity::of(value, Dims::new()))
}

/// What the function comes to over these numbers, when that is exact.
pub fn exactly(name: &str, numbers: Vec<Rat>) -> Option<Rat> {
    let args = numbers.into_iter().map(Quantity::plain).collect();
    let value = call(name, args).ok()?;
    value.is_exact().then_some(value.si)
}

/// The formula's value and the lines it used, sorted.
pub fn evaluate(
    e: &Expr,
    names: &HashMap<String, Quantity>,
) -> Result<(Quantity, Vec<String>), Refused> {
    fn go(
        e: &Expr,
        names: &HashMap<String, Quantity>,
        used: &mut Vec<String>,
    ) -> Result<Quantity, Refused> {
        let q = match e {
            Expr::Name(n) => match names.get(n) {
                Some(q) => {
                    used.push(n.clone());
                    q.clone()
                }
                None if n == "pi" => Quantity::of(Ball::pi()?, Dims::new()),
                None => return refuse(format!("{n} is not a line of the workbook")),
            },
            Expr::Int(v) => Quantity::plain(Rat::int(*v)),
            Expr::Neg(x) => {
                let q = go(x, names, used)?;
                Quantity::of(q.ball().neg(), q.dims)
            }
            Expr::Bin(op, a, b) => {
                let (a, b) = (go(a, names, used)?, go(b, names, used)?);
                match op {
                    '+' => {
                        a.like(&b, "a sum")?;
                        Quantity::of(a.ball().add(&b.ball())?, a.dims)
                    }
                    '-' => {
                        a.like(&b, "a difference")?;
                        Quantity::of(a.ball().sub(&b.ball())?, a.dims)
                    }
                    '*' => a.times(&b, 1)?,
                    _ => a.times(&b, -1)?,
                }
            }
            Expr::Pow(a, b) => power(&go(a, names, used)?, &go(b, names, used)?)?,
            Expr::Call(name, args) => {
                let args = args
                    .iter()
                    .map(|a| go(a, names, used))
                    .collect::<Result<Vec<_>, _>>()?;
                call(name, args)?
            }
        };
        let value = q.ball().keep()?;
        Ok(Quantity::of(value, q.dims))
    }
    let mut used = Vec::new();
    let q = go(e, names, &mut used)?;
    used.sort();
    used.dedup();
    Ok((q, used))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::{parse_unit, PART};

    fn given(v: &str, unit: &str) -> Quantity {
        let (k, dims) = parse_unit(unit).unwrap();
        Quantity::of(Ball::exact(Rat::parse(v).unwrap().mul(&k).unwrap()), dims)
    }

    fn names() -> HashMap<String, Quantity> {
        let mut n = HashMap::new();
        n.insert("q".into(), given("250", "psf"));
        n.insert("f".into(), given("15", "psf"));
        n.insert("s".into(), given("12", "ft"));
        n.insert("E".into(), given("200", "GPa"));
        n
    }

    #[test]
    fn a_formula_over_lines_is_exact_and_carries_units() {
        let (q, used) = evaluate(&parse("(q + f) * s**2").unwrap(), &names()).unwrap();
        assert_eq!(used, vec!["f", "q", "s"]);
        assert!(q.is_exact());
        let (lb, dims) = parse_unit("lb").unwrap();
        assert_eq!(q.dims, dims);
        assert_eq!(q.si.div(&lb).unwrap(), Rat::parse("38160").unwrap());
        // The same value by a different tree.
        let (r, _) = evaluate(&parse("q*s*s + f*s*s").unwrap(), &names()).unwrap();
        assert_eq!(q, r);
        assert_ne!(
            parse("(q + f) * s**2").unwrap(),
            parse("q*s*s + f*s*s").unwrap()
        );
        assert_eq!(
            parse("(q+f)*s**2").unwrap(),
            parse(" ( q + f ) * ( s ** 2 ) ").unwrap()
        );
    }

    #[test]
    fn bare_numbers_need_a_source() {
        assert!(parse("q * 1.5").is_err());
        assert!(parse("q * 3").is_err());
        assert!(parse("q / 2 + q * 0").is_ok());
        assert!(parse("s**3").is_ok());
        assert!(parse("s**-1").is_ok());
        assert!(parse("s**(3)").is_ok());
        assert!(parse("s^2").is_err());
    }

    #[test]
    fn units_must_agree_and_roots_follow_them() {
        assert!(evaluate(&parse("q + s").unwrap(), &names()).is_err());
        let (r, _) = evaluate(&parse("sqrt(s*s)").unwrap(), &names()).unwrap();
        assert_eq!(r, names()["s"]);
        assert!(evaluate(&parse("sqrt(s)").unwrap(), &names())
            .unwrap()
            .0
            .dims
            .values()
            .all(|p| p % PART != 0));
        assert!(evaluate(&parse("exp(s)").unwrap(), &names()).is_err());
        assert!(evaluate(&parse("max(q, f)").unwrap(), &names()).unwrap().0 == names()["q"]);
        assert!(evaluate(&parse("max(q, s)").unwrap(), &names()).is_err());
        assert!(evaluate(&parse("nope").unwrap(), &names()).is_err());
        assert!(evaluate(&parse("q / (f - f)").unwrap(), &names()).is_err());
    }

    #[test]
    fn python_precedence_for_powers_and_signs() {
        let mut n = HashMap::new();
        n.insert("a".to_string(), Quantity::plain(Rat::int(3)));
        let v = |t: &str| evaluate(&parse(t).unwrap(), &n).unwrap().0.si;
        assert_eq!(v("-a**2"), Rat::int(-9));
        assert_eq!(v("2**a**2"), Rat::int(512));
        assert_eq!(v("a - 1 - 1"), Rat::int(1));
        assert_eq!(v("a / 2 / 2"), Rat::ratio(3, 4));
    }

    #[test]
    fn long_or_deep_formulas_are_refused() {
        let open = format!("{}q{}", "(".repeat(50_000), ")".repeat(50_000));
        assert!(parse(&open).unwrap_err().0.contains("characters"));
        let signs = format!("{}q", "-".repeat(200_000));
        assert!(parse(&signs).unwrap_err().0.contains("characters"));
        let nested = format!("{}q{}", "(".repeat(100), ")".repeat(100));
        assert!(parse(&nested).unwrap_err().0.contains("nests more than"));
        let fine = format!("{}q{}", "(".repeat(20), ")".repeat(20));
        assert!(parse(&fine).is_ok());
    }

    #[test]
    fn a_power_not_quite_known_widens_the_result() {
        let inexact = |at: &str, worked: bool| {
            let mut b = Ball::new(Rat::parse(at).unwrap(), Rat::parse("1e-40").unwrap()).unwrap();
            b.worked = worked;
            Quantity::of(b, Dims::new())
        };
        // 3^2, the 2 off by 1e-40: no less than 9 times that, and no more
        // than 9 * 2 * 8192 times it.
        let got = power(&given("3", ""), &inexact("2", true)).unwrap();
        assert!(got.off >= Rat::parse("1.4e-35").unwrap(), "{got:?}");
        assert!(got.off <= Rat::parse("1.5e-35").unwrap(), "{got:?}");
        assert!(got.worked);
        let got = power(&given("3", ""), &given("2", "")).unwrap();
        assert!(got.is_exact() && !got.worked, "{got:?}");
        let got = power(&given("0", ""), &inexact("2", true)).unwrap();
        assert!(got.is_exact() && got.si.is_zero(), "{got:?}");
    }

    #[test]
    fn brackets_and_signs_one_after_another_do_not_add_to_the_depth() {
        assert!(parse(&vec!["(-a)"; 100].join(" + ")).is_ok());
        assert!(parse(&vec!["-a"; 100].join(" * ")).is_ok());
    }

    #[test]
    fn a_sign_belongs_to_a_number_only_after_its_e() {
        assert!(parse("a**2+b").is_ok() && parse("a**2-b").is_ok());
        for number in ["2e-3", "2E+3"] {
            assert!(parse(number).unwrap_err().0.contains(number), "{number}");
        }
    }

    #[test]
    fn a_place_taken_for_the_end_of_a_table_stays_marked_as_worked() {
        // Past the end by a hair, within what is known of it.
        let mut x = Ball::new(Rat::ratio(21, 10), Rat::ratio(1, 5)).unwrap();
        x.worked = true;
        let at = |v: i64| Quantity::plain(Rat::int(v));
        let got = between(vec![
            Quantity::of(x, Dims::new()),
            at(1),
            at(10),
            at(2),
            at(20),
        ])
        .unwrap();
        assert!(got.worked && !got.is_exact(), "{got:?}");
    }
}
