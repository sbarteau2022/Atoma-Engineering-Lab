//! Formulas: read, then worked over the workbook's lines.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). The
//! rules are those of `crates/om-ple/bench/calc.py` (PR 230): a formula names
//! earlier lines; the only bare numbers it may hold are 0, 1, 2 and the
//! whole number of a power; any other number is a given with a source. `pi`
//! is a name. Python's `**` is the power; `^` is refused, not read as `**`.

use crate::num::{self, refuse, Rat, Refused};
use crate::units::{Dims, Quantity, PART};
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

fn kept(q: Quantity) -> Result<Quantity, Refused> {
    if q.exact {
        return Ok(q);
    }
    Ok(Quantity {
        si: q.si.round_sig(num::KEEP)?,
        ..q
    })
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
    if b.si.is_integer() {
        let e =
            i64::try_from(b.si.numer()).map_err(|_| Refused("the power is too large".into()))?;
        if a.si.is_zero() && e < 0 {
            return refuse("division by zero");
        }
        return Ok(Quantity {
            si: a.si.powi(e)?,
            dims: a.dims_pow(e, 1)?,
            exact: a.exact && b.exact,
        });
    }
    // A broken power p/q of a unit needs q to divide every power of it.
    let (p, q) = (
        i64::try_from(b.si.numer()).map_err(|_| Refused("the power is too fine".into()))?,
        i64::try_from(b.si.denom()).map_err(|_| Refused("the power is too fine".into()))?,
    );
    let dims: Dims = if a.dims.is_empty() {
        Dims::new()
    } else {
        a.dims_pow(p, q)?
    };
    if q == 2 && p == 1 {
        let (si, exact) = num::sqrt(&a.si)?;
        return Ok(Quantity {
            si,
            dims,
            exact: exact && a.exact,
        });
    }
    Ok(Quantity {
        si: num::pow_broken(&a.si, &b.si)?,
        dims,
        exact: false,
    })
}

/// `interp(x, x0, y0, x1, y1)`: the value at x on the straight line between
/// two rows of a table. Never past them: a table says nothing there.
fn between(args: Vec<Quantity>) -> Result<Quantity, Refused> {
    let [x, x0, y0, x1, y1] = <[Quantity; 5]>::try_from(args)
        .map_err(|_| Refused("interp takes x, x0, y0, x1, y1".into()))?;
    x.like(&x0, "interp")?;
    x.like(&x1, "interp")?;
    y0.like(&y1, "interp")?;
    if x0.si == x1.si {
        return refuse("the two rows of interp are at the same place");
    }
    let (low, high) = if x0.si < x1.si {
        (&x0.si, &x1.si)
    } else {
        (&x1.si, &x0.si)
    };
    if &x.si < low || &x.si > high {
        return refuse("the value is outside the two rows of interp");
    }
    let part = x.si.sub(&x0.si)?.div(&x1.si.sub(&x0.si)?)?;
    let exact = [&x, &x0, &y0, &x1, &y1].iter().all(|q| q.exact);
    Ok(Quantity {
        si: y0.si.add(&y1.si.sub(&y0.si)?.mul(&part)?)?,
        dims: y0.dims,
        exact,
    })
}

fn call(name: &str, args: Vec<Quantity>) -> Result<Quantity, Refused> {
    if matches!(name, "min" | "max") && args.len() > 1 {
        for q in &args[1..] {
            args[0].like(q, name)?;
        }
        let pick = args
            .into_iter()
            .reduce(|a, b| {
                let take_b = if name == "min" {
                    b.si < a.si
                } else {
                    b.si > a.si
                };
                if take_b {
                    b
                } else {
                    a
                }
            })
            .expect("two or more");
        return Ok(pick);
    }
    if name == "interp" {
        return between(args);
    }
    let [q] =
        <[Quantity; 1]>::try_from(args).map_err(|_| Refused(format!("{name} takes one value")))?;
    let unitless = |si: Rat| Quantity {
        si,
        dims: Dims::new(),
        exact: false,
    };
    match name {
        "abs" => Ok(Quantity {
            si: q.si.abs(),
            ..q
        }),
        "ceil" | "floor" => {
            let x = plain(name, &q)?;
            Ok(Quantity {
                si: if name == "ceil" { x.ceil() } else { x.floor() },
                dims: Dims::new(),
                exact: q.exact,
            })
        }
        "sqrt" => power(&q, &Quantity::plain(Rat::ratio(1, 2))),
        "exp" => Ok(unitless(num::exp(plain(name, &q)?)?)),
        "ln" => Ok(unitless(num::ln(plain(name, &q)?)?)),
        "log10" => Ok(unitless(
            num::ln(plain(name, &q)?)?.div(&num::ln(&Rat::int(10))?)?,
        )),
        "sin" | "cos" => Ok(unitless(num::wave(plain(name, &q)?, name == "sin")?)),
        "tan" => {
            let x = plain(name, &q)?;
            Ok(unitless(num::wave(x, true)?.div(&num::wave(x, false)?)?))
        }
        "atan" => Ok(unitless(num::atan(plain(name, &q)?)?)),
        "asin" => Ok(unitless(num::asin(plain(name, &q)?)?)),
        "acos" => Ok(unitless(num::acos(plain(name, &q)?)?)),
        _ => refuse(format!("no function {name}")),
    }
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
                None if n == "pi" => Quantity {
                    si: num::pi()?,
                    dims: Dims::new(),
                    exact: false,
                },
                None => return refuse(format!("{n} is not a line of the workbook")),
            },
            Expr::Int(v) => Quantity::plain(Rat::int(*v)),
            Expr::Neg(x) => {
                let q = go(x, names, used)?;
                Quantity {
                    si: q.si.neg(),
                    ..q
                }
            }
            Expr::Bin(op, a, b) => {
                let (a, b) = (go(a, names, used)?, go(b, names, used)?);
                match op {
                    '+' | '-' => {
                        a.like(&b, if *op == '+' { "a sum" } else { "a difference" })?;
                        Quantity {
                            si: if *op == '+' {
                                a.si.add(&b.si)?
                            } else {
                                a.si.sub(&b.si)?
                            },
                            dims: a.dims,
                            exact: a.exact && b.exact,
                        }
                    }
                    '*' => a.times(&b, 1)?,
                    _ => {
                        if b.si.is_zero() {
                            return refuse("division by zero");
                        }
                        a.times(&b, -1)?
                    }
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
        kept(q)
    }
    let mut used = Vec::new();
    let q = go(e, names, &mut used)?;
    used.sort();
    used.dedup();
    Ok((q, used))
}

/// Whether a unit power is whole.
pub fn whole(p: i64) -> bool {
    p % PART == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::units::parse_unit;

    fn given(v: &str, unit: &str) -> Quantity {
        let (k, dims) = parse_unit(unit).unwrap();
        Quantity {
            si: Rat::parse(v).unwrap().mul(&k).unwrap(),
            dims,
            exact: true,
        }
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
        assert!(q.exact);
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
            .all(|p| !whole(*p)));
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
}
