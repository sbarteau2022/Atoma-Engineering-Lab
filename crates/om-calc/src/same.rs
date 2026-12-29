//! Whether two formulas are the same working written another way.
//!
//! Provenance: written in this repository (packet CALC-2, 2026-12-27).
//!
//! A recheck must reach a line by another route. Two correct formulas over
//! the same inputs are always equal in algebra, so equality cannot be the
//! test; what can be refused is a formula that is the first one reordered or
//! padded. [`Form`] writes a formula so that these come out alike: the order
//! of terms and factors, brackets, whole factors, `*1`, `+0`, `/x` against
//! `*x**(-1)`, `x*x` against `x**2`, `sqrt` against `**(1/2)`, the order of
//! `min` and `max`, and a line that only renames another; and what changes
//! nothing: a function of constants whose value is exact (`cos(0)`), the same
//! thing twice in `min` or `max`, `abs`, and a table read at a row's own
//! place or between rows of one value. A product over a sum is not multiplied
//! out: `(a + b)*c` and `a*c + b*c` are two routes. A stored book whose
//! recheck is one of these disguises is refused as changed when it is read,
//! as it should be: that line was never checked.

use crate::expr::{self, Expr};
use crate::num::{Rat, Refused};
use std::collections::BTreeMap;

/// A sum of terms, keyed by the text of their factors.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Form(BTreeMap<String, Term>);

/// A number times factors with their powers.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Term {
    times: Rat,
    factors: BTreeMap<String, Factor>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Factor {
    power: Rat,
    /// The sum this factor is, when it is one: a sum left alone with the
    /// power 1 is opened again.
    sum: Option<Form>,
}

fn ratio(r: &Rat) -> String {
    format!("{}/{}", r.numer(), r.denom())
}

impl Term {
    fn key(&self) -> String {
        let words: Vec<String> = self
            .factors
            .iter()
            .map(|(k, f)| format!("{k}^{}", ratio(&f.power)))
            .collect();
        words.join("*")
    }
}

impl Form {
    fn number(v: Rat) -> Form {
        Form::of(Term {
            times: v,
            factors: BTreeMap::new(),
        })
    }

    fn atom(key: String) -> Form {
        Form::of(Term {
            times: Rat::int(1),
            factors: BTreeMap::from([(
                key,
                Factor {
                    power: Rat::int(1),
                    sum: None,
                },
            )]),
        })
    }

    fn of(t: Term) -> Form {
        if t.times.is_zero() {
            return Form::default();
        }
        Form(BTreeMap::from([(t.key(), t)]))
    }

    fn key(&self) -> String {
        let words: Vec<String> = self
            .0
            .iter()
            .map(|(k, t)| format!("{}*{k}", ratio(&t.times)))
            .collect();
        format!("({})", words.join("+"))
    }

    /// The number this form is, if it is one.
    fn as_number(&self) -> Option<Rat> {
        match self.0.len() {
            0 => Some(Rat::int(0)),
            1 => self
                .0
                .values()
                .next()
                .filter(|t| t.factors.is_empty())
                .map(|t| t.times.clone()),
            _ => None,
        }
    }

    fn scaled(mut self, by: &Rat) -> Result<Form, Refused> {
        if by.is_zero() {
            return Ok(Form::default());
        }
        for t in self.0.values_mut() {
            t.times = t.times.mul(by)?;
        }
        Ok(self)
    }

    fn plus(mut self, o: Form) -> Result<Form, Refused> {
        for (k, t) in o.0 {
            let times = match self.0.get(&k) {
                Some(mine) => mine.times.add(&t.times)?,
                None => t.times.clone(),
            };
            if times.is_zero() {
                self.0.remove(&k);
            } else {
                self.0.insert(k, Term { times, ..t });
            }
        }
        Ok(self)
    }

    /// This form as one term: a sum becomes a factor, its first number taken
    /// out, so `a - b` and `b - a` are the same factor with another sign.
    fn single(self) -> Result<Term, Refused> {
        if self.0.len() == 1 {
            return Ok(self.0.into_values().next().expect("one"));
        }
        let Some(times) = self.0.values().next().map(|t| t.times.clone()) else {
            return Ok(Term {
                times: Rat::int(0),
                factors: BTreeMap::new(),
            });
        };
        let sum = self.scaled(&Rat::int(1).div(&times)?)?;
        Ok(Term {
            times,
            factors: BTreeMap::from([(
                sum.key(),
                Factor {
                    power: Rat::int(1),
                    sum: Some(sum),
                },
            )]),
        })
    }

    fn times(self, o: Form) -> Result<Form, Refused> {
        let (mut a, b) = (self.single()?, o.single()?);
        a.times = a.times.mul(&b.times)?;
        for (k, f) in b.factors {
            let power = match a.factors.get(&k) {
                Some(mine) => mine.power.add(&f.power)?,
                None => f.power.clone(),
            };
            if power.is_zero() {
                a.factors.remove(&k);
            } else {
                a.factors.insert(k, Factor { power, ..f });
            }
        }
        Form::opened(a)
    }

    /// A term that is a number times one sum, as that sum again.
    fn opened(t: Term) -> Result<Form, Refused> {
        if t.factors.len() == 1 {
            let f = t.factors.values().next().expect("one");
            if let (Some(sum), true) = (&f.sum, f.power == Rat::int(1)) {
                return sum.clone().scaled(&t.times);
            }
        }
        Ok(Form::of(t))
    }

    fn power(self, p: &Rat) -> Result<Form, Refused> {
        if p.is_zero() {
            return Ok(Form::number(Rat::int(1)));
        }
        let mut t = self.single()?;
        for f in t.factors.values_mut() {
            f.power = f.power.mul(p)?;
        }
        let whole = i64::try_from(p.numer()).ok().filter(|_| p.is_integer());
        match whole {
            Some(e) => t.times = t.times.powi(e)?,
            // The root of a number stays written as one.
            None if t.times != Rat::int(1) => {
                let key = format!("#{}^{}", ratio(&t.times), ratio(p));
                t.times = Rat::int(1);
                t.factors.insert(
                    key,
                    Factor {
                        power: Rat::int(1),
                        sum: None,
                    },
                );
            }
            None => {}
        }
        Form::opened(t)
    }

    /// A call of `name` over the forms of its arguments.
    fn call(name: &str, mut args: Vec<Form>) -> Result<Form, Refused> {
        // Of constants alone, an exact value is that number.
        if let Some(numbers) = args.iter().map(Form::as_number).collect::<Option<Vec<_>>>() {
            if let Some(v) = expr::exactly(name, numbers) {
                return Ok(Form::number(v));
            }
        }
        match name {
            "abs" => return Ok(args.remove(0)),
            "min" | "max" => {
                args.sort_by_cached_key(Form::key);
                args.dedup();
                if args.len() == 1 {
                    return Ok(args.remove(0));
                }
            }
            "interp" => {
                let [x, x0, y0, x1, y1] = [0, 1, 2, 3, 4].map(|i| &args[i]);
                if y0 == y1 || x == x0 {
                    return Ok(y0.clone());
                }
                if x == x1 {
                    return Ok(y1.clone());
                }
                // The two rows of a table may be named in either order.
                let mut rows = [(x0, y0), (x1, y1)].map(|(x, y)| [x.key(), y.key()].join(","));
                rows.sort();
                let key = format!("interp({},{})", x.key(), rows.join(","));
                return Ok(Form::atom(key));
            }
            _ => {}
        }
        let keys: Vec<String> = args.iter().map(Form::key).collect();
        Ok(Form::atom(format!("{name}({})", keys.join(","))))
    }

    /// The name this form is, if it is only a name.
    pub fn as_name(&self) -> Option<&str> {
        let (_, t) = self.0.iter().next().filter(|_| self.0.len() == 1)?;
        let (k, f) = t.factors.iter().next().filter(|_| t.factors.len() == 1)?;
        let name = k.strip_prefix('$')?;
        (t.times == Rat::int(1) && f.power == Rat::int(1)).then_some(name)
    }

    /// The form of a formula. `alias` gives the form of a line that only
    /// renames another; it is put in the name's place.
    pub fn read<'a>(e: &Expr, alias: &impl Fn(&str) -> Option<&'a Form>) -> Result<Form, Refused> {
        let go = |e: &Expr| Form::read(e, alias);
        match e {
            Expr::Name(n) => Ok(alias(n)
                .cloned()
                .unwrap_or_else(|| Form::atom(format!("${n}")))),
            Expr::Int(v) => Ok(Form::number(Rat::int(*v))),
            Expr::Neg(x) => go(x)?.scaled(&Rat::int(-1)),
            Expr::Bin('+', a, b) => go(a)?.plus(go(b)?),
            Expr::Bin('-', a, b) => go(a)?.plus(go(b)?.scaled(&Rat::int(-1))?),
            Expr::Bin('*', a, b) => go(a)?.times(go(b)?),
            Expr::Bin(_, a, b) => go(a)?.times(go(b)?.power(&Rat::int(-1))?),
            Expr::Pow(a, b) => {
                let (a, b) = (go(a)?, go(b)?);
                match b.as_number() {
                    Some(p) => a.power(&p),
                    None => Ok(Form::atom(format!("{}**{}", a.key(), b.key()))),
                }
            }
            Expr::Call(name, args) if name == "sqrt" && args.len() == 1 => {
                go(&args[0])?.power(&Rat::ratio(1, 2))
            }
            Expr::Call(name, args) => {
                let args = args.iter().map(go).collect::<Result<Vec<_>, _>>()?;
                Form::call(name, args)
            }
        }
    }
}
