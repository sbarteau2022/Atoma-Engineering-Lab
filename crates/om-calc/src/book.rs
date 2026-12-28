//! The workbook: givens with sources, computed lines, rechecks by another
//! route, and what may not be used yet.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). The
//! entries, states and file are those of `crates/om-ple/bench/calc.py`
//! (PR 230), so a book either one wrote is read by the other:
//!
//! ```text
//! {"given":"q","value":"250","unit":"psf","source":"loads.csv line 2"}
//! {"line":"P","formula":"(q + f) * s**2","unit":"lb","why":"load on one post"}
//! {"recheck":"P","formula":"q*s*s + f*s*s"}
//! ```
//!
//! A line never changes; a correction is a new line under a new name. A
//! computed line is `computed` until a recheck by another formula (not the
//! same one reordered, see [`crate::same`]) reaches the same value (exactly, or within a fraction 1e-30 of it when either is not exact, or
//! within its `within`, a fraction to [`WIDEST`], which needs a `because`); then it is
//! `recomputed`. The book file holds one entry per line with what it showed
//! and used; when it is read back every line is worked again, and a line that
//! does not come out the same is refused as changed by hand.

use crate::expr::{self, Expr};
use crate::num::{refuse, written, Rat, Refused};
use crate::same::Form;
use crate::units::{parse_unit, Quantity};
use om_json::{Node, Value};
use std::collections::{HashMap, HashSet};

/// Significant figures a value is shown with when it does not end.
pub const SHOWN: u32 = 12;

/// The widest `within` a recheck may give: past a tenth, a wrong formula
/// agrees too.
pub const WIDEST: (i64, i64) = (1, 10);

/// One entry of a book, as given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub kind: Kind,
    pub name: String,
    /// The value of a given, as written.
    pub value: Option<String>,
    /// Unit of a given's value, or the unit asked for the result.
    pub unit: Option<String>,
    pub source: Option<String>,
    pub formula: Option<String>,
    pub why: Option<String>,
    /// Tolerance of a recheck, as a fraction of the value checked against.
    pub within: Option<String>,
    /// Why `within` is allowed; required when it is not zero.
    pub because: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Given,
    Line,
    Recheck,
}

impl Kind {
    fn key(self) -> &'static str {
        match self {
            Kind::Given => "given",
            Kind::Line => "line",
            Kind::Recheck => "recheck",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Given,
    Computed,
    Recomputed,
}

impl State {
    pub fn word(self) -> &'static str {
        match self {
            State::Given => "given",
            State::Computed => "computed",
            State::Recomputed => "recomputed",
        }
    }
}

/// What adding an entry gave.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shown {
    /// The entry's value as printed.
    pub shows: String,
    /// Names of the entries its formula reads.
    pub uses: Vec<String>,
}

#[derive(Clone, Debug)]
struct Kept {
    entry: Entry,
    state: State,
    /// The formula with its order and padding taken out.
    form: Option<Form>,
    uses: Vec<String>,
    /// Each agreeing recheck and the lines it read.
    rechecks: Vec<(Entry, Vec<String>)>,
}

/// One line of a book as a reader of the whole needs it.
#[derive(Clone, Copy, Debug)]
pub struct Row<'a> {
    pub entry: &'a Entry,
    pub state: State,
    /// Names of the lines its formula reads.
    pub uses: &'a [String],
    pub value: &'a Quantity,
    /// The rechecks that agreed, and the lines each read.
    pub rechecks: &'a [(Entry, Vec<String>)],
}

#[derive(Clone, Debug, Default)]
pub struct Book {
    order: Vec<String>,
    lines: HashMap<String, Kept>,
    values: HashMap<String, Quantity>,
}

fn identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

impl Entry {
    /// Reads one entry from a JSON object; `input` is the text it was read
    /// from, so a number keeps its digits as written.
    pub fn from_json(node: &Node, input: &[u8]) -> Result<Entry, Refused> {
        let text = |key: &str| -> Result<Option<String>, Refused> {
            match node.get(key).map(|m| &m.value) {
                None => Ok(None),
                Some(v) => match &v.value {
                    Value::Str(s) => Ok(Some(s.clone())),
                    Value::Number { .. } => {
                        Ok(Some(String::from_utf8_lossy(v.bytes(input)).into_owned()))
                    }
                    Value::Null => Ok(None),
                    _ => refuse(format!("{key} is not text or a number")),
                },
            }
        };
        if !node.is_object() {
            return refuse("an entry is not an object");
        }
        let kinds = [Kind::Given, Kind::Line, Kind::Recheck];
        let Some(kind) = kinds.into_iter().find(|k| node.get(k.key()).is_some()) else {
            return refuse("an entry has no given, line or recheck");
        };
        let name = text(kind.key())?.unwrap_or_default();
        if !identifier(&name) {
            return refuse(format!("{name:?} is not a name: letters, digits and _"));
        }
        Ok(Entry {
            kind,
            name,
            value: text("value")?,
            unit: text("unit")?,
            source: text("source")?,
            formula: text("formula")?,
            why: text("why")?,
            within: text("within")?,
            because: text("because")?,
        })
    }

    /// The entry as one JSON object, with what it showed and used.
    pub fn to_json(&self, shown: &Shown) -> String {
        let mut out = Vec::new();
        out.push(b'{');
        let mut first = true;
        let mut put = |key: &str, value: &str| {
            if !first {
                out.push(b',');
            }
            first = false;
            om_json::write_string(&mut out, key);
            out.push(b':');
            om_json::write_string(&mut out, value);
        };
        put(self.kind.key(), &self.name);
        for (key, value) in [
            ("value", &self.value),
            ("unit", &self.unit),
            ("source", &self.source),
            ("formula", &self.formula),
            ("why", &self.why),
            ("within", &self.within),
            ("because", &self.because),
        ] {
            if let Some(v) = value {
                put(key, v);
            }
        }
        put("shows", &shown.shows);
        out.extend_from_slice(b",\"uses\":[");
        for (i, u) in shown.uses.iter().enumerate() {
            if i > 0 {
                out.push(b',');
            }
            om_json::write_string(&mut out, u);
        }
        out.extend_from_slice(b"]}");
        String::from_utf8(out).expect("JSON of UTF-8 text")
    }
}

impl Book {
    pub fn new() -> Book {
        Book::default()
    }

    /// Reads a book file: one entry per line, each worked again.
    pub fn read(text: &str) -> Result<Book, Refused> {
        let mut book = Book::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let node = om_json::parse(line.as_bytes())
                .map_err(|e| Refused(format!("book line {} is not JSON: {e}", n + 1)))?;
            let entry = Entry::from_json(&node, line.as_bytes())?;
            let kept = Shown {
                shows: node
                    .get("shows")
                    .and_then(|m| m.value.as_str())
                    .unwrap_or_default()
                    .to_string(),
                uses: node
                    .get("uses")
                    .and_then(|m| m.value.as_array())
                    .map(|a| {
                        a.iter()
                            .filter_map(|u| u.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            let shown = book
                .add(&entry)
                .map_err(|e| Refused(format!("book line {}: {e}", n + 1)))?;
            if shown != kept {
                return refuse(format!(
                    "book line {} does not work out again: it was changed by hand",
                    n + 1
                ));
            }
        }
        Ok(book)
    }

    /// Adds one entry, or refuses it and leaves the book as it was.
    pub fn add(&mut self, e: &Entry) -> Result<Shown, Refused> {
        match e.kind {
            Kind::Recheck => self.recheck(e),
            _ if self.lines.contains_key(&e.name) => refuse(format!(
                "{} is already in the workbook; a correction is a new line",
                e.name
            )),
            Kind::Given => self.given(e),
            Kind::Line => self.line(e),
        }
    }

    /// Whether this given or line is in the book just as it comes again.
    pub fn holds(&self, e: &Entry) -> bool {
        self.lines.get(&e.name).is_some_and(|kept| {
            let was = &kept.entry;
            (was.kind, &was.value, &was.unit, &was.formula)
                == (e.kind, &e.value, &e.unit, &e.formula)
        })
    }

    fn given(&mut self, e: &Entry) -> Result<Shown, Refused> {
        if e.source.as_deref().is_none_or(|s| s.trim().is_empty()) {
            return refuse(format!("the given {} has no source", e.name));
        }
        let Some(text) = &e.value else {
            return refuse(format!("the given {} has no value", e.name));
        };
        // The shown value is written without separators, so a report says how
        // a grouped number such as 1,234 was read.
        let value =
            Rat::parse(text).map_err(|why| Refused(format!("the given {}: {}", e.name, why.0)))?;
        let (scale, dims) = parse_unit(e.unit.as_deref().unwrap_or(""))?;
        self.values.insert(
            e.name.clone(),
            Quantity {
                si: value.mul(&scale)?,
                dims,
                exact: true,
            },
        );
        self.keep(e, State::Given, None, Vec::new());
        Ok(Shown {
            shows: written(&value, SHOWN),
            uses: Vec::new(),
        })
    }

    fn line(&mut self, e: &Entry) -> Result<Shown, Refused> {
        let Some(formula) = &e.formula else {
            return refuse(format!("the line {} has no formula", e.name));
        };
        let tree = expr::parse(formula)?;
        let (q, uses) = expr::evaluate(&tree, &self.values)?;
        let (scale, dims) = parse_unit(e.unit.as_deref().unwrap_or(""))?;
        q.like(
            &Quantity {
                si: Rat::int(1),
                dims,
                exact: true,
            },
            &format!(
                "{}, which is to be in {}",
                e.name,
                e.unit
                    .as_deref()
                    .filter(|u| !u.is_empty())
                    .unwrap_or("no unit")
            ),
        )?;
        let shows = written(&q.si.div(&scale)?, SHOWN);
        self.values.insert(e.name.clone(), q);
        let form = self.form(&tree)?;
        self.keep(e, State::Computed, Some(form), uses.clone());
        Ok(Shown { shows, uses })
    }

    fn recheck(&mut self, e: &Entry) -> Result<Shown, Refused> {
        let name = &e.name;
        let Some(first) = self.lines.get(name).filter(|k| k.form.is_some()) else {
            return refuse(format!("there is no computed line {name} to recheck"));
        };
        let Some(formula) = &e.formula else {
            return refuse(format!("the recheck of {name} has no formula"));
        };
        let tree = expr::parse(formula)?;
        let (q, uses) = expr::evaluate(&tree, &self.values)?;
        if uses.contains(name) {
            return refuse(format!("the recheck of {name} uses {name}"));
        }
        if let Some(by) = uses.iter().find(|u| self.rests_on(u, name)) {
            return refuse(format!("the recheck of {name} uses {name}, through {by}"));
        }
        let unnamed = |f: &Form| self.unnamed(f).clone();
        if first.form.as_ref().map(unnamed) == Some(unnamed(&self.form(&tree)?)) {
            return refuse(format!(
                "the recheck of {name} is the same formula again; reach it another way"
            ));
        }
        let was = &self.values[name];
        q.like(was, &format!("the recheck of {name}"))?;
        let within = match &e.within {
            None => Rat::int(0),
            Some(t) => Rat::parse(t)?,
        };
        if within.is_negative() || within > Rat::ratio(WIDEST.0, WIDEST.1) {
            return refuse("`within` is a fraction from 0 to 0.1");
        }
        if !within.is_zero() && e.because.as_deref().is_none_or(|b| b.trim().is_empty()) {
            return refuse("`within` needs a `because`");
        }
        let floor = if q.exact && was.exact {
            Rat::int(0)
        } else {
            Rat::parse("1e-30")?
        };
        let slack = within.max(floor).mul(&was.si.abs())?;
        if q.si.sub(&was.si)?.abs() > slack {
            let unit = first.entry.unit.clone().unwrap_or_default();
            let (k, _) = parse_unit(&unit)?;
            return refuse(format!(
                "{name} is {} and its recheck {} {unit}",
                written(&was.si.div(&k)?, SHOWN),
                written(&q.si.div(&k)?, SHOWN)
            ));
        }
        let line = self.lines.get_mut(name).expect("checked");
        line.state = State::Recomputed;
        line.rechecks.push((e.clone(), uses.clone()));
        Ok(Shown {
            shows: "agrees".to_string(),
            uses,
        })
    }

    /// A formula's form, lines that only rename another put back.
    fn form(&self, e: &Expr) -> Result<Form, Refused> {
        Form::read(e, &|name: &str| {
            let form = self.lines.get(name)?.form.as_ref()?;
            form.as_name().is_some().then_some(form)
        })
    }

    /// A form that is only the name of a line, as that line's own form.
    fn unnamed<'a>(&'a self, form: &'a Form) -> &'a Form {
        form.as_name()
            .and_then(|n| self.lines.get(n)?.form.as_ref())
            .unwrap_or(form)
    }

    /// Whether the line `from` is worked from `name`, at any remove.
    fn rests_on(&self, from: &str, name: &str) -> bool {
        let (mut todo, mut seen) = (vec![from], HashSet::new());
        while let Some(at) = todo.pop() {
            if at == name {
                return true;
            }
            if seen.insert(at) {
                if let Some(k) = self.lines.get(at) {
                    todo.extend(k.uses.iter().map(String::as_str));
                }
            }
        }
        false
    }

    fn keep(&mut self, e: &Entry, state: State, form: Option<Form>, uses: Vec<String>) {
        self.order.push(e.name.clone());
        self.lines.insert(
            e.name.clone(),
            Kept {
                entry: e.clone(),
                state,
                form,
                uses,
                rechecks: Vec::new(),
            },
        );
    }

    /// Every line, in the order they came.
    pub fn rows(&self) -> impl Iterator<Item = Row<'_>> {
        self.order.iter().map(|name| {
            let kept = &self.lines[name];
            Row {
                entry: &kept.entry,
                state: kept.state,
                uses: &kept.uses,
                value: &self.values[name],
                rechecks: &kept.rechecks,
            }
        })
    }

    /// What a formula over the book's lines comes to, in SI.
    pub fn worked(&self, e: &Expr) -> Result<Rat, Refused> {
        Ok(expr::evaluate(e, &self.values)?.0.si)
    }

    /// The names of the lines, in the order they came.
    pub fn names(&self) -> &[String] {
        &self.order
    }

    /// One line: its value in its own unit, as shown, its unit, state,
    /// formula or source, and why.
    pub fn show(&self, name: &str) -> Result<String, Refused> {
        let Some(k) = self.lines.get(name) else {
            return refuse(format!("{name} is not a line of the workbook"));
        };
        let unit = k.entry.unit.clone().unwrap_or_default();
        let (scale, _) = parse_unit(&unit)?;
        let value = written(&self.values[name].si.div(&scale)?, SHOWN);
        let what = k
            .entry
            .formula
            .clone()
            .or_else(|| k.entry.source.clone())
            .unwrap_or_default();
        // As calc.py prints it, with two spaces when there is no unit.
        let mut out = format!("{name} = {value} {unit} [{}] {what}", k.state.word());
        if let Some(why) = &k.entry.why {
            out.push_str(&format!("  ({why})"));
        }
        Ok(out)
    }

    /// A line's exact value in `unit`.
    pub fn value(&self, name: &str, unit: &str) -> Result<Rat, Refused> {
        let Some(q) = self.values.get(name) else {
            return refuse(format!("{name} is not a line of the workbook"));
        };
        let (scale, dims) = parse_unit(unit)?;
        q.like(
            &Quantity {
                si: Rat::int(1),
                dims,
                exact: true,
            },
            name,
        )?;
        q.si.div(&scale)
    }

    /// Lines that may not be used yet in what is handed in, with the reason:
    /// computed with no second route, resting on such a line, or rechecked
    /// only by way of such a line.
    pub fn open(&self) -> Vec<(String, String)> {
        // Start with every line pending. A proof can discharge a line only
        // after its inputs and one entire recheck route are grounded. Starting
        // with none pending would let two lines certify each other.
        let mut bad: HashSet<&str> = self.order.iter().map(String::as_str).collect();
        loop {
            let before = bad.len();
            for name in &self.order {
                let k = &self.lines[name];
                let ready = |u: &String| !bad.contains(u.as_str());
                if k.uses.iter().all(ready)
                    && (k.state == State::Given
                        || k.rechecks
                            .iter()
                            .any(|(_, inputs)| inputs.iter().all(ready)))
                {
                    bad.remove(name.as_str());
                }
            }
            if bad.len() == before {
                break;
            }
        }
        self.order
            .iter()
            .filter_map(|n| Some((n.clone(), self.why_open(&self.lines[n], &bad)?)))
            .collect()
    }

    fn why_open(&self, k: &Kept, bad: &HashSet<&str>) -> Option<String> {
        let among = |uses: &[String]| -> Vec<String> {
            uses.iter()
                .filter(|u| bad.contains(u.as_str()))
                .cloned()
                .collect()
        };
        if k.state == State::Computed {
            return Some("no second route".to_string());
        }
        let rests = among(&k.uses);
        if !rests.is_empty() {
            return Some(format!("rests on {}", rests.join(", ")));
        }
        let by: Vec<Vec<String>> = k.rechecks.iter().map(|(_, r)| among(r)).collect();
        if by.is_empty() || by.iter().any(Vec::is_empty) {
            return None;
        }
        Some(format!("its recheck rests on {}", by[0].join(", ")))
    }
}
