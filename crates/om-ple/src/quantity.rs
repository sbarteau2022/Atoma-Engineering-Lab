//! Compare scalar JSON deliveries with the current requirement and workbook.
//! Provenance: written here after the paired PLE clearance trial, 2026-12-30.
use crate::certify::Sources;
use crate::{board::Sitrep, givens::Standing, plan::Desk, session::Session};
use om_calc::{Book, Rat};
use om_json::{Node, Value};
use std::collections::{BTreeMap, BTreeSet};

enum Rule<'a> {
    Compare(&'a str, &'a str),
    Band(&'a str, &'a str),
    Range(&'a str, &'a str),
}

struct Check<'a> {
    path: Option<&'a str>,
    field: &'a str,
    line: Option<&'a str>,
    rule: Rule<'a>,
    unit: &'a str,
}

impl<'a> Check<'a> {
    fn parse(text: &'a str) -> Option<Self> {
        let parts: Vec<_> = text.split_whitespace().collect();
        let (target, line, rest) = match parts.as_slice() {
            [f, "<-", line, rest @ ..] => (*f, Some(*line), rest),
            [f, rest @ ..] => (*f, None, rest),
            _ => return None,
        };
        let (path, field) = match target.split_once("::") {
            Some((path, field)) if line.is_some() && !path.is_empty() && !field.is_empty() => {
                (Some(path), field)
            }
            Some(_) => return None,
            None => (None, target),
        };
        let (rule, unit) = match rest {
            [op, v, u] if matches!(*op, ">=" | "<=" | ">" | "<" | "==" | "≥" | "≤") => {
                (Rule::Compare(op, v), *u)
            }
            ["==", v, "±" | "+/-", tol, u] => (Rule::Band(v, tol), *u),
            ["between", lo, hi, u] => (Rule::Range(lo, hi), *u),
            _ => return None,
        };
        let check = Self {
            path,
            field,
            line,
            rule,
            unit,
        };
        check
            .operands()
            .all(|s| {
                s.strip_prefix('$').is_some_and(|name| !name.is_empty()) || Rat::parse(s).is_ok()
            })
            .then_some(check)
    }

    fn operands(&self) -> impl Iterator<Item = &'a str> {
        let (first, second) = match self.rule {
            Rule::Compare(_, v) => (v, None),
            Rule::Band(v, t) | Rule::Range(v, t) => (v, Some(t)),
        };
        std::iter::once(first).chain(second)
    }

    fn accepts(
        &self,
        value: &Rat,
        report: &Sitrep,
        documents: &mut Sources,
    ) -> Result<bool, String> {
        let mut resolve = |operand: &str| -> Result<Rat, String> {
            let number = match operand.strip_prefix('$') {
                Some(name) => {
                    let g = report
                        .givens
                        .iter()
                        .find(|g| g.name == name)
                        .ok_or_else(|| format!("Unknown limit {operand}"))?;
                    if !g.standing.certified() || g.unit != self.unit {
                        return Err(format!(
                            "Certify {operand} in {} before using it",
                            self.unit
                        ));
                    }
                    documents.verify_limit(g)?;
                    &g.value
                }
                None => operand,
            };
            Rat::parse(number).map_err(|e| e.to_string())
        };
        Ok(match self.rule {
            Rule::Compare(op, v) => {
                let limit = resolve(v)?;
                match op {
                    ">=" | "≥" => value >= &limit,
                    "<=" | "≤" => value <= &limit,
                    ">" => value > &limit,
                    "<" => value < &limit,
                    _ => value == &limit,
                }
            }
            Rule::Band(center, width) => {
                let center = resolve(center)?;
                let width = resolve(width)?;
                if width < Rat::int(0) {
                    return Err("Negative tolerance".into());
                }
                value.sub(&center).map_err(|e| e.to_string())?.abs() <= width
            }
            Rule::Range(lo, hi) => {
                let (lo, hi) = (resolve(lo)?, resolve(hi)?);
                if lo > hi {
                    return Err("Reversed limits".into());
                }
                &lo <= value && value <= &hi
            }
        })
    }

    fn resolve<'b>(&self, books: &'b [(String, Book)]) -> Result<(&'b Book, &'b str), String> {
        let mut candidates = Vec::new();
        for (_, book) in books {
            for row in book.rows() {
                let name = row.entry.name.as_str();
                if row.entry.formula.is_some()
                    && self.line.is_none_or(|n| n == name)
                    && book.value(name, self.unit).is_ok()
                {
                    candidates.push((book, name));
                }
            }
        }
        if self.line.is_none() && candidates.iter().any(|(_, n)| *n == self.field) {
            candidates.retain(|(_, name)| *name == self.field);
        }
        match candidates.as_slice() {
            [item] => Ok(*item),
            _ => Err(format!(
                "Need one compatible calc result for {}. Name it in the requirement check as FIELD <- LINE OP LIMIT UNIT.",
                self.field
            )),
        }
    }

    fn verify(
        &self,
        report: &Sitrep,
        books: &[(String, Book)],
        json: &Node,
        bytes: &[u8],
        documents: &mut Sources,
    ) -> Result<bool, String> {
        let member = |key: &str| {
            json.get(key)
                .map(|m| &m.value)
                .ok_or_else(|| format!("Missing {key}"))
        };
        let (book, name) = self.resolve(books)?;
        let expected = book.value(name, self.unit).map_err(|e| e.to_string())?;
        if book.open().iter().any(|(n, _)| n == name) {
            return Err(format!("Recheck {name} by an independent route"));
        }
        let source = origin(book, name, report, documents)?;
        let field = member(self.field)?;
        let value = std::str::from_utf8(&bytes[field.start..field.end])
            .ok()
            .and_then(|s| Rat::parse(s).ok());
        if !matches!(field.value, Value::Number { .. }) || value.as_ref() != Some(&expected) {
            return Err(format!(
                "{} must equal calc {name} in {} ({}).",
                self.field,
                self.unit,
                om_calc::num::written(&expected, 12)
            ));
        }
        if member("unit")?.as_str() != Some(self.unit) {
            return Err(format!("Use unit {} for {}", self.unit, self.field));
        }
        let cited = member("source")?;
        let matches = if source.len() == 1 {
            cited.as_str() == source.first().copied()
        } else {
            cited.as_array().is_some_and(|items| {
                items.len() == source.len()
                    && items
                        .iter()
                        .filter_map(|v| v.as_str())
                        .collect::<BTreeSet<_>>()
                        == source
            })
        };
        if !matches {
            return Err(format!("Cite current source(s) {source:?} for {name}. For multiple sources use an exact list only if the task permits that schema."));
        }
        self.accepts(&expected, report, documents)
    }
}

// Walk only the result's ancestors. An unrelated workbook value cannot
// establish either the result or the authority for its inputs.
fn origin<'a>(
    book: &Book,
    name: &str,
    report: &'a Sitrep,
    documents: &mut Sources,
) -> Result<BTreeSet<&'a str>, String> {
    let rows: BTreeMap<_, _> = book.rows().map(|r| (r.entry.name.as_str(), r)).collect();
    let mut todo = vec![name];
    let mut seen = BTreeSet::new();
    let mut sources = BTreeSet::new();
    while let Some(key) = todo.pop() {
        if !seen.insert(key) {
            continue;
        }
        let row = rows
            .get(key)
            .ok_or_else(|| format!("Missing dependency {key}"))?;
        todo.extend(row.uses.iter().map(String::as_str));
        if row.entry.formula.is_some() {
            continue;
        }
        if let Some(g) = report.givens.iter().find(|g| g.name == key) {
            documents.show(&g.document, &g.quote, &g.value)?;
            let input = book.value(key, &g.unit).map_err(|e| e.to_string())?;
            if matches!(g.standing, Standing::Disputed(_))
                || Rat::parse(&g.value).ok() != Some(input)
                || !row
                    .entry
                    .source
                    .as_deref()
                    .is_some_and(|s| is_of(s, &g.document))
            {
                return Err(format!(
                    "Reconcile calc input {key} with the current SITREP value and source {}",
                    g.document
                ));
            }
            sources.insert(g.document.as_str());
        }
    }
    if sources.is_empty() {
        return Err(format!(
            "Link {name} to governing documents through matching calc and SITREP givens"
        ));
    }
    for key in seen {
        let entry = rows[key].entry;
        if entry.formula.is_none()
            && !entry
                .source
                .as_deref()
                .is_some_and(|doc| sources.iter().any(|s| is_of(doc, s)))
        {
            return Err(format!(
                "Input {key} lacks a matching SITREP source. Check for superseded inputs."
            ));
        }
    }
    Ok(sources)
}

pub(crate) fn objective(desk: &Desk, rule: &str) -> Result<Rat, String> {
    let expression = format!("value <- {rule}");
    let check = Check::parse(&expression).ok_or("Malformed objective rule")?;
    let books = crate::delegate::books_of(desk, crate::board::LEAD)?;
    let (book, name) = check.resolve(&books)?;
    book.value(name, check.unit).map_err(|e| e.to_string())
}

pub(crate) fn valid_rule(rule: &str) -> bool {
    Check::parse(&format!("value <- {rule}")).is_some_and(|c| c.line.is_some() && !matches!(c.rule,Rule::Band(_,width) if Rat::parse(width).is_ok_and(|v|v<Rat::int(0))))
}

/// A reported failure can be correct engineering. Verify the stated disposition
/// against the exact value, including its sign, rather than asking for a pass.
pub(crate) fn verify_rule(
    e: &crate::board::Evidence,
    report: &Sitrep,
    books: &[(String, Book)],
    sources: &mut Sources,
) -> Result<(), String> {
    let expression = format!("value <- {}", e.rule);
    let check = Check::parse(&expression).ok_or("Malformed rule")?;
    let (book, name) = check.resolve(books)?;
    if book.open().iter().any(|(line, _)| line == name) {
        return Err(format!("Recheck {name} independently"));
    }
    origin(book, name, report, sources)?;
    let value = book
        .value(name, check.unit)
        .map_err(|err| err.to_string())?;
    let words: Vec<_> = e.quote.split_whitespace().collect();
    if !words.windows(2).any(|pair| {
        let n = pair[0].trim_start_matches(['(', '=']).replace('−', "-");
        pair[1].trim_end_matches(['.', ',', ';', ':', ')']) == check.unit
            && Rat::parse(&n).is_ok_and(|v| v == value)
    }) {
        return Err(format!(
            "Quote the signed result of {name} ({} {}) from the output",
            om_calc::num::written(&value, 12),
            check.unit
        ));
    }
    let result = if check.accepts(&value, report, sources)? {
        "met"
    } else {
        "unmet"
    };
    if e.status != result {
        return Err(format!(
            "{} is {result}, reported {}. Reconcile decision and outputs.",
            e.rule, e.status
        ));
    }
    Ok(())
}

/// A reader may only suggest a literal predicate, never a field binding.
pub(crate) fn candidate(rule: &str) -> bool {
    let text = format!("value {rule}");
    Check::parse(&text).is_some_and(|c| {
        c.line.is_none()
            && c.operands().all(|s| Rat::parse(s).is_ok())
            && match c.rule {
                Rule::Band(_, width) => Rat::parse(width).is_ok_and(|n| n >= Rat::int(0)),
                Rule::Range(lo, hi) => Rat::parse(lo).ok() <= Rat::parse(hi).ok(),
                Rule::Compare(..) => true,
            }
    })
}

/// The same named thresholds drive the graph and the packet's dependencies.
pub(crate) fn dependencies(check: &str) -> Vec<String> {
    let Some(parsed) = Check::parse(check) else {
        return Vec::new();
    };
    parsed
        .operands()
        .filter_map(|v| v.strip_prefix('$').map(str::to_owned))
        .collect()
}

fn explicit(text: &str) -> bool {
    // Preserve ordinary prose such as "temperature <-10 C".
    text.split_whitespace().any(|word| {
        word.split_once("<-")
            .is_some_and(|(_, after)| !after.starts_with(|c: char| c.is_ascii_digit() || c == '.'))
    }) || text.contains(".json::")
}

pub(crate) fn validate(report: &Sitrep) -> Result<(), String> {
    for r in &report.requirements {
        if !explicit(&r.check) {
            continue;
        }
        let Some(check) = Check::parse(&r.check).filter(|c| c.line.is_some()) else {
            return Err(format!(
                "Malformed delivery check {}. Use [FILE.json::]FIELD <- LINE OP LIMIT UNIT.",
                r.id
            ));
        };
        if check
            .path
            .is_some_and(|path| !path.to_ascii_lowercase().ends_with(".json"))
        {
            return Err(format!("{} must target a JSON deliverable", r.id));
        }
        let literal = |text: &str| Rat::parse(text).ok();
        match check.rule {
            Rule::Band(_, width) if literal(width).is_some_and(|n| n < Rat::int(0)) => {
                return Err(format!("{} has a negative tolerance", r.id))
            }
            Rule::Range(lo, hi) if literal(lo).zip(literal(hi)).is_some_and(|(a, b)| a > b) => {
                return Err(format!("{} has reversed limits", r.id))
            }
            _ => {}
        }
        for name in dependencies(&r.check) {
            if !report
                .givens
                .iter()
                .any(|g| g.name == name && g.unit == check.unit)
            {
                return Err(format!("{} needs a given {name} in {}", r.id, check.unit));
            }
        }
    }
    Ok(())
}

pub(crate) fn issue(desk: &Desk, session: &Session, files: &[String]) -> Option<String> {
    let report = desk.board.sitrep()?;
    if let Err(e) = validate(&report) {
        return Some(e);
    }
    let paths: BTreeSet<_> = files
        .iter()
        .filter(|p| p.to_ascii_lowercase().ends_with(".json"))
        .collect();
    let words: BTreeSet<_> = desk
        .task
        .instruction
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .collect();
    let schema = ["source", "unit", "accepted"]
        .iter()
        .all(|key| words.contains(key));
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for r in &report.requirements {
        let Some(check) = Check::parse(&r.check) else {
            continue;
        };
        if check.line.is_none() && !(schema && words.contains(check.field) && paths.len() == 1) {
            continue;
        }
        // Only select files already in the delivery inventory. A requirement
        // must never grant permission to open another path.
        let matches: Vec<_> = paths
            .iter()
            .copied()
            .filter(|path| {
                check.path.is_none_or(|target| {
                    if target.contains('/') {
                        crate::packet::absolute(&desk.task.workdir, target) == **path
                    } else {
                        path.rsplit('/').next() == Some(target)
                    }
                })
            })
            .collect();
        let [path] = matches.as_slice() else {
            return Some(format!("{} needs exactly one matching JSON deliverable. Use FILE.json::FIELD <- LINE OP LIMIT UNIT.",r.id));
        };
        groups.entry(*path).or_default().push((r, check));
    }
    if groups.is_empty() {
        return None;
    }
    let books = match crate::delegate::books_of(desk, crate::board::LEAD) {
        Ok(books) => books,
        Err(e) => return Some(e),
    };
    let mut documents = Sources::new(desk);
    let mut problems = Vec::new();
    for (path, checks) in groups {
        let verify = || -> Result<(), String> {
            let file = session.read_whole(path).map_err(|e| e.to_string())?;
            if file.truncated {
                return Err("Incomplete JSON read".into());
            }
            let json = om_json::parse(&file.bytes).map_err(|e| e.to_string())?;
            let mut failed = Vec::new();
            for (r, check) in checks {
                if !check
                    .verify(&report, &books, &json, &file.bytes, &mut documents)
                    .map_err(|e| format!("{}: {e}", r.id))?
                {
                    failed.push(r.id.as_str());
                }
            }
            if json.get("accepted").and_then(|m| m.value.as_bool()) != Some(failed.is_empty()) {
                return Err(format!(
                    "Set accepted to {}. Failed limits: {failed:?}",
                    failed.is_empty()
                ));
            }
            Ok(())
        };
        if let Err(why) = verify() {
            problems.push(format!("Delivery check failed for {path}: {why}"));
        }
    }
    (!problems.is_empty()).then(|| problems.join("\n"))
}

/// Whether the source of a workbook's given is this document, alone or with the
/// clause after it, as [`crate::grounds::Basis::words`] writes one.
fn is_of(source: &str, document: &str) -> bool {
    source
        .strip_prefix(document)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with(", "))
}

#[cfg(test)]
mod tests {
    use crate::stand;
    use serde_json::json;

    #[test]
    fn broken_declarations_cannot_fall_back_to_prose() {
        let mut report = super::Sitrep::default();
        report.requirements.push(crate::board::Requirement {
            id: "R".into(),
            text: "test".into(),
            check: "temperature <-10 C".into(),
        });
        assert!(super::validate(&report).is_ok());
        for bad in [
            "mass<-load == 3 kg",
            "mass <- load between 3 2 kg",
            "mass <- load == 3 +/- -1 kg",
            "a.csv::mass <- load <= 5 kg",
            "mass <- load == 3 kg extra",
            "mass <- load >= $missing kg",
        ] {
            report.requirements[0].check = bad.into();
            assert!(super::validate(&report).is_err(), "{bad}");
        }
    }

    #[test]
    fn exact_intervals_do_not_round_or_silently_widen() {
        let lab = stand::desk("test");
        let mut docs = super::Sources::new(&lab.desk);
        let report = super::Sitrep::default();
        for (rule, value, expected) in [
            ("== 0.3 +/- 0.1", "0.2", Some(true)),
            ("== 0.3 ± 0.1", "0.40000000000000001", Some(false)),
            ("== 0.3 ± 0", "0.30", Some(true)),
            ("== 0.3 ± -0.1", "0.3", None),
            ("between -1 2", "-1", Some(true)),
            ("between -1 2", "2", Some(true)),
            ("between 2 1", "1", None),
            ("between 1 2", "0.99999999999999999", Some(false)),
        ] {
            let check = format!("gap <- line {rule} mm");
            let check = super::Check::parse(&check).unwrap();
            assert_eq!(
                check
                    .accepts(&super::Rat::parse(value).unwrap(), &report, &mut docs)
                    .ok(),
                expected,
                "{rule} {value}"
            );
        }
    }

    // A different dimension, an upper bound and two candidate results.
    #[test]
    fn weigh_a_shipment() {
        let lab = stand::desk("Deliver mass, unit, source and accepted in shipment.json");
        let path = lab.file(
            "shipment.json",
            br#"{"mass":3.5,"unit":"kg","source":"scale.csv","accepted":true}"#,
        );
        lab.file("scale.csv", b"gross,tare,net\n4000,500,3500\n");
        let mut lines = [
            json!({"given":"gross","value":"4000","unit":"g","source":"scale.csv"}),
            json!({"given":"tare","value":"500","unit":"g","source":"scale.csv"}),
            json!({"given":"net","value":"3500","unit":"g","source":"scale.csv"}),
            json!({"line":"load","formula":"gross-tare","unit":"g"}),
            json!({"recheck":"load","formula":"net"}),
            json!({"line":"other","formula":"gross+tare","unit":"g"}),
        ];
        let entries: Vec<_> = lines
            .iter()
            .map(|line| {
                let bytes = serde_json::to_vec(line).unwrap();
                om_calc::Entry::from_json(&om_json::parse(&bytes).unwrap(), &bytes).unwrap()
            })
            .collect();
        let (text, _) = om_calc::call("", om_calc::Action::Run, &entries, &[]).unwrap();
        let desk = &lab.desk;
        desk.board.book(crate::board::LEAD, "scale.jsonl", &text);
        let report = |check: &str, document: &str| {
            lab.report(&json!({"objective":"Weigh shipment","environment":"warehouse",
                "requirements":[{"id":"R","text":"check mass","check":check}],
                "givens":[{"name":"gross","what":"gross weight","value":"4000","unit":"g","document":document,"place":"line 2","quote":"4000,500,3500"}]}).to_string());
        };
        let issue = || super::issue(desk, &desk.session, std::slice::from_ref(&path));
        report("mass <= 3.5 kg", "scale.csv");
        assert!(issue().unwrap().contains("one compatible"));
        report("mass <- load <= 3.5 kg", "scale.csv");
        assert_eq!(issue(), None);
        report("mass <- load < 3.5 kg", "scale.csv");
        assert!(issue().unwrap().contains("accepted"));
        // Each requested file owns its decision. Within one file the
        // decision must include every applicable bound.
        let other = lab.file(
            "other.json",
            br#"{"mass":3.5,"unit":"kg","source":"scale.csv","accepted":false}"#,
        );
        let both = || super::issue(desk, &desk.session, &[path.clone(), other.clone()]);
        assert!(both().unwrap().contains("exactly one"));
        let mut multi = desk.board.sitrep().unwrap();
        multi.requirements[0].check = "shipment.json::mass <- load == 3.4 ± 0.1 kg".into();
        let mut add = |id: &str, check: &str| {
            multi.requirements.push(crate::board::Requirement {
                id: id.into(),
                text: "mass".into(),
                check: check.into(),
            })
        };
        add("max", "other.json::mass <- load <= $cap kg");
        add("min", "other.json::mass <- load >= 3 kg");
        assert!(super::validate(&multi).unwrap_err().contains("cap"));
        let mut cap = multi.givens[0].clone();
        cap.name = "cap".into();
        cap.document = "revision.csv".into();
        cap.quote = "Rev B,3.49 kg".into();
        cap.value = "3.49".into();
        multi.givens.push(cap);
        assert!(super::validate(&multi).unwrap_err().contains("kg"));
        multi.givens[1].unit = "kg".into();
        lab.file("revision.csv", b"Rev B,3.49 kg");
        desk.board.report(multi.clone()).unwrap();
        assert!(both().unwrap().contains("Certify"));
        desk.board.stand("cap", super::Standing::Confirmed).unwrap();
        assert_eq!(both(), None);
        lab.file("revision.csv", b"Rev C,3.51 kg");
        assert!(both().unwrap().contains("not in revision.csv"));
        multi.givens[1].quote = "Rev C,3.51 kg".into();
        multi.givens[1].value = "3.51".into();
        desk.board.report(multi).unwrap();
        assert!(both().unwrap().contains("Certify"));
        desk.board.stand("cap", super::Standing::Confirmed).unwrap();
        assert!(both().unwrap().contains("accepted"));
        lab.file(
            "other.json",
            br#"{"mass":3.5,"unit":"kg","source":"scale.csv","accepted":true}"#,
        );
        assert_eq!(both(), None);
        let duplicate = lab.file("second/other.json", b"{}");
        assert!(
            super::issue(desk, &desk.session, &[duplicate, other, path.clone()])
                .unwrap()
                .contains("exactly one")
        );
        report("outside.json::mass <- load <= 3.5 kg", "scale.csv");
        assert!(issue().unwrap().contains("exactly one"));
        report("mass <- load <= 3.5 kg", "latest.csv");
        lab.file("latest.csv", b"4000,500,3500\n");
        assert!(issue().unwrap().contains("Reconcile"));
        report("mass <- load <= 3.5 kg", "scale.csv");
        lab.file("scale.csv", b"4001,500,3501\n");
        assert!(issue().unwrap().contains("not in scale.csv"));
        report("mass <- load ~ 3.5 kg", "scale.csv");
        assert!(issue().unwrap().contains("Malformed"));
        // A two-document formula needs exactly its current inputs, in either order.
        lab.file("scale.csv", b"item,g\ngross,4000\nnet,3500\n");
        lab.file("tare.csv", b"tare\n500\n");
        lines[1]["source"] = json!("tare.csv");
        let entries: Vec<_> = lines[..5]
            .iter()
            .map(|line| {
                let bytes = serde_json::to_vec(line).unwrap();
                om_calc::Entry::from_json(&om_json::parse(&bytes).unwrap(), &bytes).unwrap()
            })
            .collect();
        let (text, _) = om_calc::call("", om_calc::Action::Run, &entries, &[]).unwrap();
        desk.board.book(crate::board::LEAD, "scale.jsonl", &text);
        lab.report(&json!({"objective":"Weigh shipment","environment":"warehouse",
            "requirements":[{"id":"R","text":"check mass","check":"mass <- load <= 3.5 kg"}],
            "givens":[{"name":"gross","what":"gross weight","value":"4000","unit":"g","document":"scale.csv","place":"line 2","quote":"gross,4000"},
                      {"name":"tare","what":"tare weight","value":"500","unit":"g","document":"tare.csv","place":"line 2","quote":"500"}]}).to_string());
        let deliver = |source| {
            lab.file(
                "shipment.json",
                &serde_json::to_vec(
                    &json!({"mass":3.5,"unit":"kg","source":source,"accepted":true}),
                )
                .unwrap(),
            );
            issue()
        };
        for bad in [
            json!("scale.csv"),
            json!(["tare.csv", "tare.csv"]),
            json!(["scale.csv", "latest.csv"]),
            json!(["scale.csv", "tare.csv", "tare.csv"]),
        ] {
            assert!(deliver(bad).is_some());
        }
        assert_eq!(deliver(json!(["tare.csv", "scale.csv"])), None);
        lab.file("tare.csv", b"tare\n501\n");
        assert!(issue().unwrap().contains("not in tare.csv"));
    }
}
