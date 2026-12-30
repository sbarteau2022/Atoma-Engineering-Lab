//! Compare a scalar JSON delivery with the current requirement and workbook.
//! Provenance: written here after the paired PLE clearance trial, 2026-12-30.
use crate::certify::Sources;
use crate::{board::Sitrep, givens::Standing, plan::Desk, session::Session};
use om_calc::{Book, Rat};
use om_json::{Node, Value};
use std::collections::{BTreeMap, BTreeSet};

struct Check<'a> {
    field: &'a str,
    line: Option<&'a str>,
    op: &'a str,
    limit: Rat,
    unit: &'a str,
}

impl<'a> Check<'a> {
    fn parse(text: &'a str) -> Option<Self> {
        let parts: Vec<_> = text.split_whitespace().collect();
        let (field, line, op, limit, unit) = match parts.as_slice() {
            [f, op, v, u] => (*f, None, *op, *v, *u),
            [f, "<-", name, op, v, u] => (*f, Some(*name), *op, *v, *u),
            _ => return None,
        };
        if !matches!(op, ">=" | "<=" | ">" | "<" | "==" | "≥" | "≤") {
            return None;
        }
        Some(Self {
            field,
            line,
            op,
            limit: Rat::parse(limit).ok()?,
            unit,
        })
    }

    fn accepts(&self, value: &Rat) -> bool {
        match self.op {
            ">=" | "≥" => value >= &self.limit,
            "<=" | "≤" => value <= &self.limit,
            ">" => value > &self.limit,
            "<" => value < &self.limit,
            _ => value == &self.limit,
        }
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
    ) -> Result<(), String> {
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
        if member("source")?.as_str() != Some(source) {
            return Err(format!("Cite current source {source} for {name}"));
        }
        if member("accepted")?.as_bool() != Some(self.accepts(&expected)) {
            return Err(format!(
                "Recompute accepted using {} {} {} {}",
                self.field,
                self.op,
                om_calc::num::written(&self.limit, 12),
                self.unit
            ));
        }
        Ok(())
    }
}

// Walk only the result's ancestors. An unrelated workbook value cannot
// establish either the result or the authority for its inputs.
fn origin<'a>(
    book: &Book,
    name: &str,
    report: &'a Sitrep,
    documents: &mut Sources,
) -> Result<&'a str, String> {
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
                || row.entry.source.as_deref() != Some(g.document.as_str())
            {
                return Err(format!(
                    "Reconcile calc input {key} with the current SITREP value and source {}",
                    g.document
                ));
            }
            sources.insert(g.document.as_str());
        }
    }
    if sources.len() != 1 {
        return Err(format!(
            "Link {name} to one governing document through matching calc and SITREP givens"
        ));
    }
    let document = *sources.first().unwrap();
    for key in seen {
        let entry = rows[key].entry;
        if entry.formula.is_none() && entry.source.as_deref() != Some(document) {
            return Err(format!("Input {key} does not cite {document}. Resolve mixed or superseded inputs before reporting one source."));
        }
    }
    Ok(document)
}

pub(crate) fn issue(desk: &Desk, session: &Session, files: &[String]) -> Option<String> {
    let report = desk.board.sitrep()?;
    let explicit = report
        .requirements
        .iter()
        .any(|r| r.check.split_whitespace().nth(1) == Some("<-"));
    let mut paths = files
        .iter()
        .filter(|p| p.to_ascii_lowercase().ends_with(".json"));
    let path = match (paths.next(), paths.next()) {
        (Some(path), None) => path,
        _ => {
            return explicit
                .then(|| "A scalar delivery check needs exactly one JSON deliverable.".into())
        }
    };
    if report.requirements.iter().any(|r| {
        r.check.split_whitespace().nth(1) == Some("<-") && Check::parse(&r.check).is_none()
    }) {
        return Some("Malformed delivery check. Use FIELD <- LINE OP LIMIT UNIT.".into());
    }
    let words: BTreeSet<_> = desk
        .task
        .instruction
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .collect();
    let schema = ["source", "unit", "accepted"]
        .iter()
        .all(|key| words.contains(key));
    let checks: Vec<_> = report
        .requirements
        .iter()
        .filter_map(|r| Check::parse(&r.check))
        .filter(|c| c.line.is_some() || (schema && words.contains(c.field)))
        .collect();
    if checks.is_empty() {
        return None;
    }
    let verify = || -> Result<(), String> {
        let file = session.read_whole(path).map_err(|e| e.to_string())?;
        if file.truncated {
            return Err("Incomplete JSON read".into());
        }
        let json = om_json::parse(&file.bytes).map_err(|e| e.to_string())?;
        let books = crate::delegate::books_of(desk, crate::board::LEAD)?;
        let mut documents = Sources::new(desk);
        for check in checks {
            check.verify(&report, &books, &json, &file.bytes, &mut documents)?;
        }
        Ok(())
    };
    verify()
        .err()
        .map(|why| format!("Delivery check failed for {path}: {why}"))
}

#[cfg(test)]
mod tests {
    use crate::stand;
    use serde_json::json;

    // A different dimension, an upper bound and two candidate results.
    #[test]
    fn weigh_a_shipment() {
        let lab = stand::desk("Deliver mass, unit, source and accepted in shipment.json");
        let path = lab.file(
            "shipment.json",
            br#"{"mass":3.5,"unit":"kg","source":"scale.csv","accepted":true}"#,
        );
        lab.file("scale.csv", b"gross,tare,net\n4000,500,3500\n");
        let lines = [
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
        report("mass <- load <= 3.5 kg", "latest.csv");
        lab.file("latest.csv", b"4000,500,3500\n");
        assert!(issue().unwrap().contains("Reconcile"));
        report("mass <- load <= 3.5 kg", "scale.csv");
        lab.file("scale.csv", b"4001,500,3501\n");
        assert!(issue().unwrap().contains("not in scale.csv"));
        report("mass <- load ~ 3.5 kg", "scale.csv");
        assert!(issue().unwrap().contains("Malformed"));
    }
}
