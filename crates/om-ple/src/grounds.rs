//! What each given of the lead's workbook rests on, settled before a line may
//! use it.
//!
//! Provenance: written in this repository (2027-01-02). No source file is
//! carried. The owner's rule of that day: the givens are certified against the
//! source documents before they are relied on. Until then a lead that works
//! alone wrote a source in words of its own, which nothing looked up.
//!
//! A given names its document. A project file, or the task's own instructions,
//! comes with the words that hold the value, and a script looks for them
//! there. What no file holds says so by one of [`NO_FILE`], and is listed
//! before the finish. This proves that the document says the value. It does
//! not prove that the value was taken for the right thing, or that the
//! document governs: that is the reading of the lead, or of the blind auditor
//! where there is one ([`crate::certify`]).

use crate::board::LEAD;
use crate::certify::{unheld, Sources};
use crate::givens::{holds, named, other_unit, APPLICATION, BRIEF, CALC, STANDARD};
use crate::plan::Desk;
use om_calc::{book::Kind, Entry};
use om_json::Node;
use std::fmt::Write as _;

/// What a program of this run worked out of the sources.
pub const PROGRAM: &str = "program";
/// What was chosen, where nothing says it.
pub const ASSUMED: &str = "assumed";
/// The grounds of a given that no file holds.
pub const NO_FILE: [&str; 4] = [STANDARD, APPLICATION, PROGRAM, ASSUMED];
/// Words in a path that say the document is not in force.
const PAST: [&str; 5] = ["supersed", "obsolete", "archive", "withdrawn", "void"];

/// As an entry of `calc` gives it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Basis {
    pub document: String,
    pub clause: String,
    pub quote: String,
}

impl Basis {
    pub fn read(node: &Node) -> Option<Basis> {
        let basis = Basis {
            document: crate::givens::source_field(node),
            clause: crate::givens::line_field(node, "clause"),
            quote: crate::givens::field(node, "quote"),
        };
        (!basis.document.is_empty()).then_some(basis)
    }

    /// The source in words, for an entry that has none of its own.
    pub fn words(&self) -> String {
        if self.clause.is_empty() {
            self.document.clone()
        } else {
            format!("{}, {}", self.document, self.clause)
        }
    }
}

/// How a given of the workbook stands.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ground {
    pub amount: String,
    pub basis: Basis,
    /// Whether the script found the words in the document.
    pub found: bool,
}

impl Ground {
    pub fn filed(&self) -> bool {
        !NO_FILE.contains(&self.basis.document.as_str())
    }
}

/// Whether the document's own path says it is not in force.
pub fn past(document: &str) -> bool {
    let low = document.to_lowercase();
    PAST.iter().any(|w| low.contains(w))
}

/// Whether the value is a cell of this row. Two columns of figures read as one
/// number with a comma in it; a cell in quotes is one, whatever its commas.
fn in_a_cell(row: &str, value: &str) -> bool {
    let Ok(number) = om_calc::Rat::parse(value) else {
        return false;
    };
    let groups: Vec<&str> = row.trim().split(',').collect();
    let figures = |t: &str| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit());
    let one = groups.len() > 1
        && groups.iter().all(|g| figures(g))
        && groups[0].len() <= 3
        && groups[1..].iter().all(|g| g.len() == 3);
    if one {
        return false;
    }
    let (mut cells, mut inside) = (vec![String::new()], false);
    for c in row.chars() {
        match c {
            '"' => inside = !inside,
            ',' if inside => {}
            ',' | ';' | '\t' | '|' if !inside => cells.push(String::new()),
            c => cells.last_mut().expect("never empty").push(c),
        }
    }
    cells
        .iter()
        .any(|c| om_calc::Rat::parse(c.trim()).is_ok_and(|n| n == number))
}

/// Looks up one given. `Err` is why it may not be used.
pub fn settle(
    sources: &mut Sources,
    entry: &Entry,
    basis: Option<&Basis>,
) -> Result<Ground, String> {
    let name = &entry.name;
    let Some(basis) = basis else {
        return Err(format!("the given {name} names no document. Give document (the file's path, or {BRIEF} for the task's instructions), clause, and quote: the words there that hold the value, copied from one line or cell. For what no file holds give document {STANDARD} (a code or handbook that is not among the files), {PROGRAM} (worked out of the sources by a script of yours; clause says which and from what), {APPLICATION} or {ASSUMED}, with the reason in clause"));
    };
    let value = entry.value.clone().unwrap_or_default();
    let unit = entry.unit.clone().unwrap_or_default();
    let mut ground = Ground {
        amount: format!("{value} {unit}").trim().to_string(),
        basis: basis.clone(),
        found: false,
    };
    if !ground.filed() {
        if basis.clause.is_empty() {
            return Err(format!(
                "the given {name} rests on {}: say in clause what exactly",
                basis.document
            ));
        }
        return Ok(ground);
    }
    if basis.document == CALC {
        return Err(format!("the given {name} names {CALC}: what is worked there is a line with a formula, not a given"));
    }
    if basis.quote.is_empty() {
        return Err(format!("the given {name} has no quote: copy the words of {} that hold the value, from one line or cell", basis.document));
    }
    let refused = |why: String| format!("the given {name}: {why}");
    let cell = basis.document.to_lowercase().ends_with(".csv") && in_a_cell(&basis.quote, &value);
    if !cell && !holds(&basis.quote, &value) {
        return Err(refused(format!("{}. Give the value as the document writes it, with its unit (5 % is 5 pct), and work it on in a line; what a script of yours took out of many rows has document {PROGRAM}", unheld(&basis.quote, &value))));
    }
    if !unit.is_empty() {
        if let Some(other) = other_unit(&basis.quote, &value, &unit) {
            return Err(refused(format!("the quote gives {value} in {other}, not in {unit}: enter it in {other} and convert it in a line")));
        }
    }
    ground.found = sources
        .stands(&basis.document, &basis.quote)
        // What the master report calls a source is not all a given may name.
        .map_err(|why| why.replace(&format!("{BRIEF}, {CALC}, "), &format!("{BRIEF}, ")))
        .map_err(|why| {
            refused(format!(
                "{why}. For what no file holds the document is {}",
                NO_FILE.join(", ")
            ))
        })?;
    Ok(ground)
}

/// What [`admit`] let through: the entries that may be used, what the givens
/// among them rest on, what is to be said of them, and what was held back.
pub struct Admitted {
    pub entries: Vec<Entry>,
    pub grounds: Vec<(Entry, Ground)>,
    pub notes: Vec<String>,
    /// Why, for each given that does not stand.
    pub refused: Vec<String>,
    /// The lines that read one of those.
    pub waiting: Vec<String>,
}

/// Whether a formula names `name`.
fn reads(entry: &Entry, name: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let formula = entry.formula.as_deref().unwrap_or("");
    formula.split(|c: char| !word(c)).any(|w| w == name)
}

/// Looks up each given. One that does not stand holds back the lines that read
/// it, and no others: a batch is a long call to write twice.
pub fn admit(desk: &Desk, entries: &[Entry], bases: &[Option<Basis>]) -> Admitted {
    let mut sources = Sources::new(desk);
    let mut out = Admitted {
        entries: Vec::new(),
        grounds: Vec::new(),
        notes: Vec::new(),
        refused: Vec::new(),
        waiting: Vec::new(),
    };
    let mut held: Vec<&str> = Vec::new();
    for (entry, basis) in entries.iter().zip(bases) {
        let (raw, mut entry) = (entry, entry.clone());
        if entry.kind != Kind::Given {
            let late = held.contains(&raw.name.as_str()) || held.iter().any(|h| reads(raw, h));
            if late {
                if entry.kind == Kind::Line {
                    held.push(&raw.name);
                }
                out.waiting.push(entry.name);
                continue;
            }
            out.entries.push(entry);
            continue;
        }
        let ground = match settle(&mut sources, &entry, basis.as_ref()) {
            Ok(ground) => ground,
            Err(why) => {
                out.refused.push(why);
                held.push(&raw.name);
                continue;
            }
        };
        if entry.source.as_deref().unwrap_or("").trim().is_empty() {
            entry.source = Some(ground.basis.words());
        }
        let (name, document) = (&entry.name, &ground.basis.document);
        if ground.filed() {
            if !ground.found {
                out.notes.push(format!("{name}: the script cannot read those words in {document} itself (a picture, or a file it reads only in part); look again"));
            }
            if past(document) {
                out.notes.push(format!("{name}: by its name {document} is not in force; take the value from the document that replaced it"));
            }
            let value = entry.value.as_deref().unwrap_or("");
            if let Some(whole) = named(&ground.basis.quote, value) {
                out.notes.push(format!(
                    "{name}: {value} stands there only inside {whole:?}; be sure it means this"
                ));
            }
        }
        out.grounds.push((entry.clone(), ground));
        out.entries.push(entry);
    }
    out
}

/// Keeps what each given rests on that the workbook holds just so. One the
/// workbook refused is not kept: its old value is the one the lines use.
/// Gives the names of those that were there and rest on something else now.
pub fn keep(desk: &Desk, book: &str, grounds: Vec<(Entry, Ground)>) -> Result<Vec<String>, String> {
    let books = desk.board.books();
    let text = books
        .iter()
        .find(|((agent, path), _)| agent == LEAD && path == book)
        .map_or("", |(_, text)| text.as_str());
    let Ok(held) = om_calc::Book::read(text) else {
        return Ok(Vec::new());
    };
    let before = desk.board.grounds();
    let mut moved = Vec::new();
    for (entry, ground) in grounds {
        if held.holds(&entry) {
            if before
                .iter()
                .any(|(n, g)| *n == entry.name && g.basis != ground.basis)
            {
                moved.push(entry.name.clone());
            }
            desk.board.ground(&entry.name, ground)?;
        }
    }
    Ok(moved)
}

/// The givens that no file holds, for [`crate::gate`]; `None` where there is
/// none.
pub fn unfiled(desk: &Desk) -> Option<String> {
    let all = desk.board.grounds();
    let said: Vec<String> = NO_FILE
        .iter()
        .filter_map(|kind| {
            let names: Vec<&str> = all
                .iter()
                .filter(|(_, g)| g.basis.document == *kind)
                .map(|(name, _)| name.as_str())
                .collect();
            (!names.is_empty()).then(|| format!("{kind}: {}", names.join(", ")))
        })
        .collect();
    let mut said = said;
    let unseen: Vec<&str> = all
        .iter()
        .filter(|(_, g)| g.filed() && !g.found)
        .map(|(name, _)| name.as_str())
        .collect();
    if !unseen.is_empty() {
        said.push(format!(
            "quoted from what the script cannot read: {}",
            unseen.join(", ")
        ));
    }
    (!said.is_empty()).then(|| said.join("; "))
}

/// One line for each given, for what is shown again after the history was
/// shortened.
pub fn lines(desk: &Desk) -> String {
    let mut out = String::new();
    for (name, g) in desk.board.grounds() {
        let unseen = if g.filed() && !g.found {
            " (not seen by the script)"
        } else {
            ""
        };
        let _ = writeln!(out, "{name} = {} [{}]{unseen}", g.amount, g.basis.words());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stand;

    fn entry(json: &str) -> (Entry, Option<Basis>) {
        let node = om_json::parse(json.as_bytes()).unwrap();
        (
            Entry::from_json(&node, json.as_bytes()).unwrap(),
            Basis::read(&node),
        )
    }

    #[test]
    fn a_given_is_used_only_once_its_document_was_seen_to_say_it() {
        let lab = stand::desk("The span is 6 m.");
        lab.file("loads.csv", b"name,psf\nroof live,20\n");
        lab.file("old_SUPERSEDED.txt", b"roof live 12 psf\n");
        let good = r#"{"given":"q","value":"20","unit":"psf","document":"loads.csv","clause":"line 2","quote":"roof live,20"}"#;
        let brief =
            r#"{"given":"L","value":"6","unit":"m","document":"brief","quote":"span is 6 m"}"#;
        let old = r#"{"given":"q0","value":"12","unit":"psf","document":"old_SUPERSEDED.txt","quote":"roof live 12 psf"}"#;
        let chosen =
            r#"{"given":"n","value":"2","document":"assumed","clause":"two fasteners a flute"}"#;
        let line = r#"{"line":"w","formula":"q*2","unit":"psf"}"#;
        let run = |all: &[&str]| {
            let (entries, bases): (Vec<_>, Vec<_>) = all.iter().map(|j| entry(j)).unzip();
            let said = admit(&lab.desk, &entries, &bases);
            let mut book = om_calc::Book::new();
            let mut text = String::new();
            for e in &said.entries {
                text += &(e.to_json(&book.add(e).unwrap()) + "\n");
            }
            lab.desk.board.book(LEAD, "/w", &text);
            keep(&lab.desk, "/w", said.grounds.clone()).unwrap();
            (said.entries, said.notes, said.refused)
        };
        let (taken, notes, why) = run(&[good, brief, old, chosen, line]);
        assert!(taken.len() == 5 && why.is_empty(), "{why:?}");
        assert!(
            notes.len() == 1 && notes[0].starts_with("q0: by its name"),
            "{notes:?}"
        );
        assert_eq!(taken[0].source.as_deref(), Some("loads.csv, line 2"));
        assert_eq!(unfiled(&lab.desk).unwrap(), "assumed: n");
        assert!(lines(&lab.desk).contains("q = 20 psf [loads.csv, line 2]"));
        for (bad, part) in [
            (
                r#"{"given":"a","value":"20","source":"loads.csv"}"#,
                "names no document",
            ),
            (
                r#"{"given":"a","value":"20","document":"loads.csv"}"#,
                "has no quote",
            ),
            (
                r#"{"given":"a","value":"25","document":"loads.csv","quote":"roof live,25"}"#,
                "are not in",
            ),
            (
                r#"{"given":"a","value":"25","document":"loads.csv","quote":"roof live,20"}"#,
                "does not hold",
            ),
            (
                r#"{"given":"a","value":"2","document":"assumed"}"#,
                "say in clause",
            ),
            (
                r#"{"given":"a","value":"7","document":"calc","quote":"7"}"#,
                "a line with a formula",
            ),
            (
                r#"{"given":"a","value":"12","unit":"kPa","document":"old_SUPERSEDED.txt","quote":"roof live 12 psf"}"#,
                "in psf, not in kPa",
            ),
        ] {
            let uses = r#"{"line":"v","formula":"a*2"}"#;
            let (taken, _, why) = run(&[good, bad, uses, line]);
            // What does not read it goes on.
            assert_eq!(taken.len(), 2, "{bad}");
            assert!(why.len() == 1 && why[0].contains(part), "{bad}: {why:?}");
        }
        // What the workbook does not hold just so is not shown as what it rests on.
        let other =
            r#"{"given":"q","value":"6","unit":"m","document":"brief","quote":"span is 6 m"}"#;
        let (again, basis) = entry(other);
        let said = admit(&lab.desk, &[again], &[basis]);
        assert!(said.refused.is_empty(), "{:?}", said.refused);
        keep(&lab.desk, "/w", said.grounds).unwrap();
        assert!(
            lines(&lab.desk).contains("q = 20 psf"),
            "{}",
            lines(&lab.desk)
        );
    }

    #[test]
    fn a_cell_of_a_row_is_one_number() {
        for (row, value, is) in [
            ("10,250", "250", false),
            ("1,250", "1250", false),
            ("A7,10,250", "250", true),
            ("x,\"1,250\",3", "250", false),
            ("x,\"1,250\",3", "1250", true),
            ("3.5,0.25", "0.25", true),
        ] {
            assert_eq!(in_a_cell(row, value), is, "{row} {value}");
        }
    }
}
