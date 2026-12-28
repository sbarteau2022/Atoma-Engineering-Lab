//! The engineering calculator of the harness (packet CALC-1): every number
//! of a task is worked here, none in the model's head.
//!
//! Provenance: written in this repository (packet CALC-1, 2026-12-25). No
//! source file is carried. It replaces the Python stand-in
//! `crates/om-ple/bench/calc.py` of PR 230 and keeps its rules and its book
//! format; the packet is ONE_MIND.md §8.4.63. That script, and the §8.4.59
//! that states the requirement, are PR 230's and are not in this tree.
//!
//! Why not `om-fixed`: Q32.31 ends at about 4.29e9 with steps of 4.7e-10,
//! so the stiffness of steel in pascals (about 2e11) does not fit, and it
//! saturates where this must refuse. Here sums, products, quotients and whole
//! powers are exact rationals on big integers, so nothing is rounded between
//! steps; the functions with no exact value (`sqrt`, `exp`, `ln`, `log10`,
//! `sin`, `cos`, `tan`, `atan`, `asin`, `acos`, broken powers, `pi`) are worked in fixed point at 90 decimal
//! places and kept to 80 significant digits. A value past 8192 bits is
//! refused. The same input gives the same bytes on every machine: no float
//! is used anywhere.

#![forbid(unsafe_code)]

pub mod book;
pub mod expr;
pub mod num;
pub mod same;
pub mod units;
pub mod xlsx;

pub use book::{Book, Entry, Shown};
pub use num::{Rat, Refused};
pub use xlsx::xlsx;

/// What one call of the calculator asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Add entries.
    Run,
    /// Show lines (all when none is named).
    Show,
    /// List what may not be used yet.
    Open,
}

/// Whether an entry is worked from `name`.
fn rests_on(e: &Entry, name: &str) -> bool {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    let formula = e.formula.as_deref().unwrap_or("");
    formula.split(|c| !word(c)).any(|w| w == name)
        || (e.kind == book::Kind::Recheck && e.name == name)
}

/// One call over a book's text: the book's new text and the report.
///
/// `Run` adds the entries in order. One that is refused is left out and named,
/// with all that rest on it, and the others go on: what stands is entered, and
/// one report names every fault. The book text is read first and each
/// of its lines worked again, so a book changed by hand is refused whole.
pub fn call(
    book_text: &str,
    action: Action,
    entries: &[Entry],
    names: &[String],
) -> Result<(String, String), Refused> {
    let mut book = Book::read(book_text)?;
    let mut text = book_text.to_string();
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    let mut report = String::new();
    match action {
        Action::Run => {
            let (mut left_out, mut refused): (Vec<&str>, usize) = (Vec::new(), 0);
            for e in entries {
                if book.holds(e) {
                    report.push_str(&format!("{}: already entered, the same\n", e.name));
                    continue;
                }
                // The book may still hold a refused name under an older value.
                let rests = left_out.iter().find(|name| rests_on(e, name));
                let added = match rests {
                    Some(name) => Err(Refused(format!("it rests on {name}, which was refused"))),
                    None => book.add(e),
                };
                match added {
                    Ok(shown) => {
                        text.push_str(&e.to_json(&shown));
                        text.push('\n');
                        let unit = e.unit.as_deref().unwrap_or("");
                        let line = format!("{} = {} {unit}", e.name, shown.shows);
                        report.push_str(line.trim_end());
                        // A misspelt unit would else pass as a kind of its own.
                        if e.kind == book::Kind::Given {
                            let strange = units::strange(unit)?;
                            if !strange.is_empty() {
                                report.push_str(&format!(
                                    " ({} is not a unit known here: a kind of its own)",
                                    strange.join(", ")
                                ));
                            }
                        }
                        report.push('\n');
                    }
                    Err(why) => {
                        report.push_str(&format!("refused: {}: {why}\n", e.name));
                        refused += 1;
                        // A line stays in the book when its second route is
                        // refused, and `open` names it as not checked.
                        if e.kind != book::Kind::Recheck {
                            left_out.push(&e.name);
                        }
                    }
                }
            }
            if refused > 0 && entries.len() > 1 {
                report.push_str(&format!(
                    "{refused} of {} were not entered; the others stand, so send only those again.\n",
                    entries.len()
                ));
            }
        }
        Action::Show => {
            let all: Vec<String> = book.names().to_vec();
            for name in if names.is_empty() { &all } else { names } {
                report.push_str(&book.show(name)?);
                report.push('\n');
            }
        }
        Action::Open => {
            let bad = book.open();
            for (name, why) in &bad {
                report.push_str(&format!("{name}: {why}\n"));
            }
            report.push_str(&format!(
                "{} lines, {} may not be used yet\n",
                book.names().len(),
                bad.len()
            ));
        }
    }
    Ok((text, report))
}
