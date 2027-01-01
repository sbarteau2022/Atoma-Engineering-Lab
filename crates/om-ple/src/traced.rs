//! Which numbers of the files handed in come from the calculator.
//!
//! Provenance: written in this repository (packet HARD-1, 2026-12-30). No
//! source file is carried. Cause: the rule that no number is worked in the
//! model's head was asked for once and then let go, and nothing set the
//! numbers of the files beside those of the workbook (audit of 2026-12-30,
//! gap G6).
//!
//! A number here is one of a JSON, CSV or Excel file, or of one of these in an
//! archive. It is traced when a line of the workbook has that value, in the
//! line's own unit or in SI, or a thousand times more or less, or when the
//! task's words state it. This is a comparison of values and proves no origin:
//! a number may match by chance, and one read from a source or written by a
//! program of the run is not traced. So the lead is shown them and decides.
//! The lead also traces unit-bearing quantities from extractable document
//! text, including ZIP members. This does not compare two authors' prose.

use crate::plan::Desk;
use crate::second;
use om_calc::num::written;
use om_calc::Rat;

/// Values agree within one part in this many: files hold rounded numbers.
const ONE_IN: i64 = 200;
/// Whole numbers up to this one count and number things.
const SMALL: i64 = 12;
/// The most numbers looked at; what is over is said.
const MOST: usize = 20_000;
/// The most named to the lead.
const NAMED: usize = 15;

/// The numbers of the files handed in, each by its file and name.
#[derive(Default)]
pub struct Numbers {
    held: Vec<(String, Rat)>,
    /// How many were past [`MOST`].
    over: usize,
    /// Files whose numbers could not be taken, and why.
    pub unread: Vec<String>,
}

/// A value or its number, if it begins with one.
fn number(value: &str) -> Option<Rat> {
    Rat::parse(value.split(' ').next()?).ok()
}

fn small(v: &Rat) -> bool {
    v.is_integer() && v.abs() <= Rat::int(SMALL)
}

/// Those of `sorted` hold a value within one part in [`ONE_IN`] of `v`.
fn near(sorted: &[Rat], v: &Rat) -> bool {
    let v = v.abs();
    let (Ok(low), Ok(high)) = (
        v.mul(&Rat::ratio(ONE_IN - 1, ONE_IN)),
        v.mul(&Rat::ratio(ONE_IN + 1, ONE_IN)),
    ) else {
        return false;
    };
    let from = sorted.partition_point(|k| *k < low);
    sorted.get(from).is_some_and(|k| *k <= high)
}

/// The values of the lines of every book, in their own unit and in SI, and of
/// the task's words, sorted.
fn known(desk: &Desk) -> Vec<Rat> {
    let mut out = Vec::new();
    for text in desk.board.books().values() {
        let Ok(book) = om_calc::Book::read(text) else {
            continue;
        };
        for row in book.rows() {
            let unit = row.entry.unit.as_deref().unwrap_or("");
            let own = book.value(&row.entry.name, unit).ok();
            let expr = om_calc::expr::parse(&row.entry.name).ok();
            out.extend(own);
            out.extend(expr.and_then(|e| book.worked(&e).ok()));
        }
    }
    for v in out.clone() {
        for (n, d) in [(1000, 1), (1, 1000)] {
            out.extend(v.mul(&Rat::ratio(n, d)));
        }
    }
    let part = |c: char| c.is_ascii_digit() || c == '.' || c == ',';
    out.extend(
        desk.task
            .instruction
            .split(|c| !part(c))
            .filter_map(|w| Rat::parse(&w.trim_matches(['.', ',']).replace(',', "")).ok()),
    );
    let mut out: Vec<Rat> = out.iter().map(Rat::abs).collect();
    out.sort();
    out.dedup();
    out
}

impl Numbers {
    /// The numbers of those of `files` that have values a script can take.
    pub fn of(desk: &Desk, files: &[String]) -> Numbers {
        let mut out = Numbers::default();
        for path in files.iter().filter(|p| {
            second::comparable(desk, p)
                || (desk.settings.readers.is_some()
                    && matches!(
                        p.rsplit('.')
                            .next()
                            .unwrap_or("")
                            .to_ascii_lowercase()
                            .as_str(),
                        "docx" | "pdf" | "md" | "txt" | "pptx"
                    ))
        }) {
            let read = desk.session.read_whole(path).map_err(|e| e.to_string());
            let values = read.and_then(|file| {
                if file.truncated {
                    return Err("it is too long to read".to_string());
                }
                second::read_fields(desk, path, &file.bytes, true)
            });
            match values {
                Ok(values) => {
                    let short = path.rsplit('/').next().unwrap_or(path);
                    for (name, value) in values {
                        let Some(v) = value.as_deref().and_then(number) else {
                            continue;
                        };
                        if out.held.len() < MOST {
                            out.held.push((format!("{short} {name}"), v));
                        } else {
                            out.over += 1;
                        }
                    }
                }
                Err(e) => out.unread.push(format!("{path}: {e}")),
            }
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }

    pub fn len(&self) -> usize {
        self.held.len() + self.over
    }

    /// Those of the lines `names` of the lead's or another's book that stand
    /// in the files: what is handed in rests on them.
    pub fn resting(&self, desk: &Desk, names: Vec<String>) -> Vec<String> {
        let mut sorted: Vec<Rat> = self.held.iter().map(|(_, v)| v.abs()).collect();
        sorted.sort();
        let books: Vec<om_calc::Book> = desk
            .board
            .books()
            .values()
            .filter_map(|text| om_calc::Book::read(text).ok())
            .collect();
        let stands = |name: &String| {
            books.iter().any(|book| {
                let row = book.rows().find(|r| r.entry.name == *name);
                row.and_then(|r| book.value(name, r.entry.unit.as_deref().unwrap_or("")).ok())
                    .is_some_and(|v| !small(&v) && near(&sorted, &v))
            })
        };
        names.into_iter().filter(stands).collect()
    }

    /// The numbers that neither the workbook nor the task's words have: how
    /// many, and the first of them by name.
    pub fn untraced(&self, desk: &Desk) -> Option<(usize, String)> {
        let known = known(desk);
        let loose: Vec<String> = self
            .held
            .iter()
            .filter(|(_, v)| !small(v) && !near(&known, v))
            .map(|(name, v)| format!("{name} = {}", written(v, 9)))
            .collect();
        let more = loose.len().saturating_sub(NAMED);
        let mut said = loose[..loose.len() - more].join("; ");
        if more > 0 {
            said.push_str(&format!(" (and {more} more)"));
        }
        (!loose.is_empty()).then_some((loose.len(), said))
    }
}
