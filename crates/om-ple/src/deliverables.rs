//! The files a task asks for, and a watch that they are written early.
//!
//! Provenance: written in this repository (packet DELIV-1, 2026-12-25). No
//! source file is carried. Cause: on the practice task `pump-station-package`
//! (20 minutes, Beam), both the solo and the team run ended with no
//! `/app/results.json`, so both scored 0, although the system prompt asks for
//! a first version early. A prompt is advice; this watch looks at the disk.
//!
//! The paths are read from the task's words: a path with a file extension,
//! in a sentence that asks for something to be written. A path that already
//! exists when the run opens is an input, not a deliverable, and is dropped.
//! At a quarter, half and three quarters of the work time the lead's next tool
//! result carries a notice naming each deliverable still missing or empty.
//! When the run ends with no final answer, the state of each deliverable is
//! reported instead of nothing. Neither writes a deliverable: the model does.

use crate::session::Session;
use std::time::{Duration, Instant};

/// At most this many paths are watched; the first ones named are kept and the
/// rest are ignored.
const MAX_PATHS: usize = 20;
/// How long the check of the files may take.
const CHECK_SEC: u64 = 30;
/// Words that ask for a file to be made.
const ASKS: [&str; 12] = [
    "write", "save", "produce", "create", "output", "deliver", "submit", "generate", "export",
    "place", "store", "return",
];

/// The paths a task's words ask to be written, absolute, in order, without
/// repeats. Relative paths are taken under `workdir`.
pub fn named(instruction: &str, workdir: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for sentence in sentences(instruction) {
        let lower = sentence.to_ascii_lowercase();
        if !ASKS.iter().any(|w| has_word(&lower, w)) {
            continue;
        }
        for token in candidates(sentence) {
            let path = if token.starts_with('/') {
                token
            } else {
                format!(
                    "{}/{}",
                    workdir.trim_end_matches('/'),
                    token.trim_start_matches("./")
                )
            };
            if !paths.contains(&path) && paths.len() < MAX_PATHS {
                paths.push(path);
            }
        }
    }
    paths
}

fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        let ends =
            b == b'\n' || (b == b'.' && bytes.get(i + 1).is_none_or(|n| n.is_ascii_whitespace()));
        if ends {
            out.push(&text[start..i]);
            start = i + 1;
        }
    }
    out.push(&text[start..]);
    out
}

fn has_word(lower: &str, word: &str) -> bool {
    lower.split(|c: char| !c.is_ascii_alphabetic()).any(|w| {
        w == word
            || w.strip_prefix(word)
                .is_some_and(|rest| ["s", "d", "ed", "ing"].contains(&rest))
    })
}

/// Tokens that look like a file path: in backticks, or bare and absolute,
/// with an extension of 1 to 8 letters or digits, one of them a letter, after
/// the last dot.
fn candidates(sentence: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut quoted = sentence.split('`');
    quoted.next();
    let mut inside = Vec::new();
    while let Some(q) = quoted.next() {
        inside.push(q);
        quoted.next();
    }
    for q in &inside {
        if is_path(q) {
            out.push((*q).to_string());
        }
    }
    for word in sentence.split(|c: char| c.is_whitespace() || "`\"'(),;<>[]".contains(c)) {
        let word = word.trim_end_matches([':', '.']);
        if word.starts_with('/') && is_path(word) && !out.iter().any(|o| o == word) {
            out.push(word.to_string());
        }
    }
    out
}

fn is_path(token: &str) -> bool {
    if token.is_empty()
        || token.len() > 300
        || token.contains(char::is_whitespace)
        || token.contains("://")
    {
        return false;
    }
    let name = token.rsplit('/').next().unwrap_or(token);
    match name.rsplit_once('.') {
        Some((stem, ext)) => {
            !stem.is_empty()
                && (1..=8).contains(&ext.len())
                && ext.chars().all(|c| c.is_ascii_alphanumeric())
                && ext.chars().any(|c| c.is_ascii_alphabetic())
        }
        None => false,
    }
}

/// A path as one word of `sh`.
fn quoted(path: &str) -> String {
    format!("'{}'", path.replace('\'', "'\\''"))
}

/// The state of each path: its size in bytes, or `None` when it does not
/// exist. `Err` is a check that could not run.
pub fn sizes(session: &Session, paths: &[String]) -> Result<Vec<Option<u64>>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let list: Vec<String> = paths.iter().map(|p| quoted(p)).collect();
    let command = format!(
        "for p in {}; do if [ -f \"$p\" ]; then wc -c < \"$p\"; else echo -; fi; done",
        list.join(" ")
    );
    let ran = session
        .exec(&command, CHECK_SEC)
        .map_err(|f| f.to_string())?;
    let lines: Vec<&str> = ran.output.lines().map(str::trim).collect();
    if ran.exit_code != 0 || lines.len() != paths.len() {
        return Err(format!(
            "the check of the deliverables gave {:?}",
            ran.output
        ));
    }
    lines
        .iter()
        .map(|l| match *l {
            "-" => Ok(None),
            n => n
                .parse()
                .map(Some)
                .map_err(|_| format!("the check gave {n:?}")),
        })
        .collect()
}

/// Notices at set shares of the work time, each given once.
pub struct Watch {
    pub paths: Vec<String>,
    marks: Vec<(Instant, u32)>,
}

impl Watch {
    /// A watch over `paths` for work that runs from `started` for `work`.
    pub fn new(paths: Vec<String>, started: Instant, work: Duration) -> Watch {
        let marks = [25, 50, 75]
            .into_iter()
            .map(|pct| (started + work * pct / 100, pct))
            .collect();
        Watch { paths, marks }
    }

    /// The notice due now, if a mark has passed and a deliverable is missing
    /// or empty. Marks passed together give one notice.
    pub fn notice(&mut self, session: &Session) -> Option<String> {
        let now = Instant::now();
        let passed = self.marks.iter().filter(|(at, _)| *at <= now).count();
        if passed == 0 || self.paths.is_empty() {
            return None;
        }
        let pct = self.marks[passed - 1].1;
        self.marks.drain(..passed);
        let missing: Vec<&str> = match sizes(session, &self.paths) {
            Ok(sizes) => self
                .paths
                .iter()
                .zip(sizes)
                .filter(|(_, s)| s.unwrap_or(0) == 0)
                .map(|(p, _)| p.as_str())
                .collect(),
            Err(e) => {
                session.log(&format!("om-ple: {e}"));
                return None;
            }
        };
        (!missing.is_empty()).then(|| {
            format!(
                "\n\nNotice from the harness: {pct}% of the work time is used and these deliverables are missing or empty: {}. Work not in the named file scores nothing. Write a first complete version of each now, at its exact path and in its asked format, even with provisional values; note in your notes file which values are provisional, then improve them.",
                missing.join(", ")
            )
        })
    }
}

/// What is said when a run ends with no final answer: the state of each
/// deliverable, as the disk shows it.
pub fn status(session: &Session, paths: &[String]) -> String {
    if paths.is_empty() {
        return String::new();
    }
    match sizes(session, paths) {
        Ok(sizes) => {
            let mut out = String::from(" Deliverables named in the task:");
            for (path, size) in paths.iter().zip(sizes) {
                match size {
                    Some(n) => out.push_str(&format!(" {path} ({n} bytes);")),
                    None => out.push_str(&format!(" {path} (not written);")),
                }
            }
            out
        }
        Err(e) => format!(" The deliverables could not be checked: {e}."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_paths_a_task_asks_for() {
        let task = "Read `sections.csv` and /app/data/loads.xlsx.\nWrite one file, `/app/results.json`, holding a single JSON object. Save the calculation workbook as `calc/workbook.xlsx` and the drawing to /app/out/plan.dxf.";
        assert_eq!(
            named(task, "/app"),
            vec![
                "/app/results.json",
                "/app/calc/workbook.xlsx",
                "/app/out/plan.dxf"
            ]
        );
    }

    #[test]
    fn ignores_versions_urls_and_bare_names() {
        let task = "Write the report with python 3.12 to `report.md`, see https://example.org/a.pdf, and save it. Version 2.0 is current.";
        assert_eq!(named(task, "/w/"), vec!["/w/report.md"]);
    }

    #[test]
    fn a_sentence_without_an_ask_names_no_deliverable() {
        assert!(named(
            "The inputs are `/app/site.csv` and `/app/tables.pdf`.",
            "/app"
        )
        .is_empty());
    }

    #[test]
    fn quotes_a_path_for_sh() {
        assert_eq!(quoted("/app/it's.json"), "'/app/it'\\''s.json'");
    }

    #[test]
    fn marks_fall_at_quarters() {
        let t = Instant::now();
        let w = Watch::new(vec!["/a.json".into()], t, Duration::from_secs(400));
        let at: Vec<u64> = w.marks.iter().map(|(i, _)| (*i - t).as_secs()).collect();
        assert_eq!(at, vec![100, 200, 300]);
    }
}
