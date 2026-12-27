//! The files a task asks for, and a watch that they are written early.
//!
//! Provenance: written in this repository (packet DELIV-1, 2026-12-25). No
//! source file is carried. Cause: on the practice task `pump-station-package`
//! (20 minutes, Beam), both the solo and the team run ended with no
//! `/app/results.json`, so both scored 0, although the system prompt asks for
//! a first version early. A prompt is advice; this watch looks at the disk.
//!
//! The paths are read from the task's words ([`named`]): in a sentence that
//! asks for something to be written, in the list such a sentence opens, or
//! under a heading that does. Reading words is a guess, and two rules hold
//! its cost down. A path that holds something when the run opens is an input,
//! not a deliverable, and is dropped. And a finish is refused for a missing
//! path [`REFUSALS`] times, not for ever ([`FinishCheck`]).
//!
//! At a quarter, half and three quarters of the work time the lead's next tool
//! result carries a notice naming each deliverable still missing or empty.
//! When the run ends with no final answer, the state of each deliverable is
//! reported instead of nothing. Neither writes a deliverable: the model does.

use crate::session::Session;
use om_harness::{VerifierPort, VerifyAnswer};
use om_ir::error::OmError;
use std::time::{Duration, Instant};

/// At most this many paths are watched; the first ones named are kept and the
/// rest are ignored.
const MAX_PATHS: usize = 20;
/// How long the check of the files may take.
const CHECK_SEC: u64 = 30;
/// Words that ask for a file to be made.
const ASKS: [&str; 17] = [
    "write",
    "written",
    "save",
    "produce",
    "create",
    "output",
    "deliver",
    "deliverable",
    "submit",
    "generate",
    "export",
    "place",
    "put",
    "record",
    "store",
    "return",
    "provide",
];
/// Extensions a bare relative name (`results.json`, not in backticks) must
/// have to be read as a file: without this, "e.g" and "Node.js" would be.
const FILE_TYPES: [&str; 33] = [
    "csv", "docx", "dwg", "dxf", "geojson", "gltf", "html", "ifc", "inp", "ipynb", "jpeg", "jpg",
    "json", "jsonl", "md", "obj", "parquet", "pdf", "png", "pptx", "py", "step", "stl", "stp",
    "svg", "tex", "toml", "tsv", "txt", "xlsx", "xml", "yaml", "zip",
];

/// The paths a task's words ask to be written, absolute, in order, without
/// repeats. Relative paths are taken under `workdir`; one that ends in `/` is
/// a folder. A folder written without that `/` is not found.
///
/// Where an archive is asked for, the relative names are taken for what goes
/// into it. A relative name that ends an absolute one is the same file.
pub fn named(instruction: &str, workdir: &str) -> Vec<String> {
    let mut tokens: Vec<String> = Vec::new();
    for block in blocks(instruction) {
        for sentence in sentences(&block.text) {
            if block.asked || asks(sentence) {
                tokens.extend(candidates(sentence));
            }
        }
    }
    let archive = |t: &str| t.to_ascii_lowercase().ends_with(".zip");
    let packed = tokens.iter().any(|t| archive(t));
    let mut paths = Vec::new();
    for token in &tokens {
        let path = if token.starts_with('/') {
            token.clone()
        } else {
            let name = token.trim_start_matches("./");
            let whole = format!("/{name}");
            let again = tokens
                .iter()
                .any(|t| t.starts_with('/') && t.ends_with(&whole));
            if again || (packed && !archive(token)) {
                continue;
            }
            format!("{}/{name}", workdir.trim_end_matches('/'))
        };
        if !paths.contains(&path) && paths.len() < MAX_PATHS {
            paths.push(path);
        }
    }
    paths
}

/// A paragraph or a list item, its lines joined.
struct Block {
    text: String,
    /// Whether what stands above it (a heading, the line that opens its
    /// list) asks for what it names.
    asked: bool,
}

/// The text after a list mark (`-`, `*`, `+`, `1.`, `1)`, `|`), if the line
/// has one.
fn item(line: &str) -> Option<&str> {
    let rest = line.trim_start_matches(|c: char| c.is_ascii_digit());
    if rest.len() < line.len() {
        return rest.strip_prefix(". ").or_else(|| rest.strip_prefix(") "));
    }
    ["- ", "* ", "+ ", "\u{2022} ", "|"]
        .iter()
        .find_map(|mark| line.strip_prefix(mark))
}

fn blocks(text: &str) -> Vec<Block> {
    let mut out: Vec<Block> = Vec::new();
    // Whether the heading in force, and the list being read, ask for files.
    let (mut section, mut list) = (false, false);
    // What the line before was, for a line with no list mark of its own.
    let mut before = Before::Nothing;
    let mut fenced = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if line.is_empty() {
            if before != Before::Opener {
                before = Before::Nothing;
            }
            continue;
        }
        if !fenced && line.starts_with('#') {
            (section, list, before) = (asks(line), false, Before::Nothing);
            continue;
        }
        let marked = item(line);
        let goes_on = marked.is_none()
            && !fenced
            && match before {
                Before::Paragraph => true,
                Before::Item => raw.starts_with(char::is_whitespace),
                Before::Nothing | Before::Opener => false,
            };
        match out.last_mut().filter(|_| goes_on) {
            Some(last) => {
                last.text.push(' ');
                last.text.push_str(line);
            }
            None => {
                list &= marked.is_some() || fenced || before == Before::Opener;
                out.push(Block {
                    text: marked.unwrap_or(line).to_string(),
                    asked: section || list,
                });
                before = if marked.is_some() || fenced {
                    Before::Item
                } else {
                    Before::Paragraph
                };
            }
        }
        if before == Before::Paragraph && line.trim_end_matches('*').ends_with(':') {
            let opener = out.last().map_or("", |b| b.text.as_str());
            list = sentences(opener).last().is_some_and(|s| asks(s));
            before = Before::Opener;
        }
    }
    out
}

/// The line above the one being read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Before {
    Nothing,
    Paragraph,
    Item,
    /// It ends in a colon.
    Opener,
}

fn sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'.' && bytes.get(i + 1).is_none_or(|n| n.is_ascii_whitespace()) {
            out.push(&text[start..i]);
            start = i + 1;
        }
    }
    if !text[start..].trim().is_empty() {
        out.push(&text[start..]);
    }
    out
}

/// Whether a sentence asks for something to be made: it has one of [`ASKS`]
/// that no "not" or "never" stands right before.
fn asks(sentence: &str) -> bool {
    let lower = sentence.to_ascii_lowercase();
    let words: Vec<&str> = lower
        .split(|c: char| !(c.is_ascii_alphabetic() || c == '\'' || c == '\u{2019}'))
        .filter(|w| !w.is_empty())
        .collect();
    words.iter().enumerate().any(|(i, word)| {
        let denied = words[i.saturating_sub(2)..i].iter().any(|w| {
            ["not", "never", "cannot"].contains(w)
                || w.ends_with("n't")
                || w.ends_with("n\u{2019}t")
        });
        !denied && ASKS.iter().any(|ask| is_form_of(word, ask))
    })
}

fn is_form_of(word: &str, ask: &str) -> bool {
    let stem = ask.strip_suffix('e').unwrap_or(ask);
    word == ask
        || word
            .strip_prefix(ask)
            .is_some_and(|rest| ["s", "d", "ed", "ted", "ting"].contains(&rest))
        || word.strip_prefix(stem) == Some("ing")
}

/// Tokens that look like a file or a folder, in order: in backticks, or bare.
/// A bare relative one must have an extension of [`FILE_TYPES`].
fn candidates(sentence: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, part) in sentence.split('`').enumerate() {
        // The odd parts stand between backticks.
        if i % 2 == 1 && is_path(part) {
            out.push(part.to_string());
            continue;
        }
        for word in part.split(|c: char| c.is_whitespace() || "\"'(),;<>[]*|".contains(c)) {
            let word = word.trim_end_matches([':', '.', '?', '!']);
            let typed = word
                .rsplit_once('.')
                .is_some_and(|(_, ext)| FILE_TYPES.contains(&ext.to_ascii_lowercase().as_str()));
            if is_path(word) && (word.starts_with('/') || typed) {
                out.push(word.to_string());
            }
        }
    }
    out
}

/// Whether a token is a path: a folder (it ends in `/`), or a name with an
/// extension of 1 to 8 letters or digits, one of them a letter, after its
/// last dot.
fn is_path(token: &str) -> bool {
    if token.len() > 300 || token.contains(char::is_whitespace) || token.contains("://") {
        return false;
    }
    if let Some(folder) = token.strip_suffix('/') {
        return folder.contains(|c: char| c.is_ascii_alphanumeric());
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

/// The state of each path: its size in bytes (of a folder, the bytes of the
/// files in it), or `None` when it does not exist. `Err` is a check that could not run.
pub fn sizes(session: &Session, paths: &[String]) -> Result<Vec<Option<u64>>, String> {
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let list: Vec<String> = paths.iter().map(|p| quoted(p)).collect();
    let command = format!(
        "for p in {}; do if [ -f \"$p\" ]; then wc -c < \"$p\"; elif [ -d \"$p\" ]; then find \"$p\" -type f -exec cat {{}} + | wc -c; else echo -; fi; done",
        list.join(" ")
    );
    let ran = session
        .exec(&command, CHECK_SEC)
        .map_err(|f| f.to_string())?;
    let lines: Vec<&str> = ran.output.lines().map(str::trim).collect();
    if ran.exit_code != 0 || lines.len() != paths.len() {
        return Err(format!(
            "the check of the deliverables gave {:?} (exit_code={})",
            ran.output, ran.exit_code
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

/// Those of `paths` that are missing or empty.
pub fn missing(session: &Session, paths: &[String]) -> Result<Vec<String>, String> {
    Ok(paths
        .iter()
        .zip(sizes(session, paths)?)
        .filter(|(_, size)| size.unwrap_or(0) == 0)
        .map(|(path, _)| path.clone())
        .collect())
}

/// The name the plan gives [`FinishCheck`].
pub const FINISH_CHECK: &[u8] = b"deliverables";
/// How often a finish is refused. The paths are read from prose, so one may
/// be no deliverable at all, and the run must still be able to end.
pub const REFUSALS: u32 = 3;

/// Asked by the loop at each `finish` of the lead: refuses while a
/// deliverable is missing or empty, at most [`REFUSALS`] times.
pub struct FinishCheck {
    session: Session,
    paths: Vec<String>,
    refused: u32,
}

impl FinishCheck {
    pub fn new(session: Session, paths: Vec<String>) -> FinishCheck {
        FinishCheck {
            session,
            paths,
            refused: 0,
        }
    }

    /// Lets the run end, and says why in the record and the log.
    fn pass(&self, why: &str) -> VerifyAnswer {
        self.session.log(&format!("om-ple: finish is taken {why}"));
        VerifyAnswer::Pass(why.as_bytes().to_vec())
    }
}

impl VerifierPort for FinishCheck {
    /// Never an `Err`: the loop would end the run with no answer over it.
    fn verify(&mut self, _name: &[u8], _summary: &[u8]) -> Result<VerifyAnswer, OmError> {
        let missing = match missing(&self.session, &self.paths) {
            Ok(missing) => missing.join(", "),
            Err(e) => return Ok(self.pass(&format!("unchecked: {e}"))),
        };
        if missing.is_empty() {
            return Ok(self.pass("with every deliverable there"));
        }
        if self.refused == REFUSALS {
            return Ok(self.pass(&format!("with {missing} missing or empty")));
        }
        self.refused += 1;
        Ok(VerifyAnswer::Fail(
            format!(
                "The task is not finished: these files the task asks for are missing or empty: {missing}. Work not in the named file scores nothing. Write each at its exact path and in its asked format, check it, then call finish again. If the task does not ask for one of them, call finish again and say so in the summary."
            )
            .into_bytes(),
        ))
    }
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
        let missing = match missing(session, &self.paths) {
            Ok(missing) => missing,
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
    fn reads_the_ordinary_ways_a_task_asks_for_a_file() {
        for (task, want) in [
            ("Deliverables:\n\n- `results.json`: the loads\n- `report.md`: the reasoning", vec!["/app/results.json", "/app/report.md"]),
            ("## Deliverables\n\nTwo files count.\n\n1. `a.csv`\n2. `b.dxf`\n\n## Inputs\n\n- `loads.csv`", vec!["/app/a.csv", "/app/b.dxf"]),
            ("Write the following files:\n1. /app/a.json\n2. /app/b.csv", vec!["/app/a.json", "/app/b.csv"]),
            ("Write the following files:\n```\n/app/a.json\n```\nUse `loads.csv`.", vec!["/app/a.json"]),
            ("The result must be written to `/app/results.json`.", vec!["/app/results.json"]),
            ("Finish by saving the table as `table.csv`.", vec!["/app/table.csv"]),
            ("Put your answer in `/app/answer.txt`.", vec!["/app/answer.txt"]),
            ("Save the answer as results.json in the working directory.", vec!["/app/results.json"]),
            ("Write the drawings to `/app/out/`.", vec!["/app/out/"]),
            ("Write your results as one JSON object to\n`/app/results.json`.", vec!["/app/results.json"]),
        ] {
            assert_eq!(named(task, "/app"), want, "{task:?}");
        }
    }

    #[test]
    fn what_goes_into_an_archive_is_not_asked_for_beside_it() {
        let task = "## Deliverables\n\n`out/pack.zip` holding:\n\n- `loads.csv`\n- `sheets/`\n\nSave your log to `/app/log.md`.";
        assert_eq!(
            named(task, "/app"),
            vec!["/app/out/pack.zip", "/app/log.md"]
        );
    }

    #[test]
    fn a_file_named_by_its_whole_path_and_a_part_of_it_is_one_file() {
        let task = "Write the answer to `/data/job7/out/a.json`. Write `out/a.json` early.";
        assert_eq!(named(task, "/data"), vec!["/data/job7/out/a.json"]);
        let task = "Write `out/a.json` early. The answer is written to `/data/job7/out/a.json`.";
        assert_eq!(named(task, "/data"), vec!["/data/job7/out/a.json"]);
    }

    #[test]
    fn a_file_that_must_not_be_written_is_not_asked_for() {
        assert!(named("Do not write to `/app/site.csv`.", "/app").is_empty());
        assert!(named(
            "Write clear prose, e.g. as in Node.js docs, and/or a list.",
            "/app"
        )
        .is_empty());
        // The list has ended before the inputs are named.
        assert_eq!(
            named(
                "Write these files:\n- `a.json`\nThe inputs are `b.csv` and `c.csv`.",
                "/app"
            ),
            vec!["/app/a.json"]
        );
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
