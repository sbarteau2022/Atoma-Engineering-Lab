//! The `index` subcommand of `om-loop` (the argument handling and the
//! output; `om-loop`'s `main` only hands the arguments over).
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18). No
//! source file is carried.
//!
//! ```text
//! om-loop index DB RUNDIR...            verify each run folder's chain, then
//!                                       write its rows into DB (created if
//!                                       there is none)
//! om-loop index --verify DB RUNDIR...   prove DB holds exactly the rows of
//!                                       those run folders
//! om-loop index --ask DB QUESTION       one line for each row of the answer,
//!                                       read-only
//!   counts                              decisions by kind and choice
//!   tools                               calls by run, tool and how they ended
//!   decisions KIND [CHOICE]             each such decision, with its run,
//!                                       entry, turn, clock reading, receipt
//!                                       and the digests it was chosen from
//! ```
//!
//! Exit status 0 on success, 1 on a refusal (the error is printed to
//! standard error), 2 on a malformed command line. With several folders every
//! chain is verified before the file is touched. No run folder is written to.

use crate::index::{index_all, verify};
use crate::query::Database;
use crate::rows::DecisionKind;
use crate::schema::refuse;
use om_ir::OmError;
use std::fmt::Display;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str =
    "usage: om-loop index [--verify] DB RUNDIR...\n       om-loop index --ask DB counts|tools|decisions KIND [CHOICE]";

/// Why a question was not answered.
#[derive(Debug)]
pub enum Unasked {
    /// The words are no question.
    Usage(String),
    /// The file was not read.
    Refused(OmError),
}

impl From<OmError> for Unasked {
    fn from(e: OmError) -> Unasked {
        Unasked::Refused(e)
    }
}

enum Question<'a> {
    Counts,
    Tools,
    Decisions(DecisionKind, Option<&'a str>),
}

fn question(words: &[String]) -> Result<Question<'_>, Unasked> {
    let usage = |why: String| Err(Unasked::Usage(why));
    let words: Vec<&str> = words.iter().map(String::as_str).collect();
    match words[..] {
        ["counts"] => Ok(Question::Counts),
        ["tools"] => Ok(Question::Tools),
        ["decisions", kind] | ["decisions", kind, _] => match DecisionKind::from_name(kind) {
            Some(kind) => Ok(Question::Decisions(kind, words.get(2).copied())),
            None => usage(format!(
                "no decision kind {}; the kinds are {}",
                kind.escape_debug(),
                DecisionKind::ALL.map(DecisionKind::name).join(" ")
            )),
        },
        _ => usage("one question is required".to_string()),
    }
}

/// A value of a row, or `-` where the file holds none.
fn or_none(value: Option<impl Display>) -> String {
    value.map_or_else(|| "-".to_string(), |v| v.to_string())
}

/// A text of the file as a field of a line: a name a run wrote, or what was
/// put into the file by hand. It holds no control character and no space raw,
/// so it neither drives a terminal nor makes another field.
fn plain(text: &str) -> String {
    text.escape_debug().to_string().replace(' ', "\\u{20}")
}

/// A role in `from=`, which is also divided by `,` and `:`.
fn role(text: &str) -> String {
    plain(text).replace(',', "\\u{2c}").replace(':', "\\u{3a}")
}

/// Why the answer stops before its end.
enum End {
    /// Nobody reads it any longer.
    Quiet,
    Failed(Unasked),
}

impl From<OmError> for End {
    fn from(e: OmError) -> End {
        End::Failed(e.into())
    }
}

/// What writing to `out` came to. A pipe that is closed ends the answer
/// without an error; any other failure, as of a full disk, is one.
fn written(done: std::io::Result<()>) -> Result<(), End> {
    done.map_err(|e| match e.kind() {
        ErrorKind::BrokenPipe => End::Quiet,
        _ => End::from(refuse("the answer cannot be written", e)),
    })
}

/// Writes the answer of `question` about the file `db`, which is only read,
/// a line as soon as it is known.
fn answer(db: &Database, question: Question<'_>, out: &mut dyn Write) -> Result<(), End> {
    match question {
        Question::Counts => {
            for c in db.decision_counts()? {
                written(writeln!(
                    out,
                    "kind={} choice={} runs={} decisions={}",
                    c.kind.name(),
                    plain(&c.choice),
                    c.runs,
                    c.decisions
                ))?;
            }
        }
        Question::Tools => {
            for t in db.tool_call_outcomes()? {
                written(writeln!(
                    out,
                    "run={} tool={} ended={} detail={} calls={}",
                    t.run_id,
                    or_none(t.tool_name.as_deref().map(plain)),
                    plain(&t.disposition),
                    or_none(t.detail.as_deref().map(plain)),
                    t.calls
                ))?;
            }
        }
        Question::Decisions(kind, choice) => db.decisions(kind, choice, |d| {
            let from: Vec<String> = d
                .from
                .iter()
                .map(|(name, digest)| format!("{}:{digest}", role(name)))
                .collect();
            written(writeln!(
                out,
                "run={} entry={} ordinal={} turn={} kind={} choice={} arg={} elapsed_millis={} receipt={} from={}",
                d.run_id,
                d.entry_seq,
                d.ordinal,
                or_none(d.turn),
                d.kind.name(),
                plain(&d.choice),
                or_none(d.arg),
                or_none(d.elapsed_millis),
                d.receipt,
                from.join(",")
            ))
        })?,
    }
    written(out.flush())
}

/// Runs `om-loop index --ask` on the arguments after `--ask`, writing the
/// answer to `out`. A reader that stops reading ends it without an error.
pub fn ask(args: &[String], out: &mut dyn Write) -> Result<(), Unasked> {
    let Some((db, words)) = args.split_first() else {
        return Err(Unasked::Usage("a database file is required".to_string()));
    };
    let question = question(words)?;
    match answer(&Database::open(Path::new(db))?, question, out) {
        Ok(()) | Err(End::Quiet) => Ok(()),
        Err(End::Failed(why)) => Err(why),
    }
}

/// Runs `om-loop index` on the arguments after the word `index`.
pub fn index(args: &[String]) -> ExitCode {
    if let Some((_, rest)) = args.split_first().filter(|(first, _)| *first == "--ask") {
        return match ask(rest, &mut std::io::stdout().lock()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(Unasked::Usage(why)) => {
                eprintln!("om-loop index: {why}");
                eprintln!("{USAGE}");
                ExitCode::from(2)
            }
            Err(Unasked::Refused(e)) => {
                eprintln!("om-loop index: {e}");
                ExitCode::from(1)
            }
        };
    }
    let (verifying, rest) = match args.split_first() {
        Some((first, rest)) if first == "--verify" => (true, rest),
        _ => (false, args),
    };
    if let Some(flag) = rest.iter().find(|a| a.starts_with("--")) {
        eprintln!("om-loop index: unknown option {flag}");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let Some((db, folders)) = rest.split_first() else {
        eprintln!("om-loop index: a database file is required");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if folders.is_empty() {
        eprintln!("om-loop index: at least one run folder is required");
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    }
    let db = PathBuf::from(db);
    let folders: Vec<PathBuf> = folders.iter().map(PathBuf::from).collect();
    let folders: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    if verifying {
        match verify(&db, &folders) {
            Ok(done) => {
                println!(
                    "verified: {} holds exactly the rows of {} run(s) ({} rows)",
                    db.display(),
                    done.runs,
                    done.rows
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-loop index: {e}");
                ExitCode::from(1)
            }
        }
    } else {
        match index_all(&folders, &db) {
            Ok(done) => {
                for (folder, one) in folders.iter().zip(done) {
                    let what = if one.written {
                        "indexed"
                    } else {
                        "already indexed"
                    };
                    println!(
                        "{what}: {} run={} rows={}",
                        folder.display(),
                        one.run_id,
                        one.rows
                    );
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("om-loop index: {e}");
                ExitCode::from(1)
            }
        }
    }
}
