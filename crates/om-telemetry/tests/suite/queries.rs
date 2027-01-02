//! The questions of `om-loop index --ask`, driven through the command.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18; asked
//! through the command since the crate audit, 2027-01-02).

use super::kit::*;
use om_telemetry::command::{ask, Unasked};
use om_telemetry::{index_all, Database};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn indexed(root: &TempDir, folders: &[PathBuf]) -> PathBuf {
    let db = root.path().join("t.db");
    let refs: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    index_all(&refs, &db).unwrap();
    db
}

fn words(db: &Path, question: &[&str]) -> Vec<String> {
    std::iter::once(db.to_str().unwrap())
        .chain(question.iter().copied())
        .map(String::from)
        .collect()
}

fn lines(db: &Path, question: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    ask(&words(db, question), &mut out).unwrap();
    String::from_utf8(out)
        .unwrap()
        .lines()
        .map(String::from)
        .collect()
}

/// The value of `name=` in a line; the last field may hold what it likes.
fn field<'a>(line: &'a str, name: &str) -> &'a str {
    let from = line.find(&format!("{name}=")).unwrap() + name.len() + 1;
    line[from..].split(' ').next().unwrap()
}

#[test]
fn questions_across_runs_are_answered_a_line_a_row() {
    let root = TempDir::new("queries");
    let db = indexed(&root, &all_folders(root.path()));
    let rows = Database::open(&db).unwrap().contents().unwrap();
    assert_eq!(rows.runs.len(), 9);

    // "Every run where a call was refused for budget": one run.
    let budget = lines(&db, &["decisions", "call_refused", "call_budget"]);
    let runs: BTreeSet<_> = budget.iter().map(|l| field(l, "run")).collect();
    assert_eq!(runs.len(), 1, "{budget:?}");

    let refused = lines(&db, &["decisions", "call_refused"]);
    let reasons: BTreeSet<_> = refused.iter().map(|l| field(l, "choice")).collect();
    for reason in ["call_budget", "denied", "unknown_tool"] {
        assert!(reasons.contains(reason), "{reasons:?}");
    }
    let denied = refused
        .iter()
        .find(|l| field(l, "choice") == "denied")
        .unwrap();
    assert_eq!(
        field(denied, "arg"),
        "0",
        "the argument index the deny list matched"
    );
    assert_ne!(
        field(denied, "elapsed_millis"),
        "-",
        "the clock reading the loop acted on"
    );
    // A row of the table, with its entry, turn and receipt.
    let row = rows
        .decisions
        .iter()
        .find(|d| d.choice == "denied")
        .unwrap();
    assert_eq!(field(denied, "run"), row.run_id.to_string());
    assert_eq!(field(denied, "entry"), row.entry_seq.to_string());
    assert_eq!(field(denied, "turn"), row.turn.unwrap().to_string());
    assert_eq!(field(denied, "receipt"), row.receipt.to_string());
    // What the refused call was chosen from.
    let roles: Vec<_> = field(denied, "from")
        .split(',')
        .map(|f| f.split_once(':').unwrap().0)
        .collect();
    assert_eq!(roles, ["args", "call_id", "name", "shown"]);

    // Counts by kind and choice.
    let counts = lines(&db, &["counts"]);
    let closes: Vec<_> = counts
        .iter()
        .filter(|l| field(l, "kind") == "close")
        .collect();
    assert!(closes.iter().any(|l| field(l, "choice") == "finished"));
    let closed: u64 = closes
        .iter()
        .map(|l| field(l, "decisions").parse::<u64>().unwrap())
        .sum();
    assert_eq!(closed, 8, "nine runs, one cut off");

    // Calls and how they ended, per run.
    let tools = lines(&db, &["tools"]);
    let total: usize = tools
        .iter()
        .map(|l| field(l, "calls").parse::<usize>().unwrap())
        .sum();
    assert_eq!(total, rows.tool_calls.len());
    assert!(tools
        .iter()
        .any(|l| field(l, "ended") == "ran" && field(l, "tool") == "shell"));
    assert!(
        tools
            .iter()
            .any(|l| field(l, "ended") == "gated" && field(l, "detail") == "executor_not_attached"),
        "the no-executor run"
    );
}

#[test]
fn a_value_given_by_a_caller_is_a_parameter_not_sql_and_other_words_are_no_question() {
    let root = TempDir::new("param");
    let db = indexed(&root, &[echo_then_finish(root.path(), "r")]);
    assert!(lines(&db, &["decisions", "call_ran", "x' OR '1'='1"]).is_empty());
    assert_eq!(lines(&db, &["decisions", "call_ran"]).len(), 1);
    assert_eq!(
        Database::open(&db).unwrap().contents().unwrap().runs.len(),
        1
    );
    for question in [
        &[][..],
        &["runs"],
        &["counts", "more"],
        &["decisions"],
        &["decisions", "guessed\u{1b}"],
        &["decisions", "close", "finished", "more"],
    ] {
        let got = ask(&words(&db, question), &mut Vec::new());
        assert!(
            matches!(&got, Err(Unasked::Usage(why)) if !why.contains('\u{1b}')),
            "{question:?}: {got:?}"
        );
    }
    let missing = words(&root.path().join("no.db"), &["counts"]);
    assert!(matches!(
        ask(&missing, &mut Vec::new()),
        Err(Unasked::Refused(_))
    ));
}

/// A file edited by hand can hold anything in a text column: none of it
/// reaches a terminal as a control character.
#[test]
fn no_text_of_the_file_reaches_a_terminal_raw() {
    let root = TempDir::new("control");
    let db = indexed(&root, &all_folders(root.path()));
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "UPDATE decision SET choice = choice || char(27) || '[2J' || char(10);
         UPDATE decision_input SET role = role || char(13);
         UPDATE tool_call SET tool_name = 'a' || char(27), disposition = disposition || char(7),
             detail = 'b' || char(10);",
    )
    .unwrap();
    for question in [&["counts"][..], &["tools"], &["decisions", "call_refused"]] {
        let mut out = Vec::new();
        ask(&words(&db, question), &mut out).unwrap();
        assert!(
            out.iter().all(|b| *b == b'\n' || *b >= b' '),
            "{question:?}"
        );
        assert!(out.windows(3).any(|w| w == b"\\u{"), "{question:?}");
    }
}

/// Two things of one role that one decision was chosen from (two files a
/// reset handed in, two tools offered from one turn) are two rows, read back
/// in the order of their digests. The runs that make such decisions are in
/// `om-harness-model`'s suite.
#[test]
fn one_decision_can_name_several_digests_of_one_role() {
    let root = TempDir::new("one-role");
    let db = indexed(&root, &all_folders(root.path()));
    let conn = rusqlite::Connection::open(&db).unwrap();
    let before = Database::open(&db).unwrap().contents().unwrap();
    let one = &before.decision_inputs[0];
    let add = |byte: u8| {
        conn.execute(
            "INSERT INTO decision_input VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![
                one.run_id.0.as_slice(),
                one.entry_seq as i64,
                one.ordinal,
                one.role,
                [byte; 32].as_slice()
            ],
        )
    };
    assert_eq!(add(0xff).unwrap(), 1);
    assert_eq!(add(0).unwrap(), 1);
    assert!(add(0).is_err(), "the same row twice");
    let decision = before
        .decisions
        .iter()
        .find(|d| (d.run_id, d.entry_seq, d.ordinal) == (one.run_id, one.entry_seq, one.ordinal))
        .unwrap();
    let line = lines(&db, &["decisions", decision.kind.name()])
        .into_iter()
        .find(|l| {
            field(l, "run") == one.run_id.to_string()
                && field(l, "entry") == one.entry_seq.to_string()
                && field(l, "ordinal") == one.ordinal.to_string()
        })
        .unwrap();
    let digests: Vec<_> = field(&line, "from")
        .split(',')
        .filter_map(|f| f.strip_prefix(&format!("{}:", one.role)))
        .collect();
    let [low, high] = [0, 0xff].map(|b| om_ir::digest::Digest32([b; 32]).to_string());
    assert_eq!(digests, [low, one.digest.to_string(), high]);
    let after = Database::open(&db).unwrap().contents().unwrap();
    assert_eq!(
        after.decision_inputs.len(),
        before.decision_inputs.len() + 2
    );
    let mut sorted = after.clone();
    sorted.normalize();
    assert_eq!(after, sorted, "the file is not read in canonical order");
}

/// A writer that fails as a full disk does, or as a pipe nobody reads.
struct Fails(std::io::ErrorKind);

impl std::io::Write for Fails {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(self.0.into())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Err(self.0.into())
    }
}

#[test]
fn an_answer_that_cannot_be_written_is_a_refusal_unless_nobody_reads_it() {
    use std::io::ErrorKind::{BrokenPipe, StorageFull};
    let root = TempDir::new("full");
    let db = indexed(&root, &[echo_then_finish(root.path(), "r")]);
    for question in [&["counts"][..], &["tools"], &["decisions", "close"]] {
        let got = ask(&words(&db, question), &mut Fails(StorageFull));
        assert!(
            matches!(&got, Err(Unasked::Refused(e)) if e.to_string().contains("cannot be written")),
            "{question:?}: {got:?}"
        );
        assert!(ask(&words(&db, question), &mut Fails(BrokenPipe)).is_ok());
    }
}

/// A space separates the fields, a comma and a colon the digests: no text of
/// the file holds one of them raw.
#[test]
fn no_text_of_the_file_makes_a_field() {
    let root = TempDir::new("forge");
    let db = indexed(&root, &[echo_then_finish(root.path(), "r")]);
    let conn = rusqlite::Connection::open(&db).unwrap();
    conn.execute_batch(
        "UPDATE decision SET choice = 'x run=forged' WHERE kind = 'close';
         UPDATE decision_input SET role = 'a:00,b c' WHERE role = 'summary';
         UPDATE tool_call SET tool_name = 'x calls=9', detail = 'y z';",
    )
    .unwrap();
    let close = lines(&db, &["decisions", "close"]);
    assert_eq!(close[0].split(' ').count(), 10, "{close:?}");
    assert!(close[0].contains("choice=x\\u{20}run=forged "), "{close:?}");
    let from: Vec<_> = field(&close[0], "from").split(',').collect();
    assert_eq!(from.len(), 1, "{close:?}");
    assert!(
        from[0].starts_with("a\\u{3a}00\\u{2c}b\\u{20}c:"),
        "{close:?}"
    );
    for line in lines(&db, &["tools"]) {
        assert_eq!(line.split(' ').count(), 5, "{line}");
    }
    assert!(lines(&db, &["counts"])
        .iter()
        .all(|l| l.split(' ').count() == 4));
}

/// `om-loop index`, as `main` hands it the words: 0 when it did what was
/// asked, 1 for a refusal, 2 for words that ask nothing.
#[test]
fn the_command_answers_with_its_exit_status() {
    use om_telemetry::command::index;
    use std::process::ExitCode;
    let root = TempDir::new("command");
    let folder = echo_then_finish(root.path(), "r").display().to_string();
    let db = root.path().join("t.db").display().to_string();
    let other = model_fails(root.path(), "other").display().to_string();
    let status = |words: &[&str]| {
        let words: Vec<String> = words.iter().map(|w| w.to_string()).collect();
        format!("{:?}", index(&words))
    };
    let [ok, refused, usage] = [0u8, 1, 2].map(|c| format!("{:?}", ExitCode::from(c)));
    for (words, want) in [
        (&["--verify", &db, &folder][..], &refused),
        (&[&db, &folder], &ok),
        (&["--verify", &db, &folder], &ok),
        (&["--verify", &db, &other], &refused),
        (&[&db, &other], &ok),
        (&["--ask", &db, "counts"], &ok),
        (&["--ask", &db, "nothing"], &usage),
        (&["--ask", &folder, "counts"], &refused),
        (&["--other", &db, &folder], &usage),
        (&[&db, "--verify", &folder], &usage),
        (&[&db], &usage),
        (&[], &usage),
        (&[&db, &db], &refused),
    ] {
        assert_eq!(&status(words), want, "{words:?}");
    }
    // The first word alone makes it a proof: without it the run is written.
    assert_eq!(
        Database::open(Path::new(&db))
            .unwrap()
            .contents()
            .unwrap()
            .runs
            .len(),
        2
    );
}
