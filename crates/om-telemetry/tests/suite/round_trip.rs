//! H-OBS-1 (the projection loses nothing and invents nothing), the rebuild,
//! and idempotence.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::kit::*;
use om_harness::ir::harness_loop::EntryKind;
use om_harness::LoopLog;
use om_ir::digest::Digest32;
use om_telemetry::{
    index, index_all, is_outcome, project_folder, verify, Database, DecisionKind, DecisionRow,
    Projection, SCHEMA_VERSION,
};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

fn paths(folders: &[PathBuf]) -> Vec<&Path> {
    folders.iter().map(PathBuf::as_path).collect()
}

fn hex(text: &str) -> Digest32 {
    let text = text.trim();
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
    }
    Digest32(out)
}

fn rows(db: &Path) -> Projection {
    Database::open(db).unwrap().contents().unwrap()
}

/// The decisions of one kind, in every run.
fn of(t: &Projection, kind: DecisionKind) -> Vec<&DecisionRow> {
    t.decisions.iter().filter(|d| d.kind == kind).collect()
}

/// The verified chain of a folder, read by the harness's own code, not by
/// this crate.
fn chain(folder: &Path) -> LoopLog {
    let (log, head) = if folder.join("loop.log").exists() {
        ("loop.log", "loop.head")
    } else {
        ("loop.partial.log", "loop.partial.head")
    };
    let head = hex(&fs::read_to_string(folder.join(head)).unwrap());
    LoopLog::read_verified(&folder.join(log), head).unwrap()
}

#[test]
fn h_obs_1_the_database_holds_exactly_the_rows_of_the_run_folders() {
    let root = TempDir::new("h-obs-1");
    let folders = all_folders(root.path());
    assert_eq!(folders.len(), 9, "six generated runs and three recorded");
    let db = root.path().join("telemetry.db");
    let done = index_all(&paths(&folders), &db).unwrap();
    assert!(done.iter().all(|d| d.written));

    let proved = verify(&db, &paths(&folders)).unwrap();
    assert_eq!(proved.runs, 9);

    // The same rows read the other way: from the folders, with no file.
    let mut want = Projection::default();
    for f in &folders {
        want.extend(project_folder(f).unwrap());
    }
    want.normalize();
    let got = Database::open(&db).unwrap().contents().unwrap();
    assert_eq!(got, want);
    assert_eq!(proved.rows, got.row_count());

    // Independent of the projection code: every row of every table carries
    // the digest of an entry of a chain the harness's own reader verifies,
    // at the entry number the row names.
    let mut by_run = std::collections::BTreeMap::new();
    for f in &folders {
        let log = chain(f);
        by_run.insert(log.head(), log);
    }
    let digest_at = |run: &Digest32, seq: u64| -> Digest32 {
        by_run[run].entries()[usize::try_from(seq).unwrap()].digest()
    };
    for r in &got.runs {
        let log = &by_run[&r.run_id];
        assert_eq!(r.open_receipt, log.entries()[0].digest());
        assert_eq!(r.entries as usize, log.len());
        assert_eq!(r.close_receipt.is_some(), log.closed().is_some());
    }
    for r in &got.inputs {
        assert_eq!(r.receipt, digest_at(&r.run_id, r.entry_seq));
    }
    for r in &got.turns {
        assert_eq!(r.receipt, digest_at(&r.run_id, r.entry_seq));
    }
    for r in &got.model_calls {
        assert_eq!(r.receipt, digest_at(&r.run_id, r.entry_seq));
    }
    for r in &got.tool_calls {
        assert_eq!(r.receipt, digest_at(&r.run_id, r.entry_seq));
    }
    for r in &got.decisions {
        assert_eq!(r.receipt, digest_at(&r.run_id, r.entry_seq), "{r:?}");
        if let Some(input) = r.input_seq {
            let EntryKind::Input { turn, .. } = &by_run[&r.run_id].entries()
                [usize::try_from(input).unwrap()]
            .body()
            .kind
            else {
                panic!("decision {r:?} names an entry that is not an Input");
            };
            assert_eq!(Some(*turn), r.turn);
        }
    }
    let decided: BTreeSet<_> = got
        .decisions
        .iter()
        .map(|r| (r.run_id, r.entry_seq, r.ordinal))
        .collect();
    for r in &got.decision_inputs {
        assert!(
            decided.contains(&(r.run_id, r.entry_seq, r.ordinal)),
            "{r:?}"
        );
    }

    // Counts that follow from the chains alone.
    for (run, log) in &by_run {
        let (mut turns, mut calls, mut attempts, mut inputs) = (0, 0, 0, 0);
        for e in log.entries() {
            match &e.body().kind {
                EntryKind::Turn(t) => {
                    turns += 1;
                    calls += t.calls.len();
                    attempts += t.failures.len() + usize::from(t.reply.is_some());
                }
                EntryKind::Input { .. } => inputs += 1,
                _ => {}
            }
        }
        let n = |count: usize, table: &str, have: usize| {
            assert_eq!(count, have, "{table} rows of run {run}");
        };
        n(
            turns,
            "turn",
            got.turns.iter().filter(|r| r.run_id == *run).count(),
        );
        n(
            calls,
            "tool_call",
            got.tool_calls.iter().filter(|r| r.run_id == *run).count(),
        );
        n(
            attempts,
            "model_call",
            got.model_calls.iter().filter(|r| r.run_id == *run).count(),
        );
        n(
            inputs,
            "input",
            got.inputs.iter().filter(|r| r.run_id == *run).count(),
        );
    }
}

#[test]
fn the_rows_say_what_the_runs_did() {
    let root = TempDir::new("facts");
    let db = root.path().join("t.db");

    // echo, finish: two turns; the echo ran and exited 0; the finish is a claim.
    let one = echo_then_finish(root.path(), "one");
    index(&one, &db).unwrap();
    let t = Database::open(&db).unwrap().contents().unwrap();
    assert_eq!(t.runs.len(), 1);
    let run = &t.runs[0];
    assert_eq!(run.outcome.as_deref(), Some("finished"));
    assert_eq!((run.turns, run.tool_calls), (2, 1));
    assert_eq!(run.summary_label.as_deref(), Some("finish_claim"));
    let calls: Vec<_> = t
        .tool_calls
        .iter()
        .map(|c| {
            (
                c.tool_name.as_deref(),
                c.disposition.as_str(),
                c.detail.as_deref(),
                c.detail_arg,
            )
        })
        .collect();
    assert_eq!(
        calls,
        [
            (Some("echo"), "ran", Some("exited"), Some(0)),
            (Some("finish"), "finished", Some("claimed"), None),
        ]
    );
    let kinds: Vec<_> = t.decisions.iter().map(|d| d.kind).collect();
    use DecisionKind::*;
    assert_eq!(
        kinds,
        [
            Open,
            Intent,
            TurnShape,
            CallRan,
            TurnShape,
            FinishAccepted,
            Close
        ],
        "decisions in the order of the chain: the intent entry comes before its turn receipt"
    );
    // The call decision acted on the clock reading taken before it.
    let ran = t.decisions.iter().find(|d| d.kind == CallRan).unwrap();
    let input = t
        .inputs
        .iter()
        .find(|i| Some(i.entry_seq) == ran.input_seq)
        .unwrap();
    assert_eq!(
        (input.point.as_str(), input.point_arg),
        ("before_call", Some(0))
    );

    // A retry, an unknown tool, a deny list, a call budget.
    let two = retries_and_refusals(root.path(), "two");
    index(&two, &db).unwrap();
    let t = Database::open(&db).unwrap().contents().unwrap();
    let retried = of(&t, ModelRetry);
    assert_eq!(retried.len(), 1, "only the second run retried a model call");
    let run_two = t
        .runs
        .iter()
        .find(|r| r.run_id == retried[0].run_id)
        .unwrap();
    assert_eq!(
        run_two.outcome.as_deref(),
        Some("tool_call_limit"),
        "{run_two:?}"
    );
    assert_eq!(run_two.turns, 1);
    let mine: Vec<_> = t
        .tool_calls
        .iter()
        .filter(|c| c.run_id == run_two.run_id)
        .collect();
    let words: Vec<_> = mine
        .iter()
        .map(|c| {
            (
                c.disposition.as_str(),
                c.detail.as_deref(),
                c.tool_name.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        words,
        [
            ("refused", Some("unknown_tool"), None),
            ("refused", Some("denied"), Some("guarded")),
            ("ran", Some("exited"), Some("echo")),
            ("refused", Some("call_budget"), Some("echo")),
        ],
        "the run's budget of one call is spent by the first echo, so the loop ends the run"
    );
    let retries: Vec<_> = t
        .decisions
        .iter()
        .filter(|d| d.run_id == run_two.run_id && d.kind == ModelRetry)
        .collect();
    assert_eq!(retries.len(), 1);
    assert_eq!(retries[0].choice, "rate_limited");
    let attempts: Vec<_> = t
        .model_calls
        .iter()
        .filter(|m| m.run_id == run_two.run_id && m.turn == 1)
        .map(|m| (m.attempt, m.failure.as_deref(), m.reply.is_some()))
        .collect();
    assert_eq!(
        attempts,
        [(1, Some("rate_limited"), false), (2, None, true)]
    );

    // A model that fails for good: gave up, outcome says which failure.
    let three = model_fails(root.path(), "three");
    index(&three, &db).unwrap();
    let t = rows(&db);
    let gave_up = of(&t, ModelGaveUp);
    assert_eq!(gave_up.len(), 1);
    assert_eq!(gave_up[0].choice, "auth");
    assert!(t
        .runs
        .iter()
        .any(|r| r.outcome.as_deref() == Some("model_failed_auth")));

    // A verifier that refuses, then passes.
    let four = verified_finish(root.path(), "four");
    index(&four, &db).unwrap();
    let t = rows(&db);
    assert_eq!(of(&t, FinishRefused).len(), 1);
    let mut accepted: Vec<_> = of(&t, FinishAccepted)
        .into_iter()
        .map(|d| d.choice.as_str())
        .collect();
    accepted.sort();
    assert_eq!(
        accepted,
        ["claimed", "passed"],
        "one plain run, one verified"
    );

    // An archive step and a recall.
    let five = archived(root.path(), "five");
    index(&five, &db).unwrap();
    let t = rows(&db);
    let archived_steps = of(&t, Archive);
    assert_eq!(archived_steps.len(), 1);
    assert_eq!(archived_steps[0].arg, Some(4));
    assert_eq!(of(&t, RecallServed).len(), 1);
}

#[test]
fn a_recorded_run_projects_to_what_its_run_txt_says() {
    // The run of A-1: run.txt was written by the recorder, outside the chain.
    let db_root = TempDir::new("recorded");
    let db = db_root.path().join("t.db");
    let folder = evidence("three-step");
    let done = index(&folder, &db).unwrap();
    let t = Database::open(&db).unwrap().contents().unwrap();
    assert_eq!(t.runs.len(), 1);
    let run = &t.runs[0];
    assert_eq!(done.run_id, run.run_id);
    let txt = fs::read_to_string(folder.join("run.txt")).unwrap();
    assert!(
        txt.contains(&format!("log_head: {}\n", run.run_id)),
        "{txt}"
    );
    assert!(
        txt.contains(&format!("plan_digest: {}\n", run.plan)),
        "{txt}"
    );
    assert!(txt.contains(&format!("turns: {}\n", run.turns)), "{txt}");
    assert!(
        txt.contains(&format!("tool_calls: {}\n", run.tool_calls)),
        "{txt}"
    );
    assert!(
        txt.contains(&format!("tokens_reported: {}\n", run.tokens)),
        "{txt}"
    );
    assert_eq!(run.outcome.as_deref(), Some("finished"));
    // Three shell calls ran, and the model's finish ended the run.
    let ran: Vec<_> = t
        .tool_calls
        .iter()
        .filter(|c| c.disposition == "ran")
        .map(|c| {
            (
                c.tool_name.clone().unwrap(),
                c.detail.clone().unwrap(),
                c.detail_arg,
            )
        })
        .collect();
    assert_eq!(
        ran,
        vec![("shell".to_string(), "exited".to_string(), Some(0)); 3]
    );
    let finished = t
        .tool_calls
        .iter()
        .filter(|c| c.disposition == "finished")
        .count();
    assert_eq!(finished, 1);
    // The model's tokens as the chain records them.
    let prompt: u64 = t
        .model_calls
        .iter()
        .filter_map(|m| m.prompt_tokens)
        .map(u64::from)
        .sum();
    let completion: u64 = t
        .model_calls
        .iter()
        .filter_map(|m| m.completion_tokens)
        .map(u64::from)
        .sum();
    assert_eq!(prompt + completion, run.tokens);
}

#[test]
fn the_file_is_a_projection_deleting_it_and_indexing_again_gives_the_same_content() {
    let root = TempDir::new("rebuild");
    let folders = all_folders(root.path());
    let first = root.path().join("first.db");
    index_all(&paths(&folders), &first).unwrap();
    let before = Database::open(&first).unwrap().contents().unwrap();
    fs::remove_file(&first).unwrap();

    // The other order, one folder at a time, into a new file.
    let second = root.path().join("second.db");
    for f in folders.iter().rev() {
        index(f, &second).unwrap();
    }
    let after = Database::open(&second).unwrap().contents().unwrap();
    assert_eq!(before, after);
    verify(&second, &paths(&folders)).unwrap();
}

#[test]
fn indexing_the_same_run_twice_changes_nothing() {
    let root = TempDir::new("idempotent");
    let folders = all_folders(root.path());
    let db = root.path().join("t.db");
    index_all(&paths(&folders), &db).unwrap();
    let bytes = fs::read(&db).unwrap();
    let rows = Database::open(&db).unwrap().contents().unwrap();

    let again = index_all(&paths(&folders), &db).unwrap();
    assert!(again.iter().all(|d| !d.written), "{again:?}");
    assert_eq!(Database::open(&db).unwrap().contents().unwrap(), rows);
    assert_eq!(
        fs::read(&db).unwrap(),
        bytes,
        "the file's bytes are unchanged"
    );

    // A copy of a folder is the same run: nothing is added.
    let copy = root.path().join("copy-of-echo");
    copy_dir(&folders[0], &copy);
    let copied = index(&copy, &db).unwrap();
    assert!(!copied.written);
    assert_eq!(fs::read(&db).unwrap(), bytes);
    verify(&db, &paths(&folders)).unwrap();
}

#[test]
fn the_file_carries_its_version() {
    let root = TempDir::new("version");
    let db = root.path().join("t.db");
    index(&echo_then_finish(root.path(), "r"), &db).unwrap();
    let conn = rusqlite::Connection::open(&db).unwrap();
    let v: i64 = conn
        .pragma_query_value(None, "user_version", |r| r.get(0))
        .unwrap();
    assert_eq!(v, i64::from(SCHEMA_VERSION));
    let app: i64 = conn
        .pragma_query_value(None, "application_id", |r| r.get(0))
        .unwrap();
    assert_eq!(app, i64::from(om_telemetry::APPLICATION_ID));
}

/// Recorded runs, and every row each projects to, held to constants: latency
/// from the clock readings (the enrolment run), a retried model call and a
/// summary turn (the relay run), user turns from a port (the ACP session).
#[test]
fn recorded_runs_project_to_the_rows_written_here() {
    for (folder, rows, printed) in PINNED {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../evidence")
            .join(folder);
        let got = project_folder(&folder).unwrap();
        assert_eq!(got.row_count(), rows, "{folder:?}");
        let digest = om_harness::sha256(format!("{got:?}").as_bytes());
        assert_eq!(digest.to_string(), printed, "{folder:?}");
    }
}

const PINNED: [(&str, usize, &str); 3] = [
    (
        "harness/enrol/c3-s010",
        976,
        "e56e787bd9fd43beff148bbd5d3342b3ad1038902d30799ce065fdd55ba7323d",
    ),
    (
        "review/relay-live/records/kimi-T1/run",
        25,
        "738a4ea9a1cb07ee95bdf0722991e85b23c6d44c4c71311a11362a1d42a603c2",
    ),
    (
        "harness/acp-1/live-1/acp/sessions/om-30a5618a20a2fa32/run-1",
        124,
        "1ff6954d22706a4515b4fff890012add25a89b2f57ba9a8d7616fb8026901e7e",
    ),
];

#[test]
fn a_model_that_gives_up_was_retried_until_its_last_attempt() {
    let root = TempDir::new("gives-up");
    let got = project_folder(&model_gives_up(root.path(), "r")).unwrap();
    let said: Vec<_> = got
        .decisions
        .iter()
        .filter_map(|d| match d.kind {
            DecisionKind::ModelRetry => Some(("retry", d.arg)),
            DecisionKind::ModelGaveUp => Some(("gave_up", d.arg)),
            _ => None,
        })
        .collect();
    let retry = |n| ("retry", Some(n));
    assert_eq!(said, [retry(1), retry(2), retry(3), ("gave_up", Some(4))]);
    assert_eq!(got.turns[0].attempts, 4);
}

#[test]
fn a_tool_offered_from_a_later_turn_is_said_at_the_first_request_that_has_it() {
    let root = TempDir::new("later");
    let got = project_folder(&later_tools(root.path(), "r")).unwrap();
    let of = |kind| {
        got.decisions
            .iter()
            .filter(|d| d.kind == kind)
            .map(|d| (d.turn, d.choice.as_str(), d.arg))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        of(DecisionKind::UserTurn),
        [
            (None, "task", Some(1)),
            (Some(1), "listed", Some(2)),
            (Some(2), "listed", Some(3)),
        ]
    );
    assert_eq!(
        of(DecisionKind::ToolsOffered),
        [(Some(2), "added", Some(1)), (Some(3), "added", Some(1))]
    );
    // Each names the tool of its own user turn.
    let named: Vec<_> = got
        .decision_inputs
        .iter()
        .filter(|i| i.role == "tool")
        .map(|i| i.digest)
        .collect();
    assert_eq!(
        named,
        [om_harness::sha256(b"guarded"), om_harness::sha256(b"echo")]
    );
}

/// A run cut off has no closing entry to count its turns: they are counted.
#[test]
fn a_run_cut_off_counts_the_turns_it_holds() {
    let root = TempDir::new("cut-turns");
    let whole = verified_finish(root.path(), "whole");
    assert_eq!(project_folder(&whole).unwrap().runs[0].turns, 2);
    let last_turn = chain(&whole)
        .entries()
        .iter()
        .rposition(|e| matches!(e.body().kind, EntryKind::Turn(_)))
        .unwrap();
    let cut = root.path().join("cut");
    cut_off(&whole, &cut, last_turn + 1);
    let run = &project_folder(&cut).unwrap().runs[0];
    assert_eq!((run.outcome.as_deref(), run.turns), (None, 2));
}

/// A finished chain and any file of a partial one is not one run's folder.
#[test]
fn a_folder_with_a_finished_chain_and_a_stray_partial_file_is_refused() {
    let root = TempDir::new("stray");
    for stray in ["loop.partial.log", "loop.partial.head"] {
        let folder = echo_then_finish(root.path(), stray);
        fs::write(folder.join(stray), b"x").unwrap();
        let err = project_folder(&folder).unwrap_err().to_string();
        assert!(err.contains("both a finished and a partial"), "{err}");
    }
}

#[test]
fn an_outcome_is_a_word_of_the_list_or_a_model_failure_with_its_kind() {
    for word in ["finished", "model_failed_auth", "model_failed_rate_limited"] {
        assert!(is_outcome(word), "{word}");
    }
    for word in [
        "model_failed",
        "model_failed_",
        "model_failed_x",
        "done",
        "",
    ] {
        assert!(!is_outcome(word), "{word:?}");
    }
}
