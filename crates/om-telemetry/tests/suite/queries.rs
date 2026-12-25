//! The typed questions across runs.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::kit::*;
use om_telemetry::{index_all, Database, DecisionKind};
use std::path::{Path, PathBuf};

#[test]
fn questions_across_runs_have_typed_answers() {
    let root = TempDir::new("queries");
    let folders = all_folders(root.path());
    let db_path = root.path().join("t.db");
    let refs: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    index_all(&refs, &db_path).unwrap();
    let db = Database::open(&db_path).unwrap();
    let runs = db.runs().unwrap();
    assert_eq!(runs.len(), 9);

    // "Every run where a call was refused for budget": one run.
    let budget = db
        .runs_with_decision(DecisionKind::CallRefused, Some("call_budget"))
        .unwrap();
    assert_eq!(budget.len(), 1);
    let refused = db.decisions_by_kind(DecisionKind::CallRefused).unwrap();
    let mut reasons: Vec<_> = refused.iter().map(|d| d.choice.as_str()).collect();
    reasons.sort();
    assert!(
        reasons.contains(&"call_budget")
            && reasons.contains(&"denied")
            && reasons.contains(&"unknown_tool"),
        "{reasons:?}"
    );
    let denied = refused.iter().find(|d| d.choice == "denied").unwrap();
    assert_eq!(
        denied.arg,
        Some(0),
        "the argument index the deny list matched"
    );
    assert!(
        denied.elapsed_millis.is_some(),
        "the clock reading the loop acted on"
    );

    // A decision's digests: what a refused call was chosen from.
    let digests = db
        .decision_digests(&denied.run_id, denied.entry_seq, denied.ordinal)
        .unwrap();
    let roles: Vec<_> = digests.iter().map(|(r, _)| r.as_str()).collect();
    assert_eq!(roles, ["args", "call_id", "name", "shown"]);

    // Counts by kind and choice.
    let counts = db.decision_counts().unwrap();
    let close = counts
        .iter()
        .filter(|c| c.kind == DecisionKind::Close)
        .map(|c| (c.choice.as_str(), c.decisions))
        .collect::<Vec<_>>();
    assert!(
        close.contains(&("finished", 5)) || close.iter().any(|(c, _)| *c == "finished"),
        "{close:?}"
    );
    assert_eq!(
        counts
            .iter()
            .filter(|c| c.kind == DecisionKind::Close)
            .map(|c| c.decisions)
            .sum::<u64>(),
        8,
        "nine runs, one cut off"
    );

    // Calls and how they ended, per run.
    let outcomes = db.tool_call_outcomes().unwrap();
    let total: u64 = outcomes.iter().map(|o| o.calls).sum();
    let table = db.contents().unwrap().tool_calls.len() as u64;
    assert_eq!(total, table);
    assert!(outcomes
        .iter()
        .any(|o| o.disposition == "ran" && o.tool_name.as_deref() == Some("shell")));
    assert!(
        outcomes
            .iter()
            .any(|o| o.disposition == "gated"
                && o.detail.as_deref() == Some("executor_not_attached")),
        "the no-executor run"
    );
}

#[test]
fn a_value_given_by_a_caller_is_a_parameter_not_sql() {
    let root = TempDir::new("param");
    let f = echo_then_finish(root.path(), "r");
    let db_path = root.path().join("t.db");
    index_all(&[f.as_path()], &db_path).unwrap();
    let db = Database::open(&db_path).unwrap();
    let hostile = "x' OR '1'='1";
    assert!(db
        .runs_with_decision(DecisionKind::CallRan, Some(hostile))
        .unwrap()
        .is_empty());
    assert_eq!(
        db.runs_with_decision(DecisionKind::CallRan, None)
            .unwrap()
            .len(),
        1
    );
    assert_eq!(db.runs().unwrap().len(), 1, "no table was touched");
}

/// Two things of one role that one decision was chosen from (two files a
/// reset handed in, two tools offered from one turn) are two rows, read back
/// in the order of their digests. The runs that make such decisions are in
/// `om-harness-model`'s suite.
#[test]
fn one_decision_can_name_several_digests_of_one_role() {
    let root = TempDir::new("one-role");
    let folders = all_folders(root.path());
    let db_path = root.path().join("t.db");
    let refs: Vec<&Path> = folders.iter().map(PathBuf::as_path).collect();
    index_all(&refs, &db_path).unwrap();
    let conn = rusqlite::Connection::open(&db_path).unwrap();
    let before = Database::open(&db_path).unwrap().contents().unwrap();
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
    let db = Database::open(&db_path).unwrap();
    let mut of_role = db
        .decision_digests(&one.run_id, one.entry_seq, one.ordinal)
        .unwrap();
    of_role.retain(|(role, _)| *role == one.role);
    let digests: Vec<[u8; 32]> = of_role.iter().map(|(_, d)| d.0).collect();
    assert_eq!(digests, [[0; 32], one.digest.0, [0xff; 32]]);
    let after = db.contents().unwrap();
    assert_eq!(
        after.decision_inputs.len(),
        before.decision_inputs.len() + 2
    );
    let mut sorted = after.clone();
    sorted.normalize();
    assert_eq!(after, sorted, "the file is not read in canonical order");
}
