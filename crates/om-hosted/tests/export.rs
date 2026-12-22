//! The export against the store of record: what leaves, what never does, and
//! that no receipt moves. No server is needed (a byte-capture fixture or the
//! dry run); the live proof is `tests/live.rs`.
//!
//! Provenance: written in this repository (2026-12-20, packet OBS-3).

mod common;

use common::{answer, capture, recorded_runs, scratch, snapshot};
use om_hosted::endpoint::{Endpoint, Secret};
use om_hosted::export::{export, read_cursor, Target};
use om_hosted::http::Client;
use om_hosted::otlp::{keys_in, EXPORTED};
use std::path::{Path, PathBuf};
use std::time::Duration;

const PROMPT: &str = "Please read the design notes of the owner and summarise them for me";
const PATH: &str = "/home/owner/atoma/private/notes.md";
const SECRET: &str = "om-planted-secret-7f3a9c2e1b4d6a80";

fn indexed(name: &str) -> (PathBuf, Vec<PathBuf>, PathBuf) {
    let dir = scratch(name);
    let runs = recorded_runs(&dir.join("runs"));
    let db = dir.join("telemetry.sqlite");
    let folders: Vec<&Path> = runs.iter().map(PathBuf::as_path).collect();
    om_telemetry::index_all(&folders, &db).unwrap();
    (dir, runs, db)
}

fn dry(db: &Path, cursor: &Path) -> (om_hosted::export::ExportReport, Vec<Vec<u8>>) {
    let mut bodies = Vec::new();
    let mut f = |b: &[u8]| {
        bodies.push(b.to_vec());
        Ok(())
    };
    let r = export(
        db,
        Target::DryRun(&mut f),
        cursor,
        1_766_000_000_000_000_000,
        2,
    )
    .unwrap();
    (r, bodies)
}

#[test]
fn an_export_writes_only_allow_listed_keys_and_changes_no_receipt() {
    let (dir, runs, db) = indexed("allow");
    let before: Vec<_> = runs.iter().map(|r| snapshot(r)).collect();
    let heads: Vec<_> = runs
        .iter()
        .map(|r| std::fs::read(r.join("loop.head")).unwrap())
        .collect();
    let cursor = dir.join("cursor.txt");
    let (report, bodies) = dry(&db, &cursor);
    assert_eq!(report.runs_sent, 3, "{report:?}");
    assert_eq!(bodies.len(), 2, "batches of two");
    let mut seen = std::collections::BTreeSet::new();
    for b in &bodies {
        for k in keys_in(b).unwrap() {
            assert!(
                EXPORTED.iter().any(|f| f.key == k),
                "{k} is not allow-listed"
            );
            seen.insert(k);
        }
    }
    for k in [
        "gen_ai.operation.name",
        "gen_ai.conversation.id",
        "gen_ai.usage.input_tokens",
        "om.decision.kind",
        "om.receipt",
    ] {
        assert!(seen.contains(k), "{k} was never written: {seen:?}");
    }
    // H-OBS-3, the export half: the run folders are byte-equal, heads equal.
    for ((r, b), h) in runs.iter().zip(&before).zip(&heads) {
        assert_eq!(&snapshot(r), b, "{} changed", r.display());
        assert_eq!(&std::fs::read(r.join("loop.head")).unwrap(), h);
    }
    // The cursor holds the three runs, and a second export sends nothing.
    assert_eq!(read_cursor(&cursor).unwrap().len(), 3);
    let (again, bodies) = dry(&db, &cursor);
    assert_eq!(
        (again.runs_sent, again.already_sent, bodies.len()),
        (0, 3, 0)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

fn plant(db: &Path, sql: &str) {
    let c = rusqlite::Connection::open(db).unwrap();
    let n = c.execute(sql, []).unwrap();
    assert!(n > 0, "the plant changed no row: {sql}");
}

#[test]
fn planted_prompt_path_and_secret_never_reach_the_wire() {
    let (dir, _runs, db) = indexed("planted");
    // Text the store holds and the export must never read: the tool's name,
    // the summary label, a refusal's detail and a decision's choice.
    plant(&db, &format!("UPDATE tool_call SET tool_name = '{PROMPT}'"));
    plant(&db, &format!("UPDATE run SET summary_label = '{PATH}'"));
    plant(&db, &format!("UPDATE tool_call SET detail = '{SECRET}'"));
    plant(
        &db,
        &format!("UPDATE decision SET choice = '{PATH} {SECRET}'"),
    );
    let key_env = "OM_HOSTED_TEST_EXPORT_KEY";
    std::env::set_var(key_env, "export-key-value-1");
    let (port, got) = capture(vec![
        answer(200, "{}"),
        answer(200, "{\"partialSuccess\":{}}"),
    ]);
    let client = Client::new(
        Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
        Some(("authorization".into(), Secret::from_env(key_env).unwrap())),
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let report = export(&db, Target::Endpoint(&client), &dir.join("cursor"), 1, 2).unwrap();
    assert_eq!(report.runs_sent, 3);
    let mut wire = Vec::new();
    for _ in 0..2 {
        wire.extend(got.recv_timeout(Duration::from_secs(5)).unwrap());
    }
    let text = String::from_utf8(wire).unwrap();
    for planted in [
        PROMPT,
        PATH,
        SECRET,
        "/home/",
        "summarise",
        "om-planted-secret",
    ] {
        assert!(!text.contains(planted), "{planted} reached the wire");
    }
    // The export's own key is in its header, once per request, and nowhere else.
    assert_eq!(text.matches("export-key-value-1").count(), 2);
    assert_eq!(
        text.matches("authorization: export-key-value-1\r\n")
            .count(),
        2
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_planted_word_in_an_exported_column_refuses_and_sends_nothing() {
    for (sql, column) in [
        (
            format!("UPDATE run SET outcome = '{PROMPT}' WHERE outcome IS NOT NULL"),
            "run.outcome",
        ),
        (
            format!("UPDATE tool_call SET disposition = '{PATH}'"),
            "tool_call.disposition",
        ),
        (
            format!("UPDATE model_call SET stop = '{SECRET}' WHERE stop IS NOT NULL"),
            "model_call.stop",
        ),
    ] {
        let (dir, _runs, db) = indexed("planted-word");
        plant(&db, &sql);
        let cursor = dir.join("cursor");
        let mut sent = 0usize;
        let mut f = |_: &[u8]| {
            sent += 1;
            Ok(())
        };
        let why = export(&db, Target::DryRun(&mut f), &cursor, 0, 16)
            .unwrap_err()
            .to_string();
        assert!(why.contains(&format!("column={column}")), "{why}");
        for planted in [PROMPT, PATH, SECRET] {
            assert!(!why.contains(planted), "{why}");
        }
        assert_eq!(sent, 0);
        assert!(read_cursor(&cursor).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn an_older_store_is_refused_naming_both_versions() {
    let (dir, _runs, db) = indexed("older");
    let c = rusqlite::Connection::open(&db).unwrap();
    c.pragma_update(None, "user_version", 6).unwrap();
    drop(c);
    let mut f = |_: &[u8]| Ok(());
    let why = export(&db, Target::DryRun(&mut f), &dir.join("c"), 0, 1)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("found_version=6")
            && why.contains(&format!(
                "supported_version={}",
                om_telemetry::SCHEMA_VERSION
            )),
        "{why}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_busy_endpoint_leaves_the_cursor_and_a_later_export_resumes() {
    let (dir, _runs, db) = indexed("busy");
    let cursor = dir.join("cursor");
    let (port, got) = capture(vec![answer(503, "{}")]);
    let client = Client::new(
        Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
        None,
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let why = export(&db, Target::Endpoint(&client), &cursor, 0, 16)
        .unwrap_err()
        .to_string();
    assert!(
        why.contains("retryable") && why.contains("status=503"),
        "{why}"
    );
    got.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(read_cursor(&cursor).unwrap().is_empty());
    let (port, _got) = capture(vec![answer(
        200,
        "{\"partialSuccess\":{\"rejectedSpans\":\"2\"}}",
    )]);
    let client = Client::new(
        Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
        None,
        Duration::from_secs(5),
        None,
    )
    .unwrap();
    let r = export(&db, Target::Endpoint(&client), &cursor, 0, 16).unwrap();
    assert_eq!((r.runs_sent, r.spans_rejected), (3, 2));
    assert_eq!(read_cursor(&cursor).unwrap().len(), 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_unreadable_rejected_count_is_refused_not_read_as_zero() {
    for (i, bad) in ["\"two\"", "-3", "1.5", "null"].iter().enumerate() {
        let (dir, _runs, db) = indexed(&format!("badcount{i}"));
        let cursor = dir.join("cursor");
        let body = format!("{{\"partialSuccess\":{{\"rejectedSpans\":{bad}}}}}");
        let (port, got) = capture(vec![answer(200, &body)]);
        let client = Client::new(
            Endpoint::parse(&format!("http://127.0.0.1:{port}"), "--url").unwrap(),
            None,
            Duration::from_secs(5),
            None,
        )
        .unwrap();
        let why = export(&db, Target::Endpoint(&client), &cursor, 0, 16)
            .unwrap_err()
            .to_string();
        assert!(why.contains("rejectedSpans is not a count"), "{bad}: {why}");
        got.recv_timeout(Duration::from_secs(5)).unwrap();
        assert!(read_cursor(&cursor).unwrap().is_empty(), "{bad}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
