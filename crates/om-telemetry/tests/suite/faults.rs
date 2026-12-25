//! Planted faults. Each one is made on a real run folder or on a file built
//! from one, and each must fail loudly, naming what is wrong.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

use super::kit::*;
use om_telemetry::{index, index_all, verify, Database, SCHEMA_VERSION};
use rusqlite::Connection;
use std::fs;
use std::path::{Path, PathBuf};

fn paths(folders: &[PathBuf]) -> Vec<&Path> {
    folders.iter().map(PathBuf::as_path).collect()
}

/// A file indexed from every scenario, and the folders it came from.
fn indexed(root: &TempDir) -> (PathBuf, Vec<PathBuf>) {
    let folders = all_folders(root.path());
    let db = root.path().join("t.db");
    index_all(&paths(&folders), &db).unwrap();
    verify(&db, &paths(&folders)).unwrap();
    (db, folders)
}

fn sql(db: &Path, statement: &str) {
    // A planted fault is made behind the crate's back, so it may break the
    // constraints the crate sets.
    let conn = Connection::open(db).unwrap();
    conn.pragma_update(None, "foreign_keys", false).unwrap();
    conn.execute_batch(statement).unwrap();
}

#[test]
fn a_dropped_row_is_found() {
    for (table, pk, key) in [
        (
            "tool_call",
            "run_id, turn, call_index",
            "call_index = 0 AND turn = 1",
        ),
        ("decision", "run_id, entry_seq, ordinal", "kind = 'close'"),
        (
            "model_call",
            "run_id, turn, attempt",
            "attempt = 1 AND turn = 1",
        ),
        ("turn", "run_id, turn", "turn = 1"),
        (
            "input",
            "run_id, entry_seq",
            "point = 'turn_start' AND turn = 1",
        ),
        (
            "decision_input",
            "run_id, entry_seq, ordinal, role, digest",
            "role = 'plan'",
        ),
        ("run", "run_id", "outcome = 'finished'"),
    ] {
        let root = TempDir::new("dropped");
        let (db, folders) = indexed(&root);
        // Delete one row (foreign keys are switched off on the raw connection, so
        // a run row can be dropped under its children).
        sql(
            &db,
            &format!("DELETE FROM {table} WHERE ({pk}) IN (SELECT {pk} FROM {table} WHERE {key} LIMIT 1)"),
        );
        let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
        assert!(err.contains(&format!("table={table}")), "{table}: {err}");
        assert!(err.contains("lost=1"), "{table}: {err}");
        assert!(err.contains("invented=0"), "{table}: {err}");
    }
}

#[test]
fn a_wrong_receipt_digest_in_a_row_is_found() {
    for (table, pk, column) in [
        ("tool_call", "run_id, turn, call_index", "receipt"),
        ("decision", "run_id, entry_seq, ordinal", "receipt"),
        ("turn", "run_id, turn", "receipt"),
        ("model_call", "run_id, turn, attempt", "receipt"),
        ("input", "run_id, entry_seq", "receipt"),
        ("run", "run_id", "open_receipt"),
        ("tool_call", "run_id, turn, call_index", "result"),
        (
            "decision_input",
            "run_id, entry_seq, ordinal, role, digest",
            "digest",
        ),
    ] {
        let root = TempDir::new("wrong-digest");
        let (db, folders) = indexed(&root);
        sql(
            &db,
            &format!(
                "UPDATE {table} SET {column} = zeroblob(32) WHERE ({pk}) IN (SELECT {pk} FROM {table} WHERE {column} IS NOT NULL LIMIT 1)"
            ),
        );
        let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
        assert!(
            err.contains(&format!("table={table}")),
            "{table}.{column}: {err}"
        );
        assert!(
            err.contains("lost=1") && err.contains("invented=1"),
            "{table}.{column}: {err}"
        );
    }
}

#[test]
fn an_invented_row_is_found() {
    let root = TempDir::new("invented");
    let (db, folders) = indexed(&root);
    sql(
        &db,
        "INSERT INTO decision SELECT run_id, entry_seq, ordinal + 100, turn, input_seq, kind, choice, arg, receipt FROM decision LIMIT 1",
    );
    let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
    assert!(
        err.contains("table=decision") && err.contains("invented=1") && err.contains("lost=0"),
        "{err}"
    );
}

#[test]
fn a_run_with_no_folder_among_those_named_is_invented() {
    let root = TempDir::new("no-folder");
    let (db, folders) = indexed(&root);
    let err = verify(&db, &paths(&folders[1..])).unwrap_err().to_string();
    assert!(
        err.contains("table=run") && err.contains("invented=1"),
        "{err}"
    );
}

#[test]
fn a_folder_that_was_never_indexed_is_lost() {
    let root = TempDir::new("never-indexed");
    let (db, folders) = indexed(&root);
    // The same script and plan run in another directory is another run: the
    // process executor's identity names its working directory, which the
    // chain's `Intent` entries carry. A run the file never saw is lost.
    let extra = echo_then_finish(root.path(), "extra-run");
    let mut all: Vec<&Path> = paths(&folders);
    all.push(&extra);
    let err = verify(&db, &all).unwrap_err().to_string();
    assert!(
        err.contains("table=run") && err.contains("lost=1") && err.contains("invented=0"),
        "{err}"
    );
    index(&extra, &db).unwrap();
    verify(&db, &all).unwrap();
}

#[test]
fn an_older_schema_version_is_refused_naming_both_versions() {
    // Packet LOOP-2 moved the schema to version 2, packet CTX-1b to
    // version 3, packet CTX-2 to version 4, packet HAR-TURN to version 5
    // packet CODE-4 to version 6, packet HAR-YIELD to version 7, packet
    // HAR-LATE to version 8, packet LIB-PORT to version 9, packet COORD-1 to
    // version 10 and the key of `decision_input` to version 11. Every version
    // before today's, the next newer one and a far one are refused.
    let now = i64::from(SCHEMA_VERSION);
    for found in (0..now).chain([now + 1, 99]) {
        let root = TempDir::new("version");
        let (db, folders) = indexed(&root);
        sql(&db, &format!("PRAGMA user_version = {found}"));
        let want = format!("found_version={found}, supported_version={SCHEMA_VERSION}");
        // Every door refuses it: reading, verifying, indexing more.
        let e1 = Database::open(&db)
            .err()
            .expect("opened a file of another version")
            .to_string();
        let e2 = verify(&db, &paths(&folders)).unwrap_err().to_string();
        let e3 = index(&folders[0], &db).unwrap_err().to_string();
        for e in [e1, e2, e3] {
            assert!(e.contains(&want), "{want}: {e}");
            assert!(e.contains("not migrated"), "{e}");
        }
        // Nothing was migrated: the file still says what it said.
        let conn = Connection::open(&db).unwrap();
        let v: i64 = conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .unwrap();
        assert_eq!(v, found);
    }
}

#[test]
fn a_file_that_is_not_ours_is_refused() {
    let root = TempDir::new("not-ours");
    let db = root.path().join("other.db");
    sql(
        &db,
        "CREATE TABLE notes (a TEXT); INSERT INTO notes VALUES ('x')",
    );
    let folder = echo_then_finish(root.path(), "r");
    let err = index(&folder, &db).unwrap_err().to_string();
    assert!(err.contains("not a telemetry file of this lab"), "{err}");
    let text = root.path().join("text.db");
    fs::write(
        &text,
        b"this is not a database at all, just some text to fill a page",
    )
    .unwrap();
    assert!(index(&folder, &text).is_err());
    assert!(verify(&root.path().join("missing.db"), &[folder.as_path()]).is_err());
}

#[test]
fn a_file_holding_a_decision_kind_this_build_does_not_know_is_refused_on_read() {
    let root = TempDir::new("kind");
    let (db, folders) = indexed(&root);
    sql(&db, "UPDATE decision SET kind = 'guessed' WHERE (run_id, entry_seq, ordinal) IN (SELECT run_id, entry_seq, ordinal FROM decision LIMIT 1)");
    let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
    assert!(
        err.contains("a decision kind this build does not know") && err.contains("kind=guessed"),
        "{err}"
    );
}

#[test]
fn a_run_the_file_holds_with_other_rows_is_not_overwritten() {
    let root = TempDir::new("different");
    let (db, folders) = indexed(&root);
    sql(&db, "UPDATE turn SET idle_turns = idle_turns + 5 WHERE (run_id, turn) IN (SELECT run_id, turn FROM turn LIMIT 1)");
    let err = index(&folders[0], &db).and_then(|_| index(&folders[1], &db));
    // Whichever run held the changed row refuses; the others are as they were.
    let all: Vec<_> = folders.iter().map(|f| index(f, &db)).collect();
    assert!(
        err.is_err() || all.iter().any(Result::is_err),
        "a changed row must be refused, not overwritten"
    );
    let msg = all.into_iter().find_map(Result::err).unwrap().to_string();
    assert!(msg.contains("other rows than its folder gives"), "{msg}");
}

#[test]
fn a_chain_that_does_not_verify_indexes_nothing_and_returns_the_chains_error() {
    // The chain edited, truncated and read against the wrong head: each is
    // the harness reader's own refusal, unchanged.
    let root = TempDir::new("chain");
    let (db, folders) = indexed(&root);
    let before = fs::read(&db).unwrap();
    let bad = root.path().join("bad");
    type Edit = fn(&Path);
    let tamper: [(&str, Edit); 5] = [
        ("an entry's byte changed", |f| {
            let mut b = fs::read(f.join("loop.log")).unwrap();
            let at = b.len() - 50;
            b[at] ^= 1;
            fs::write(f.join("loop.log"), b).unwrap();
        }),
        ("the log cut short", |f| {
            let b = fs::read(f.join("loop.log")).unwrap();
            fs::write(f.join("loop.log"), &b[..b.len() - 20]).unwrap();
        }),
        ("another head", |f| {
            fs::write(f.join("loop.head"), format!("{}\n", "ab".repeat(32))).unwrap();
        }),
        ("a head that is not hex", |f| {
            fs::write(f.join("loop.head"), "not a digest\n").unwrap();
        }),
        ("the head in upper case", |f| {
            let head = fs::read_to_string(f.join("loop.head")).unwrap();
            fs::write(f.join("loop.head"), head.to_uppercase()).unwrap();
        }),
    ];
    for (what, edit) in tamper {
        copy_dir(&folders[0], &bad);
        edit(&bad);
        let err = index(&bad, &db).unwrap_err().to_string();
        assert!(
            err.starts_with("harness.loop.log:")
                || err.contains("a head file does not hold one SHA-256"),
            "{what}: {err}"
        );
        assert!(index_all(
            &paths(&folders[1..2])
                .iter()
                .copied()
                .chain([bad.as_path()])
                .collect::<Vec<_>>(),
            &db
        )
        .is_err());
        assert_eq!(fs::read(&db).unwrap(), before, "{what}: the file changed");
        fs::remove_dir_all(&bad).unwrap();
    }
}

#[test]
fn a_folder_that_is_not_one_run_is_refused() {
    let root = TempDir::new("folder");
    let db = root.path().join("t.db");
    let good = echo_then_finish(root.path(), "good");

    // plan.bin of another plan.
    let other = root.path().join("other-plan");
    copy_dir(&good, &other);
    fs::copy(
        evidence("three-step").join("plan.bin"),
        other.join("plan.bin"),
    )
    .unwrap();
    let err = index(&other, &db).unwrap_err().to_string();
    assert!(
        err.contains("plan.bin is not the plan the chain opened with"),
        "{err}"
    );

    // No plan.bin.
    let none = root.path().join("no-plan");
    copy_dir(&good, &none);
    fs::remove_file(none.join("plan.bin")).unwrap();
    assert!(index(&none, &db)
        .unwrap_err()
        .to_string()
        .contains("cannot read a run folder file"));

    // Both a finished and a partial chain.
    let both = root.path().join("both");
    cut_off(&good, &both, 3);
    fs::copy(good.join("loop.log"), both.join("loop.log")).unwrap();
    fs::copy(good.join("loop.head"), both.join("loop.head")).unwrap();
    assert!(index(&both, &db)
        .unwrap_err()
        .to_string()
        .contains("both a finished and a partial chain"));

    // Neither.
    let empty = root.path().join("empty");
    fs::create_dir_all(&empty).unwrap();
    assert!(index(&empty, &db)
        .unwrap_err()
        .to_string()
        .contains("not a run folder"));
    assert!(!db.exists());
}
