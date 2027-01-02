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

/// TEL-2. What the rows alone do not show: a key taken away and every row
/// of the table doubled, a flag that is no flag, and anything added to the
/// schema.
#[test]
fn a_changed_schema_a_doubled_row_and_a_flag_that_is_none_are_found() {
    let doubled = "CREATE TABLE copy AS SELECT * FROM decision; DROP TABLE decision;
        CREATE TABLE decision AS SELECT * FROM copy; INSERT INTO decision SELECT * FROM copy;
        DROP TABLE copy";
    for (statement, why) in [
        (doubled, "schema is not the one this build makes"),
        ("CREATE TABLE extra (a)", "(object=extra)"),
        ("ALTER TABLE run ADD COLUMN extra", "(object=run)"),
        ("CREATE INDEX extra ON run (plan)", "(object=extra)"),
        ("CREATE VIEW extra AS SELECT 1", "(object=extra)"),
        (
            "CREATE TRIGGER extra AFTER INSERT ON run BEGIN DELETE FROM run; END",
            "(object=extra)",
        ),
        ("DROP INDEX decision_by_kind", "(object=decision_by_kind)"),
        (
            "PRAGMA ignore_check_constraints = 1; UPDATE input SET cancelled = 7",
            "neither 0 nor 1 (field=input.cancelled, value=7)",
        ),
        (
            "PRAGMA ignore_check_constraints = 1; UPDATE turn SET replied = 2",
            "neither 0 nor 1 (field=turn.replied, value=2)",
        ),
    ] {
        let root = TempDir::new("schema");
        let (db, folders) = indexed(&root);
        sql(&db, statement);
        let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
        assert!(err.contains(why), "{statement}: {err}");
    }
    // Nor does the export read it: a row can be held twice only without the
    // key, and no open takes such a file.
    let root = TempDir::new("doubled");
    let (db, _) = indexed(&root);
    sql(&db, doubled);
    assert!(Database::open(&db).is_err());
}

/// TEL-3. Several first writers of one file.
#[test]
fn writers_that_make_the_file_at_once_all_succeed() {
    let root = TempDir::new("together");
    let folder = echo_then_finish(root.path(), "r");
    for round in 0..40 {
        let db = root.path().join(format!("{round}.db"));
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            let writers: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        index(&folder, &db)
                    })
                })
                .collect();
            let done: Vec<_> = writers
                .into_iter()
                .map(|w| w.join().unwrap().unwrap())
                .collect();
            assert_eq!(done.iter().filter(|d| d.written).count(), 1);
        });
    }
}

#[test]
fn a_writer_that_does_not_end_is_waited_for_and_named() {
    let root = TempDir::new("busy");
    let (db, folders) = indexed(&root);
    let holder = Connection::open(&db).unwrap();
    holder.execute_batch("BEGIN IMMEDIATE").unwrap();
    let err = index(&folders[0], &db).unwrap_err().to_string();
    assert!(
        err.contains("another process held the file") && err.contains("wait=10 s"),
        "{err}"
    );
}

/// TEL-4.
#[test]
fn a_name_that_keeps_nothing_is_refused() {
    let root = TempDir::new("nothing");
    let folder = echo_then_finish(root.path(), "r");
    for name in [":memory:", ""] {
        let err = index(&folder, Path::new(name)).unwrap_err().to_string();
        assert!(err.contains("kept nowhere"), "{name:?}: {err}");
    }
}

/// TEL-1. On a thread of its own: a read that waits for a pipe's writer
/// fails the test instead of holding it.
#[test]
fn a_pipe_a_link_and_a_file_over_the_bound_in_a_folder_are_not_read() {
    let root = TempDir::new("nonregular");
    let good = echo_then_finish(root.path(), "good");
    for file in ["loop.head", "plan.bin"] {
        for (kind, why) in [
            ("pipe", "it is a pipe"),
            ("link", "it is a link"),
            ("long", "longer than"),
        ] {
            let folder = root.path().join(format!("{kind}-{file}"));
            copy_dir(&good, &folder);
            let path = folder.join(file);
            fs::remove_file(&path).unwrap();
            match kind {
                "pipe" => assert!(std::process::Command::new("mkfifo")
                    .arg(&path)
                    .status()
                    .unwrap()
                    .success()),
                "link" => std::os::unix::fs::symlink(good.join(file), &path).unwrap(),
                // Sparse: no disk is used.
                _ => fs::File::create(&path)
                    .unwrap()
                    .set_len(om_harness::MAX_OUTPUT_LIMIT + 1)
                    .unwrap(),
            }
            let db = root.path().join("t.db");
            let (tell, told) = std::sync::mpsc::channel();
            std::thread::spawn(move || tell.send(index(&folder, &db).map_err(|e| e.to_string())));
            let err = told
                .recv_timeout(std::time::Duration::from_secs(20))
                .expect("the read does not wait")
                .unwrap_err();
            assert!(err.contains(why), "{kind} {file}: {err}");
        }
    }
}

/// A name of SQLite's own kind of URI names the file of that name, for
/// writing and for reading. The names are relative, so the case runs as a
/// process of its own, in a folder of its own.
#[test]
fn a_name_that_reads_as_a_uri_is_still_the_name_of_a_file() {
    if let Ok(folder) = std::env::var("OM_TELEMETRY_URI_RUN") {
        let folder = PathBuf::from(folder);
        let other = PathBuf::from(std::env::var("OM_TELEMETRY_URI_OTHER").unwrap());
        index(&other, Path::new("decoy")).unwrap();
        for name in ["file:decoy", "file::memory:", "file:x?mode=memory"] {
            let db = Path::new(name);
            assert!(index(&folder, db).unwrap().written, "{name}");
            assert!(db.is_file(), "{name}");
            verify(db, &[&folder]).unwrap();
            assert_eq!(
                Database::open(db).unwrap().contents().unwrap().runs.len(),
                1
            );
        }
        return;
    }
    let root = TempDir::new("uri");
    let (run, other) = (
        echo_then_finish(root.path(), "run"),
        retries_and_refusals(root.path(), "other"),
    );
    let done = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "faults::a_name_that_reads_as_a_uri_is_still_the_name_of_a_file",
        ])
        .current_dir(root.path())
        .env("OM_TELEMETRY_URI_RUN", run)
        .env("OM_TELEMETRY_URI_OTHER", other)
        .output()
        .unwrap();
    assert!(
        done.status.success(),
        "{}",
        String::from_utf8_lossy(&done.stdout)
    );
}

/// `_` in a `LIKE` pattern is any character: a table whose name only starts
/// like SQLite's own is a table.
#[test]
fn a_table_named_almost_as_sqlites_own_is_seen() {
    let root = TempDir::new("sqlitex");
    let (db, folders) = indexed(&root);
    sql(&db, "CREATE TABLE sqliteX (a)");
    let err = verify(&db, &paths(&folders)).unwrap_err().to_string();
    assert!(err.contains("(object=sqliteX)"), "{err}");
    let foreign = root.path().join("foreign.db");
    sql(&foreign, "CREATE TABLE sqliteX (a)");
    let err = index(&folders[0], &foreign).unwrap_err().to_string();
    assert!(err.contains("not a telemetry file"), "{err}");
}

/// Every open holds the schema to what this build makes, not `verify` alone:
/// a trigger could take the rows out as `index` writes them, and a view in a
/// table's place could keep a question from ever ending.
#[test]
fn a_changed_schema_stops_indexing_and_asking() {
    let root = TempDir::new("open");
    let db = root.path().join("t.db");
    let first = echo_then_finish(root.path(), "first");
    index(&first, &db).unwrap();
    sql(
        &db,
        "CREATE TRIGGER gone AFTER INSERT ON decision BEGIN DELETE FROM decision; END",
    );
    let err = index(&model_fails(root.path(), "second"), &db)
        .unwrap_err()
        .to_string();
    assert!(err.contains("(object=gone)"), "{err}");
    sql(
        &db,
        "DROP TRIGGER gone; DROP TABLE decision;
         CREATE VIEW decision AS WITH RECURSIVE r(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM r)
         SELECT x AS kind, x AS choice, x AS run_id FROM r",
    );
    let (tell, told) = std::sync::mpsc::channel();
    let words = [db.display().to_string(), "counts".to_string()];
    std::thread::spawn(move || {
        tell.send(om_telemetry::command::ask(&words, &mut Vec::new()).map_err(|e| format!("{e:?}")))
    });
    let err = told
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the question is refused, not run")
        .unwrap_err();
    assert!(err.contains("schema is not the one"), "{err}");
}

/// A reader holds the file too, and is not called a writer.
#[test]
fn a_reader_that_does_not_end_is_not_called_a_writer() {
    let root = TempDir::new("read-busy");
    let (db, _) = indexed(&root);
    let holder = Connection::open(&db).unwrap();
    holder
        .execute_batch("BEGIN; SELECT count(*) FROM run;")
        .unwrap();
    let err = index(&archived(root.path(), "another"), &db)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("held the file for longer") && !err.contains("writer"),
        "{err}"
    );
}

/// SQLite's own message quotes what the file holds.
#[test]
fn a_message_of_sqlite_brings_no_control_character_out_of_the_file() {
    let root = TempDir::new("escape");
    let (db, folders) = indexed(&root);
    sql(
        &db,
        "PRAGMA writable_schema = ON;
         UPDATE sqlite_schema SET name = 'a' || char(27) || '[2J', sql = 'CREATE nonsense'
         WHERE name = 'decision_by_kind'",
    );
    for err in [
        verify(&db, &paths(&folders)).unwrap_err().to_string(),
        index(&folders[0], &db).unwrap_err().to_string(),
    ] {
        assert!(err.contains("malformed"), "{err:?}");
        assert!(!err.chars().any(char::is_control), "{err:?}");
    }
}

/// One read of the file is one state of it: while a writer empties and fills
/// the tables, a reader sees all the rows or none.
#[test]
fn the_rows_read_are_those_of_one_moment() {
    let root = TempDir::new("moment");
    let (db, _) = indexed(&root);
    let full = Database::open(&db).unwrap().contents().unwrap();
    let copy = root.path().join("copy.db");
    fs::copy(&db, &copy).unwrap();
    let writer = Connection::open(&db).unwrap();
    writer
        .busy_timeout(std::time::Duration::from_secs(30))
        .unwrap();
    writer
        .execute("ATTACH ?1 AS whole", [copy.to_str().unwrap()])
        .unwrap();
    writer.pragma_update(None, "foreign_keys", false).unwrap();
    let tables = [
        "run",
        "input",
        "turn",
        "model_call",
        "tool_call",
        "decision",
        "decision_input",
    ];
    let all = |each: fn(&str) -> String| {
        let body: String = tables.iter().map(|t| each(t)).collect();
        format!("BEGIN IMMEDIATE; {body} COMMIT;")
    };
    let empty = all(|t| format!("DELETE FROM main.{t};"));
    let fill = all(|t| format!("INSERT INTO main.{t} SELECT * FROM whole.{t};"));
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        let stop = &done;
        scope.spawn(move || {
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                writer.execute_batch(&empty).unwrap();
                writer.execute_batch(&fill).unwrap();
                std::thread::sleep(std::time::Duration::from_micros(300));
            }
        });
        let reader = Database::open(&db).unwrap();
        let mixed = (0..60)
            .map(|_| reader.contents().unwrap())
            .filter(|got| got.row_count() != 0 && *got != full)
            .count();
        done.store(true, std::sync::atomic::Ordering::Relaxed);
        assert_eq!(mixed, 0);
    });
}
