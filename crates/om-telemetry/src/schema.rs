//! The schema of the telemetry file, and the one door a file is opened by.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18,
//! `evidence/review/harness-r22.txt` sections 4.1, 4.2 and 7). No source file
//! is carried. The hash-chained SQLite sink of the research-grade harness
//! (`evidence/intake/harness/AUDIT.txt`, findings H4, H12 and H15) is not
//! imported and its faults are not repeated: this file has no hash chain of
//! its own, holds no placeholder where a digest belongs, and holds no clock
//! reading that is not also in a chained entry.
//!
//! # The version
//!
//! The schema version is stored in the file, in SQLite's `user_version`
//! header field, and the file is marked as ours by `application_id`. A file is
//! opened only if both are what this build writes. A file with another
//! version, older or newer, is refused with an error that names both
//! versions. Nothing is migrated: the file is a projection, so the way to
//! an older file's content is to delete it and index the run folders again.
//! A file that has tables but no version is refused too.
//!
//! # Version 11
//!
//! Version 11 (2026-12-25) puts the digest into the key of `decision_input`,
//! and gives the symbol that a `symbol_read` or `seam_walk` named the role
//! `symbol`. A decision can be chosen from several things of one role:
//! `files_handed` names every file it handed in (`handed`) and every file it
//! cut (`cut`), `tools_offered` every tool it added (`tool`). Under the key
//! without the digest the second file or tool was a duplicate, so a run that
//! handed in two files, or offered two tools from one turn, could not be
//! indexed at all. The same refusal met a run with a `symbol_read` or a
//! `seam_walk`: the symbol had the role `name`, which is the called tool's.
//! No other role repeats in a decision, and no row that a version 10 file
//! held is changed. A version 10 file is refused like any other version.
//!
//! # Version 10
//!
//! Version 10 (packet COORD-1) adds the decision kinds `redesign` (one for
//! each `Redesign` entry; `choice` `stall_limit`, `same_approach` or
//! `ordered`, `arg` the redesign's number, input the order's message for
//! `ordered`), `proposed` (a call of the propose tool that sent a proposal;
//! `choice` `proposed`, `arg` the redesign's number, input the message),
//! `bus_sent` (one for each `Outbox` entry; `choice` `proposal`, `arg` the
//! sequence number, input the message) and `bus_taken` (one for each
//! `Inbox` entry; `choice` `nudge`, `order`, `answer` or `cancel`, `arg`
//! the sequence number, input the message); the refusal words
//! `redesign_due`, `same_proposal` and `proposal_not_due`; the notice
//! words `nudge`, `redesign` and `answer`; the input point `await_answer`;
//! the disposition word `proposed`; and the outcome word `halted`. No
//! column is added or changed. A version 9 file is refused like any other
//! version.
//!
//! # Version 9
//!
//! Version 9 (packet LIB-PORT) adds the decision kinds `library_answered`
//! (a call of the library query tool the library port answered; `choice`
//! `queried`, `arg` the hits of the answer, inputs the library, the query,
//! the raw reply and the answer) and `library_failed` (the port gave no
//! usable answer; `choice` `unreachable`, `tls_refused`, `refused`,
//! `bad_reply` or `not_asked`, inputs the library and the query), and the disposition
//! words `library_queried` and `library_failed`. No column is added or
//! changed. A version 8 file is refused like any other version.
//!
//! # Version 8
//!
//! Version 8 (packet HAR-LATE) adds the decision kind `tools_offered` (at
//! the turn receipt whose request is the first to offer a tool the plan
//! offers only from a later user turn: `choice` `added`, `arg` the number
//! of tools added, inputs the request and the SHA-256 of each added
//! tool's name; it marks where the tool list, and with it the prompt's
//! prefix, changed) and the refusal word `not_yet_offered` (`arg` the user
//! turn the tool is offered from). No column is added or changed. A
//! version 7 file is refused like any other version.
//!
//! # Version 7
//!
//! Version 7 (packet HAR-YIELD) adds the decision kind `text_yielded` (one
//! for each `TextYield` entry: a reply with no tool call yielded the user
//! turn; `choice` `delivered`, `ended` or `source_failed`, `arg` the user
//! turn it answered, input the reply; it has no `tool_call` row, since no
//! call was made). No column is added or changed. A version 6 file is
//! refused like any other version.
//!
//! # Version 6
//!
//! Version 6 (packet CODE-4) adds the decision kinds `symbol_read` (a call
//! of the symbol read tool; `choice` `read`, `arg` the symbol's bytes,
//! inputs the path, the name, the file's key and bytes, the symbol's
//! content, the code graph and the symbol's surface and body digests) and
//! `seam_walked` (a call of the seam walk tool; `choice` `walked`, `arg`
//! the seams the graph gave, inputs the path, the name, the code graph,
//! the seam list and the answer), the refusal words `code_*` (`arg` and
//! `field` as the fault carries them) and the disposition words
//! `symbol_read` and `seam_walked`. No column is added or changed. A
//! version 5 file is refused like any other version.
//!
//! # Version 5
//!
//! Version 5 (packet HAR-TURN) adds the decision kinds `user_turn` (one for
//! each `UserTurn` entry; `choice` `task`, `listed` or `port`, `arg` the
//! turn's index, inputs the text and, from a port, the port's identity) and
//! `yielded` (a call of the yield tool; `choice` `delivered`, `ended` or
//! `source_failed`, `arg` the user turn it answered, input the reply), the
//! refusal word `yield_beside_others`, the disposition word `yielded`, and
//! the outcome words `turns_done` and `turn_source_failed`. No column is
//! added or changed. A version 4 file is refused like any other version.
//!
//! # Version 4
//!
//! Version 4 (packet CTX-2) adds the decision kinds `file_read` (choice
//! `read`, or `asked` for a version a reset had already handed in: what
//! the harness handed in and what the agent asked for are kept apart),
//! `files_handed` (one for each `Handed` entry; `arg` the files pinned;
//! inputs the graph, the neighbourhood, and each handed and cut key) and
//! `graph_walked`, the notice word `pinned`, the refusal words `path_*`
//! and `graph_*`, and the disposition words `file_read` and
//! `graph_walked`. No column is added or changed. A version 3 file is
//! refused like any other version.
//!
//! # Version 3
//!
//! Version 3 (packet CTX-1b) adds the decision kinds `reset` (one for each
//! `Reset` entry, chosen from its facts, report text and dropped span),
//! `readback_ok` and `readback_refused`, the notice word `reset`, the
//! refusal word `no_such_cut`, the disposition words `restated` and
//! `report_recalled`, and the outcome words `report_unrenderable` and
//! `readback_failed`. No column is added or changed. A version 2 file is
//! refused like any other version: a version 2 reader would refuse the new
//! decision kinds when it read them, so the version names the vocabulary.
//!
//! # Version 2
//!
//! Version 2 (packet LOOP-2) adds `model_call.request_id` (the server's
//! request id from a `Served` entry), `model_call.latency_millis` and
//! `tool_call.latency_millis` (derived from the hook readings, below), and
//! the decision kinds `note_kept`, `memory_answered`, `memory_failed` and
//! `attempt`. The input points `after_model` and `after_tool` are new words
//! of `input.point`. A version 1 file is refused like any other version.
//!
//! # Version 1
//!
//! Every digest is a 32-byte BLOB and every integer an INTEGER; no column
//! holds JSON or any other encoded document. Every row of every table but
//! `decision_input` carries the digest of the chained entry it was projected
//! from (`receipt`, or `open_receipt` and `close_receipt` on `run`).
//!
//! ```text
//! run            one per run folder, keyed by the head of its chain
//! input          one per `Input` entry (the clock reading and cancel flag the loop acted on)
//! turn           one per `Turn` receipt
//! model_call     one per model attempt of a turn: each failure, then the reply
//! tool_call      one per call of a turn, with what became of it
//! decision       one per decision the loop took, with the input point it acted on
//! decision_input the digests a decision was chosen from, by role; a role can hold several
//! ```
//!
//! The words of the closed vocabularies are written in `words.rs` (outcomes,
//! failures, stops, dispositions), in `project.rs` (refusals and the rest)
//! and in `rows.rs` ([`crate::DecisionKind::name`], the decision kinds); a file holding a
//! decision kind this build does not know is refused when it is read.

use om_ir::OmError;
use rusqlite::{Connection, ErrorCode, OpenFlags, TransactionBehavior};
use std::path::Path;
use std::time::Duration;

/// The schema version this build writes and reads.
pub const SCHEMA_VERSION: u32 = 11;

/// `application_id` of a telemetry file: "OMT1" as a big-endian integer.
pub const APPLICATION_ID: i32 = 0x4F4D_5431;

pub(crate) fn refuse(what: &str, detail: impl std::fmt::Display) -> OmError {
    OmError::Refused(format!("telemetry: {what} ({detail})"))
}

/// The longest another writer of the file is waited for.
pub(crate) const BUSY_WAIT: Duration = Duration::from_secs(10);

/// SQLite's own message, which can quote what a file holds: its control
/// characters are shown escaped.
fn said(e: &rusqlite::Error) -> String {
    let mut out = String::new();
    for c in e.to_string().chars() {
        if c.is_control() {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn db_err(what: &'static str) -> impl Fn(rusqlite::Error) -> OmError + Copy {
    move |e| match e.sqlite_error_code() {
        Some(ErrorCode::DatabaseBusy) => refuse(
            "another process held the file for longer than it is waited for",
            format!(
                "wait={} s, {what}, sqlite=\"{}\"",
                BUSY_WAIT.as_secs(),
                said(&e)
            ),
        ),
        _ => refuse(what, format!("sqlite=\"{}\"", said(&e))),
    }
}

const DDL: &str = "
CREATE TABLE run (
    run_id        BLOB NOT NULL PRIMARY KEY CHECK (length(run_id) = 32),
    open_receipt  BLOB NOT NULL CHECK (length(open_receipt) = 32),
    close_receipt BLOB CHECK (close_receipt IS NULL OR length(close_receipt) = 32),
    plan          BLOB NOT NULL CHECK (length(plan) = 32),
    model         BLOB NOT NULL CHECK (length(model) = 32),
    window        INTEGER NOT NULL,
    entries       INTEGER NOT NULL,
    outcome       TEXT,
    turns         INTEGER NOT NULL,
    tool_calls    INTEGER NOT NULL,
    tokens        INTEGER NOT NULL,
    summary_label TEXT,
    summary       BLOB CHECK (summary IS NULL OR length(summary) = 32)
) WITHOUT ROWID;

CREATE TABLE input (
    run_id         BLOB NOT NULL REFERENCES run (run_id),
    entry_seq      INTEGER NOT NULL,
    receipt        BLOB NOT NULL CHECK (length(receipt) = 32),
    turn           INTEGER NOT NULL,
    point          TEXT NOT NULL,
    point_arg      INTEGER,
    elapsed_millis INTEGER NOT NULL,
    cancelled      INTEGER NOT NULL CHECK (cancelled IN (0, 1)),
    PRIMARY KEY (run_id, entry_seq)
) WITHOUT ROWID;

CREATE TABLE turn (
    run_id           BLOB NOT NULL REFERENCES run (run_id),
    turn             INTEGER NOT NULL,
    entry_seq        INTEGER NOT NULL,
    receipt          BLOB NOT NULL CHECK (length(receipt) = 32),
    shape            TEXT NOT NULL,
    request          BLOB NOT NULL CHECK (length(request) = 32),
    request_len      INTEGER NOT NULL,
    attempts         INTEGER NOT NULL,
    replied          INTEGER NOT NULL CHECK (replied IN (0, 1)),
    calls            INTEGER NOT NULL,
    tokens_total     INTEGER NOT NULL,
    tool_calls_total INTEGER NOT NULL,
    idle_turns       INTEGER NOT NULL,
    PRIMARY KEY (run_id, turn)
) WITHOUT ROWID;

CREATE TABLE model_call (
    run_id            BLOB NOT NULL REFERENCES run (run_id),
    turn              INTEGER NOT NULL,
    attempt           INTEGER NOT NULL,
    entry_seq         INTEGER NOT NULL,
    receipt           BLOB NOT NULL CHECK (length(receipt) = 32),
    request           BLOB NOT NULL CHECK (length(request) = 32),
    failure           TEXT,
    reply             BLOB CHECK (reply IS NULL OR length(reply) = 32),
    reply_len         INTEGER,
    prompt_tokens     INTEGER,
    completion_tokens INTEGER,
    stop              TEXT,
    request_id        INTEGER,
    latency_millis    INTEGER,
    PRIMARY KEY (run_id, turn, attempt)
) WITHOUT ROWID;

CREATE TABLE tool_call (
    run_id      BLOB NOT NULL REFERENCES run (run_id),
    turn        INTEGER NOT NULL,
    call_index  INTEGER NOT NULL,
    entry_seq   INTEGER NOT NULL,
    receipt     BLOB NOT NULL CHECK (length(receipt) = 32),
    call_id     BLOB NOT NULL CHECK (length(call_id) = 32),
    name_digest BLOB NOT NULL CHECK (length(name_digest) = 32),
    tool_name   TEXT,
    args        BLOB NOT NULL CHECK (length(args) = 32),
    shown       BLOB NOT NULL CHECK (length(shown) = 32),
    disposition TEXT NOT NULL,
    detail      TEXT,
    detail_arg  INTEGER,
    dispatch    TEXT,
    executor    BLOB CHECK (executor IS NULL OR length(executor) = 32),
    result      BLOB CHECK (result IS NULL OR length(result) = 32),
    result_len  INTEGER,
    pass        BLOB CHECK (pass IS NULL OR length(pass) = 32),
    latency_millis INTEGER,
    PRIMARY KEY (run_id, turn, call_index)
) WITHOUT ROWID;

CREATE TABLE decision (
    run_id    BLOB NOT NULL REFERENCES run (run_id),
    entry_seq INTEGER NOT NULL,
    ordinal   INTEGER NOT NULL,
    turn      INTEGER,
    input_seq INTEGER,
    kind      TEXT NOT NULL,
    choice    TEXT NOT NULL,
    arg       INTEGER,
    receipt   BLOB NOT NULL CHECK (length(receipt) = 32),
    PRIMARY KEY (run_id, entry_seq, ordinal)
) WITHOUT ROWID;

CREATE TABLE decision_input (
    run_id    BLOB NOT NULL REFERENCES run (run_id),
    entry_seq INTEGER NOT NULL,
    ordinal   INTEGER NOT NULL,
    role      TEXT NOT NULL,
    digest    BLOB NOT NULL CHECK (length(digest) = 32),
    PRIMARY KEY (run_id, entry_seq, ordinal, role, digest)
) WITHOUT ROWID;

CREATE INDEX decision_by_kind ON decision (kind, choice);
CREATE INDEX tool_call_by_disposition ON tool_call (disposition, detail);
";

/// Reads the two header fields. `tables` says whether the file holds any
/// table or index of its own.
fn header(conn: &Connection, path: &Path) -> Result<(i64, i64, bool), OmError> {
    let what = "cannot read the file header";
    let version: i64 = conn
        .pragma_query_value(None, "user_version", |r| r.get(0))
        .map_err(db_err(what))?;
    let app: i64 = conn
        .pragma_query_value(None, "application_id", |r| r.get(0))
        .map_err(db_err(what))?;
    let objects: i64 = conn
        .query_row(
            "SELECT count(*) FROM sqlite_schema WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\'",
            [],
            |r| r.get(0),
        )
        .map_err(|e| {
            refuse(
                "the file is not a SQLite database",
                format!("path={}, sqlite=\"{}\"", path.display(), said(&e)),
            )
        })?;
    Ok((version, app, objects > 0))
}

/// Whether the file is empty and still to be made; any other file must be
/// this build's in its header and in its schema. Every open goes through here.
fn check_header(conn: &Connection, path: &Path) -> Result<bool, OmError> {
    let (version, app, has_objects) = header(conn, path)?;
    let fresh = version == 0 && app == 0 && !has_objects;
    if fresh {
        return Ok(true);
    }
    if app != i64::from(APPLICATION_ID) {
        return Err(refuse(
            "the file is not a telemetry file of this lab",
            format!(
                "path={}, application_id={app}, expected={APPLICATION_ID}",
                path.display()
            ),
        ));
    }
    if version != i64::from(SCHEMA_VERSION) {
        return Err(refuse(
            "the file holds another schema version and is not migrated: delete it and index the run folders again",
            format!(
                "path={}, found_version={version}, supported_version={SCHEMA_VERSION}",
                path.display()
            ),
        ));
    }
    check_schema(conn)?;
    Ok(false)
}

/// Opens the file of the name `path`. The bundled SQLite reads a name that
/// begins with `file:` as a URI, and one of `:memory:` as no file: a relative
/// name is given to it behind `./`, which is neither.
fn open(path: &Path, flags: OpenFlags) -> Result<Connection, OmError> {
    let file = Path::new(".").join(path);
    let flags = flags | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(file, flags).map_err(|e| {
        refuse(
            "cannot open the file",
            format!("path={}, sqlite=\"{}\"", path.display(), said(&e)),
        )
    })?;
    conn.busy_timeout(BUSY_WAIT)
        .map_err(db_err("cannot set the wait for another writer"))?;
    Ok(conn)
}

/// Opens (creating it if there is none) a telemetry file for writing. A new
/// or empty file gets the schema; any other file must already be version
/// [`SCHEMA_VERSION`] and ours. The look and the making are one transaction,
/// so of several first writers one makes the schema and the others find it.
pub(crate) fn open_for_write(path: &Path) -> Result<Connection, OmError> {
    // Neither is taken for the name of a file.
    if path.as_os_str().is_empty() || path.as_os_str() == ":memory:" {
        return Err(refuse(
            "the name is no file, and what is written to it would be kept nowhere",
            format!("path=\"{}\"", path.display()),
        ));
    }
    let mut conn = open(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE,
    )?;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(db_err("cannot begin a transaction"))?;
    if check_header(&tx, path)? {
        let batch = format!(
            "{DDL}\nPRAGMA application_id = {APPLICATION_ID};\nPRAGMA user_version = {SCHEMA_VERSION};"
        );
        tx.execute_batch(&batch)
            .map_err(db_err("cannot create the schema"))?;
    }
    tx.commit().map_err(db_err("cannot commit"))?;
    conn.pragma_update(None, "foreign_keys", true)
        .map_err(db_err("cannot enable foreign keys"))?;
    Ok(conn)
}

/// Every table, index, view and trigger of a file, as the text that made it.
fn objects(conn: &Connection) -> Result<Vec<(String, String, Option<String>)>, OmError> {
    let what = db_err("cannot read the schema");
    let mut stmt = conn
        .prepare("SELECT type, name, sql FROM sqlite_schema WHERE name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY type, name")
        .map_err(what)?;
    let found = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
        .map_err(what)?
        .collect::<Result<_, _>>()
        .map_err(what)?;
    Ok(found)
}

/// Refuses a file whose schema is not the one this build makes: a key or a
/// check taken away, or something added, changes what a query can answer.
fn check_schema(conn: &Connection) -> Result<(), OmError> {
    let made = Connection::open_in_memory().map_err(db_err("cannot make the schema"))?;
    made.execute_batch(DDL)
        .map_err(db_err("cannot make the schema"))?;
    let (want, got) = (objects(&made)?, objects(conn)?);
    if want == got {
        return Ok(());
    }
    let name = want
        .iter()
        .find(|o| !got.contains(o))
        .or_else(|| got.iter().find(|o| !want.contains(o)))
        .map(|o| o.1.as_str())
        .unwrap_or_default();
    Err(refuse(
        "the file's schema is not the one this build makes",
        format!("object={}", name.escape_debug()),
    ))
}

/// Opens an existing telemetry file read-only. A missing file is refused; the
/// file is never created and never changed.
pub(crate) fn open_read_only(path: &Path) -> Result<Connection, OmError> {
    if !path.is_file() {
        return Err(refuse(
            "there is no telemetry file to read",
            format!("path={}", path.display()),
        ));
    }
    let conn = open(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    if check_header(&conn, path)? {
        return Err(refuse(
            "the file holds no schema: it is not a telemetry file",
            format!("path={}", path.display()),
        ));
    }
    Ok(conn)
}
