//! Questions across runs: the reader of `om-loop index --ask`, and of the
//! export.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18,
//! `evidence/review/harness-r22.txt` section 4.2, "views answer the
//! questions F-4(a) cannot"). No source file is carried.
//!
//! A question takes values (a decision kind, a word of the closed vocabulary)
//! and gives rows back; no caller writes SQL, and every value is bound as a
//! parameter, never spliced into text. The handle is read-only.

use crate::rows::{blob, kind_of, small, small32, DecisionKind, Projection};
use crate::schema::{db_err, open_read_only};
use om_ir::digest::Digest32;
use om_ir::OmError;
use rusqlite::{params, Connection, Row};
use std::path::Path;

/// A telemetry file opened for reading.
pub struct Database {
    conn: Connection,
}

/// One decision, with the clock reading the loop acted on when the chain
/// holds one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecisionRecord {
    pub run_id: Digest32,
    pub entry_seq: u64,
    pub ordinal: u32,
    pub turn: Option<u32>,
    pub kind: DecisionKind,
    pub choice: String,
    pub arg: Option<i64>,
    /// The digest of the chained entry that proves the decision.
    pub receipt: Digest32,
    /// Milliseconds since the run began at the input point of this decision.
    pub elapsed_millis: Option<u64>,
    /// The digests it was chosen from, by role, in that order.
    pub from: Vec<(String, Digest32)>,
}

/// How many decisions of one kind and choice, and in how many runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DecisionCount {
    pub kind: DecisionKind,
    pub choice: String,
    pub runs: u64,
    pub decisions: u64,
}

/// How many calls of one tool in one run ended one way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ToolOutcomeCount {
    pub run_id: Digest32,
    /// `None` for calls to a name the plan does not offer.
    pub tool_name: Option<String>,
    /// The word of [`crate::ToolCallRow::disposition`].
    pub disposition: String,
    /// The reason, gate kind or way of ending, where the disposition has one.
    pub detail: Option<String>,
    pub calls: u64,
}

fn rows<T>(
    conn: &Connection,
    sql: &str,
    params: impl rusqlite::Params,
    mut each: impl FnMut(&Row<'_>) -> Result<T, OmError>,
) -> Result<Vec<T>, OmError> {
    let mut stmt = conn
        .prepare(sql)
        .map_err(db_err("cannot prepare a query"))?;
    let mut found = stmt.query(params).map_err(db_err("cannot run a query"))?;
    let mut out = Vec::new();
    while let Some(row) = found.next().map_err(db_err("cannot read a row"))? {
        out.push(each(row)?);
    }
    Ok(out)
}

impl Database {
    /// Opens an existing telemetry file read-only. A file with another
    /// schema version is refused, naming both versions.
    pub fn open(path: &Path) -> Result<Database, OmError> {
        Ok(Database {
            conn: open_read_only(path)?,
        })
    }

    /// Every row of every table, in canonical order, as the file stood at
    /// one moment.
    pub fn contents(&self) -> Result<Projection, OmError> {
        let one = self
            .conn
            .unchecked_transaction()
            .map_err(db_err("cannot begin a transaction"))?;
        Projection::load(&one, None)
    }

    /// Gives `each` every decision of `kind` and, when `choice` is given,
    /// that choice, in every run: "where was a call refused for budget" is
    /// `CallRefused` with `call_budget`. One query in the order of the key
    /// (the `+` keeps SQLite off the index by kind, which is in another
    /// order and would be sorted first): a decision is handed on when the
    /// next begins, and none is kept.
    pub(crate) fn decisions<E: From<OmError>>(
        &self,
        kind: DecisionKind,
        choice: Option<&str>,
        mut each: impl FnMut(&DecisionRecord) -> Result<(), E>,
    ) -> Result<(), E> {
        let read = db_err("cannot read a row");
        let mut stmt = self
            .conn
            .prepare(
                "SELECT d.run_id, d.entry_seq, d.ordinal, d.turn, d.choice, d.arg, d.receipt,
                        i.elapsed_millis, f.role, f.digest
                 FROM decision d
                 LEFT JOIN input i ON i.run_id = d.run_id AND i.entry_seq = d.input_seq
                 LEFT JOIN decision_input f
                   ON f.run_id = d.run_id AND f.entry_seq = d.entry_seq AND f.ordinal = d.ordinal
                 WHERE +d.kind = ?1 AND (?2 IS NULL OR d.choice = ?2)
                 ORDER BY d.run_id, d.entry_seq, d.ordinal, f.role, f.digest",
            )
            .map_err(db_err("cannot prepare a query"))?;
        let mut found = stmt
            .query(params![kind.name(), choice])
            .map_err(db_err("cannot run a query"))?;
        let mut held: Option<DecisionRecord> = None;
        while let Some(r) = found.next().map_err(read)? {
            let run_id = blob(r, 0, "decision.run_id")?;
            let entry_seq = small(r.get(1).map_err(read)?, "decision.entry_seq")?;
            let ordinal = small32(r.get(2).map_err(read)?, "decision.ordinal")?;
            let next = held
                .as_ref()
                .is_none_or(|h| (h.run_id, h.entry_seq, h.ordinal) != (run_id, entry_seq, ordinal));
            if next {
                if let Some(done) = held.take() {
                    each(&done)?;
                }
                let turn: Option<i64> = r.get(3).map_err(read)?;
                let millis: Option<i64> = r.get(7).map_err(read)?;
                held = Some(DecisionRecord {
                    run_id,
                    entry_seq,
                    ordinal,
                    turn: turn.map(|t| small32(t, "decision.turn")).transpose()?,
                    kind,
                    choice: r.get(4).map_err(read)?,
                    arg: r.get(5).map_err(read)?,
                    receipt: blob(r, 6, "decision.receipt")?,
                    elapsed_millis: millis
                        .map(|m| small(m, "input.elapsed_millis"))
                        .transpose()?,
                    from: Vec::new(),
                });
            }
            let role: Option<String> = r.get(8).map_err(read)?;
            if let (Some(role), Some(held)) = (role, held.as_mut()) {
                held.from.push((role, blob(r, 9, "decision_input.digest")?));
            }
        }
        match held {
            Some(last) => each(&last),
            None => Ok(()),
        }
    }

    /// How many decisions of each kind and choice the file holds, and in how
    /// many runs.
    pub(crate) fn decision_counts(&self) -> Result<Vec<DecisionCount>, OmError> {
        rows(
            &self.conn,
            "SELECT kind, choice, count(DISTINCT run_id), count(*) FROM decision GROUP BY kind, choice ORDER BY kind, choice",
            [],
            |r| {
                let word: String = r.get(0).map_err(db_err("cannot read a row"))?;
                let kind = kind_of(&word)?;
                Ok(DecisionCount {
                    kind,
                    choice: r.get(1).map_err(db_err("cannot read a row"))?,
                    runs: small(r.get(2).map_err(db_err("cannot read a row"))?, "runs")?,
                    decisions: small(r.get(3).map_err(db_err("cannot read a row"))?, "decisions")?,
                })
            },
        )
    }

    /// Calls per run, per tool and per way they ended.
    pub(crate) fn tool_call_outcomes(&self) -> Result<Vec<ToolOutcomeCount>, OmError> {
        rows(
            &self.conn,
            "SELECT run_id, tool_name, disposition, detail, count(*) FROM tool_call GROUP BY run_id, tool_name, disposition, detail ORDER BY run_id, tool_name, disposition, detail",
            [],
            |r| {
                Ok(ToolOutcomeCount {
                    run_id: blob(r, 0, "tool_call.run_id")?,
                    tool_name: r.get(1).map_err(db_err("cannot read a row"))?,
                    disposition: r.get(2).map_err(db_err("cannot read a row"))?,
                    detail: r.get(3).map_err(db_err("cannot read a row"))?,
                    calls: small(r.get(4).map_err(db_err("cannot read a row"))?, "calls")?,
                })
            },
        )
    }
}
