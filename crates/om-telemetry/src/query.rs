//! Questions across runs, as typed functions.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18,
//! `evidence/review/harness-r22.txt` section 4.2, "views answer the
//! questions F-4(a) cannot"). No source file is carried.
//!
//! A caller gives values (a decision kind, a word of the closed vocabulary)
//! and gets rows back; no caller writes SQL, and every value is bound as a
//! parameter, never spliced into text. The handle is read-only.

use crate::rows::{DecisionKind, Projection, RunRow};
use crate::schema::{db_err, open_read_only, refuse};
use om_ir::harness::Digest32;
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
pub struct DecisionRecord {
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
}

/// How many decisions of one kind and choice, and in how many runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecisionCount {
    pub kind: DecisionKind,
    pub choice: String,
    pub runs: u64,
    pub decisions: u64,
}

/// How many calls of one tool in one run ended one way.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutcomeCount {
    pub run_id: Digest32,
    /// `None` for calls to a name the plan does not offer.
    pub tool_name: Option<String>,
    /// `refused`, `gated`, `ran`, `executor_failed`, `finished`,
    /// `finish_refused` or `recalled`.
    pub disposition: String,
    /// The reason, gate kind or way of ending, where the disposition has one.
    pub detail: Option<String>,
    pub calls: u64,
}

fn count(value: i64, what: &str) -> Result<u64, OmError> {
    u64::try_from(value).map_err(|_| {
        refuse(
            "a stored count is negative",
            format!("field={what}, value={value}"),
        )
    })
}

fn digest(row: &Row<'_>, i: usize) -> Result<Digest32, OmError> {
    let bytes: Vec<u8> = row.get(i).map_err(db_err("cannot read a row"))?;
    let array: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        refuse(
            "a stored digest is not 32 bytes",
            format!("len={}", bytes.len()),
        )
    })?;
    Ok(Digest32(array))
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

    /// Every row of every table, in canonical order.
    pub fn contents(&self) -> Result<Projection, OmError> {
        Projection::load(&self.conn, None)
    }

    /// Every run, by head.
    pub fn runs(&self) -> Result<Vec<RunRow>, OmError> {
        Ok(Projection::load(&self.conn, None)?.runs)
    }

    /// Every decision of `kind`, in every run, with its choice: the question
    /// "where did the loop refuse a call" is `CallRefused`.
    pub fn decisions_by_kind(&self, kind: DecisionKind) -> Result<Vec<DecisionRecord>, OmError> {
        rows(
            &self.conn,
            "SELECT d.run_id, d.entry_seq, d.ordinal, d.turn, d.kind, d.choice, d.arg, d.receipt, i.elapsed_millis
             FROM decision d
             LEFT JOIN input i ON i.run_id = d.run_id AND i.entry_seq = d.input_seq
             WHERE d.kind = ?1
             ORDER BY d.run_id, d.entry_seq, d.ordinal",
            params![kind.name()],
            |r| {
                let word: String = r.get(4).map_err(db_err("cannot read a row"))?;
                let kind = DecisionKind::from_name(&word).ok_or_else(|| {
                    refuse(
                        "the file holds a decision kind this build does not know",
                        format!("kind={word}"),
                    )
                })?;
                let seq: i64 = r.get(1).map_err(db_err("cannot read a row"))?;
                let ordinal: i64 = r.get(2).map_err(db_err("cannot read a row"))?;
                let turn: Option<i64> = r.get(3).map_err(db_err("cannot read a row"))?;
                let millis: Option<i64> = r.get(8).map_err(db_err("cannot read a row"))?;
                Ok(DecisionRecord {
                    run_id: digest(r, 0)?,
                    entry_seq: count(seq, "decision.entry_seq")?,
                    ordinal: u32::try_from(count(ordinal, "decision.ordinal")?).map_err(|_| {
                        refuse("a stored ordinal is outside 32 bits", format!("value={ordinal}"))
                    })?,
                    turn: turn
                        .map(|t| {
                            u32::try_from(count(t, "decision.turn")?).map_err(|_| {
                                refuse("a stored turn is outside 32 bits", format!("value={t}"))
                            })
                        })
                        .transpose()?,
                    kind,
                    choice: r.get(5).map_err(db_err("cannot read a row"))?,
                    arg: r.get(6).map_err(db_err("cannot read a row"))?,
                    receipt: digest(r, 7)?,
                    elapsed_millis: millis.map(|m| count(m, "input.elapsed_millis")).transpose()?,
                })
            },
        )
    }

    /// How many decisions of each kind and choice the file holds, and in how
    /// many runs.
    pub fn decision_counts(&self) -> Result<Vec<DecisionCount>, OmError> {
        rows(
            &self.conn,
            "SELECT kind, choice, count(DISTINCT run_id), count(*) FROM decision GROUP BY kind, choice ORDER BY kind, choice",
            [],
            |r| {
                let word: String = r.get(0).map_err(db_err("cannot read a row"))?;
                let kind = DecisionKind::from_name(&word).ok_or_else(|| {
                    refuse(
                        "the file holds a decision kind this build does not know",
                        format!("kind={word}"),
                    )
                })?;
                Ok(DecisionCount {
                    kind,
                    choice: r.get(1).map_err(db_err("cannot read a row"))?,
                    runs: count(r.get(2).map_err(db_err("cannot read a row"))?, "runs")?,
                    decisions: count(r.get(3).map_err(db_err("cannot read a row"))?, "decisions")?,
                })
            },
        )
    }

    /// The runs with at least one decision of `kind` and, when `choice` is
    /// given, that choice: "every run where a call was refused for budget" is
    /// `(CallRefused, Some("call_budget"))`.
    pub fn runs_with_decision(
        &self,
        kind: DecisionKind,
        choice: Option<&str>,
    ) -> Result<Vec<Digest32>, OmError> {
        rows(
            &self.conn,
            "SELECT DISTINCT run_id FROM decision WHERE kind = ?1 AND (?2 IS NULL OR choice = ?2) ORDER BY run_id",
            params![kind.name(), choice],
            |r| digest(r, 0),
        )
    }

    /// Calls per run, per tool and per way they ended.
    pub fn tool_call_outcomes(&self) -> Result<Vec<ToolOutcomeCount>, OmError> {
        rows(
            &self.conn,
            "SELECT run_id, tool_name, disposition, detail, count(*) FROM tool_call GROUP BY run_id, tool_name, disposition, detail ORDER BY run_id, tool_name, disposition, detail",
            [],
            |r| {
                Ok(ToolOutcomeCount {
                    run_id: digest(r, 0)?,
                    tool_name: r.get(1).map_err(db_err("cannot read a row"))?,
                    disposition: r.get(2).map_err(db_err("cannot read a row"))?,
                    detail: r.get(3).map_err(db_err("cannot read a row"))?,
                    calls: count(r.get(4).map_err(db_err("cannot read a row"))?, "calls")?,
                })
            },
        )
    }

    /// The digests one decision was chosen from, by role.
    pub fn decision_digests(
        &self,
        run_id: &Digest32,
        entry_seq: u64,
        ordinal: u32,
    ) -> Result<Vec<(String, Digest32)>, OmError> {
        let seq = i64::try_from(entry_seq).map_err(|_| {
            refuse(
                "an entry number does not fit SQLite's 64-bit integer",
                format!("entry_seq={entry_seq}"),
            )
        })?;
        rows(
            &self.conn,
            "SELECT role, digest FROM decision_input WHERE run_id = ?1 AND entry_seq = ?2 AND ordinal = ?3 ORDER BY role",
            params![run_id.0.as_slice(), seq, ordinal],
            |r| {
                Ok((
                    r.get(0).map_err(db_err("cannot read a row"))?,
                    digest(r, 1)?,
                ))
            },
        )
    }
}
