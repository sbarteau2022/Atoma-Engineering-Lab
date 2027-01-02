//! `index` and `verify`: the two operations that connect a file to run
//! folders.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18,
//! `evidence/review/harness-r22.txt` sections 4.1 and 5, hypotheses H-OBS-1
//! and H-OBS-3). No source file is carried.
//!
//! The run folders are the only authority. [`index`] verifies a folder's
//! chain, then writes what the chain says in one transaction; [`verify`]
//! builds the same rows again from the folders and proves the file holds
//! exactly those, no more and no fewer.

use crate::project::project_folder;
use crate::rows::Projection;
use crate::schema::{check_schema, db_err, open_for_write, open_read_only, refuse};
use om_ir::digest::Digest32;
use om_ir::OmError;
use rusqlite::{Connection, TransactionBehavior};
use std::fmt::Debug;
use std::path::Path;

/// What indexing one run folder did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indexed {
    /// The run: the head of its chain.
    pub run_id: Digest32,
    /// Rows the run has in all tables.
    pub rows: usize,
    /// False when the file already held this run, exactly as the folder says
    /// it, and nothing was written.
    pub written: bool,
}

/// Verifies the chain of `run_folder` and writes its rows into `db`, creating
/// the file if there is none. In one transaction: the run is in the file
/// whole or not at all.
///
/// The chain is checked first, by the harness's own code, and a chain that
/// does not verify returns that code's error with nothing written (the file
/// is not even created). Indexing the same run again changes nothing. If the
/// file holds a run with this head whose rows are not the rows the folder
/// gives, that is an error and nothing is changed: the file is the one that
/// is wrong, and it is repaired by deleting it. The folder is only read.
pub fn index(run_folder: &Path, db: &Path) -> Result<Indexed, OmError> {
    let projection = project_folder(run_folder)?;
    let mut conn = open_for_write(db)?;
    write_run(&mut conn, &projection)
}

/// [`index`] for several folders, all verified before the file is touched: if
/// any chain fails, nothing is written for any (the file is not created).
/// Each run is still its own transaction.
pub fn index_all(run_folders: &[&Path], db: &Path) -> Result<Vec<Indexed>, OmError> {
    let mut projections = Vec::with_capacity(run_folders.len());
    for folder in run_folders {
        projections.push(project_folder(folder)?);
    }
    let mut conn = open_for_write(db)?;
    projections
        .iter()
        .map(|p| write_run(&mut conn, p))
        .collect()
}

fn write_run(conn: &mut Connection, projection: &Projection) -> Result<Indexed, OmError> {
    let [run] = projection.runs.as_slice() else {
        return Err(refuse(
            "a folder's projection does not hold exactly one run",
            format!("runs={}", projection.runs.len()),
        ));
    };
    let run_id = run.run_id;
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(db_err("cannot begin a transaction"))?;
    let held = Projection::load(&tx, Some(&run_id))?;
    let written = if held.runs.is_empty() {
        projection.insert(&tx)?;
        true
    } else if held == *projection {
        false
    } else {
        return Err(refuse(
            "the file holds this run with other rows than its folder gives: delete the file and index again",
            format!("run={run_id}"),
        ));
    };
    tx.commit().map_err(db_err("cannot commit"))?;
    Ok(Indexed {
        run_id,
        rows: projection.row_count(),
        written,
    })
}

/// What a passing [`verify`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Verified {
    pub runs: usize,
    pub rows: usize,
}

/// Proves `db` holds exactly the rows of `run_folders`: each folder's chain
/// is verified and projected again, and the projection is compared with what
/// the file holds, table by table. A row the folders give and the file lacks
/// is lost; a row the file holds and the folders do not give is invented
/// (this includes a whole run with no folder among those named); a row that
/// differs is both, and a row held twice is invented once. The first failure
/// names the table, the counts and the first row of each kind. A schema that
/// is not the one this build makes is refused too. The file is opened
/// read-only.
pub fn verify(db: &Path, run_folders: &[&Path]) -> Result<Verified, OmError> {
    let mut want = Projection::default();
    for folder in run_folders {
        want.extend(project_folder(folder)?);
    }
    want.normalize();
    let conn = open_read_only(db)?;
    check_schema(&conn)?;
    let got = Projection::load(&conn, None)?;
    diff("run", &want.runs, &got.runs)?;
    diff("input", &want.inputs, &got.inputs)?;
    diff("turn", &want.turns, &got.turns)?;
    diff("model_call", &want.model_calls, &got.model_calls)?;
    diff("tool_call", &want.tool_calls, &got.tool_calls)?;
    diff("decision", &want.decisions, &got.decisions)?;
    diff(
        "decision_input",
        &want.decision_inputs,
        &got.decision_inputs,
    )?;
    Ok(Verified {
        runs: want.runs.len(),
        rows: want.row_count(),
    })
}

/// Compares two sorted lists of rows, the first free of duplicates.
fn diff<T: Ord + Debug>(table: &str, want: &[T], got: &[T]) -> Result<(), OmError> {
    let (mut i, mut j) = (0, 0);
    let (mut lost, mut invented) = (0usize, 0usize);
    let (mut first_lost, mut first_invented) = (None, None);
    while i < want.len() || j < got.len() {
        match (want.get(i), got.get(j)) {
            (Some(w), Some(g)) if w == g => {
                i += 1;
                j += 1;
            }
            (Some(w), Some(g)) if w < g => {
                lost += 1;
                first_lost.get_or_insert(w);
                i += 1;
            }
            (Some(_), Some(g)) => {
                invented += 1;
                first_invented.get_or_insert(g);
                j += 1;
            }
            (Some(w), None) => {
                lost += 1;
                first_lost.get_or_insert(w);
                i += 1;
            }
            (None, Some(g)) => {
                invented += 1;
                first_invented.get_or_insert(g);
                j += 1;
            }
            (None, None) => break,
        }
    }
    if lost == 0 && invented == 0 {
        return Ok(());
    }
    Err(refuse(
        "the file does not hold exactly the rows of the run folders",
        format!(
            "table={table}, lost={lost}, invented={invented}, first_lost={first_lost:?}, first_invented={first_invented:?}"
        ),
    ))
}
