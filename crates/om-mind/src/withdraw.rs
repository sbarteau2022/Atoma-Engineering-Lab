//! Withdrawal by provenance: removing exactly what one run put in the mind.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4, PH-4's accept line "withdrawal by provenance removes
//! exactly that run's atoms"). No source file is carried. Built only with the
//! `surreal` feature.
//!
//! A withdrawal of run R deletes R's atoms, R's trajectories, the links R
//! made and every link that touches one of R's atoms, and writes the
//! withdrawal record, all in one transaction. The withdrawal record syncs
//! like any other, and it is enforced after every sync, so a copy that still
//! holds R's records loses them at its next sync.
//!
//! The payload files are not in that transaction. Before it, the payloads of
//! the atoms it removes are noted in `DIR/erase` and synced; after it, each
//! one no served atom names is removed, and then the note. While an atom
//! bucket is refused nothing is removed and the note stays. A process that
//! stops between the two finishes at the next open; one that stops before the
//! transaction leaves atoms that still name their payloads, so nothing goes.

use crate::blob::Blobs;
use crate::record::{Atom, Record, Table, Withdrawal};
use crate::store::{unhex, Store};
use crate::view::MindView;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;
use std::fs;
use std::io::{ErrorKind, Write};
use std::path::Path;

/// The note of payloads to erase, in the mind's directory: one digest a line.
const ERASE: &str = "erase";

/// What a withdrawal of one run removes from a store.
struct Removal {
    /// The rows, as `(table, id)`.
    rows: Vec<(Table, Digest32)>,
    /// The payloads of the atoms among them.
    payloads: Vec<Digest32>,
}

fn rows_to_remove(store: &Store, run: &Digest32) -> Result<Removal, OmError> {
    let mut out: BTreeSet<(Table, [u8; 32])> = BTreeSet::new();
    let atoms = store.rows_of_run(Table::Atom, run)?;
    let atom_ids: Vec<Digest32> = atoms.iter().map(|(k, _)| *k).collect();
    let mut payloads = Vec::new();
    for (k, body) in &atoms {
        out.insert((Table::Atom, k.0));
        // A damaged row no longer says which payload was its own.
        if let Ok(a) = Atom::decode(body) {
            payloads.push(a.payload);
        }
    }
    for (k, _) in store.rows_of_run(Table::Trajectory, run)? {
        out.insert((Table::Trajectory, k.0));
    }
    for (k, _) in store.rows_of_run(Table::Link, run)? {
        out.insert((Table::Link, k.0));
    }
    for (k, _) in store.links_touching(&atom_ids)? {
        out.insert((Table::Link, k.0));
    }
    let rows = out.into_iter().map(|(t, k)| (t, Digest32(k))).collect();
    Ok(Removal { rows, payloads })
}

/// Withdraws `w.run` from `store`, the local copy of the mind at `dir`.
/// Returns how many records were removed. The payload files go when the mind
/// next finishes its erasures.
pub fn withdraw(store: &Store, w: &Withdrawal, dir: &Path) -> Result<usize, OmError> {
    w.check()?;
    let Removal {
        rows: gone,
        payloads,
    } = rows_to_remove(store, &w.run)?;
    note(dir, &payloads)?;
    store.apply(&[Record::Withdrawal(*w)], &gone)?;
    Ok(gone.len())
}

/// Applies every withdrawal `store` holds to it, noting the payloads in the
/// mind at `erase` when `store` is its local copy. A damaged withdrawal still
/// names its run in the row's `run` column. Returns how many records it
/// removed (zero when the store is already clean).
pub(crate) fn enforce_withdrawals(store: &Store, erase: Option<&Path>) -> Result<usize, OmError> {
    let mut runs: BTreeSet<[u8; 32]> = BTreeSet::new();
    for (key, body, run) in store.withdrawal_rows()? {
        let read = unhex(&key).and_then(|id| Record::from_row(Table::Withdrawal, &id, &body));
        match read {
            Ok(Record::Withdrawal(w)) => runs.insert(w.run.0),
            _ => unhex(&run).is_ok_and(|r| runs.insert(r.0)),
        };
    }
    let mut removed = 0usize;
    for run in runs {
        let Removal {
            rows: gone,
            payloads,
        } = rows_to_remove(store, &Digest32(run))?;
        if !gone.is_empty() {
            removed += gone.len();
            if let Some(dir) = erase {
                note(dir, &payloads)?;
            }
            store.apply(&[], &gone)?;
        }
    }
    Ok(removed)
}

fn io(path: &Path, e: std::io::Error) -> OmError {
    OmError::Refused(format!("om-mind erase: {e} (path={})", path.display()))
}

/// The payloads noted and not yet erased.
fn noted(dir: &Path) -> Result<BTreeSet<[u8; 32]>, OmError> {
    let path = dir.join(ERASE);
    let text = match fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
        Err(e) => return Err(io(&path, e)),
    };
    // A line that cannot be read is a payload that would stay without a word.
    text.lines()
        .enumerate()
        .map(|(i, l)| {
            unhex(l).map(|d| d.0).map_err(|_| {
                OmError::Refused(format!(
                    "om-mind erase: line {} of the note is not a payload digest, so nothing is \
                     erased (path={})",
                    i + 1,
                    path.display()
                ))
            })
        })
        .collect()
}

/// Adds `payloads` to the note, whole or not at all, and on disk on return.
fn note(dir: &Path, payloads: &[Digest32]) -> Result<(), OmError> {
    if payloads.is_empty() {
        return Ok(());
    }
    let mut all = noted(dir)?;
    all.extend(payloads.iter().map(|d| d.0));
    let text: String = all.iter().map(|d| format!("{}\n", Digest32(*d))).collect();
    let tmp = dir.join(".erase.tmp");
    let mut f = fs::File::create(&tmp).map_err(|e| io(&tmp, e))?;
    f.write_all(text.as_bytes()).map_err(|e| io(&tmp, e))?;
    f.sync_all().map_err(|e| io(&tmp, e))?;
    let path = dir.join(ERASE);
    fs::rename(&tmp, &path).map_err(|e| io(&path, e))?;
    om_private::sync_parent(&path).map_err(|e| io(&path, e))
}

/// Removes every noted payload that no atom of `view` names, then the note.
/// Does neither while an atom bucket is refused.
pub(crate) fn finish_erasures(
    dir: &Path,
    blobs: &Blobs,
    refused: &BTreeSet<(Table, u8)>,
    view: &MindView,
) -> Result<(), OmError> {
    let mut gone = noted(dir)?;
    if refused.iter().any(|(t, _)| *t == Table::Atom) {
        return Ok(());
    }
    for (_, a) in view.atoms() {
        gone.remove(&a.payload.0);
    }
    for d in &gone {
        blobs.remove(&Digest32(*d))?;
    }
    let path = dir.join(ERASE);
    match fs::remove_file(&path) {
        Err(e) if e.kind() != ErrorKind::NotFound => Err(io(&path, e)),
        _ => Ok(()),
    }
}
