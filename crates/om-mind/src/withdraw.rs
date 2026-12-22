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
//! like any other, and [`enforce_withdrawals`] runs after every sync, so a
//! copy that still holds R's records loses them at its next sync.

use crate::record::{Record, Table, Withdrawal};
use crate::store::Store;
use om_ir::harness::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;

/// The rows a withdrawal of `run` removes from `store`, as `(table, id)`.
pub(crate) fn rows_to_remove(
    store: &Store,
    run: &Digest32,
) -> Result<Vec<(Table, Digest32)>, OmError> {
    let mut out: BTreeSet<(Table, [u8; 32])> = BTreeSet::new();
    let atoms = store.rows_of_run(Table::Atom, run)?;
    let atom_ids: Vec<Digest32> = atoms.iter().map(|(k, _)| *k).collect();
    for (k, _) in &atoms {
        out.insert((Table::Atom, k.0));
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
    Ok(out.into_iter().map(|(t, k)| (t, Digest32(k))).collect())
}

/// Withdraws `w.run` from `store`. Returns how many records were removed.
pub fn withdraw(store: &Store, w: &Withdrawal) -> Result<usize, OmError> {
    w.check()?;
    let gone = rows_to_remove(store, &w.run)?;
    store.apply(&[Record::Withdrawal(*w)], &gone)?;
    Ok(gone.len())
}

/// Applies every withdrawal `store` holds to it. Returns how many records it
/// removed (zero when the store is already clean).
pub fn enforce_withdrawals(store: &Store) -> Result<usize, OmError> {
    let mut runs: BTreeSet<[u8; 32]> = BTreeSet::new();
    let sums = store.summaries(Table::Withdrawal)?;
    for (b, s) in sums.iter().enumerate() {
        if s.count == 0 {
            continue;
        }
        for (_, body) in store.bucket_rows(Table::Withdrawal, b as u8)? {
            runs.insert(Withdrawal::decode(&body)?.run.0);
        }
    }
    let mut removed = 0usize;
    for run in runs {
        let gone = rows_to_remove(store, &Digest32(run))?;
        if !gone.is_empty() {
            removed += gone.len();
            store.apply(&[], &gone)?;
        }
    }
    Ok(removed)
}
