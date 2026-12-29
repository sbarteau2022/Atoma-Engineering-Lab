//! Sync between two copies of the mind, one bucket at a time: the clone at
//! start-up (home to local) and the write-behind (local to home), §3.5.1
//! rule 2.
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). No source file is carried. Built only with the
//! `surreal` feature.
//!
//! For each table and each of its 256 buckets:
//! - equal summaries on both sides: skipped (this is what makes a stopped
//!   sync resume, and an unchanged mind cheap);
//! - otherwise the source bucket is read and every row checked (decode, the
//!   key is the id recomputed from the bytes, the id falls in this bucket) and
//!   the count and sum recomputed and compared with the source's summary. A
//!   bucket that fails is REFUSED by name and the target's copy is left as it
//!   was; the sync goes on (rule 2: "refused block by block while the run
//!   continues"). A target bucket that fails is named too: its good rows are
//!   kept, the source's are added, and a damaged row the source does not hold
//!   is named and removed, except a withdrawal, which stays;
//! - a bucket that passes is merged into the target: a union, since atoms,
//!   trajectories and withdrawals are content-addressed. Where both sides
//!   hold one id with different bytes (a link whose belief changed, an atom
//!   re-placed), the higher version wins; equal versions with different bytes
//!   are a CONFLICT, named, and the target keeps its own unless its bucket
//!   fails its checks.
//!
//! After the merge, every withdrawal the target holds is enforced in it, so a
//! copy that still held a withdrawn run's records loses them instead of
//! bringing them back.

use crate::bucket::{bucket_of, Summary, BUCKETS};
use crate::record::{Record, Table};
use crate::store::{moved, summary_of, unhex, Row, Store, TRIES};
use crate::withdraw::enforce_withdrawals;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// A bucket that was not merged, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub table: Table,
    pub bucket: u8,
    pub reason: String,
}

/// Two copies holding one id with different bytes and the same version.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    pub table: Table,
    pub id: Digest32,
}

/// What a sync did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SyncReport {
    /// Buckets skipped because both sides already agreed.
    pub equal: usize,
    /// Buckets read from the source and merged into the target.
    pub merged: usize,
    /// Records the target gained or had replaced.
    pub records_written: usize,
    pub refused: Vec<Refused>,
    pub conflicts: Vec<Conflict>,
    /// Records the target lost to withdrawals after the merge.
    pub withdrawn_removed: usize,
}

/// One bucket, checked row by row and against its summary.
pub(crate) struct Checked {
    /// The rows that decode, are stored under their own id and in their own
    /// bucket.
    pub(crate) good: Vec<Record>,
    /// Why the bucket is refused; none when every row is good and the summary
    /// matches them.
    pub(crate) fault: Option<String>,
    /// The keys of the rows that are not good.
    pub(crate) bad: Vec<String>,
}

pub(crate) fn check(table: Table, bucket: u8, rows: &[Row], stored: Option<&[u8]>) -> Checked {
    let mut good = Vec::with_capacity(rows.len());
    let mut bad = Vec::new();
    let mut fault = None;
    let mut sum = Summary::EMPTY;
    for (key, body) in rows {
        sum.add(body);
        let read = unhex(key).and_then(|id| {
            if bucket_of(&id) != bucket {
                return Err(OmError::Refused(format!(
                    "row {key} is stored in bucket {bucket}, not its own"
                )));
            }
            Record::from_row(table, &id, body)
        });
        match read {
            Ok(r) => good.push(r),
            Err(e) => {
                bad.push(key.clone());
                fault.get_or_insert_with(|| format!("row {key}: {e}"));
            }
        }
    }
    if fault.is_none() {
        fault = match summary_of(stored, table, bucket) {
            Err(e) => Some(format!("its summary is damaged: {e}")),
            Ok(expect) if expect != sum => Some(format!(
                "the bucket's rows do not match its summary (rows={}, summary_count={})",
                sum.count, expect.count
            )),
            Ok(_) => None,
        };
    }
    Checked { good, fault, bad }
}

fn version(r: &Record) -> u64 {
    match r {
        Record::Atom(a) => u64::from(a.address.version),
        Record::Link(l) => l.version,
        // Every field is identity: two different encodings cannot share an id.
        Record::Trajectory(_) | Record::Withdrawal(_) => 0,
    }
}

/// Merges `from` into `to`, bucket by bucket, then enforces withdrawals in
/// `to`. Errors only when a store cannot be read or written; a bad bucket is
/// a [`Refused`] entry, not an error.
pub fn sync(from: &Store, to: &Store) -> Result<SyncReport, OmError> {
    let mut rep = SyncReport::default();
    sync_into(from, to, None, None, &mut rep)?;
    Ok(rep)
}

/// [`sync`], added to `rep`. With `only`, those buckets are read though both
/// summaries agree (rows damaged under an unchanged summary), and no other.
/// The payloads its withdrawals remove are noted in the mind at `erase`.
pub(crate) fn sync_into(
    from: &Store,
    to: &Store,
    only: Option<&BTreeSet<(Table, u8)>>,
    erase: Option<&Path>,
    rep: &mut SyncReport,
) -> Result<(), OmError> {
    for table in Table::ALL {
        let src = from.stored_summaries(table)?;
        let dst = to.stored_summaries(table)?;
        for b in 0..BUCKETS {
            let bucket = b as u8;
            if only.is_some_and(|o| !o.contains(&(table, bucket))) {
                continue;
            }
            if only.is_none() && src[b] == dst[b] {
                rep.equal += 1;
                continue;
            }
            let rows = from.bucket_rows(table, bucket)?;
            let mut incoming = check(table, bucket, &rows, src[b].as_deref());
            // A writer may have moved the bucket between the two reads. Under
            // a summary that has not moved, what was read is damaged.
            let mut read = src[b].clone();
            for _ in 1..TRIES {
                if incoming.fault.is_none() {
                    break;
                }
                let now = from.stored_summaries(table)?.swap_remove(b);
                if now == read {
                    break;
                }
                let rows = from.bucket_rows(table, bucket)?;
                incoming = check(table, bucket, &rows, now.as_deref());
                read = now;
            }
            if let Some(reason) = incoming.fault {
                rep.refused.push(Refused {
                    table,
                    bucket,
                    reason: format!("source {}: {reason}", from.url()),
                });
                continue;
            }
            merge(to, table, bucket, incoming.good, rep)?;
        }
    }
    rep.withdrawn_removed += enforce_withdrawals(to, erase)?;
    Ok(())
}

/// Merges the checked records of one source bucket into `to`, working the
/// bucket out again when another writer moves it meanwhile.
fn merge(
    to: &Store,
    table: Table,
    bucket: u8,
    incoming: Vec<Record>,
    rep: &mut SyncReport,
) -> Result<(), OmError> {
    let mut attempt = 0;
    loop {
        attempt += 1;
        let stored = to.stored_summaries(table)?;
        let stored = stored[usize::from(bucket)].as_deref();
        let own = check(table, bucket, &to.bucket_rows(table, bucket)?, stored);
        let mut merged: BTreeMap<[u8; 32], Record> =
            own.good.into_iter().map(|r| (r.id().0, r)).collect();
        let mut taken = Vec::new();
        let mut conflicts = Vec::new();
        for r in &incoming {
            let id = r.id();
            match merged.get(&id.0) {
                Some(have) if have.encode() == r.encode() => continue,
                Some(have) if version(r) < version(have) => continue,
                // Different bytes at one version are a conflict. The target
                // keeps its own, unless its bucket fails its check: then the
                // source's row, which passed one, takes its place.
                Some(have) if version(r) == version(have) => {
                    conflicts.push(Conflict { table, id });
                    if own.fault.is_none() {
                        continue;
                    }
                }
                _ => {}
            }
            merged.insert(id.0, r.clone());
            taken.push(r.clone());
        }
        // A damaged withdrawal the source cannot replace stays where it is:
        // it is the only sign left that a run was withdrawn.
        let lost: Vec<&String> = own
            .bad
            .iter()
            .filter(|k| !merged.keys().any(|id| Digest32(*id).to_string() == **k))
            .collect();
        // Rows only the target holds: whole, but their bucket's summary no
        // longer says they are what was written.
        let unchecked = merged
            .keys()
            .filter(|id| !incoming.iter().any(|r| r.id().0 == **id))
            .count();
        let written = taken.len();
        let done = if table == Table::Withdrawal && !lost.is_empty() {
            to.apply(&taken, &[])
        } else {
            let recs: Vec<Record> = merged.into_values().collect();
            let bodies: Vec<Vec<u8>> = recs.iter().map(Record::encode).collect();
            let now = Summary::of(bodies.iter().map(Vec::as_slice));
            if own.fault.is_none() && summary_of(stored, table, bucket)? == now {
                Ok(())
            } else {
                to.replace_bucket(table, bucket, &recs, stored)
            }
        };
        match done {
            Err(e) if moved(&e) && attempt < TRIES => continue,
            done => done?,
        }
        if let Some(reason) = own.fault {
            let lost: Vec<&str> = lost.iter().map(|k| k.as_str()).collect();
            rep.refused.push(Refused {
                table,
                bucket,
                reason: format!(
                    "target {} (its good rows are kept and the source's added; rows neither holds \
                     whole: {}; rows only it holds, kept unchecked: {unchecked}): {reason}",
                    to.url(),
                    if lost.is_empty() {
                        "none".to_string()
                    } else {
                        lost.join(" ")
                    }
                ),
            });
        }
        rep.conflicts.extend(conflicts);
        rep.merged += 1;
        rep.records_written += written;
        return Ok(());
    }
}
