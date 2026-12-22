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
//!   continues");
//! - a bucket that passes is merged into the target: a union, since atoms,
//!   trajectories and withdrawals are content-addressed. Where both sides
//!   hold one id with different bytes (a link whose belief changed, an atom
//!   re-placed), the higher version wins; equal versions with different bytes
//!   are a CONFLICT, named, and the target keeps its own.
//!
//! After the merge, every withdrawal the target holds is enforced in it, so a
//! copy that still held a withdrawn run's records loses them instead of
//! bringing them back.

use crate::bucket::{bucket_of, Summary, BUCKETS};
use crate::record::{Record, Table};
use crate::store::Store;
use crate::withdraw::enforce_withdrawals;
use om_ir::harness::Digest32;
use om_ir::OmError;
use std::collections::BTreeMap;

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

/// Reads and checks one bucket of `store`. Returns the records, or the reason
/// the bucket is refused. `expect` is the summary the bucket must match.
pub(crate) fn read_checked(
    store: &Store,
    table: Table,
    bucket: u8,
    expect: &Summary,
) -> Result<Result<Vec<Record>, String>, OmError> {
    let rows = store.bucket_rows(table, bucket)?;
    let mut recs = Vec::with_capacity(rows.len());
    let mut sum = Summary::EMPTY;
    for (key, body) in &rows {
        if bucket_of(key) != bucket {
            return Ok(Err(format!(
                "row {key} is stored in bucket {bucket}, not its own"
            )));
        }
        match Record::from_row(table, key, body) {
            Ok(r) => recs.push(r),
            Err(e) => return Ok(Err(format!("row {key}: {e}"))),
        }
        sum.add(body);
    }
    if sum != *expect {
        return Ok(Err(format!(
            "the bucket's rows do not match its summary (rows={}, summary_count={})",
            sum.count, expect.count
        )));
    }
    Ok(Ok(recs))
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
    for table in Table::ALL {
        let src = from.summaries(table)?;
        let dst = to.summaries(table)?;
        for b in 0..BUCKETS {
            let bucket = b as u8;
            if src[b] == dst[b] {
                rep.equal += 1;
                continue;
            }
            let incoming = match read_checked(from, table, bucket, &src[b])? {
                Ok(r) => r,
                Err(reason) => {
                    rep.refused.push(Refused {
                        table,
                        bucket,
                        reason: format!("source {}: {reason}", from.url()),
                    });
                    continue;
                }
            };
            // The target's own copy is checked too: a corrupt target bucket is
            // replaced by the source's, and the bad rows are named.
            let mut merged: BTreeMap<[u8; 32], Record> = BTreeMap::new();
            match read_checked(to, table, bucket, &dst[b])? {
                Ok(own) => {
                    for r in own {
                        merged.insert(r.id().0, r);
                    }
                }
                Err(reason) => rep.refused.push(Refused {
                    table,
                    bucket,
                    reason: format!(
                        "target {} (its copy is replaced by the source's): {reason}",
                        to.url()
                    ),
                }),
            }
            let mut written = 0usize;
            for r in incoming {
                let id = r.id();
                match merged.get(&id.0) {
                    None => {
                        merged.insert(id.0, r);
                        written += 1;
                    }
                    Some(have) if have.encode() == r.encode() => {}
                    Some(have) => {
                        let (vh, vr) = (version(have), version(&r));
                        if vr > vh {
                            merged.insert(id.0, r);
                            written += 1;
                        } else if vr == vh {
                            rep.conflicts.push(Conflict { table, id });
                        }
                    }
                }
            }
            let recs: Vec<Record> = merged.into_values().collect();
            let now = Summary::of(
                recs.iter()
                    .map(|r| r.encode())
                    .collect::<Vec<_>>()
                    .iter()
                    .map(|v| v.as_slice()),
            );
            if now != dst[b] {
                to.replace_bucket(table, bucket, &recs)?;
            }
            rep.merged += 1;
            rep.records_written += written;
        }
    }
    rep.withdrawn_removed = enforce_withdrawals(to)?;
    Ok(rep)
}
