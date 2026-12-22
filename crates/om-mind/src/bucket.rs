//! Buckets: how a table is cut so two copies of the mind can be compared, and
//! a clone checked, resumed and refused one piece at a time (§3.5.1 rule 2).
//!
//! Provenance: written in this repository (packet MIND-1, 2026-12-22; design
//! ONE_MIND.md §3.5.4). No source file is carried.
//!
//! A record's bucket is the first byte of its id, so a table has 256 buckets
//! and a new record changes exactly one. A bucket's [`Summary`] is its record
//! count and the sum, modulo 2^256, of the SHA-256 of each record's encoding.
//! The sum is order-free and updates in O(1) on insert and delete, so the
//! store keeps it in the same transaction as the records.
//!
//! What it detects and what it does not. Any change to one record's bytes, a
//! dropped or an added record, changes the summary unless the change is
//! crafted (a sum of hashes is not collision resistant against someone who
//! chooses the records). It detects corruption, not tampering; ONE_MIND.md
//! §3.5.4 names that hole.

use crate::canon::{sha256, Reader, Writer};
use crate::record::Table;
use om_ir::harness::Digest32;
use om_ir::OmError;

/// Buckets per table.
pub const BUCKETS: usize = 256;

/// The bucket a record id falls in.
pub fn bucket_of(id: &Digest32) -> u8 {
    id.0[0]
}

/// A bucket's count and its order-free sum of record hashes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Summary {
    pub count: u64,
    /// The sum of the record hashes as a 256-bit little-endian integer.
    pub sum: [u64; 4],
}

fn limbs(d: &Digest32) -> [u64; 4] {
    let mut out = [0u64; 4];
    for (i, limb) in out.iter_mut().enumerate() {
        let mut a = [0u8; 8];
        a.copy_from_slice(&d.0[i * 8..i * 8 + 8]);
        *limb = u64::from_le_bytes(a);
    }
    out
}

impl Summary {
    pub const EMPTY: Summary = Summary {
        count: 0,
        sum: [0; 4],
    };

    /// Adds one record's encoding.
    pub fn add(&mut self, encoding: &[u8]) {
        let h = limbs(&sha256(encoding));
        let mut carry = false;
        for (s, v) in self.sum.iter_mut().zip(h) {
            let (a, c1) = s.overflowing_add(v);
            let (b, c2) = a.overflowing_add(u64::from(carry));
            *s = b;
            carry = c1 || c2;
        }
        self.count = self.count.wrapping_add(1);
    }

    /// Removes one record's encoding.
    pub fn remove(&mut self, encoding: &[u8]) {
        let h = limbs(&sha256(encoding));
        let mut borrow = false;
        for (s, v) in self.sum.iter_mut().zip(h) {
            let (a, b1) = s.overflowing_sub(v);
            let (b, b2) = a.overflowing_sub(u64::from(borrow));
            *s = b;
            borrow = b1 || b2;
        }
        self.count = self.count.wrapping_sub(1);
    }

    /// The summary of a set of encodings.
    pub fn of<'a>(encodings: impl IntoIterator<Item = &'a [u8]>) -> Summary {
        let mut s = Summary::EMPTY;
        for e in encodings {
            s.add(e);
        }
        s
    }

    pub fn encode(&self, table: Table, bucket: u8) -> Vec<u8> {
        let mut w = Writer::new(b"OMBS", 1);
        w.u8(table.code());
        w.u8(bucket);
        w.u64(self.count);
        for l in self.sum {
            w.u64(l);
        }
        w.finish()
    }

    pub fn decode(bytes: &[u8], table: Table, bucket: u8) -> Result<Summary, OmError> {
        let mut r = Reader::open("bucket summary", bytes, b"OMBS", 1)?;
        let t = r.u8()?;
        let b = r.u8()?;
        if t != table.code() || b != bucket {
            return Err(OmError::Refused(format!(
                "om-mind bucket summary: stored under {} bucket {bucket} but names table code {t} \
                 bucket {b}",
                table.name()
            )));
        }
        let count = r.u64()?;
        let sum = [r.u64()?, r.u64()?, r.u64()?, r.u64()?];
        r.end()?;
        Ok(Summary { count, sum })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_summary_is_order_free_and_add_then_remove_is_identity() {
        let recs: Vec<Vec<u8>> = (0u8..50).map(|i| vec![i; 40]).collect();
        let fwd = Summary::of(recs.iter().map(|r| r.as_slice()));
        let rev = Summary::of(recs.iter().rev().map(|r| r.as_slice()));
        assert_eq!(fwd, rev);
        assert_eq!(fwd.count, 50);

        let mut s = fwd;
        s.remove(&recs[7]);
        assert_ne!(s, fwd);
        assert_eq!(
            s,
            Summary::of(
                recs.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != 7)
                    .map(|(_, r)| r.as_slice())
            )
        );
        s.add(&recs[7]);
        assert_eq!(s, fwd);

        let mut all = Summary::EMPTY;
        for r in &recs {
            all.add(r);
        }
        for r in &recs {
            all.remove(r);
        }
        assert_eq!(all, Summary::EMPTY);
    }

    #[test]
    fn one_changed_byte_changes_the_summary() {
        let a = vec![1u8; 64];
        let mut b = a.clone();
        b[10] ^= 1;
        assert_ne!(Summary::of([a.as_slice()]), Summary::of([b.as_slice()]));
    }

    #[test]
    fn a_summary_round_trips_and_refuses_another_bucket() {
        let s = Summary::of([b"x".as_slice(), b"y".as_slice()]);
        let e = s.encode(Table::Link, 9);
        assert_eq!(Summary::decode(&e, Table::Link, 9).unwrap(), s);
        assert!(Summary::decode(&e, Table::Link, 8).is_err());
        assert!(Summary::decode(&e, Table::Atom, 9).is_err());
    }
}
