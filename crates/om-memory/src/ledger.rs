//! Provenance: written in this repository (2026-12-29, finding MEM-1 of the
//! crate audit; the owner decided the change of the folder's format).
//!
//! The ledger: what the shard has to hold. It is the number of entries and the
//! sum of their entry digests modulo 2^256, in integers, beside the identity
//! record. An entry digest covers the content and the search terms stored for
//! it. The engine can drop or change entries without a word when
//! one of its files is damaged; what it then returns does not add up to this.
//! The ledger is a check against damage, not against a writer of the folder,
//! who can write a ledger too.
//!
//! The file: the magic, the format version (u32), the count (u64), the sum
//! (32 bytes) and the SHA-256 of all the bytes before it; integers big-endian.

// Without the `edge` feature the store that calls this file does not exist;
// the unit tests below still do, so it is checked in both builds.
#![cfg_attr(not(feature = "edge"), allow(dead_code))]

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
#[cfg(feature = "edge")]
use std::path::Path;

/// File name of the ledger, inside the directory given to `open`.
pub const LEDGER_FILE: &str = "om-memory.ledger";

/// File name of the ledger as it will be once the write under way is in the
/// shard. It is renamed to [`LEDGER_FILE`] then.
pub const NEXT_FILE: &str = "om-memory.ledger.next";

const MAGIC: &[u8; 16] = b"om-memory-ledger";
const VERSION: u32 = 1;

/// The length of a ledger file.
pub(crate) const LEDGER_BYTES: usize = 16 + 4 + 8 + 32 + 32;

/// A count of entries and the sum of their entry digests modulo 2^256.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Totals {
    pub(crate) count: u64,
    /// The sum, most significant byte first.
    sum: [u8; 32],
}

/// `a + b + carry` modulo 2^256, the numbers most significant byte first.
fn add(a: [u8; 32], b: [u8; 32], mut carry: u8) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in (0..32).rev() {
        let [high, low] = (u16::from(a[i]) + u16::from(b[i]) + u16::from(carry)).to_be_bytes();
        out[i] = low;
        carry = high;
    }
    out
}

/// What one entry adds to the sum: SHA-256 over its content digest and its
/// stored BM25 vector, as stored (how many indices, the indices, the values'
/// bits; integers big-endian). The vector cannot be made again from the
/// summary: two words may share a token id, and which count the engine keeps
/// then differs from one embedding to the next.
pub(crate) fn entry_digest(content: Digest32, indices: &[u32], values: &[f32]) -> Digest32 {
    let mut h = Sha256::new();
    h.update(b"om-memory-entry\0");
    h.update(content.0);
    h.update((indices.len() as u64).to_be_bytes());
    for index in indices {
        h.update(index.to_be_bytes());
    }
    for value in values {
        h.update(value.to_bits().to_be_bytes());
    }
    Digest32(h.finalize().into())
}

impl Totals {
    /// These totals with one entry more.
    #[must_use]
    pub(crate) fn with(self, content: Digest32) -> Totals {
        Totals {
            count: self.count.wrapping_add(1),
            sum: add(self.sum, content.0, 0),
        }
    }

    /// These totals with one entry less.
    #[must_use]
    pub(crate) fn without(self, content: Digest32) -> Totals {
        Totals {
            count: self.count.wrapping_sub(1),
            // Adding the two's complement subtracts.
            sum: add(self.sum, content.0.map(|b| !b), 1),
        }
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(LEDGER_BYTES);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_be_bytes());
        bytes.extend_from_slice(&self.count.to_be_bytes());
        bytes.extend_from_slice(&self.sum);
        let check: [u8; 32] = Sha256::digest(&bytes).into();
        bytes.extend_from_slice(&check);
        bytes
    }

    /// Reads the bytes of the ledger file `name`: exactly what `encode`
    /// writes, or a refusal. Another version is named before anything else
    /// about the file is judged, since its layout may differ.
    pub(crate) fn decode(bytes: &[u8], name: &str, site: &str) -> Result<Totals, OmError> {
        let bad = |what: String| {
            OmError::Refused(format!(
                "{site}: the ledger is not accepted: {what} (file={name})"
            ))
        };
        let rest = bytes
            .strip_prefix(MAGIC.as_slice())
            .ok_or_else(|| bad("it does not begin with the magic".to_string()))?;
        let Some((version, rest)) = rest.split_first_chunk::<4>() else {
            return Err(bad(format!("it is cut short (bytes={})", bytes.len())));
        };
        let version = u32::from_be_bytes(*version);
        if version != VERSION {
            return Err(bad(format!(
                "it is of another version (found={version}, expected={VERSION})"
            )));
        }
        if bytes.len() != LEDGER_BYTES {
            return Err(bad(format!(
                "it has the wrong length (bytes={}, expected={LEDGER_BYTES})",
                bytes.len()
            )));
        }
        let (body, check) = bytes.split_at(LEDGER_BYTES - 32);
        if Sha256::digest(body).as_slice() != check {
            return Err(bad("its check does not match its bytes".to_string()));
        }
        let cut = || bad("it is cut short".to_string());
        let (count, rest) = rest.split_first_chunk::<8>().ok_or_else(cut)?;
        let (sum, _) = rest.split_first_chunk::<32>().ok_or_else(cut)?;
        Ok(Totals {
            count: u64::from_be_bytes(*count),
            sum: *sum,
        })
    }
}

/// Writes `bytes` as `dir`/`name` for this account only: a temporary file,
/// synced, renamed, and the folder synced, so a stop leaves the old file or the
/// new one.
#[cfg(feature = "edge")]
pub(crate) fn replace(dir: &Path, name: &str, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = dir.join(format!("{name}.tmp"));
    // What a stop left; `new_own` takes a free name only.
    remove(&tmp)?;
    let mut file = om_private::new_own(&tmp)?;
    std::io::Write::write_all(&mut file, bytes)?;
    file.sync_all()?;
    crate::stop::point();
    rename(dir, &tmp, name)
}

/// Renames `from` to `dir`/`name` and syncs the folder.
#[cfg(feature = "edge")]
pub(crate) fn rename(dir: &Path, from: &Path, name: &str) -> std::io::Result<()> {
    let to = dir.join(name);
    std::fs::rename(from, &to)?;
    crate::stop::point();
    om_private::sync_parent(&to)
}

/// Removes the file at `path` if one is there.
#[cfg(feature = "edge")]
pub(crate) fn remove(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The ledger file `name` of `dir`; `Ok(None)` when there is none.
#[cfg(feature = "edge")]
pub(crate) fn read(dir: &Path, name: &str, site: &str) -> Result<Option<Totals>, OmError> {
    let path = dir.join(name);
    if let Err(e) = std::fs::symlink_metadata(&path) {
        if e.kind() == std::io::ErrorKind::NotFound {
            return Ok(None);
        }
    }
    let bytes = om_private::read_own(&path, LEDGER_BYTES).map_err(|e| {
        OmError::Refused(format!(
            "{site}: the ledger is not accepted: {e} (file={name})"
        ))
    })?;
    Totals::decode(&bytes, name, site).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(last: u8, rest: u8) -> Digest32 {
        let mut bytes = [rest; 32];
        bytes[31] = last;
        Digest32(bytes)
    }

    #[test]
    fn an_entry_digest_covers_the_content_and_every_bit_of_the_terms() {
        let content = Digest32([7; 32]);
        let base = entry_digest(content, &[1, 2], &[1.0, 2.0]);
        assert_eq!(base, entry_digest(content, &[1, 2], &[1.0, 2.0]));
        for other in [
            entry_digest(Digest32([8; 32]), &[1, 2], &[1.0, 2.0]),
            entry_digest(content, &[1, 3], &[1.0, 2.0]),
            entry_digest(
                content,
                &[1, 2],
                &[1.0, f32::from_bits(2.0f32.to_bits() ^ 1)],
            ),
            entry_digest(content, &[1], &[1.0, 2.0]),
            entry_digest(content, &[], &[]),
        ] {
            assert_ne!(base, other);
        }
    }

    #[test]
    fn the_sum_is_modulo_two_to_the_256_and_a_removal_undoes_an_addition() {
        let all_ones = Digest32([0xff; 32]);
        let one = d(1, 0);
        // (2^256 - 1) + 1 = 0.
        assert_eq!(Totals::default().with(all_ones).with(one).sum, [0; 32]);
        // The carry runs through every byte.
        assert_eq!(
            Totals::default().with(d(0xff, 0)).with(one).sum[30..],
            [1, 0]
        );
        let some = Totals::default().with(d(7, 0x90)).with(d(200, 0x81));
        for x in [all_ones, one, d(0, 0), d(0x80, 0x7f)] {
            assert_eq!(some.with(x).without(x), some);
        }
        assert_eq!(
            some.without(d(7, 0x90)).without(d(200, 0x81)),
            Totals::default()
        );
    }

    #[test]
    fn a_ledger_reads_back_and_no_changed_cut_or_longer_one_is_read() {
        let totals = Totals::default().with(d(3, 4)).with(d(5, 6));
        let bytes = totals.encode();
        assert_eq!(bytes.len(), LEDGER_BYTES);
        assert_eq!(Totals::decode(&bytes, "f", "t").unwrap(), totals);
        for at in 0..bytes.len() {
            for bit in 0..8 {
                let mut changed = bytes.clone();
                changed[at] ^= 1 << bit;
                assert!(Totals::decode(&changed, "f", "t").is_err(), "{at} {bit}");
            }
            assert!(Totals::decode(&bytes[..at], "f", "t").is_err(), "cut {at}");
        }
        let longer = [bytes.clone(), vec![0]].concat();
        assert!(Totals::decode(&longer, "f", "t").is_err());
    }

    #[test]
    fn a_ledger_of_another_version_is_named_so() {
        let mut bytes = Totals::default().encode();
        bytes[19] = 2;
        let err = Totals::decode(&bytes[..40], "f", "t").unwrap_err();
        assert!(matches!(&err, OmError::Refused(m) if m.contains("found=2, expected=1")));
    }
}
