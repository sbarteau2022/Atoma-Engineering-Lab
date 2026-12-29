//! Provenance: written in this repository (packet MEM-1, 2026-12-18). The
//! digest framing follows the harness's habit (a scheme string, a zero byte,
//! fixed-width fields; `om-harness::digest`) and nothing is carried from
//! another repository.
//!
//! Entries, ids and answers: the typed values of the public API. Nothing here
//! needs the engine, so the digests are tested without the `edge` feature.

// Without the `edge` feature the store that calls the rest of this file does not
// exist; the unit tests below still call it, so it is checked in both builds.
#![cfg_attr(not(feature = "edge"), allow(dead_code))]

use om_ir::digest::Digest32;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::fmt;

/// Hashed first in an entry's content digest; it names the scheme.
const ENTRY_SCHEME: &str = "om-memory-entry-v1";
/// Hashed first in an answer digest; it names the scheme.
const ANSWER_SCHEME: &str = "om-memory-answer-v1";

/// The longest summary [`Entry::new`] accepts, in bytes. A summary is a short
/// recollection, not a document (the R22 card: "a summary is committed"); the
/// bound keeps one entry from being a large WAL record and from meaning
/// anything to BM25's length normalization. It is a stated limit, not a
/// measured one.
pub const MAX_SUMMARY_BYTES: usize = 64 * 1024;

/// The most distinct sources an entry names: with 32 bytes each, twice the
/// bytes of the longest summary. A stated limit, not a measured one.
pub const MAX_SOURCES: usize = 4096;

fn sha256(bytes: &[u8]) -> Digest32 {
    Digest32(Sha256::digest(bytes).into())
}

/// The id of an entry: the first 16 bytes of its content digest. It is the
/// engine's point id (as a UUID) and the tie-break of a recall, compared as
/// bytes, smallest first.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EntryId(pub [u8; 16]);

impl fmt::Display for EntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for b in self.0 {
            write!(f, "{b:02x}")?;
        }
        Ok(())
    }
}

impl fmt::Debug for EntryId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "EntryId({self})")
    }
}

/// A summary and its provenance.
///
/// Built only by [`Entry::new`], which refuses an entry that could not be
/// traced: a zero receipt digest (the harness's "no receipt") or a zero source
/// digest. `sources` are kept sorted and without repeats, so the same set of
/// sources in another order is the same entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    summary: String,
    receipt: Digest32,
    sources: Vec<Digest32>,
}

impl Entry {
    /// An entry, or the reason it is refused.
    ///
    /// Refused: an empty or all-blank summary; a summary longer than
    /// [`MAX_SUMMARY_BYTES`]; a zero receipt digest; a zero source digest; more
    /// than [`MAX_SOURCES`] distinct sources. An
    /// entry with no sources is allowed (a summary of the run's own reasoning
    /// has none); it still needs its receipt.
    pub fn new(
        summary: impl Into<String>,
        receipt: Digest32,
        sources: Vec<Digest32>,
    ) -> Result<Entry, OmError> {
        let summary = summary.into();
        if summary.trim().is_empty() {
            return Err(OmError::Invalid(
                "om-memory entry: the summary is empty (bytes=0)".to_string(),
            ));
        }
        if summary.len() > MAX_SUMMARY_BYTES {
            return Err(OmError::Invalid(format!(
                "om-memory entry: the summary is longer than the limit (bytes={}, limit={MAX_SUMMARY_BYTES})",
                summary.len()
            )));
        }
        if receipt == Digest32::ZERO {
            return Err(OmError::Invalid(
                "om-memory entry: no receipt digest; an entry is admitted by a receipt only (receipt=zero)"
                    .to_string(),
            ));
        }
        if sources.contains(&Digest32::ZERO) {
            return Err(OmError::Invalid(
                "om-memory entry: a source digest is zero (source=zero)".to_string(),
            ));
        }
        let mut sources = sources;
        sources.sort();
        sources.dedup();
        if sources.len() > MAX_SOURCES {
            return Err(OmError::Invalid(format!(
                "om-memory entry: more sources than the limit (sources={}, limit={MAX_SOURCES})",
                sources.len()
            )));
        }
        Ok(Entry {
            summary,
            receipt,
            sources,
        })
    }

    /// The summary text, as committed.
    pub fn summary(&self) -> &str {
        &self.summary
    }

    /// The digest of the receipt that admitted the entry.
    pub fn receipt(&self) -> Digest32 {
        self.receipt
    }

    /// The digests of the sources the summary covers, sorted, no repeats.
    pub fn sources(&self) -> &[Digest32] {
        &self.sources
    }

    /// SHA-256 of the summary's bytes, nothing added. The store keeps it beside
    /// the text and checks it on every recall.
    pub fn text_digest(&self) -> Digest32 {
        sha256(self.summary.as_bytes())
    }

    /// The content digest, scheme `om-memory-entry-v1`: SHA-256 of the scheme
    /// string, one 0x00 byte, the summary length as u64 big-endian and the
    /// summary bytes, the receipt digest, the source count as u64 big-endian
    /// and each source digest in order. Two entries are the same entry exactly
    /// when this is equal.
    pub fn content_digest(&self) -> Digest32 {
        let mut hasher = Sha256::new();
        hasher.update(ENTRY_SCHEME.as_bytes());
        hasher.update([0u8]);
        hasher.update((self.summary.len() as u64).to_be_bytes());
        hasher.update(self.summary.as_bytes());
        hasher.update(self.receipt.0);
        hasher.update((self.sources.len() as u64).to_be_bytes());
        for source in &self.sources {
            hasher.update(source.0);
        }
        Digest32(hasher.finalize().into())
    }

    /// The id: the first 16 bytes of [`Entry::content_digest`].
    pub fn id(&self) -> EntryId {
        let digest = self.content_digest();
        let mut id = [0u8; 16];
        id.copy_from_slice(&digest.0[..16]);
        EntryId(id)
    }
}

/// What [`crate::Memory::commit`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Committed {
    /// The entry's id.
    pub id: EntryId,
    /// True when the entry was already stored (and read back intact), so
    /// nothing was written. False when this call stored it.
    pub already_present: bool,
}

/// One recalled entry.
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    /// The entry's id.
    pub id: EntryId,
    /// The entry, rebuilt from the store and checked: text digest and id both
    /// agree with the stored bytes.
    pub entry: Entry,
    /// The engine's BM25 score (`f32`). Informational: not in the answer
    /// digest, because it is a float the engine computed.
    pub score: f32,
}

/// The answer to one recall: hits in order, and the digest of that order.
#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    hits: Vec<Hit>,
    digest: Digest32,
}

impl Answer {
    /// An answer over `hits`, already in recall order.
    pub(crate) fn new(hits: Vec<Hit>) -> Answer {
        let digest = answer_digest(&hits);
        Answer { hits, digest }
    }

    /// The hits: best first, ties by id ascending.
    pub fn hits(&self) -> &[Hit] {
        &self.hits
    }

    /// The answer digest, scheme `om-memory-answer-v1`: SHA-256 of the scheme
    /// string, one 0x00 byte, the hit count as u64 big-endian, then for each
    /// hit in order its id (16 bytes) and its text digest (32 bytes). No score,
    /// no query, no `k`: the digest names what came back, in what order. A
    /// caller keeps it in a receipt and replay compares against it.
    pub fn digest(&self) -> Digest32 {
        self.digest
    }
}

fn answer_digest(hits: &[Hit]) -> Digest32 {
    let mut hasher = Sha256::new();
    hasher.update(ANSWER_SCHEME.as_bytes());
    hasher.update([0u8]);
    hasher.update((hits.len() as u64).to_be_bytes());
    for hit in hits {
        hasher.update(hit.id.0);
        hasher.update(hit.entry.text_digest().0);
    }
    Digest32(hasher.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u8) -> Digest32 {
        Digest32([n; 32])
    }

    #[test]
    fn an_entry_with_no_receipt_digest_is_refused() {
        let err = Entry::new("a summary", Digest32::ZERO, vec![d(1)]).unwrap_err();
        assert!(matches!(&err, OmError::Invalid(m) if m.contains("no receipt digest")));
    }

    #[test]
    fn a_zero_source_digest_an_empty_or_a_long_summary_is_refused() {
        assert!(Entry::new("a summary", d(1), vec![d(2), Digest32::ZERO]).is_err());
        assert!(Entry::new("  \n", d(1), vec![]).is_err());
        assert!(Entry::new("x".repeat(MAX_SUMMARY_BYTES + 1), d(1), vec![]).is_err());
        assert!(Entry::new("x".repeat(MAX_SUMMARY_BYTES), d(1), vec![]).is_ok());
    }

    #[test]
    fn more_sources_than_the_limit_are_refused_and_repeats_do_not_count() {
        let source = |i: usize| {
            let mut b = [1u8; 32];
            b[..8].copy_from_slice(&(i as u64).to_be_bytes());
            Digest32(b)
        };
        let most: Vec<_> = (0..MAX_SOURCES).map(source).collect();
        let twice = [most.clone(), most.clone()].concat();
        assert!(Entry::new("a summary", d(1), twice).is_ok());
        let over: Vec<_> = (0..=MAX_SOURCES).map(source).collect();
        let err = Entry::new("a summary", d(1), over).unwrap_err();
        assert!(matches!(&err, OmError::Invalid(m) if m.contains("sources=4097")));
    }

    #[test]
    fn the_same_entry_has_one_id_whatever_the_order_of_its_sources() {
        let a = Entry::new("same text", d(1), vec![d(3), d(2), d(3)]).unwrap();
        let b = Entry::new("same text", d(1), vec![d(2), d(3)]).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.id(), b.id());
        assert_eq!(a.sources(), &[d(2), d(3)]);
    }

    #[test]
    fn any_change_to_text_receipt_or_sources_changes_the_id() {
        let base = Entry::new("same text", d(1), vec![d(2)]).unwrap();
        assert_ne!(
            base.id(),
            Entry::new("same text.", d(1), vec![d(2)]).unwrap().id()
        );
        assert_ne!(
            base.id(),
            Entry::new("same text", d(9), vec![d(2)]).unwrap().id()
        );
        assert_ne!(
            base.id(),
            Entry::new("same text", d(1), vec![d(2), d(4)])
                .unwrap()
                .id()
        );
        assert_ne!(
            base.id(),
            Entry::new("same text", d(1), vec![]).unwrap().id()
        );
    }

    #[test]
    fn the_text_digest_is_the_sha256_of_the_bytes() {
        let e = Entry::new("abc", d(1), vec![]).unwrap();
        // SHA-256("abc"), the standard test vector.
        assert_eq!(
            e.text_digest().to_string(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn the_answer_digest_names_the_order() {
        let a = Entry::new("first", d(1), vec![]).unwrap();
        let b = Entry::new("second", d(1), vec![]).unwrap();
        let hit = |e: &Entry, s: f32| Hit {
            id: e.id(),
            entry: e.clone(),
            score: s,
        };
        let ab = Answer::new(vec![hit(&a, 2.0), hit(&b, 1.0)]);
        let ba = Answer::new(vec![hit(&b, 2.0), hit(&a, 1.0)]);
        assert_ne!(ab.digest(), ba.digest());
        // The score is not in the digest.
        let ab_other_scores = Answer::new(vec![hit(&a, 9.5), hit(&b, 0.25)]);
        assert_eq!(ab.digest(), ab_other_scores.digest());
        // An empty answer has a digest of its own.
        assert_ne!(Answer::new(vec![]).digest(), ab.digest());
    }
}
