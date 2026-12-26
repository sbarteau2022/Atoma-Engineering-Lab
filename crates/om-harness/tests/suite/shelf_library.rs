//! A research library held in memory: the second implementation of
//! [`LibraryPort`] (packet LIB-PORT), for the tests of the loop.
//!
//! Provenance: written in this repository (2026-12-21, packet LIB-PORT; the
//! hosted library it stands beside is `om-hosted`, R22 card
//! `evidence/review/harness-r22.txt` section 11, A-1), moved here from
//! `src/agent/library.rs` on 2026-12-25, since no shipped program used it
//! (crate audit HAR-7). No source file is carried.
//!
//! [`ShelfLibrary`] is a library, not a recording of one: it holds the
//! entries it is given, each held to the bounds a library answer's hits are
//! held to, and answers a query by ranking them itself. It is the proof
//! that the loop's half of the port does not depend on the hosted wire.
//!
//! # The ranking (all of it)
//!
//! A text's words are its maximal runs of alphanumeric characters, lower
//! cased. An entry's score for a query is the number of distinct words of
//! the query that are words of the entry's text. Entries with a score of 0
//! are not hits. Hits are ordered by score, highest first, and entries of
//! one score in the order they were added. This is a word match and is not
//! presented as BM25; the hosted library ranks on its server.
//!
//! # The reply digest
//!
//! There is no wire, so the answer's `raw` is SHA-256 of
//! `"om-harness-shelf-reply-v1" 0x00 query_len:u32 query k:u32 n:u32
//! index:u32*`: the query, the bound and the positions of the entries
//! answered, in order.

use om_harness::agent::{LibraryError, LibraryPort};
use om_harness::ir::harness_loop::{LibraryAnswer, LibraryFault, LibraryItem, MAX_LIBRARY_HITS};
use om_harness::sha256;
use om_ir::digest::Digest32;
use om_ir::OmError;
use std::collections::BTreeSet;

const IDENTITY_SCHEME: &[u8] = b"om-harness-shelf-library-v1";
const REPLY_SCHEME: &[u8] = b"om-harness-shelf-reply-v1";

/// A library in memory. See the module docs.
#[derive(Clone, Debug)]
pub struct ShelfLibrary {
    name: Vec<u8>,
    entries: Vec<(LibraryItem, BTreeSet<String>)>,
}

fn words(text: &[u8]) -> BTreeSet<String> {
    String::from_utf8_lossy(text)
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

impl ShelfLibrary {
    /// An empty library called `name` (1 to 64 bytes of `[A-Za-z0-9_-]`).
    pub fn new(name: &str) -> Result<ShelfLibrary, OmError> {
        if name.is_empty()
            || name.len() > 64
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(OmError::Invalid(format!(
                "harness.library: a shelf library's name is 1 to 64 bytes of [A-Za-z0-9_-] (bytes={})",
                name.len()
            )));
        }
        Ok(ShelfLibrary {
            name: name.as_bytes().to_vec(),
            entries: Vec::new(),
        })
    }

    /// Adds an entry. It is held to the bounds of a library answer's hit
    /// (the answer's own encoding checks it), and refused, naming the
    /// field, outside them.
    pub fn add(&mut self, item: LibraryItem) -> Result<(), OmError> {
        LibraryAnswer {
            library: self.identity(),
            raw: Digest32::ZERO,
            hits: vec![item.clone()],
        }
        .encode()?;
        let w = words(&item.text);
        self.entries.push((item, w));
        Ok(())
    }

    /// How many entries it holds.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl LibraryPort for ShelfLibrary {
    fn identity(&self) -> Digest32 {
        let mut b = Vec::new();
        b.extend_from_slice(IDENTITY_SCHEME);
        b.push(0);
        b.extend_from_slice(&self.name);
        sha256(&b)
    }

    fn query(&mut self, query: &[u8], k: u32) -> Result<LibraryAnswer, LibraryError> {
        if k == 0 || k > MAX_LIBRARY_HITS {
            return Err(LibraryError::new(
                LibraryFault::NotAsked,
                format!("a shelf library answers 1 to {MAX_LIBRARY_HITS} hits (k={k})"),
            ));
        }
        let asked = words(query);
        let mut scored: Vec<(usize, usize)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(at, (_, w))| (asked.intersection(w).count(), at))
            .filter(|(score, _)| *score > 0)
            .collect();
        // Highest score first; a stable sort keeps the order of adding
        // among entries of one score.
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored.truncate(k as usize);
        let mut raw = Vec::new();
        raw.extend_from_slice(REPLY_SCHEME);
        raw.push(0);
        raw.extend_from_slice(&(query.len() as u32).to_le_bytes());
        raw.extend_from_slice(query);
        raw.extend_from_slice(&k.to_le_bytes());
        raw.extend_from_slice(&(scored.len() as u32).to_le_bytes());
        for (_, at) in &scored {
            raw.extend_from_slice(&(*at as u32).to_le_bytes());
        }
        Ok(LibraryAnswer {
            library: self.identity(),
            raw: sha256(&raw),
            hits: scored
                .into_iter()
                .map(|(_, at)| self.entries[at].0.clone())
                .collect(),
        })
    }
}

mod tests {
    use super::*;

    fn item(source: &str, text: &str) -> LibraryItem {
        LibraryItem {
            source: source.as_bytes().to_vec(),
            date_read: b"2026-12-20".to_vec(),
            receipt: Digest32([7; 32]),
            text: text.as_bytes().to_vec(),
        }
    }

    fn shelf() -> ShelfLibrary {
        let mut s = ShelfLibrary::new("shelf").unwrap();
        s.add(item("https://a.example/1", "Sparse vectors rank by BM25."))
            .unwrap();
        s.add(item("https://a.example/2", "Dense vectors need a model."))
            .unwrap();
        s.add(item(
            "https://a.example/3",
            "BM25 needs no model: sparse vectors, IDF on the server.",
        ))
        .unwrap();
        s.add(item("https://a.example/4", "An unrelated note on TLS."))
            .unwrap();
        s
    }

    fn sources(a: &LibraryAnswer) -> Vec<String> {
        a.hits
            .iter()
            .map(|h| String::from_utf8(h.source.clone()).unwrap())
            .collect()
    }

    #[test]
    fn hits_are_ranked_by_matched_words_then_by_order_added() {
        let mut s = shelf();
        // "sparse" and "bm25" match 1 and 3 (two words each), "model"
        // matches 2 and 3: 3 has three, 1 has two, 2 has one.
        let a = s.query(b"sparse BM25 model?", 8).unwrap();
        assert_eq!(
            sources(&a),
            [
                "https://a.example/3",
                "https://a.example/1",
                "https://a.example/2"
            ]
        );
        assert_eq!(a.library, s.identity());
        // Equal scores keep the order of adding; a word is matched whole
        // and without regard to case.
        let a = s.query(b"VECTORS", 8).unwrap();
        assert_eq!(
            sources(&a),
            [
                "https://a.example/1",
                "https://a.example/2",
                "https://a.example/3"
            ]
        );
        assert!(s.query(b"vector", 8).unwrap().hits.is_empty());
        // A word counted once however often the query says it.
        let a = s.query(b"model model model sparse", 8).unwrap();
        assert_eq!(sources(&a)[0], "https://a.example/3");
        assert_eq!(a.hits.len(), 3);
    }

    #[test]
    fn k_bounds_the_hits_and_the_reply_digest_names_what_was_answered() {
        let mut s = shelf();
        let two = s.query(b"vectors", 2).unwrap();
        assert_eq!(
            sources(&two),
            ["https://a.example/1", "https://a.example/2"]
        );
        let three = s.query(b"vectors", 3).unwrap();
        assert_ne!(two.raw, three.raw);
        assert_eq!(s.query(b"vectors", 2).unwrap(), two);
        assert_ne!(s.query(b"Vectors", 2).unwrap().raw, two.raw);
        for k in [0, MAX_LIBRARY_HITS + 1] {
            let e = s.query(b"vectors", k).unwrap_err();
            assert_eq!(e.fault, LibraryFault::NotAsked);
            assert!(e.to_string().contains(&format!("k={k}")), "{e}");
        }
        assert_eq!(s.query(b"vectors", 1).unwrap().hits.len(), 1);
        assert_eq!(s.query(b"vectors", MAX_LIBRARY_HITS).unwrap().hits.len(), 3);
    }

    #[test]
    fn a_name_and_an_entry_are_held_to_their_bounds() {
        for bad in ["", "a b", &"n".repeat(65)] {
            assert!(ShelfLibrary::new(bad).is_err(), "{bad:?}");
        }
        assert!(ShelfLibrary::new(&"n".repeat(64)).is_ok());
        let a = ShelfLibrary::new("a").unwrap();
        let b = ShelfLibrary::new("b").unwrap();
        assert_ne!(a.identity(), b.identity());
        assert_ne!(a.identity(), Digest32::ZERO);
        let mut s = ShelfLibrary::new("shelf").unwrap();
        assert!(s.is_empty());
        let e = s.add(item("", "text")).unwrap_err().to_string();
        assert!(e.contains("field=source"), "{e}");
        let mut bad_date = item("https://a.example/1", "text");
        bad_date.date_read = b"yesterday".to_vec();
        let e = s.add(bad_date).unwrap_err().to_string();
        assert!(e.contains("field=date_read"), "{e}");
        assert!(s.is_empty());
        s.add(item("https://a.example/1", "text")).unwrap();
        assert_eq!(s.len(), 1);
    }
}
