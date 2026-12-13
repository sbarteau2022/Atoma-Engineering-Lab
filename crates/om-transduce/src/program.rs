//! TransducerProgram: the compiled form of a Vocabulary.
//!
//! This is a pure data structure - flat arrays, no hash maps, no string
//! comparisons. All decisions depending on the model are taken at compile time.

use om_ir::text::{AddedTokenFlags, VocabularyDigest};
use serde::{Deserialize, Serialize};

/// Normalizer map: per-byte mapping for fast normalization.
/// For NFC/NFD/NFKC/NFKD, the `has_*` flags indicate Unicode normalization
/// is needed (handled as a pre-pass). For Lowercase, the map is populated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NormalizerMap {
    /// Per-byte map: input byte -> normalized byte (identity for most).
    pub map: Vec<u8>,
    /// Whether NFC normalization is required (pre-pass).
    pub has_nfc: bool,
    /// Whether NFD normalization is required (pre-pass).
    pub has_nfd: bool,
    /// Whether NFKC normalization is required (pre-pass).
    pub has_nfkc: bool,
    /// Whether NFKD normalization is required (pre-pass).
    pub has_nfkd: bool,
    /// True if the map is pure identity (no Lowercase, no Replace, etc).
    pub identity: bool,
}

/// Pre-tokenizer automaton: byte-class DFA for splitting.
/// Qwen3.5 uses Split with `\s+(?!\S)` which needs 1 state of lookahead.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreTokenizerAutomaton {
    /// Flattened transitions: [state * 256 + byte] -> next_state.
    /// u16::MAX = no transition (should not happen with complete DFA).
    pub transitions: Vec<u16>,
    /// Accept states: true = this state is a split boundary.
    pub accept: Vec<bool>,
    /// Number of states.
    pub num_states: usize,
}

/// ACDFA (Aho-Corasick DFA) for special/added tokens.
/// Longest match via failure links and output inheritance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Automaton {
    /// Flattened transitions: [state * 256 + byte] -> next_state.
    pub transitions: Vec<u32>,
    /// Failure links.
    pub fail: Vec<u32>,
    /// Output: Some(token_id) if this state ends a token, None otherwise.
    /// Inherits from fail state if None.
    pub output: Vec<Option<u32>>,
}

/// Special token entry for the automaton.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokenEntry {
    pub id: u32,
    pub content: Vec<u8>,
    pub name: String,
}

/// Added token entry for the program (with flags).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedTokenEntry {
    pub id: u32,
    pub content: Vec<u8>,
    pub flags: AddedTokenFlags,
}

/// Merge table entry: (first, second) -> merged.
/// Stored as flat sorted array for binary search or perfect hash.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MergeEntry {
    pub first: u32,
    pub second: u32,
    pub merged: u32,
}

/// The compiled transducer program.
/// Keyed by vocabulary digest, not family name.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TransducerProgram {
    /// Digest of the source Vocabulary.
    pub vocab_digest: VocabularyDigest,
    /// Total vocabulary size (pieces + merges).
    pub vocab_size: u32,
    /// All vocabulary pieces indexed by token ID (base + merged).
    /// Each piece is the UTF-8 bytes of the token.
    pub pieces: Vec<Vec<u8>>,
    /// Normalizer map.
    pub normalizer: NormalizerMap,
    /// Pre-tokenizer automaton.
    pub pre_tokenizer: PreTokenizerAutomaton,
    /// Special tokens ACDFA (includes BOS/EOS/PAD + added_tokens).
    pub special_tokens: Automaton,
    /// Added tokens with flags (subset of special_tokens with non-default flags).
    pub added_tokens: Vec<AddedTokenEntry>,
    /// Merge table entries.
    pub merges: Vec<MergeEntry>,
    /// Special token IDs.
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub pad_id: Option<u32>,
}

impl TransducerProgram {
    /// Returns the total number of tokens (pieces + merges).
    pub fn total_vocab_size(&self) -> u32 {
        self.vocab_size + self.merges.len() as u32
    }

    /// Looks up a merge by (first, second) using binary search.
    /// Returns merged id or None if no merge.
    pub fn lookup_merge(&self, first: u32, second: u32) -> Option<u32> {
        self.merges
            .binary_search_by(|m| (m.first, m.second).cmp(&(first, second)))
            .ok()
            .map(|i| self.merges[i].merged)
    }

    /// Finds the longest special/added token match at the given position in bytes.
    /// Returns (token_id, match_len) or None.
    pub fn find_special_token(&self, bytes: &[u8], pos: usize) -> Option<(u32, usize)> {
        let mut state = 0u32;
        let mut best_match = None;
        let mut best_len = 0;

        for (i, &byte) in bytes[pos..].iter().enumerate() {
            let next = self.special_tokens.transitions[state as usize * 256 + byte as usize];
            if next == u32::MAX {
                break;
            }
            state = next;
            if let Some(token_id) = self.special_tokens.output[state as usize] {
                best_match = Some(token_id);
                best_len = i + 1;
            }
        }

        best_match.map(|id| (id, best_len))
    }

    /// Returns the piece bytes for a given token ID.
    /// Returns None if the token ID is out of bounds.
    pub fn piece(&self, token_id: u32) -> Option<&[u8]> {
        self.pieces.get(token_id as usize).map(|v| v.as_slice())
    }
}
