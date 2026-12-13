//! Typed vocabulary at the edge (ONE_MIND.md §3.4.6 items 1 and 2).
//!
//! This is the description the compiler of P2-30 takes, not a runtime table.
//! No `String` op, no JSON. Every normalizer, pre-tokenizer, model type and
//! added-token flag the build does not implement is a refusal naming it.
//! The vocabulary carries a digest of its own content, so a store can key on
//! it as it keys on the weights digest.

use crate::OmError;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;

/// A normalizer step this build implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NormalizerStep {
    /// Unicode NFC normalization.
    Nfc,
    /// Unicode NFD normalization.
    Nfd,
    /// Unicode NFKC normalization.
    Nfkc,
    /// Unicode NFKD normalization.
    Nfkd,
    /// Lowercase mapping.
    Lowercase,
    /// Strip accents.
    StripAccents,
    /// Replace specific characters.
    Replace,
    /// Remove specific characters.
    Remove,
    /// Bert-style normalization (clean text, handle Chinese chars, strip accents, lowercase).
    BertNormalizer,
}

impl NormalizerStep {
    pub const ALL: &'static [NormalizerStep] = &[
        NormalizerStep::Nfc,
        NormalizerStep::Nfd,
        NormalizerStep::Nfkc,
        NormalizerStep::Nfkd,
        NormalizerStep::Lowercase,
        NormalizerStep::StripAccents,
        NormalizerStep::Replace,
        NormalizerStep::Remove,
        NormalizerStep::BertNormalizer,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            NormalizerStep::Nfc => "nfc",
            NormalizerStep::Nfd => "nfd",
            NormalizerStep::Nfkc => "nfkc",
            NormalizerStep::Nfkd => "nfkd",
            NormalizerStep::Lowercase => "lowercase",
            NormalizerStep::StripAccents => "strip_accents",
            NormalizerStep::Replace => "replace",
            NormalizerStep::Remove => "remove",
            NormalizerStep::BertNormalizer => "bert_normalizer",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "nfc" => Some(NormalizerStep::Nfc),
            "nfd" => Some(NormalizerStep::Nfd),
            "nfkc" => Some(NormalizerStep::Nfkc),
            "nfkd" => Some(NormalizerStep::Nfkd),
            "lowercase" => Some(NormalizerStep::Lowercase),
            "strip_accents" => Some(NormalizerStep::StripAccents),
            "replace" => Some(NormalizerStep::Replace),
            "remove" => Some(NormalizerStep::Remove),
            "bert_normalizer" => Some(NormalizerStep::BertNormalizer),
            _ => None,
        }
    }
}

/// A pre-tokenizer step this build implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PreTokenizerStep {
    /// Split on whitespace with look-ahead: `\s+(?!\S)`.
    /// This is Qwen3.5's pre-tokenizer pattern.
    SplitWhitespaceLookahead,
    /// Byte-level BPE pre-tokenizer (GPT-2 style).
    ByteLevel,
    /// Word-level pre-tokenizer.
    WordLevel,
    /// Whitespace pre-tokenizer.
    Whitespace,
    /// Character-level pre-tokenizer.
    Char,
    /// Punctuation pre-tokenizer.
    Punctuation,
    /// Digits pre-tokenizer.
    Digits,
    /// Metaspace pre-tokenizer (replaces spaces with ▁).
    Metaspace,
    /// Sequence of pre-tokenizers.
    Sequence,
}

impl PreTokenizerStep {
    pub const ALL: &'static [PreTokenizerStep] = &[
        PreTokenizerStep::SplitWhitespaceLookahead,
        PreTokenizerStep::ByteLevel,
        PreTokenizerStep::WordLevel,
        PreTokenizerStep::Whitespace,
        PreTokenizerStep::Char,
        PreTokenizerStep::Punctuation,
        PreTokenizerStep::Digits,
        PreTokenizerStep::Metaspace,
        PreTokenizerStep::Sequence,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            PreTokenizerStep::SplitWhitespaceLookahead => "split_whitespace_lookahead",
            PreTokenizerStep::ByteLevel => "byte_level",
            PreTokenizerStep::WordLevel => "word_level",
            PreTokenizerStep::Whitespace => "whitespace",
            PreTokenizerStep::Char => "char",
            PreTokenizerStep::Punctuation => "punctuation",
            PreTokenizerStep::Digits => "digits",
            PreTokenizerStep::Metaspace => "metaspace",
            PreTokenizerStep::Sequence => "sequence",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_lowercase().as_str() {
            "split_whitespace_lookahead" => Some(PreTokenizerStep::SplitWhitespaceLookahead),
            "byte_level" | "bytelevel" => Some(PreTokenizerStep::ByteLevel),
            "word_level" | "wordlevel" => Some(PreTokenizerStep::WordLevel),
            "whitespace" => Some(PreTokenizerStep::Whitespace),
            "char" => Some(PreTokenizerStep::Char),
            "punctuation" => Some(PreTokenizerStep::Punctuation),
            "digits" => Some(PreTokenizerStep::Digits),
            "metaspace" => Some(PreTokenizerStep::Metaspace),
            "sequence" => Some(PreTokenizerStep::Sequence),
            _ => None,
        }
    }
}

/// The tokenizer model type this build implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ModelType {
    /// Byte-Pair Encoding.
    Bpe,
    /// WordPiece (BERT style).
    WordPiece,
    /// Unigram (SentencePiece style).
    Unigram,
    /// WordLevel.
    WordLevel,
}

impl ModelType {
    pub const ALL: &'static [ModelType] = &[
        ModelType::Bpe,
        ModelType::WordPiece,
        ModelType::Unigram,
        ModelType::WordLevel,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            ModelType::Bpe => "bpe",
            ModelType::WordPiece => "wordpiece",
            ModelType::Unigram => "unigram",
            ModelType::WordLevel => "wordlevel",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bpe" | "BPE" => Some(ModelType::Bpe),
            "wordpiece" | "WordPiece" => Some(ModelType::WordPiece),
            "unigram" | "Unigram" => Some(ModelType::Unigram),
            "wordlevel" | "WordLevel" => Some(ModelType::WordLevel),
            _ => None,
        }
    }
}

/// Flags for an added token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AddedTokenFlags {
    /// Token is special (e.g., BOS, EOS, PAD).
    pub special: bool,
    /// Token should be treated as a single word (no splitting).
    pub single_word: bool,
    /// Strip left/right whitespace when tokenizing.
    pub lstrip: bool,
    pub rstrip: bool,
    /// Token should be normalized by the normalizer.
    pub normalized: bool,
}

impl AddedTokenFlags {
    pub const fn new(
        special: bool,
        single_word: bool,
        lstrip: bool,
        rstrip: bool,
        normalized: bool,
    ) -> Self {
        Self {
            special,
            single_word,
            lstrip,
            rstrip,
            normalized,
        }
    }

    pub const fn default_special() -> Self {
        Self::new(true, false, false, false, false)
    }

    pub const fn default_added() -> Self {
        Self::new(false, false, false, false, true)
    }
}

/// An added token with its id and flags.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AddedToken {
    /// The token text as bytes (UTF-8).
    pub content: Vec<u8>,
    /// The token id.
    pub id: u32,
    /// Token flags.
    pub flags: AddedTokenFlags,
}

/// A BPE merge rule: pair of token ids and the resulting merged token id.
/// The merges are in rank order (first merge has rank 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Merge {
    /// First token id in the pair.
    pub first: u32,
    /// Second token id in the pair.
    pub second: u32,
    /// The merged token id (assigned sequentially starting from vocab size).
    pub merged: u32,
}

/// Vocabulary digest: SHA-256 over the canonical representation.
/// This allows a store to key on the vocabulary as it keys on the weights digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct VocabularyDigest([u8; 32]);

impl VocabularyDigest {
    pub const fn new(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    pub fn to_hex(&self) -> String {
        hex::encode(self.0)
    }
}

impl fmt::Display for VocabularyDigest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_hex())
    }
}

/// The typed vocabulary: the description, not what runs.
///
/// Pieces as byte strings indexed by id; the merge table as pairs of ids in
/// rank order; the normalizer and the pre-tokenizer each as a closed enum of
/// the steps this build implements, in order; the added tokens with their
/// flags (special, single-word, strip sides, normalized); the ids of BOS,
/// EOS and padding where stated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Vocabulary {
    /// Vocabulary pieces: index is the token id, value is the UTF-8 bytes.
    /// Length equals vocab_size.
    pub pieces: Vec<Vec<u8>>,
    /// BPE merges in rank order.
    pub merges: Vec<Merge>,
    /// Normalizer pipeline steps in order.
    pub normalizer: Vec<NormalizerStep>,
    /// Pre-tokenizer pipeline steps in order.
    pub pre_tokenizer: Vec<PreTokenizerStep>,
    /// Model type (e.g., BPE).
    pub model_type: ModelType,
    /// Added tokens with their flags and ids.
    pub added_tokens: Vec<AddedToken>,
    /// Beginning-of-sequence token id, if stated.
    pub bos_id: Option<u32>,
    /// End-of-sequence token id, if stated.
    pub eos_id: Option<u32>,
    /// Padding token id, if stated.
    pub pad_id: Option<u32>,
    /// The vocabulary digest.
    pub digest: VocabularyDigest,
}

impl Vocabulary {
    /// Returns the vocabulary size (number of pieces).
    pub fn vocab_size(&self) -> u32 {
        self.pieces.len() as u32
    }

    /// Returns the number of merges.
    pub fn merge_count(&self) -> u32 {
        self.merges.len() as u32
    }

    /// Returns the number of added tokens.
    pub fn added_token_count(&self) -> u32 {
        self.added_tokens.len() as u32
    }

    /// Computes the vocabulary digest from the canonical representation.
    pub fn compute_digest(&self) -> VocabularyDigest {
        let mut hasher = Sha256::new();

        // Pieces: each piece length (u32 LE) followed by bytes
        for piece in &self.pieces {
            hasher.update((piece.len() as u32).to_le_bytes());
            hasher.update(piece);
        }

        // Merges: each merge as three u32 LE
        for merge in &self.merges {
            hasher.update(merge.first.to_le_bytes());
            hasher.update(merge.second.to_le_bytes());
            hasher.update(merge.merged.to_le_bytes());
        }

        // Normalizer steps: count then each step name as length-prefixed bytes
        hasher.update((self.normalizer.len() as u32).to_le_bytes());
        for step in &self.normalizer {
            let name = step.name().as_bytes();
            hasher.update((name.len() as u32).to_le_bytes());
            hasher.update(name);
        }

        // Pre-tokenizer steps: count then each step name
        hasher.update((self.pre_tokenizer.len() as u32).to_le_bytes());
        for step in &self.pre_tokenizer {
            let name = step.name().as_bytes();
            hasher.update((name.len() as u32).to_le_bytes());
            hasher.update(name);
        }

        // Model type
        let model_name = self.model_type.name().as_bytes();
        hasher.update((model_name.len() as u32).to_le_bytes());
        hasher.update(model_name);

        // Added tokens: count then each (id, content length, content, flags)
        hasher.update((self.added_tokens.len() as u32).to_le_bytes());
        for token in &self.added_tokens {
            hasher.update(token.id.to_le_bytes());
            hasher.update((token.content.len() as u32).to_le_bytes());
            hasher.update(&token.content);
            // Flags as single byte: bit 0=special, 1=single_word, 2=lstrip, 3=rstrip, 4=normalized
            let flags_byte = (token.flags.special as u8)
                | ((token.flags.single_word as u8) << 1)
                | ((token.flags.lstrip as u8) << 2)
                | ((token.flags.rstrip as u8) << 3)
                | ((token.flags.normalized as u8) << 4);
            hasher.update([flags_byte]);
        }

        // Special token ids
        hasher.update(self.bos_id.unwrap_or(0xFFFFFFFF).to_le_bytes());
        hasher.update(self.eos_id.unwrap_or(0xFFFFFFFF).to_le_bytes());
        hasher.update(self.pad_id.unwrap_or(0xFFFFFFFF).to_le_bytes());

        let result = hasher.finalize();
        let mut bytes = [0u8; 32];
        bytes.copy_from_slice(&result);
        VocabularyDigest::new(bytes)
    }

    /// Validates that the stored digest matches the computed digest.
    pub fn validate_digest(&self) -> Result<(), OmError> {
        let computed = self.compute_digest();
        if computed != self.digest {
            return Err(OmError::Refused(format!(
                "vocabulary: digest mismatch (computed={}, stored={})",
                computed.to_hex(),
                self.digest.to_hex()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizer_step_names_are_unique() {
        let mut names = std::collections::BTreeSet::new();
        for step in NormalizerStep::ALL {
            assert!(names.insert(step.name()), "duplicate: {}", step.name());
        }
    }

    #[test]
    fn pre_tokenizer_step_names_are_unique() {
        let mut names = std::collections::BTreeSet::new();
        for step in PreTokenizerStep::ALL {
            assert!(names.insert(step.name()), "duplicate: {}", step.name());
        }
    }

    #[test]
    fn model_type_names_are_unique() {
        let mut names = std::collections::BTreeSet::new();
        for mt in ModelType::ALL {
            assert!(names.insert(mt.name()), "duplicate: {}", mt.name());
        }
    }

    #[test]
    fn vocabulary_digest_is_deterministic() {
        let vocab = Vocabulary {
            pieces: vec![b"a".to_vec(), b"b".to_vec(), b"ab".to_vec()],
            merges: vec![Merge {
                first: 0,
                second: 1,
                merged: 2,
            }],
            normalizer: vec![NormalizerStep::Nfc],
            pre_tokenizer: vec![PreTokenizerStep::Whitespace],
            model_type: ModelType::Bpe,
            added_tokens: vec![],
            bos_id: Some(0),
            eos_id: Some(1),
            pad_id: None,
            digest: VocabularyDigest([0; 32]),
        };
        let d1 = vocab.compute_digest();
        let d2 = vocab.compute_digest();
        assert_eq!(d1, d2);
    }

    #[test]
    fn vocabulary_digest_changes_with_content() {
        let mut vocab1 = Vocabulary {
            pieces: vec![b"a".to_vec()],
            merges: vec![],
            normalizer: vec![],
            pre_tokenizer: vec![],
            model_type: ModelType::Bpe,
            added_tokens: vec![],
            bos_id: None,
            eos_id: None,
            pad_id: None,
            digest: VocabularyDigest([0; 32]),
        };
        vocab1.digest = vocab1.compute_digest();

        let mut vocab2 = vocab1.clone();
        vocab2.pieces[0] = b"b".to_vec();
        vocab2.digest = vocab2.compute_digest();

        assert_ne!(vocab1.digest, vocab2.digest);
    }
}
