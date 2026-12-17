//! Typed description of a checkpoint's tokenizer (ONE_MIND.md section 3.4.6,
//! items 1 and 2), and the typed chat template, chat request and spans
//! (items 3 and 5; the submodules `template`, `chat` and `span`).
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6; the spans and chat submodules by packet P2-31). No
//! source file is carried.
//!
//! A [`Vocabulary`] is what the edge (`om-discover`) produces from a
//! checkpoint's own tokenizer files, once. It is a description: the compiler
//! in `om-transduce` turns it into the program that runs. Nothing here is a
//! string-typed operation and no regular expression is carried as text: every
//! step is a member of a closed enum, and a step the build does not have is
//! refused at the edge, by name.
//!
//! Pieces are raw bytes. Any printable alphabet a tokenizer file uses to write
//! bytes down (the byte-level alphabet of GPT-2 style files) is undone at the
//! edge and never enters the boundary.

use crate::error::OmError;

mod chat;
mod span;
mod template;

pub use chat::{ChatMessage, ChatRequest, Content, ContentPart, Role, ToolCall};
pub use span::{check_tiling, Span, SpanId, SpanKind};
pub use template::{Template, TemplateParts, ToolLayout, TurnLayout, TurnPiece};

/// The id a checkpoint was trained with for one piece.
pub type TokenId = u32;

/// One step of the checkpoint's normalizer, in the order it is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalizerStep {
    /// Unicode Normalization Form C.
    Nfc,
}

/// A split rule the build implements. A tokenizer file states its rule as a
/// regular expression; the edge recognises the exact text of a rule listed
/// here and refuses any other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitPattern {
    /// Seven ordered alternatives, the first that matches at a position wins:
    ///
    /// 1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)`
    /// 2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`
    /// 3. `\p{N}`
    /// 4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`
    /// 5. `\s*[\r\n]+`
    /// 6. `\s+(?!\S)`
    /// 7. `\s+`
    ContractionWordDigitPunctSpace,
}

impl SplitPattern {
    /// The text of the rule as tokenizer files state it. The edge compares
    /// against this; the boundary never parses it.
    pub const fn source_text(self) -> &'static str {
        match self {
            SplitPattern::ContractionWordDigitPunctSpace => {
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            }
        }
    }

    pub const ALL: &'static [SplitPattern] = &[SplitPattern::ContractionWordDigitPunctSpace];
}

/// One step of the checkpoint's pre-tokenizer, in the order it is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreTokenizerStep {
    /// Cut the text into words by the rule; every match is a word and so is
    /// any text between two matches.
    SplitIsolated(SplitPattern),
    /// Treat each word as its UTF-8 bytes, with no added leading space and no
    /// further splitting.
    ByteLevel,
}

/// How words become ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    /// Byte-pair encoding over bytes: no unknown token, no dropout, no
    /// subword prefix or suffix, merges always applied.
    BytePairOverBytes,
}

/// One merge: where `first` is directly followed by `second`, the two become
/// `merged`. The position in [`Vocabulary::merges`] is the rank; a lower rank
/// is applied first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Merge {
    pub first: TokenId,
    pub second: TokenId,
    pub merged: TokenId,
}

/// A token the checkpoint matches in the raw text, before the normalizer, and
/// never splits. Flags the build does not implement (strip sides, single word,
/// normalized content) are refused at the edge, so none is carried here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    pub id: TokenId,
    pub content: Vec<u8>,
    /// Stated by the checkpoint: a control token rather than text.
    pub special: bool,
}

/// What the edge hands to [`Vocabulary::new`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabularyParts {
    /// The bytes of piece `i` are `piece_bytes[piece_ends[i-1]..piece_ends[i]]`.
    pub piece_bytes: Vec<u8>,
    pub piece_ends: Vec<u32>,
    pub merges: Vec<Merge>,
    pub normalizer: Vec<NormalizerStep>,
    pub pre_tokenizer: Vec<PreTokenizerStep>,
    pub model: ModelKind,
    pub added: Vec<AddedToken>,
    /// The ids the checkpoint states for these roles; `None` where it states
    /// none.
    pub bos: Option<TokenId>,
    pub eos: Option<TokenId>,
    pub pad: Option<TokenId>,
}

/// The typed description of one checkpoint's tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Vocabulary {
    parts: VocabularyParts,
    digest: [u8; 32],
}

fn refuse(what: &str, detail: String) -> OmError {
    OmError::Refused(format!("vocabulary: {what} ({detail})"))
}

impl Vocabulary {
    /// Checks the description is self-consistent and keeps it. `digest` is the
    /// digest of the content under the scheme the edge names; this crate has
    /// no hash function and does not recompute it.
    pub fn new(parts: VocabularyParts, digest: [u8; 32]) -> Result<Self, OmError> {
        let n = parts.piece_ends.len();
        if n == 0 {
            return Err(refuse("has no pieces", "pieces=0".into()));
        }
        let mut prev = 0u32;
        for (id, &end) in parts.piece_ends.iter().enumerate() {
            if end <= prev {
                return Err(refuse("a piece is empty", format!("id={id}")));
            }
            prev = end;
        }
        if prev as usize != parts.piece_bytes.len() {
            return Err(refuse(
                "piece table and piece bytes disagree",
                format!("last_end={prev}, bytes={}", parts.piece_bytes.len()),
            ));
        }
        for (rank, m) in parts.merges.iter().enumerate() {
            for id in [m.first, m.second, m.merged] {
                if id as usize >= n {
                    return Err(refuse(
                        "a merge names an id outside the pieces",
                        format!("rank={rank}, id={id}, pieces={n}"),
                    ));
                }
            }
        }
        for (i, a) in parts.added.iter().enumerate() {
            let want = n + i;
            if a.id as usize != want {
                return Err(refuse(
                    "added token ids must follow the pieces without a gap",
                    format!("id={}, expected={want}", a.id),
                ));
            }
            if a.content.is_empty() {
                return Err(refuse("an added token is empty", format!("id={}", a.id)));
            }
        }
        let ids = n + parts.added.len();
        for (role, id) in [("bos", parts.bos), ("eos", parts.eos), ("pad", parts.pad)] {
            if let Some(id) = id {
                if id as usize >= ids {
                    return Err(refuse(
                        "a role names an id outside the vocabulary",
                        format!("role={role}, id={id}, ids={ids}"),
                    ));
                }
            }
        }
        Ok(Self { parts, digest })
    }

    pub fn piece_count(&self) -> usize {
        self.parts.piece_ends.len()
    }

    /// Pieces plus added tokens: one more than the largest id.
    pub fn id_count(&self) -> usize {
        self.piece_count() + self.parts.added.len()
    }

    /// The bytes of a piece, or `None` for an id that is not a piece.
    pub fn piece(&self, id: TokenId) -> Option<&[u8]> {
        let i = id as usize;
        let end = *self.parts.piece_ends.get(i)? as usize;
        let start = if i == 0 {
            0
        } else {
            self.parts.piece_ends[i - 1] as usize
        };
        Some(&self.parts.piece_bytes[start..end])
    }

    pub fn piece_bytes(&self) -> &[u8] {
        &self.parts.piece_bytes
    }

    pub fn piece_ends(&self) -> &[u32] {
        &self.parts.piece_ends
    }

    pub fn merges(&self) -> &[Merge] {
        &self.parts.merges
    }

    pub fn normalizer(&self) -> &[NormalizerStep] {
        &self.parts.normalizer
    }

    pub fn pre_tokenizer(&self) -> &[PreTokenizerStep] {
        &self.parts.pre_tokenizer
    }

    pub fn model(&self) -> ModelKind {
        self.parts.model
    }

    pub fn added(&self) -> &[AddedToken] {
        &self.parts.added
    }

    pub fn bos(&self) -> Option<TokenId> {
        self.parts.bos
    }

    pub fn eos(&self) -> Option<TokenId> {
        self.parts.eos
    }

    pub fn pad(&self) -> Option<TokenId> {
        self.parts.pad
    }

    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parts() -> VocabularyParts {
        VocabularyParts {
            piece_bytes: b"abab".to_vec(),
            piece_ends: vec![1, 2, 4],
            merges: vec![Merge {
                first: 0,
                second: 1,
                merged: 2,
            }],
            normalizer: vec![],
            pre_tokenizer: vec![PreTokenizerStep::ByteLevel],
            model: ModelKind::BytePairOverBytes,
            added: vec![AddedToken {
                id: 3,
                content: b"<x>".to_vec(),
                special: true,
            }],
            bos: None,
            eos: Some(3),
            pad: None,
        }
    }

    fn refusal(p: VocabularyParts) -> String {
        match Vocabulary::new(p, [0; 32]) {
            Err(OmError::Refused(why)) => why,
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn pieces_are_addressed_by_id() {
        let v = Vocabulary::new(parts(), [7; 32]).unwrap();
        assert_eq!(v.piece(0), Some(&b"a"[..]));
        assert_eq!(v.piece(1), Some(&b"b"[..]));
        assert_eq!(v.piece(2), Some(&b"ab"[..]));
        assert_eq!(v.piece(3), None);
        assert_eq!(v.id_count(), 4);
        assert_eq!(v.digest(), &[7; 32]);
    }

    #[test]
    fn a_merge_outside_the_pieces_is_refused_with_its_rank() {
        let mut p = parts();
        p.merges[0].merged = 9;
        assert_eq!(
            refusal(p),
            "vocabulary: a merge names an id outside the pieces (rank=0, id=9, pieces=3)"
        );
    }

    #[test]
    fn an_added_token_that_leaves_a_gap_is_refused() {
        let mut p = parts();
        p.added[0].id = 5;
        assert_eq!(
            refusal(p),
            "vocabulary: added token ids must follow the pieces without a gap (id=5, expected=3)"
        );
    }

    #[test]
    fn a_role_outside_the_vocabulary_is_refused() {
        let mut p = parts();
        p.eos = Some(4);
        assert_eq!(
            refusal(p),
            "vocabulary: a role names an id outside the vocabulary (role=eos, id=4, ids=4)"
        );
    }

    #[test]
    fn an_empty_piece_is_refused_with_its_id() {
        let mut p = parts();
        p.piece_ends = vec![1, 1, 4];
        assert_eq!(refusal(p), "vocabulary: a piece is empty (id=1)");
    }

    #[test]
    fn a_piece_table_that_does_not_cover_the_bytes_is_refused() {
        let mut p = parts();
        p.piece_bytes.push(b'c');
        assert_eq!(
            refusal(p),
            "vocabulary: piece table and piece bytes disagree (last_end=4, bytes=5)"
        );
    }
}
