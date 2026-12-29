//! The compiled form of one checkpoint's tokenizer, and the compiler.
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6). The source repository has no tokenizer in Rust
//! (§8.4.1, packet P2-23); the parity reference is
//! `sandbox/tokenizer/reference/`, not a dependency. No source file is
//! carried.

use om_ir::text::{ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, TokenId, Vocabulary};
use om_ir::{HoleId, OmError};
use sha2::{Digest, Sha256};

/// Bumped whenever the same vocabulary would give different ids or text:
/// a change to the compiler, to the run loop, or to the Unicode data either
/// uses. Part of the program digest.
///
/// 2: NFC from the reference's own tables (Unicode 9.0.0). Version 1 used
/// newer tables and reordered 188 later-assigned marks; it was never merged.
///
/// Not bumped by packet GUARD-1: `ingress` gives the same ids as before. What
/// a chat rendering hands it as the request's own bytes belongs to the
/// renderer, which was never part of this digest.
pub const COMPILER_VERSION: u64 = 2;

/// The name of the scheme of [`TransducerProgram::digest`]:
/// `SHA-256("om-transducer-program-v1" 0x00, COMPILER_VERSION as u64 LE,
/// the vocabulary digest)`. The program is a pure function of those two.
pub const PROGRAM_DIGEST_SCHEME: &str = "om-transducer-program-v1";

/// Marks a byte that is not a piece of the vocabulary.
pub(crate) const NO_ID: TokenId = TokenId::MAX;

/// What the run loop executes. Built by [`compile`], never edited.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransducerProgram {
    /// Whether the text between added tokens is put in NFC first.
    pub(crate) nfc: bool,
    pub(crate) split: SplitPattern,
    /// The id of the one-byte piece for each byte, or [`NO_ID`].
    pub(crate) byte_id: [TokenId; 256],
    /// Merges in compressed rows: the merges whose first id is `f` are entries
    /// `merge_row[f]..merge_row[f + 1]`, in ascending order of second id.
    pub(crate) merge_row: Vec<u32>,
    pub(crate) merge_second: Vec<TokenId>,
    pub(crate) merge_rank: Vec<u32>,
    pub(crate) merge_merged: Vec<TokenId>,
    /// The bytes of every id, pieces first, then added tokens.
    pub(crate) id_bytes: Vec<u8>,
    pub(crate) id_end: Vec<u32>,
    pub(crate) piece_count: u32,
    /// Added tokens by the first byte of their content: those that start with
    /// byte `b` are `added_order[added_row[b]..added_row[b + 1]]`, longest
    /// content first. Each entry is an id.
    pub(crate) added_row: [u32; 257],
    pub(crate) added_order: Vec<TokenId>,
    /// One flag per added token, in id order.
    pub(crate) added_special: Vec<bool>,
    digest: [u8; 32],
}

fn hole(step: &str, detail: String) -> OmError {
    crate::refuse(
        "compile",
        "the vocabulary uses a step the transducer does not have",
        format!("hole={}, step={step}, {detail}", HoleId::Tokenizer01.code()),
    )
}

/// Compiles the program for one vocabulary. The same vocabulary always gives
/// the same program and the same digest.
pub fn compile(v: &Vocabulary) -> Result<TransducerProgram, OmError> {
    let nfc = match v.normalizer() {
        [] => false,
        [NormalizerStep::Nfc] => true,
        other => return Err(hole("normalizer", format!("steps={other:?}"))),
    };
    let split = match v.pre_tokenizer() {
        [PreTokenizerStep::SplitIsolated(rule), PreTokenizerStep::ByteLevel] => *rule,
        other => return Err(hole("pre_tokenizer", format!("steps={other:?}"))),
    };
    match v.model() {
        ModelKind::BytePairOverBytes => {}
    }

    // Text is cut at the first and last byte of an added token.
    if let Some(a) = v
        .added()
        .iter()
        .find(|a| std::str::from_utf8(&a.content).is_err())
    {
        return Err(crate::refuse(
            "compile",
            "an added token's content is not UTF-8",
            format!("id={}", a.id),
        ));
    }

    let pieces = v.piece_count();
    let mut byte_id = [NO_ID; 256];
    for id in 0..pieces {
        if let Some(&[b]) = v.piece(id as TokenId) {
            byte_id[b as usize] = id as TokenId;
        }
    }

    // Merges, sorted by (first, second) into compressed rows.
    let mut order: Vec<u32> = (0..v.merges().len() as u32).collect();
    order.sort_by_key(|&rank| {
        let m = v.merges()[rank as usize];
        (m.first, m.second)
    });
    let mut merge_row = vec![0u32; pieces + 1];
    let mut merge_second = Vec::with_capacity(order.len());
    let mut merge_rank = Vec::with_capacity(order.len());
    let mut merge_merged = Vec::with_capacity(order.len());
    for pair in order.windows(2) {
        let (a, b) = (v.merges()[pair[0] as usize], v.merges()[pair[1] as usize]);
        if (a.first, a.second) == (b.first, b.second) {
            return Err(crate::refuse(
                "compile",
                "two merges join the same pair",
                format!(
                    "ranks={} and {}, first={}, second={}",
                    pair[0], pair[1], a.first, a.second
                ),
            ));
        }
    }
    // The text of an id is its own bytes, so a merge into another spelling
    // would change the text on the way back.
    for (rank, m) in v.merges().iter().enumerate() {
        let spelled = match (v.piece(m.first), v.piece(m.second), v.piece(m.merged)) {
            (Some(a), Some(b), Some(whole)) => whole.strip_prefix(a) == Some(b),
            _ => false,
        };
        if !spelled {
            return Err(crate::refuse(
                "compile",
                "a merge does not spell its pair",
                format!(
                    "rank={rank}, first={}, second={}, merged={}",
                    m.first, m.second, m.merged
                ),
            ));
        }
    }
    for &rank in &order {
        let m = v.merges()[rank as usize];
        merge_row[m.first as usize + 1] += 1;
        merge_second.push(m.second);
        merge_rank.push(rank);
        merge_merged.push(m.merged);
    }
    for f in 0..pieces {
        merge_row[f + 1] += merge_row[f];
    }

    let mut id_bytes = v.piece_bytes().to_vec();
    let mut id_end = v.piece_ends().to_vec();
    for a in v.added() {
        id_bytes.extend_from_slice(&a.content);
        id_end.push(id_bytes.len() as u32);
    }

    let mut by_first: Vec<&om_ir::text::AddedToken> = v.added().iter().collect();
    by_first.sort_by(|a, b| {
        (
            a.content[0],
            std::cmp::Reverse(a.content.len()),
            &a.content,
            a.id,
        )
            .cmp(&(
                b.content[0],
                std::cmp::Reverse(b.content.len()),
                &b.content,
                b.id,
            ))
    });
    for pair in by_first.windows(2) {
        if pair[0].content == pair[1].content {
            return Err(crate::refuse(
                "compile",
                "two added tokens have the same content",
                format!("ids={} and {}", pair[0].id, pair[1].id),
            ));
        }
    }
    let mut added_row = [0u32; 257];
    for a in &by_first {
        added_row[a.content[0] as usize + 1] += 1;
    }
    for b in 0..256 {
        added_row[b + 1] += added_row[b];
    }

    let mut h = Sha256::new();
    h.update(PROGRAM_DIGEST_SCHEME.as_bytes());
    h.update([0u8]);
    h.update(COMPILER_VERSION.to_le_bytes());
    h.update(v.digest());

    Ok(TransducerProgram {
        nfc,
        split,
        byte_id,
        merge_row,
        merge_second,
        merge_rank,
        merge_merged,
        id_bytes,
        id_end,
        piece_count: pieces as u32,
        added_row,
        added_order: by_first.iter().map(|a| a.id).collect(),
        added_special: v.added().iter().map(|a| a.special).collect(),
        digest: h.finalize().into(),
    })
}

impl TransducerProgram {
    /// The identity of this program (scheme [`PROGRAM_DIGEST_SCHEME`]).
    pub fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// One more than the largest id.
    pub fn id_count(&self) -> usize {
        self.id_end.len()
    }

    pub fn merge_count(&self) -> usize {
        self.merge_second.len()
    }

    pub fn added_count(&self) -> usize {
        self.added_special.len()
    }

    /// The bytes an id stands for, or `None` for an id outside the vocabulary.
    pub fn bytes_of(&self, id: TokenId) -> Option<&[u8]> {
        let i = id as usize;
        let end = *self.id_end.get(i)? as usize;
        let start = if i == 0 {
            0
        } else {
            self.id_end[i - 1] as usize
        };
        Some(&self.id_bytes[start..end])
    }

    /// Whether `id` is an added token the checkpoint marks as special.
    pub(crate) fn is_special(&self, id: TokenId) -> bool {
        id.checked_sub(self.piece_count)
            .and_then(|i| self.added_special.get(i as usize))
            .copied()
            .unwrap_or(false)
    }

    /// The rank and result of the merge of `first` followed by `second`.
    pub(crate) fn merge(&self, first: TokenId, second: TokenId) -> Option<(u32, TokenId)> {
        let f = first as usize;
        if f >= self.piece_count as usize {
            return None;
        }
        let (lo, hi) = (self.merge_row[f] as usize, self.merge_row[f + 1] as usize);
        let at = lo + self.merge_second[lo..hi].binary_search(&second).ok()?;
        Some((self.merge_rank[at], self.merge_merged[at]))
    }

    /// The added token whose content starts at `text[at..]`, the longest if
    /// several do.
    pub(crate) fn added_at(&self, text: &[u8], at: usize) -> Option<TokenId> {
        let b = *text.get(at)? as usize;
        let row = &self.added_order[self.added_row[b] as usize..self.added_row[b + 1] as usize];
        row.iter().copied().find(|&id| {
            self.bytes_of(id)
                .is_some_and(|content| text[at..].starts_with(content))
        })
    }
}
