//! Text to ids.
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6). The source repository has no tokenizer in Rust
//! (§8.4.1, packet P2-23); the parity reference is
//! `sandbox/tokenizer/reference/`, not a dependency. No source file is
//! carried.

use std::ops::Range;

use om_ir::text::TokenId;
use om_ir::OmError;
use unicode_normalization_alignments::char::canonical_combining_class;
use unicode_normalization_alignments::{is_nfc_quick, IsNormalized, UnicodeNormalization};

use crate::bpe::{encode_word, Scratch};
use crate::program::TransducerProgram;
use crate::{refuse, split};

/// An added token found in the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AddedMatch {
    /// Where its content starts in the input, in bytes.
    pub byte_offset: usize,
    /// Its position in the ids.
    pub index: usize,
    pub id: TokenId,
    pub special: bool,
}

/// The account of one ingress call. Nothing is changed without a count here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IngressReceipt {
    pub bytes_in: usize,
    /// Bytes after the normalizer, added tokens included. Equal to `bytes_in`
    /// when the normalizer changed nothing.
    pub bytes_normalized: usize,
    /// How many places the normalizer changed. A place starts at a character
    /// that never combines with what precedes it (every ASCII character, for
    /// one) and runs up to the next such character.
    pub normalizer_changes: usize,
    pub words: usize,
    /// The added tokens matched in the input. The transducer inserts no token
    /// of its own.
    pub added: Vec<AddedMatch>,
    /// How many times the text of an added token stood in, or ran into, a
    /// request's content and was read as ordinary text (packet GUARD-1).
    /// Always 0 for
    /// [`TransducerProgram::ingress`], which knows no content.
    pub held: usize,
    pub ids_out: usize,
}

/// Ids and the receipt for them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ingress {
    pub ids: Vec<TokenId>,
    pub receipt: IngressReceipt,
}

/// Whether a normalized place can start at `c`: a character that has
/// combining class 0 and never combines with what precedes it.
fn starts_place(c: char) -> bool {
    c.is_ascii()
        || (canonical_combining_class(c) == 0
            && is_nfc_quick(std::iter::once(c)) == IsNormalized::Yes)
}

/// Appends the NFC form of `text` to `out` and returns the number of places
/// that changed. The tables are those of the reference tokenizer (Unicode
/// 9.0.0): a mark assigned later has no combining class here, as there.
fn nfc_into(text: &str, out: &mut String) -> usize {
    if text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes {
        out.push_str(text);
        return 0;
    }
    let mut changes = 0;
    let mut start = 0;
    let mut place = |a: usize, b: usize, out: &mut String| {
        let before = out.len();
        out.extend(text[a..b].nfc().map(|(c, _)| c));
        if out[before..] != text[a..b] {
            changes += 1;
        }
    };
    for (at, c) in text.char_indices() {
        if at > start && starts_place(c) {
            place(start, at, out);
            start = at;
        }
    }
    place(start, text.len(), out);
    changes
}

impl TransducerProgram {
    /// Turns text into the ids the checkpoint was trained with.
    ///
    /// Refuses input that is not UTF-8, naming the offset of the first bad
    /// byte, and input holding a byte the vocabulary has no piece for.
    ///
    /// Every byte may be part of an added token, as in the reference: the
    /// caller vouches for all of `input`.
    pub fn ingress(&self, input: &[u8]) -> Result<Ingress, OmError> {
        self.ingress_guarded(input, &[])
    }

    /// As [`TransducerProgram::ingress`], where the bytes of `content` were
    /// written by a request and not by the template (packet GUARD-1,
    /// ONE_MIND.md §3.4.6): an added token that would touch one of them is not
    /// matched, and its bytes are read as ordinary text together with what
    /// stands beside them. `content` is in ascending order, disjoint, and has
    /// no empty range.
    pub(crate) fn ingress_guarded(
        &self,
        input: &[u8],
        content: &[Range<usize>],
    ) -> Result<Ingress, OmError> {
        let text = std::str::from_utf8(input).map_err(|e| {
            refuse(
                "ingress",
                "the input is not UTF-8",
                format!("offset={}, bytes={}", e.valid_up_to(), input.len()),
            )
        })?;
        let mut ids = Vec::with_capacity(input.len() / 3 + 1);
        let mut receipt = IngressReceipt {
            bytes_in: input.len(),
            ..IngressReceipt::default()
        };
        let mut scratch = Scratch::default();
        let mut normalized = String::new();
        let mut plain = 0usize;
        let mut at = 0usize;
        // The first range of content that ends after `at`, and the end of the
        // last match held, so that one marker is counted once.
        let mut next = 0usize;
        let mut held_to = 0usize;
        while at <= input.len() {
            // Added tokens are found in the raw text, leftmost first and the
            // longest at a position; the text between them goes through the
            // normalizer, the split rule and the merges.
            let mut found = None;
            if at < input.len() {
                while content.get(next).is_some_and(|c| c.end <= at) {
                    next += 1;
                }
                // How far a match from here may reach: not into content.
                let limit = content.get(next).map_or(input.len(), |c| c.start.max(at));
                found = self.added_at(&input[..limit], at);
                if found.is_none() && limit < input.len() && at >= held_to {
                    if let Some(id) = self.added_at(input, at) {
                        receipt.held += 1;
                        held_to = at + self.bytes_of(id).map_or(0, <[u8]>::len);
                    }
                }
            }
            if found.is_none() && at < input.len() {
                at += 1;
                continue;
            }
            let segment = &text[plain..at];
            let segment = if self.nfc {
                normalized.clear();
                receipt.normalizer_changes += nfc_into(segment, &mut normalized);
                normalized.as_str()
            } else {
                segment
            };
            receipt.bytes_normalized += segment.len();
            let mut bad = None;
            split::split(self.split, segment, |a, b| {
                receipt.words += 1;
                if bad.is_none() {
                    if let Err(k) =
                        encode_word(self, &segment.as_bytes()[a..b], &mut scratch, &mut ids)
                    {
                        bad = Some(a + k);
                    }
                }
            });
            if let Some(k) = bad {
                return Err(refuse(
                    "ingress",
                    "the vocabulary has no piece for a byte of the input",
                    format!(
                        "byte=0x{:02x}, offset_after_normalizer={}",
                        segment.as_bytes()[k],
                        receipt.bytes_normalized - segment.len() + k
                    ),
                ));
            }
            match found {
                Some(id) => {
                    receipt.added.push(AddedMatch {
                        byte_offset: at,
                        index: ids.len(),
                        id,
                        special: self.is_special(id),
                    });
                    ids.push(id);
                    // `added_at` only returns ids that have bytes.
                    let len = self.bytes_of(id).map_or(0, <[u8]>::len);
                    receipt.bytes_normalized += len;
                    at += len;
                    plain = at;
                }
                None => break,
            }
        }
        receipt.ids_out = ids.len();
        Ok(Ingress { ids, receipt })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nfc(text: &str) -> (String, usize) {
        let mut out = String::new();
        let n = nfc_into(text, &mut out);
        (out, n)
    }

    #[test]
    fn text_already_in_nfc_is_returned_unchanged_with_no_change_counted() {
        assert_eq!(nfc("plain"), ("plain".to_string(), 0));
        assert_eq!(
            nfc("caf\u{e9} \u{4e2d}\u{6587}"),
            ("caf\u{e9} \u{4e2d}\u{6587}".to_string(), 0)
        );
    }

    #[test]
    fn each_composed_place_is_counted_once() {
        // e + acute twice, apart: two places, each becomes one character.
        assert_eq!(nfc("e\u{301}xe\u{301}"), ("\u{e9}x\u{e9}".to_string(), 2));
    }

    #[test]
    fn marks_out_of_order_are_reordered_and_counted() {
        // Acute (class 230) before dot below (class 220): NFC puts the lower
        // class first and composes it with the base.
        let (out, n) = nfc("a\u{301}\u{323}");
        assert_eq!(out, "\u{1ea1}\u{301}");
        assert_eq!(n, 1);
    }

    #[test]
    fn a_mark_newer_than_the_reference_tables_is_left_where_it_stands() {
        // U+07FD (Unicode 11) has class 220 in current tables, which would
        // move it before U+0ECA (class 122 since Unicode 12). The checkpoint's
        // tokenizer knows neither, so the order of the input is kept.
        assert_eq!(nfc("Z\u{eca}\u{7fd}"), ("Z\u{eca}\u{7fd}".to_string(), 0));
        assert_eq!(nfc("Z\u{7fd}\u{eca}"), ("Z\u{7fd}\u{eca}".to_string(), 0));
    }

    #[test]
    fn the_places_join_to_the_normal_form_of_the_whole() {
        let text = "A\u{30a}ngstro\u{308}m \u{1100}\u{1161}\u{11a8} x\u{327}\u{301}";
        assert_eq!(nfc(text).0, text.nfc().map(|(c, _)| c).collect::<String>());
    }
}
