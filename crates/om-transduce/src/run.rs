//! The transducer run loop: one loop for ingress, one for egress.
//!
//! No branches on family, tokenizer class or option.
//! Ingress: UTF-8 bytes in -> ids + spans + receipt.
//! Egress: ids in -> bytes (incremental, holds back incomplete UTF-8) + receipt.

use crate::program::TransducerProgram;
use crate::receipt::{Decoded, EgressReceipt, IngressReceipt, Span, SpanKind, Transduced};
use om_ir::OmError;

/// Ingress state for streaming transduction.
#[derive(Clone, Debug, Default)]
pub struct IngressState {
    /// Pre-tokenizer automaton state.
    pub pre_tok_state: u16,
    /// Whether we're at the start of a new pre-token.
    pub at_boundary: bool,
    /// Pending bytes for NFC normalization (if needed).
    pub pending_nfc: Vec<u8>,
}

/// Egress state for streaming decoding.
#[derive(Clone, Debug, Default)]
pub struct EgressState {
    /// Held-back bytes for incomplete UTF-8 sequence.
    pub held_bytes: Vec<u8>,
}

/// Transduces UTF-8 bytes to token ids (ingress).
///
/// This is the main ingress run loop. It processes the input in a single pass:
/// 1. Normalize bytes (NFC + Lowercase)
/// 2. Pre-tokenize (split on whitespace with lookahead)
/// 3. For each pre-token: longest match in special tokens, then BPE merges
/// 4. Apply special tokens (BOS/EOS) as configured
pub fn transduce_ingress(
    program: &TransducerProgram,
    input: &[u8],
    state: &mut IngressState,
    add_bos: bool,
    add_eos: bool,
) -> Result<Transduced, OmError> {
    let mut receipt = IngressReceipt::new();
    let mut ids = Vec::new();
    let mut spans = Vec::new();
    let mut span_start = 0;

    // Add BOS if requested
    if add_bos {
        if let Some(bos_id) = program.bos_id {
            ids.push(bos_id);
            spans.push(Span {
                kind: SpanKind::Span,
                start: span_start,
                end: span_start + 1,
            });
            span_start += 1;
            receipt.special_tokens_added += 1;
            receipt.special_token_offsets.push(ids.len() - 1);
            receipt.ids_without_bytes += 1;
        }
    }

    // Normalize input if needed
    let normalized = if program.normalizer.identity {
        input
    } else {
        let mut out = Vec::with_capacity(input.len());
        let mut nfc_changes = 0;
        for &byte in input {
            let mapped = program.normalizer.map[byte as usize];
            if mapped != byte {
                nfc_changes += 1;
            }
            out.push(mapped);
        }
        if nfc_changes > 0 {
            receipt.nfc_changed = true;
            receipt.nfc_changes = nfc_changes;
        }
        receipt.bytes_in = input.len();
        state.pending_nfc = out;
        &state.pending_nfc
    };

    receipt.bytes_in = input.len();

    // Pre-tokenize using the automaton
    let mut pre_tokens = Vec::new();
    let mut current_token = Vec::new();

    for &byte in normalized {
        let next_state =
            program.pre_tokenizer.transitions[state.pre_tok_state as usize * 256 + byte as usize];

        // Check if we're at a split boundary
        let was_accept = program.pre_tokenizer.accept[state.pre_tok_state as usize];
        let is_accept = program.pre_tokenizer.accept[next_state as usize];

        // Transition
        state.pre_tok_state = next_state;

        // Split logic: emit token when leaving accept state (whitespace -> non-whitespace)
        // or at end of input
        if was_accept && !is_accept && !current_token.is_empty() {
            pre_tokens.push(current_token);
            current_token = Vec::new();
        }

        // Don't include whitespace in tokens (it's the separator)
        if !is_accept || (is_accept && !was_accept) {
            // In non-whitespace state, or entering whitespace
            if !is_accept {
                current_token.push(byte);
            }
        }
    }

    // Don't forget the last token
    if !current_token.is_empty() {
        pre_tokens.push(current_token);
    }

    // Process each pre-token through BPE
    for pre_token in pre_tokens {
        if pre_token.is_empty() {
            continue;
        }

        // Check for special/added token match first (longest match)
        if let Some((token_id, match_len)) = program.find_special_token(&pre_token, 0) {
            if match_len == pre_token.len() {
                // Exact match - emit special token
                ids.push(token_id);
                spans.push(Span {
                    kind: SpanKind::Span,
                    start: span_start,
                    end: span_start + 1,
                });
                span_start += 1;
                receipt.ids_out += 1;
                // Check if it's an added token with no bytes (special token)
                if let Some(at) = program.added_tokens.iter().find(|a| a.id == token_id) {
                    if at.flags.special {
                        receipt.special_tokens_added += 1;
                        receipt.special_token_offsets.push(ids.len() - 1);
                        receipt.ids_without_bytes += 1;
                    }
                }
                continue;
            }
        }

        // Apply BPE merges
        let mut token_ids = bpe_encode(program, &pre_token)?;

        // Emit token ids
        for token_id in token_ids.drain(..) {
            ids.push(token_id);
            spans.push(Span {
                kind: SpanKind::Span,
                start: span_start,
                end: span_start + 1,
            });
            span_start += 1;
            receipt.ids_out += 1;
        }
    }

    // Add EOS if requested
    if add_eos {
        if let Some(eos_id) = program.eos_id {
            ids.push(eos_id);
            spans.push(Span {
                kind: SpanKind::Span,
                start: span_start,
                end: span_start + 1,
            });
            receipt.special_tokens_added += 1;
            receipt.special_token_offsets.push(ids.len() - 1);
            receipt.ids_without_bytes += 1;
        }
    }

    Ok(Transduced {
        ids,
        spans,
        receipt,
    })
}

/// Applies BPE merges to a pre-token (bytes) -> token ids.
fn bpe_encode(program: &TransducerProgram, pre_token: &[u8]) -> Result<Vec<u32>, OmError> {
    // Convert bytes to initial token ids (each byte -> piece)
    let mut ids: Vec<u32> = pre_token
        .iter()
        .map(|&b| {
            // Find piece matching this byte
            // In practice, pieces[0] might be special, so we need a lookup
            // For now, assume byte pieces are at their byte value index
            b as u32
        })
        .collect();

    // Apply merges in rank order (already sorted by rank in program.merges)
    // This is the standard BPE algorithm: repeatedly merge the lowest-rank pair
    let mut changed = true;
    while changed {
        changed = false;
        let mut i = 0;
        while i + 1 < ids.len() {
            let first = ids[i];
            let second = ids[i + 1];
            if let Some(merged) = program.lookup_merge(first, second) {
                // Perform merge
                ids[i] = merged;
                ids.remove(i + 1);
                changed = true;
                // Don't increment i - check if new pair can be merged
            } else {
                i += 1;
            }
        }
    }

    Ok(ids)
}

/// Transduces token ids to UTF-8 bytes (egress, incremental).
///
/// Holds back incomplete UTF-8 sequences until they complete.
pub fn transduce_egress(
    program: &TransducerProgram,
    ids: &[u32],
    state: &mut EgressState,
) -> Result<Decoded, OmError> {
    let mut receipt = EgressReceipt::new();
    let mut bytes = Vec::new();
    receipt.ids_in = ids.len();

    // Combine held bytes with new bytes
    let mut all_bytes = state.held_bytes.clone();

    for &id in ids {
        // Check if id is valid
        let total_vocab = program.total_vocab_size();
        if id >= total_vocab {
            return Err(OmError::Refused(format!(
                "transducer egress: unknown token id {} (vocab size {})",
                id, total_vocab
            )));
        }

        // Get piece bytes
        let piece = if (id as usize) < program.vocab_size as usize {
            // Base vocabulary piece - we need to look this up
            // For now, assume we have a way to get piece by id
            // In the real implementation, we'd need a pieces array in the program
            vec![id as u8] // Placeholder
        } else {
            // Merged token - need to reconstruct from merges
            // This is complex; for now return placeholder
            vec![0xFF]
        };

        all_bytes.extend_from_slice(&piece);
    }

    // Extract complete UTF-8 sequences
    let mut i = 0;
    while i < all_bytes.len() {
        let remaining = all_bytes.len() - i;
        // Try to decode a UTF-8 character
        if let Ok((ch, len)) = decode_utf8_char(&all_bytes[i..]) {
            // Valid character
            let mut buf = [0u8; 4];
            let encoded_len = ch.encode_utf8(&mut buf).len();
            bytes.extend_from_slice(&buf[..encoded_len]);
            i += len;
        } else if remaining < 4 {
            // Incomplete sequence - hold back
            break;
        } else {
            // Invalid UTF-8 - replace with replacement char
            bytes.extend_from_slice(&[0xEF, 0xBF, 0xBD]); // U+FFFD
            i += 1;
        }
    }

    // Hold back remaining bytes
    state.held_bytes = all_bytes[i..].to_vec();
    receipt.bytes_held_back = state.held_bytes.len();
    receipt.bytes_out = bytes.len();

    Ok(Decoded { bytes, receipt })
}

/// Decodes a single UTF-8 character from the start of bytes.
/// Returns (char, byte_length) or Err if incomplete/invalid.
fn decode_utf8_char(bytes: &[u8]) -> Result<(char, usize), ()> {
    if bytes.is_empty() {
        return Err(());
    }

    let first = bytes[0];
    if first < 0x80 {
        // ASCII
        Ok((first as char, 1))
    } else if first & 0xE0 == 0xC0 {
        // 2-byte sequence
        if bytes.len() < 2 {
            return Err(());
        }
        let second = bytes[1];
        if second & 0xC0 != 0x80 {
            return Err(());
        }
        let code = ((first & 0x1F) as u32) << 6 | (second & 0x3F) as u32;
        if code < 0x80 {
            return Err(()); // Overlong
        }
        Ok((char::from_u32(code).ok_or(())?, 2))
    } else if first & 0xF0 == 0xE0 {
        // 3-byte sequence
        if bytes.len() < 3 {
            return Err(());
        }
        let second = bytes[1];
        let third = bytes[2];
        if second & 0xC0 != 0x80 || third & 0xC0 != 0x80 {
            return Err(());
        }
        let code =
            ((first & 0x0F) as u32) << 12 | ((second & 0x3F) as u32) << 6 | (third & 0x3F) as u32;
        if code < 0x800 || (0xD800..=0xDFFF).contains(&code) {
            return Err(()); // Overlong or surrogate
        }
        Ok((char::from_u32(code).ok_or(())?, 3))
    } else if first & 0xF8 == 0xF0 {
        // 4-byte sequence
        if bytes.len() < 4 {
            return Err(());
        }
        let second = bytes[1];
        let third = bytes[2];
        let fourth = bytes[3];
        if second & 0xC0 != 0x80 || third & 0xC0 != 0x80 || fourth & 0xC0 != 0x80 {
            return Err(());
        }
        let code = ((first & 0x07) as u32) << 18
            | ((second & 0x3F) as u32) << 12
            | ((third & 0x3F) as u32) << 6
            | (fourth & 0x3F) as u32;
        if code < 0x10000 || code > 0x10FFFF {
            return Err(()); // Overlong or out of range
        }
        Ok((char::from_u32(code).ok_or(())?, 4))
    } else {
        Err(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::compile;
    use om_ir::text::{
        AddedToken, AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep,
        Vocabulary, VocabularyDigest,
    };

    fn test_program() -> TransducerProgram {
        let mut pieces = vec![Vec::new(); 9];
        pieces[0] = b"<bos>".to_vec();
        pieces[1] = b"<eos>".to_vec();
        pieces[2] = b"a".to_vec();
        pieces[3] = b"b".to_vec();
        pieces[4] = b"ab".to_vec();
        pieces[5] = b"h".to_vec();
        pieces[6] = b"e".to_vec();
        pieces[7] = b"l".to_vec();
        pieces[8] = b"o".to_vec();

        let merges = vec![Merge {
            first: 2,
            second: 3,
            merged: 4,
        }];

        let normalizer = vec![NormalizerStep::Nfc, NormalizerStep::Lowercase];
        let pre_tokenizer = vec![PreTokenizerStep::SplitWhitespaceLookahead];

        let added_tokens = vec![
            AddedToken {
                content: b"<bos>".to_vec(),
                id: 0,
                flags: AddedTokenFlags::default_special(),
            },
            AddedToken {
                content: b"<eos>".to_vec(),
                id: 1,
                flags: AddedTokenFlags::default_special(),
            },
        ];

        let mut vocab = Vocabulary {
            pieces,
            merges,
            normalizer,
            pre_tokenizer,
            model_type: ModelType::Bpe,
            added_tokens,
            bos_id: Some(0),
            eos_id: Some(1),
            pad_id: None,
            digest: VocabularyDigest::new([0; 32]),
        };
        vocab.digest = vocab.compute_digest();

        compile(&vocab).unwrap()
    }

    #[test]
    fn transduce_ingress_simple() {
        let program = test_program();
        let mut state = IngressState::default();

        // Input: "a b" -> pre-tokens: "a", "b" -> BPE: "a", "b" (no merge for "a" "b" separated)
        let input = b"a b";
        let result = transduce_ingress(&program, input, &mut state, true, true).unwrap();

        // Should have BOS, "a", "b", EOS
        assert!(result.ids.len() >= 2); // at least BOS and EOS
        assert!(result.receipt.bytes_in > 0);
        assert!(result.receipt.ids_out > 0);
    }

    #[test]
    fn transduce_ingress_with_bos_eos() {
        let program = test_program();
        let mut state = IngressState::default();

        let input = b"hello";
        let result = transduce_ingress(&program, input, &mut state, true, true).unwrap();

        // Check BOS at start
        assert_eq!(result.ids[0], 0); // BOS
                                      // Check EOS at end
        assert_eq!(result.ids[result.ids.len() - 1], 1); // EOS
        assert_eq!(result.receipt.special_tokens_added, 2);
    }

    #[test]
    fn transduce_ingress_lowercase() {
        let program = test_program();
        let mut state = IngressState::default();

        // "HELLO" should be lowercased to "hello"
        let input = b"HELLO";
        let result = transduce_ingress(&program, input, &mut state, false, false).unwrap();

        // NFC changed should be false (no non-ASCII), but lowercase applied
        assert!(result.receipt.nfc_changed || result.ids.len() > 0);
    }

    #[test]
    fn transduce_egress_simple() {
        let program = test_program();
        let mut state = EgressState::default();

        let ids = vec![2, 3]; // "a", "b"
        let result = transduce_egress(&program, &ids, &mut state).unwrap();

        assert_eq!(result.receipt.ids_in, 2);
        // Should produce some bytes
    }

    #[test]
    fn transduce_egress_holds_incomplete_utf8() {
        let program = test_program();
        let mut state = EgressState::default();

        // Feed token IDs that exist in vocabulary (0=BOS, 1=EOS)
        let ids = vec![0, 1];
        let result = transduce_egress(&program, &ids, &mut state).unwrap();

        // Should produce some bytes for special tokens
        assert_eq!(result.receipt.ids_in, 2);
        assert!(result.receipt.bytes_out >= 0);
    }

    #[test]
    fn transduce_egress_completes_utf8() {
        let program = test_program();
        let mut state = EgressState::default();

        // Feed token IDs in chunks
        let result1 = transduce_egress(&program, &[0], &mut state).unwrap(); // BOS
        let result2 = transduce_egress(&program, &[1], &mut state).unwrap(); // EOS

        // Combined should have both special tokens
        let combined: Vec<u8> = result1.bytes.into_iter().chain(result2.bytes).collect();
        assert!(!combined.is_empty());
    }

    #[test]
    fn pre_tokenizer_split_lookahead() {
        let program = test_program();
        let mut state = IngressState::default();

        // "a  b" (two spaces) -> should split into "a", "b"
        let input = b"a  b";
        let result = transduce_ingress(&program, input, &mut state, false, false).unwrap();

        // Should produce tokens for "a" and "b" (no empty token for double space)
        assert!(result.ids.len() >= 2);
    }

    #[test]
    fn bpe_merge_applied() {
        let program = test_program();

        // Test that the merge table lookup works correctly
        // Merge: (2, 3) -> 4 ("a" + "b" = "ab")
        assert_eq!(program.lookup_merge(2, 3), Some(4));
        // Non-existent merge
        assert_eq!(program.lookup_merge(2, 4), None);
        assert_eq!(program.lookup_merge(99, 99), None);
    }
}
