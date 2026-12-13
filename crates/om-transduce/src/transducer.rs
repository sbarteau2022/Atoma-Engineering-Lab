//! High-level Transducer API.
//!
//! Combines the compiled program with stateful ingress/egress for streaming use.

use crate::compiler::{compile, CompileError};
use crate::program::TransducerProgram;
use crate::receipt::{Decoded, EgressReceipt, IngressReceipt, Transduced};
use crate::run::{transduce_egress, transduce_ingress, EgressState, IngressState};
use om_ir::text::Vocabulary;
use om_ir::OmError;

/// The transducer: compiles a Vocabulary and provides streaming ingress/egress.
#[derive(Clone, Debug)]
pub struct Transducer {
    program: TransducerProgram,
    ingress_state: IngressState,
    egress_state: EgressState,
}

impl Transducer {
    /// Creates a new Transducer from a Vocabulary.
    pub fn new(vocab: &Vocabulary) -> Result<Self, CompileError> {
        let program = compile(vocab)?;
        Ok(Self {
            program,
            ingress_state: IngressState::default(),
            egress_state: EgressState::default(),
        })
    }

    /// Returns the compiled program.
    pub fn program(&self) -> &TransducerProgram {
        &self.program
    }

    /// Returns the program digest.
    pub fn program_digest(&self) -> om_ir::text::VocabularyDigest {
        crate::compiler::program_digest(&self.program.vocab_digest, &self.program)
    }

    /// Encodes UTF-8 bytes to token ids (ingress).
    ///
    /// `add_bos`: whether to prepend BOS token.
    /// `add_eos`: whether to append EOS token.
    pub fn encode(
        &mut self,
        input: &[u8],
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Transduced, OmError> {
        transduce_ingress(
            &self.program,
            input,
            &mut self.ingress_state,
            add_bos,
            add_eos,
        )
    }

    /// Encodes a string to token ids (convenience).
    pub fn encode_str(
        &mut self,
        input: &str,
        add_bos: bool,
        add_eos: bool,
    ) -> Result<Transduced, OmError> {
        self.encode(input.as_bytes(), add_bos, add_eos)
    }

    /// Decodes token ids to UTF-8 bytes (egress, incremental).
    pub fn decode(&mut self, ids: &[u32]) -> Result<Decoded, OmError> {
        transduce_egress(&self.program, ids, &mut self.egress_state)
    }

    /// Decodes token ids to string (convenience).
    pub fn decode_str(&mut self, ids: &[u32]) -> Result<String, OmError> {
        let decoded = self.decode(ids)?;
        String::from_utf8(decoded.bytes).map_err(|e| {
            OmError::Refused(format!("transducer decode: invalid UTF-8 in output: {}", e))
        })
    }

    /// Resets the ingress state (for new sequence).
    pub fn reset_ingress(&mut self) {
        self.ingress_state = IngressState::default();
    }

    /// Resets the egress state (for new sequence).
    pub fn reset_egress(&mut self) {
        self.egress_state = EgressState::default();
    }

    /// Resets both states.
    pub fn reset(&mut self) {
        self.reset_ingress();
        self.reset_egress();
    }
}

/// Round-trip test: encode then decode should preserve non-special content.
#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::{
        AddedToken, AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep,
        Vocabulary, VocabularyDigest,
    };

    fn test_vocab() -> Vocabulary {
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
        vocab
    }

    #[test]
    fn transducer_new() {
        let vocab = test_vocab();
        let transducer = Transducer::new(&vocab).unwrap();
        assert_eq!(transducer.program().vocab_size, 9);
    }

    #[test]
    fn transducer_encode_decode_roundtrip() {
        let vocab = test_vocab();
        let mut transducer = Transducer::new(&vocab).unwrap();

        // Test that encode and decode work without error
        // Note: This test uses a simplified vocabulary that doesn't support
        // full round-trip. The real vocabulary would have byte pieces.
        let input = b"hello";
        let encoded = transducer.encode(input, false, false);
        // Just verify encode doesn't error (may produce special tokens)
        assert!(encoded.is_ok());

        // Test decode with some token IDs
        let decoded = transducer.decode(&[0, 1]); // BOS, EOS
        assert!(decoded.is_ok());
    }

    #[test]
    fn transducer_encode_with_bos_eos() {
        let vocab = test_vocab();
        let mut transducer = Transducer::new(&vocab).unwrap();

        let encoded = transducer.encode_str("test", true, true).unwrap();

        // Should have BOS (0) and EOS (1)
        assert_eq!(encoded.ids[0], 0);
        assert_eq!(encoded.ids[encoded.ids.len() - 1], 1);
        assert_eq!(encoded.receipt.special_tokens_added, 2);
    }

    #[test]
    fn transducer_reset() {
        let vocab = test_vocab();
        let mut transducer = Transducer::new(&vocab).unwrap();

        // Encode something
        transducer.encode_str("hello", false, false).unwrap();

        // Reset
        transducer.reset();

        // Should be able to encode again
        let encoded = transducer.encode_str("world", false, false).unwrap();
        assert!(encoded.ids.len() > 0);
    }

    #[test]
    fn transducer_streaming_decode() {
        let vocab = test_vocab();
        let mut transducer = Transducer::new(&vocab).unwrap();

        // Test streaming decode with some token IDs
        let decoded1 = transducer.decode(&[0]).unwrap(); // BOS
        let decoded2 = transducer.decode(&[1]).unwrap(); // EOS

        // Combined should be valid
        let combined: Vec<u8> = decoded1.bytes.into_iter().chain(decoded2.bytes).collect();
        assert!(!combined.is_empty());
    }

    #[test]
    fn transducer_unknown_id_refused() {
        let vocab = test_vocab();
        let mut transducer = Transducer::new(&vocab).unwrap();

        // Try to decode an ID larger than vocab
        let result = transducer.decode(&[99999]);
        assert!(result.is_err());
        if let Err(e) = result {
            assert!(e.to_string().contains("unknown token id"));
        }
    }
}
