//! Rules AI-X1 and AI-X2: what tokenizer a checkpoint has, and the transducer
//! program compiled for it (ONE_MIND.md section 3.4.6, item 4).
//!
//! Provenance: written in this repository (packets P2-29 and P2-30,
//! ONE_MIND.md §3.4.6 item 4 and rules AI-X1 and AI-X2). No source file is
//! carried.

use std::fmt;

use om_ir::text::{ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, Vocabulary};
use om_ir::OmError;
use om_transduce::{compile, TransducerProgram};

/// Rule AI-X1: the class of a tokenizer, read from the typed vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizerClass {
    /// Byte-pair encoding over bytes, words cut by `split`, the text put in
    /// NFC first when `nfc` is set.
    BytePairOverBytes { nfc: bool, split: SplitPattern },
}

impl fmt::Display for TokenizerClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerClass::BytePairOverBytes { nfc, split } => write!(
                f,
                "byte-pair encoding over bytes; normalizer {}; split rule {split:?}",
                if *nfc { "NFC" } else { "none" }
            ),
        }
    }
}

/// What AtomaIntelligence resolves for a checkpoint's tokenizer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerPlan {
    pub class: TokenizerClass,
    /// Rule AI-X2: the compiled program; its digest is its identity.
    pub program: TransducerProgram,
}

/// Rules AI-X1 and AI-X2. A vocabulary whose steps the compiler does not have
/// is refused by the compiler with `H-TOKENIZER-01` and the step's name; this
/// function adds no second opinion.
pub fn tokenizer_plan(v: &Vocabulary) -> Result<TokenizerPlan, OmError> {
    let program = compile(v)?;
    let nfc = v.normalizer().contains(&NormalizerStep::Nfc);
    let split = v.pre_tokenizer().iter().find_map(|s| match s {
        PreTokenizerStep::SplitIsolated(rule) => Some(*rule),
        PreTokenizerStep::ByteLevel => None,
    });
    let class = match (v.model(), split) {
        (ModelKind::BytePairOverBytes, Some(split)) => {
            TokenizerClass::BytePairOverBytes { nfc, split }
        }
        (ModelKind::BytePairOverBytes, None) => {
            // `compile` accepts only a split step followed by the byte-level
            // step, so a vocabulary without a split rule was refused above.
            return Err(OmError::Refused(
                "intel.tokenizer: the compiler accepted a vocabulary with no split rule (rule=AI-X1)"
                    .into(),
            ));
        }
    };
    Ok(TokenizerPlan { class, program })
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::{Merge, VocabularyParts};

    fn parts() -> VocabularyParts {
        VocabularyParts {
            piece_bytes: b"abab".to_vec(),
            piece_ends: vec![1, 2, 4],
            merges: vec![Merge {
                first: 0,
                second: 1,
                merged: 2,
            }],
            normalizer: vec![NormalizerStep::Nfc],
            pre_tokenizer: vec![
                PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
                PreTokenizerStep::ByteLevel,
            ],
            model: ModelKind::BytePairOverBytes,
            added: vec![],
            bos: None,
            eos: None,
            pad: None,
        }
    }

    #[test]
    fn the_class_states_the_model_the_normalizer_and_the_split_rule() {
        let plan = tokenizer_plan(&Vocabulary::new(parts(), [1; 32]).unwrap()).unwrap();
        assert_eq!(
            plan.class,
            TokenizerClass::BytePairOverBytes {
                nfc: true,
                split: SplitPattern::ContractionWordDigitPunctSpace
            }
        );
        assert_eq!(
            plan.class.to_string(),
            "byte-pair encoding over bytes; normalizer NFC; split rule ContractionWordDigitPunctSpace"
        );
        assert_eq!(plan.program.ingress(b"ab").unwrap().ids, [2]);
    }

    #[test]
    fn the_program_identity_follows_the_vocabulary_digest() {
        let a = tokenizer_plan(&Vocabulary::new(parts(), [1; 32]).unwrap()).unwrap();
        let b = tokenizer_plan(&Vocabulary::new(parts(), [1; 32]).unwrap()).unwrap();
        let c = tokenizer_plan(&Vocabulary::new(parts(), [2; 32]).unwrap()).unwrap();
        assert_eq!(a.program.digest(), b.program.digest());
        assert_ne!(a.program.digest(), c.program.digest());
    }

    #[test]
    fn a_vocabulary_the_compiler_lacks_a_step_for_is_refused_with_the_hole() {
        let mut p = parts();
        p.pre_tokenizer = vec![PreTokenizerStep::ByteLevel];
        let got = tokenizer_plan(&Vocabulary::new(p, [1; 32]).unwrap());
        assert_eq!(
            got.unwrap_err(),
            OmError::Refused(
                "transduce.compile: the vocabulary uses a step the transducer does not have (hole=H-TOKENIZER-01, step=pre_tokenizer, steps=[ByteLevel])".into()
            )
        );
    }
}
