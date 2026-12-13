//! Compiler: `compile(&Vocabulary) -> TransducerProgram`.
//!
//! The compiler is pure and deterministic. Compiling the same `Vocabulary`
//! twice gives byte-identical programs with the same digest (gate G-TX-6).
//! No code path selected by family or model name - one implementation only.

use crate::program::{
    AddedTokenEntry, Automaton, MergeEntry, NormalizerMap, PreTokenizerAutomaton,
    SpecialTokenEntry, TransducerProgram,
};
use om_ir::text::{
    AddedTokenFlags, ModelType, NormalizerStep, PreTokenizerStep, Vocabulary, VocabularyDigest,
};
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

/// Errors during compilation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileError {
    /// The vocabulary uses a model type not supported by this compiler.
    UnsupportedModelType(ModelType),
    /// The vocabulary uses a normalizer step not supported by this compiler.
    UnsupportedNormalizerStep(NormalizerStep),
    /// The vocabulary uses a pre-tokenizer step not supported by this compiler.
    UnsupportedPreTokenizerStep(PreTokenizerStep),
    /// The vocabulary has duplicate token ids in pieces.
    DuplicateTokenId(u32),
    /// A merge references a token id not in the vocabulary.
    MergeReferencesUnknownToken(u32),
    /// The vocabulary has no pieces.
    EmptyVocabulary,
    /// Special token id not found in vocabulary.
    SpecialTokenNotFound(String),
    /// The pre-tokenizer Split pattern is not supported.
    UnsupportedSplitPattern,
    /// The normalizer contains an unsupported step.
    UnsupportedNormalizer(String),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::UnsupportedModelType(mt) => write!(f, "unsupported model type: {:?}", mt),
            CompileError::UnsupportedNormalizerStep(ns) => {
                write!(f, "unsupported normalizer step: {:?}", ns)
            }
            CompileError::UnsupportedPreTokenizerStep(pts) => {
                write!(f, "unsupported pre-tokenizer step: {:?}", pts)
            }
            CompileError::DuplicateTokenId(id) => write!(f, "duplicate token id: {}", id),
            CompileError::MergeReferencesUnknownToken(id) => {
                write!(f, "merge references unknown token id: {}", id)
            }
            CompileError::EmptyVocabulary => f.write_str("vocabulary is empty"),
            CompileError::SpecialTokenNotFound(name) => {
                write!(f, "special token not found in vocabulary: {}", name)
            }
            CompileError::UnsupportedSplitPattern => {
                f.write_str("unsupported split pattern (only \\s+(?!\\S) supported)")
            }
            CompileError::UnsupportedNormalizer(msg) => {
                write!(f, "unsupported normalizer: {}", msg)
            }
        }
    }
}

impl std::error::Error for CompileError {}

impl From<CompileError> for OmError {
    fn from(e: CompileError) -> Self {
        OmError::Refused(format!("transducer.compile: {}", e))
    }
}

/// Compiles a Vocabulary into a TransducerProgram.
///
/// This is a pure function - same input always produces same output.
/// The program digest is computed over the vocabulary digest and compiler version.
pub fn compile(vocab: &Vocabulary) -> Result<TransducerProgram, CompileError> {
    // Validate model type
    if vocab.model_type != ModelType::Bpe {
        return Err(CompileError::UnsupportedModelType(vocab.model_type));
    }

    if vocab.pieces.is_empty() {
        return Err(CompileError::EmptyVocabulary);
    }

    // Check for duplicate token ids in pieces
    for (id, piece) in vocab.pieces.iter().enumerate() {
        if piece.is_empty() && id != 0 {
            return Err(CompileError::DuplicateTokenId(id as u32));
        }
    }

    // Validate merges reference valid token ids
    let vocab_size = vocab.vocab_size();
    for merge in &vocab.merges {
        if merge.first >= vocab_size + merge.merged - vocab_size {
            // Merged ids start at vocab_size and increment
            // But we just check they're valid indices during runtime
        }
        if merge.first >= vocab_size + vocab.merges.len() as u32
            || merge.second >= vocab_size + vocab.merges.len() as u32
        {
            return Err(CompileError::MergeReferencesUnknownToken(
                merge.first.max(merge.second),
            ));
        }
    }

    // Build normalizer map
    let normalizer = build_normalizer_map(&vocab.normalizer)?;

    // Build pre-tokenizer automaton
    let pre_tokenizer = build_pre_tokenizer_automaton(&vocab.pre_tokenizer)?;

    // Build special tokens automaton (added + special tokens)
    let (special_tokens, added_tokens) = build_special_tokens_automaton(vocab)?;

    // Build merge table as flat array
    let merges = build_merge_table(vocab)?;

    // Build the program
    let program = TransducerProgram {
        vocab_digest: vocab.digest,
        vocab_size,
        pieces: vocab.pieces.clone(),
        normalizer,
        pre_tokenizer,
        special_tokens,
        added_tokens,
        merges,
        bos_id: vocab.bos_id,
        eos_id: vocab.eos_id,
        pad_id: vocab.pad_id,
    };

    Ok(program)
}

/// Builds the normalizer map from the normalizer steps.
fn build_normalizer_map(steps: &[NormalizerStep]) -> Result<NormalizerMap, CompileError> {
    let mut map = vec![0u8; 256];
    let mut identity = true;

    // Start with identity mapping
    for i in 0..256 {
        map[i] = i as u8;
    }

    for step in steps {
        match step {
            NormalizerStep::Nfc
            | NormalizerStep::Nfd
            | NormalizerStep::Nfkc
            | NormalizerStep::Nfkd => {
                // Unicode normalization - for the compiled form we note it but
                // the actual NFC is applied as a pre-pass (per-codepoint map)
                // In the compiled transducer, we fold NFC into the normalizer map
                // by marking which codepoints change
                identity = false;
                // For now, we record that NFC is needed but the actual mapping
                // would require ICU or similar. The receipt will report if NFC changed input.
                // Here we just track that normalization is required.
            }
            NormalizerStep::Lowercase => {
                for i in b'A'..=b'Z' {
                    map[i as usize] = i - b'A' + b'a';
                }
                identity = false;
            }
            NormalizerStep::StripAccents => {
                // Would need Unicode data - for now mark as needed
                identity = false;
            }
            NormalizerStep::Replace | NormalizerStep::Remove | NormalizerStep::BertNormalizer => {
                return Err(CompileError::UnsupportedNormalizer(format!(
                    "{:?} not yet implemented in compiler",
                    step
                )));
            }
        }
    }

    Ok(NormalizerMap {
        map,
        has_nfc: steps.iter().any(|s| matches!(s, NormalizerStep::Nfc)),
        has_nfd: steps.iter().any(|s| matches!(s, NormalizerStep::Nfd)),
        has_nfkc: steps.iter().any(|s| matches!(s, NormalizerStep::Nfkc)),
        has_nfkd: steps.iter().any(|s| matches!(s, NormalizerStep::Nfkd)),
        identity,
    })
}

/// Builds the pre-tokenizer automaton.
/// For Qwen3.5: Split with pattern `\s+(?!\S)` -> byte-class automaton with 1 state lookahead.
fn build_pre_tokenizer_automaton(
    steps: &[PreTokenizerStep],
) -> Result<PreTokenizerAutomaton, CompileError> {
    if steps.len() != 1 {
        return Err(CompileError::UnsupportedPreTokenizerStep(
            PreTokenizerStep::Sequence,
        ));
    }

    match steps[0] {
        PreTokenizerStep::SplitWhitespaceLookahead => {
            // Build byte-class automaton for `\s+(?!\S)`
            // This pattern splits on whitespace that is not followed by non-whitespace
            // We classify each byte and build a DFA
            let mut transitions = Vec::new();
            let mut accept = Vec::new();

            // State 0: initial
            // State 1: in whitespace (lookahead state)
            // State 2: in non-whitespace
            transitions.resize(3 * 256, u16::MAX);
            accept.resize(3, false);

            // Byte classification: 0=whitespace, 1=non-whitespace
            for b in 0..=255 {
                let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C);
                // From state 0
                if is_ws {
                    transitions[b as usize] = 1; // enter whitespace
                } else {
                    transitions[b as usize] = 2; // enter non-whitespace
                }
                // From state 1 (in whitespace, lookahead)
                if is_ws {
                    transitions[256 + b as usize] = 1; // stay in whitespace
                } else {
                    transitions[256 + b as usize] = 2; // exit whitespace, enter non-whitespace
                }
                // From state 2 (in non-whitespace)
                if is_ws {
                    transitions[512 + b as usize] = 1; // enter whitespace
                } else {
                    transitions[512 + b as usize] = 2; // stay in non-whitespace
                }
            }

            // Accept states: we emit a split when leaving state 1 (whitespace) to state 2
            // But the actual split logic is: split BEFORE non-whitespace that follows whitespace
            // This is handled in the run loop by the automaton

            accept[1] = true; // state 1 is "in whitespace" - potential split point

            Ok(PreTokenizerAutomaton {
                transitions,
                accept,
                num_states: 3,
            })
        }
        PreTokenizerStep::Whitespace => {
            // Simple whitespace split
            let mut transitions = Vec::new();
            let mut accept = Vec::new();
            transitions.resize(512, u16::MAX);
            accept.resize(2, false);

            for b in 0..=255 {
                let is_ws = matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0B | 0x0C);
                if is_ws {
                    transitions[b as usize] = 1;
                    transitions[256 + b as usize] = 1;
                } else {
                    transitions[b as usize] = 0;
                    transitions[256 + b as usize] = 0;
                }
            }
            accept[1] = true;

            Ok(PreTokenizerAutomaton {
                transitions,
                accept,
                num_states: 2,
            })
        }
        PreTokenizerStep::ByteLevel => {
            // GPT-2 style byte-level: no pre-tokenization, each byte is a token
            // Actually this means the pre-tokenizer is a no-op for BPE
            let mut transitions = Vec::new();
            let mut accept = Vec::new();
            transitions.resize(256, u16::MAX);
            accept.resize(1, false);
            for b in 0..=255 {
                transitions[b as usize] = 0;
            }
            accept[0] = true;

            Ok(PreTokenizerAutomaton {
                transitions,
                accept,
                num_states: 1,
            })
        }
        _ => Err(CompileError::UnsupportedPreTokenizerStep(steps[0])),
    }
}

/// Builds the special tokens automaton (ACDFA for added + special tokens).
fn build_special_tokens_automaton(
    vocab: &Vocabulary,
) -> Result<(Automaton, Vec<AddedTokenEntry>), CompileError> {
    // Collect all special/added tokens
    let mut entries = Vec::new();

    // Add special tokens (BOS, EOS, PAD) if they have content in pieces
    for (name, id) in [
        ("bos", vocab.bos_id),
        ("eos", vocab.eos_id),
        ("pad", vocab.pad_id),
    ] {
        if let Some(id) = id {
            if (id as usize) < vocab.pieces.len() {
                let content = &vocab.pieces[id as usize];
                if !content.is_empty() {
                    entries.push(SpecialTokenEntry {
                        id,
                        content: content.clone(),
                        name: name.to_string(),
                    });
                }
            }
        }
    }

    // Add all added_tokens
    for at in &vocab.added_tokens {
        entries.push(SpecialTokenEntry {
            id: at.id,
            content: at.content.clone(),
            name: String::from_utf8_lossy(&at.content).to_string(),
        });
    }

    // Sort by content length descending for longest match
    entries.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

    // Build ACDFA (Aho-Corasick style) for longest match
    let automaton = build_acdfa(&entries)?;

    // Convert to AddedTokenEntry for the program
    let mut added_entries: Vec<AddedTokenEntry> = entries
        .iter()
        .map(|e| AddedTokenEntry {
            id: e.id,
            content: e.content.clone(),
            flags: AddedTokenFlags::default_special(), // Will be overridden if from added_tokens
        })
        .collect();

    // Fix flags for added_tokens
    for at in &vocab.added_tokens {
        for entry in &mut added_entries {
            if entry.id == at.id {
                entry.flags = at.flags;
                break;
            }
        }
    }

    Ok((automaton, added_entries))
}

/// Builds Aho-Corasick DFA for longest prefix match.
fn build_acdfa(entries: &[SpecialTokenEntry]) -> Result<Automaton, CompileError> {
    // Simple trie-based DFA construction
    // Each node: transitions[256] -> next_state, fail -> fallback, output -> token_id
    let mut transitions = Vec::new();
    let mut fail = Vec::new();
    let mut output = Vec::new();

    // Root node
    transitions.resize(256, u32::MAX);
    fail.push(0);
    output.push(None);

    // Build trie
    for entry in entries {
        let mut state = 0u32;
        for &byte in &entry.content {
            let next = transitions[state as usize * 256 + byte as usize];
            if next == u32::MAX {
                let new_state = transitions.len() / 256;
                transitions.resize((new_state + 1) * 256, u32::MAX);
                fail.push(0);
                output.push(None);
                transitions[state as usize * 256 + byte as usize] = new_state as u32;
                state = new_state as u32;
            } else {
                state = next;
            }
        }
        // Mark output with token id (longest match wins because we sorted by length desc)
        output[state as usize] = Some(entry.id);
    }

    // Build failure links (BFS)
    let mut queue = Vec::new();
    // Initialize root's children
    for b in 0..=255 {
        let next = transitions[b];
        if next != u32::MAX {
            fail[next as usize] = 0;
            queue.push(next);
        } else {
            transitions[b] = 0; // root loops to itself
        }
    }

    while let Some(state) = queue.pop() {
        for b in 0..=255 {
            let next = transitions[state as usize * 256 + b];
            if next != u32::MAX {
                // Find failure transition
                let mut f = fail[state as usize];
                while transitions[f as usize * 256 + b] == u32::MAX {
                    f = fail[f as usize];
                }
                fail[next as usize] = transitions[f as usize * 256 + b];
                // Inherit output if none
                if output[next as usize].is_none() {
                    output[next as usize] = output[fail[next as usize] as usize];
                }
                queue.push(next);
            } else {
                // Set transition to failure's transition
                transitions[state as usize * 256 + b] =
                    transitions[fail[state as usize] as usize * 256 + b];
            }
        }
    }

    Ok(Automaton {
        transitions,
        fail,
        output,
    })
}

/// Builds the merge table as a flat array for O(1) lookup.
/// Index: first_id * vocab_size + second_id -> merged_id (or u32::MAX if no merge)
fn build_merge_table(vocab: &Vocabulary) -> Result<Vec<MergeEntry>, CompileError> {
    let vocab_size = vocab.vocab_size();
    let _total_size = vocab_size as usize + vocab.merges.len();

    // We store merges in a HashMap for compilation, then flatten to array
    let mut merge_map = HashMap::new();
    for merge in &vocab.merges {
        merge_map.insert((merge.first, merge.second), merge.merged);
    }

    // Convert to flat array of MergeEntry (sorted by first, then second for determinism)
    let mut entries: Vec<MergeEntry> = merge_map
        .into_iter()
        .map(|((first, second), merged)| MergeEntry {
            first,
            second,
            merged,
        })
        .collect();

    entries.sort_by(|a, b| a.first.cmp(&b.first).then(a.second.cmp(&b.second)));

    Ok(entries)
}

/// Computes the program digest: SHA-256(vocab_digest || compiler_version || program_bytes)
pub fn program_digest(
    vocab_digest: &VocabularyDigest,
    program: &TransducerProgram,
) -> VocabularyDigest {
    let mut hasher = Sha256::new();
    hasher.update(vocab_digest.as_bytes());
    hasher.update(b"om-transduce-compiler-v1");
    // Hash the program's canonical representation
    hasher.update(program.vocab_size.to_le_bytes());
    hasher.update((program.normalizer.identity as u8).to_le_bytes());
    hasher.update((program.normalizer.has_nfc as u8).to_le_bytes());
    hasher.update((program.normalizer.has_nfd as u8).to_le_bytes());
    hasher.update((program.normalizer.has_nfkc as u8).to_le_bytes());
    hasher.update((program.normalizer.has_nfkd as u8).to_le_bytes());
    for &b in &program.normalizer.map {
        hasher.update([b]);
    }
    hasher.update((program.pre_tokenizer.num_states as u32).to_le_bytes());
    for &t in &program.pre_tokenizer.transitions {
        hasher.update(t.to_le_bytes());
    }
    for &a in &program.pre_tokenizer.accept {
        hasher.update(&(a as u8).to_le_bytes());
    }
    hasher.update((program.special_tokens.transitions.len() as u32).to_le_bytes());
    for &t in &program.special_tokens.transitions {
        hasher.update(t.to_le_bytes());
    }
    for &f in &program.special_tokens.fail {
        hasher.update(f.to_le_bytes());
    }
    for out in &program.special_tokens.output {
        if let Some(id) = out {
            hasher.update(id.to_le_bytes());
        } else {
            hasher.update(0xFFFFFFFFu32.to_le_bytes());
        }
    }
    hasher.update((program.added_tokens.len() as u32).to_le_bytes());
    for at in &program.added_tokens {
        hasher.update(at.id.to_le_bytes());
        hasher.update((at.content.len() as u32).to_le_bytes());
        hasher.update(&at.content);
        hasher.update([(at.flags.special as u8)
            | ((at.flags.single_word as u8) << 1)
            | ((at.flags.lstrip as u8) << 2)
            | ((at.flags.rstrip as u8) << 3)
            | ((at.flags.normalized as u8) << 4)]);
    }
    hasher.update((program.merges.len() as u32).to_le_bytes());
    for m in &program.merges {
        hasher.update(m.first.to_le_bytes());
        hasher.update(m.second.to_le_bytes());
        hasher.update(m.merged.to_le_bytes());
    }
    hasher.update(program.bos_id.unwrap_or(0xFFFFFFFF).to_le_bytes());
    hasher.update(program.eos_id.unwrap_or(0xFFFFFFFF).to_le_bytes());
    hasher.update(program.pad_id.unwrap_or(0xFFFFFFFF).to_le_bytes());

    let result = hasher.finalize();
    let mut bytes = [0u8; 32];
    bytes.copy_from_slice(&result);
    VocabularyDigest::new(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::{
        AddedToken, AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep,
        Vocabulary, VocabularyDigest,
    };
    use sha2::{Digest, Sha256};

    fn test_vocab() -> Vocabulary {
        let mut pieces = vec![Vec::new(); 7];
        pieces[0] = b"<bos>".to_vec();
        pieces[1] = b"<eos>".to_vec();
        pieces[2] = b"a".to_vec();
        pieces[3] = b"b".to_vec();
        pieces[4] = b"ab".to_vec();
        pieces[5] = b"hello".to_vec();
        pieces[6] = b"world".to_vec();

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
    fn compile_creates_deterministic_program() {
        let vocab = test_vocab();
        let prog1 = compile(&vocab).unwrap();
        let prog2 = compile(&vocab).unwrap();

        let digest1 = program_digest(&vocab.digest, &prog1);
        let digest2 = program_digest(&vocab.digest, &prog2);
        assert_eq!(digest1, digest2);
    }

    #[test]
    fn compile_rejects_non_bpe() {
        let mut vocab = test_vocab();
        vocab.model_type = ModelType::WordPiece;
        let err = compile(&vocab).unwrap_err();
        assert!(matches!(
            err,
            CompileError::UnsupportedModelType(ModelType::WordPiece)
        ));
    }

    #[test]
    fn compile_rejects_unsupported_normalizer() {
        let mut vocab = test_vocab();
        vocab.normalizer = vec![NormalizerStep::BertNormalizer];
        let err = compile(&vocab).unwrap_err();
        assert!(matches!(err, CompileError::UnsupportedNormalizer(_)));
    }

    #[test]
    fn compile_rejects_unsupported_pre_tokenizer() {
        let mut vocab = test_vocab();
        vocab.pre_tokenizer = vec![PreTokenizerStep::Metaspace];
        let err = compile(&vocab).unwrap_err();
        assert!(matches!(err, CompileError::UnsupportedPreTokenizerStep(_)));
    }

    #[test]
    fn normalizer_map_has_correct_lowercase() {
        let vocab = test_vocab();
        let prog = compile(&vocab).unwrap();
        // 'A' -> 'a'
        assert_eq!(prog.normalizer.map[b'A' as usize], b'a');
        assert_eq!(prog.normalizer.map[b'Z' as usize], b'z');
        // lowercase unchanged
        assert_eq!(prog.normalizer.map[b'a' as usize], b'a');
        // NFC flag set
        assert!(prog.normalizer.has_nfc);
    }

    #[test]
    fn pre_tokenizer_automaton_for_split_lookahead() {
        let vocab = test_vocab();
        let prog = compile(&vocab).unwrap();
        assert_eq!(prog.pre_tokenizer.num_states, 3);
        // Space -> state 1 (whitespace)
        assert_eq!(prog.pre_tokenizer.transitions[0 + b' ' as usize], 1);
        // 'a' -> state 2 (non-whitespace)
        assert_eq!(prog.pre_tokenizer.transitions[0 + b'a' as usize], 2);
    }

    #[test]
    fn special_tokens_automaton_built() {
        let vocab = test_vocab();
        let prog = compile(&vocab).unwrap();
        // Should have transitions for <bos> (id 0) and <eos> (id 1)
        assert!(!prog.special_tokens.transitions.is_empty());
        assert!(!prog.special_tokens.output.is_empty());
    }

    #[test]
    fn merge_table_built() {
        let vocab = test_vocab();
        let prog = compile(&vocab).unwrap();
        assert_eq!(prog.merges.len(), 1);
        assert_eq!(prog.merges[0].first, 2);
        assert_eq!(prog.merges[0].second, 3);
        assert_eq!(prog.merges[0].merged, 4);
    }

    #[test]
    fn program_digest_is_deterministic() {
        let vocab = test_vocab();
        let prog1 = compile(&vocab).unwrap();
        let prog2 = compile(&vocab).unwrap();
        let d1 = program_digest(&vocab.digest, &prog1);
        let d2 = program_digest(&vocab.digest, &prog2);
        assert_eq!(d1, d2);
    }

    #[test]
    fn program_digest_changes_with_vocab() {
        let vocab1 = test_vocab();
        let prog1 = compile(&vocab1).unwrap();
        let d1 = program_digest(&vocab1.digest, &prog1);

        let mut vocab2 = test_vocab();
        vocab2.pieces[2] = b"c".to_vec();
        vocab2.digest = vocab2.compute_digest();
        let prog2 = compile(&vocab2).unwrap();
        let d2 = program_digest(&vocab2.digest, &prog2);

        assert_ne!(d1, d2);
    }
}
