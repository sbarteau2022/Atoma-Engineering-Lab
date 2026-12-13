//! Reads `tokenizer.json` and `tokenizer_config.json` into `om_ir::text::Vocabulary`.
//!
//! Provenance: ONE_MIND.md §3.4.6 items 1 and 2, packet P2-29.
//! The reference tokenizer files are Qwen3.5-0.8B's: NFC normalizer, split
//! pre-tokenizer with pattern `\s+(?!\S)`, BPE with 248,044 pieces and
//! 247,587 merges, 33 added tokens.

use crate::cfg::{as_array, as_str, as_u32, parse, refuse, Obj};
use om_ir::text::{
    AddedToken, AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep, Vocabulary,
    VocabularyDigest,
};
use om_ir::OmError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

/// Reads the vocabulary from a checkpoint directory.
///
/// Looks for `tokenizer.json` and `tokenizer_config.json` in the directory.
/// Returns a typed `Vocabulary` with a content digest.
pub fn vocabulary(dir: &Path) -> Result<Vocabulary, OmError> {
    let tokenizer_path = dir.join("tokenizer.json");
    let tokenizer_bytes = fs::read(&tokenizer_path).map_err(|e| {
        refuse(
            "vocabulary.tokenizer_json",
            "cannot read tokenizer.json",
            format!("path={}, error={}", tokenizer_path.display(), e),
        )
    })?;

    let tokenizer_json: Value = parse(&String::from_utf8_lossy(&tokenizer_bytes))?;

    // Read tokenizer_config.json if present (for special token ids)
    let config_path = dir.join("tokenizer_config.json");
    let config_json = if config_path.is_file() {
        let config_bytes = fs::read(&config_path).map_err(|e| {
            refuse(
                "vocabulary.tokenizer_config_json",
                "cannot read tokenizer_config.json",
                format!("path={}, error={}", config_path.display(), e),
            )
        })?;
        Some(parse(&String::from_utf8_lossy(&config_bytes))?)
    } else {
        None
    };

    build_vocabulary(&tokenizer_json, config_json.as_ref())
}

/// Builds the Vocabulary from parsed JSON values.
fn build_vocabulary(
    tokenizer_json: &Value,
    config_json: Option<&Value>,
) -> Result<Vocabulary, OmError> {
    let tokenizer_obj = tokenizer_json.as_object().ok_or_else(|| {
        refuse(
            "vocabulary.tokenizer_json",
            "must be a JSON object",
            "got=non_object",
        )
    })?;

    // Read model type and vocab/merges
    let model_type = read_model_type(tokenizer_obj)?;
    let (pieces, merges) = read_model_vocab_and_merges(tokenizer_obj, model_type)?;

    // Read normalizer
    let normalizer = read_normalizer(tokenizer_obj)?;

    // Read pre-tokenizer
    let pre_tokenizer = read_pre_tokenizer(tokenizer_obj)?;

    // Read added tokens
    let added_tokens = read_added_tokens(tokenizer_obj)?;

    // Read special token ids from tokenizer_config.json
    let (bos_id, eos_id, pad_id) = read_special_token_ids(config_json, &pieces, &added_tokens)?;

    // Build vocabulary without digest first
    let mut vocab = Vocabulary {
        pieces,
        merges,
        normalizer,
        pre_tokenizer,
        model_type,
        added_tokens,
        bos_id,
        eos_id,
        pad_id,
        digest: VocabularyDigest::new([0; 32]),
    };

    // Compute and set digest
    vocab.digest = vocab.compute_digest();

    Ok(vocab)
}

/// Reads the model type and returns it.
fn read_model_type(obj: &Obj) -> Result<ModelType, OmError> {
    let model = obj
        .get("model")
        .and_then(|v| v.as_object())
        .ok_or_else(|| refuse("vocabulary.model", "missing or not an object", "key=model"))?;

    let type_val = model
        .get("type")
        .ok_or_else(|| refuse("vocabulary.model.type", "missing", "key=type"))?;
    let type_str = as_str("model.type", type_val)?;
    ModelType::from_name(type_str).ok_or_else(|| {
        refuse(
            "vocabulary.model.type",
            "unsupported model type",
            format!("got={type_str}, supported=bpe,wordpiece,unigram,wordlevel"),
        )
    })
}

/// Reads the vocabulary pieces and merges from the model object.
fn read_model_vocab_and_merges(
    obj: &Obj,
    model_type: ModelType,
) -> Result<(Vec<Vec<u8>>, Vec<Merge>), OmError> {
    match model_type {
        ModelType::Bpe => read_bpe_vocab_and_merges(obj),
        ModelType::WordPiece => Err(refuse(
            "vocabulary.model",
            "WordPiece not yet implemented",
            "model_type=wordpiece",
        )),
        ModelType::Unigram => Err(refuse(
            "vocabulary.model",
            "Unigram not yet implemented",
            "model_type=unigram",
        )),
        ModelType::WordLevel => Err(refuse(
            "vocabulary.model",
            "WordLevel not yet implemented",
            "model_type=wordlevel",
        )),
    }
}

/// Reads BPE vocabulary and merges.
fn read_bpe_vocab_and_merges(obj: &Obj) -> Result<(Vec<Vec<u8>>, Vec<Merge>), OmError> {
    let model = obj
        .get("model")
        .and_then(|v| v.as_object())
        .ok_or_else(|| refuse("vocabulary.model", "missing BPE model object", "key=model"))?;

    // Read vocab: map from token string to id
    let vocab_obj = model
        .get("vocab")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            refuse(
                "vocabulary.model.vocab",
                "missing or not an object",
                "key=vocab",
            )
        })?;

    // Determine vocab size from max id
    let mut max_id = 0u32;
    for (_, id_val) in vocab_obj {
        let id = as_u32("vocab.value", id_val)?;
        if id > max_id {
            max_id = id;
        }
    }
    let vocab_size = max_id + 1;

    // Build pieces array indexed by id
    let mut pieces = vec![Vec::new(); vocab_size as usize];
    for (token, id_val) in vocab_obj {
        let id = as_u32("vocab.value", id_val)?;
        let bytes = token.as_bytes().to_vec();
        if (id as usize) < pieces.len() {
            pieces[id as usize] = bytes;
        } else {
            return Err(refuse(
                "vocabulary.model.vocab",
                "token id exceeds vocab size",
                format!("id={id}, vocab_size={vocab_size}"),
            ));
        }
    }

    // Verify no empty pieces (except possibly id 0)
    for (i, piece) in pieces.iter().enumerate() {
        if piece.is_empty() && i != 0 {
            return Err(refuse(
                "vocabulary.model.vocab",
                "empty piece at non-zero id",
                format!("id={i}"),
            ));
        }
    }

    // Read merges: array of "token1 token2" strings
    let merges_arr = model
        .get("merges")
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            refuse(
                "vocabulary.model.merges",
                "missing or not an array",
                "key=merges",
            )
        })?;

    let mut merges = Vec::with_capacity(merges_arr.len());
    for (rank, merge_val) in merges_arr.iter().enumerate() {
        let merge_str = as_str("merges.item", merge_val)?;
        let parts: Vec<&str> = merge_str.split(' ').collect();
        if parts.len() != 2 {
            return Err(refuse(
                "vocabulary.model.merges",
                "merge must be two tokens separated by space",
                format!("rank={rank}, got={merge_str}"),
            ));
        }

        // Look up token ids
        let first_id = vocab_obj
            .get(parts[0])
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                refuse(
                    "vocabulary.model.merges",
                    "first token not in vocab",
                    format!("rank={rank}, token={}", parts[0]),
                )
            })?;

        let second_id = vocab_obj
            .get(parts[1])
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                refuse(
                    "vocabulary.model.merges",
                    "second token not in vocab",
                    format!("rank={rank}, token={}", parts[1]),
                )
            })?;

        // Merged id is vocab_size + rank
        let merged_id = vocab_size + rank as u32;

        merges.push(Merge {
            first: first_id,
            second: second_id,
            merged: merged_id,
        });
    }

    Ok((pieces, merges))
}

/// Reads the normalizer pipeline.
fn read_normalizer(obj: &Obj) -> Result<Vec<NormalizerStep>, OmError> {
    let normalizer_val = match obj.get("normalizer") {
        Some(v) => v,
        None => return Ok(Vec::new()), // No normalizer is valid
    };

    let normalizer_obj = normalizer_val.as_object().ok_or_else(|| {
        refuse(
            "vocabulary.normalizer",
            "must be an object",
            "got=non_object",
        )
    })?;

    // Check type
    let type_val = normalizer_obj
        .get("type")
        .ok_or_else(|| refuse("vocabulary.normalizer.type", "missing", "key=type"))?;
    let type_str = as_str("normalizer.type", type_val)?;

    match type_str {
        "Sequence" => read_normalizer_sequence(normalizer_obj),
        "NFC" => Ok(vec![NormalizerStep::Nfc]),
        "NFD" => Ok(vec![NormalizerStep::Nfd]),
        "NFKC" => Ok(vec![NormalizerStep::Nfkc]),
        "NFKD" => Ok(vec![NormalizerStep::Nfkd]),
        "Lowercase" => Ok(vec![NormalizerStep::Lowercase]),
        "StripAccents" => Ok(vec![NormalizerStep::StripAccents]),
        "Replace" => Ok(vec![NormalizerStep::Replace]),
        "Remove" => Ok(vec![NormalizerStep::Remove]),
        "BertNormalizer" => Ok(vec![NormalizerStep::BertNormalizer]),
        _ => Err(refuse(
            "vocabulary.normalizer.type",
            "unsupported normalizer type",
            format!("got={type_str}, supported=Sequence,NFC,NFD,NFKC,NFKD,Lowercase,StripAccents,Replace,Remove,BertNormalizer"),
        )),
    }
}

/// Reads a Sequence normalizer.
fn read_normalizer_sequence(obj: &Obj) -> Result<Vec<NormalizerStep>, OmError> {
    let normalizers_val = obj.get("normalizers").ok_or_else(|| {
        refuse(
            "vocabulary.normalizer.normalizers",
            "missing",
            "key=normalizers",
        )
    })?;
    let normalizers_arr = as_array("normalizer.normalizers", normalizers_val)?;

    let mut steps = Vec::with_capacity(normalizers_arr.len());
    for (i, norm_val) in normalizers_arr.iter().enumerate() {
        let _norm_obj = norm_val.as_object().ok_or_else(|| {
            refuse(
                "vocabulary.normalizer.normalizers",
                "normalizer must be an object",
                format!("index={i}"),
            )
        })?;

        let type_val = norm_val.get("type").ok_or_else(|| {
            refuse(
                "vocabulary.normalizer.normalizers.type",
                "missing",
                format!("index={i}"),
            )
        })?;
        let type_str = as_str("normalizer.type", type_val)?;

        let step = NormalizerStep::from_name(type_str).ok_or_else(|| {
            refuse(
                "vocabulary.normalizer.normalizers",
                "unsupported normalizer in sequence",
                format!("index={i}, got={type_str}"),
            )
        })?;

        steps.push(step);
    }

    Ok(steps)
}

/// Reads the pre-tokenizer pipeline.
fn read_pre_tokenizer(obj: &Obj) -> Result<Vec<PreTokenizerStep>, OmError> {
    let pre_tokenizer_val = match obj.get("pre_tokenizer") {
        Some(v) => v,
        None => return Ok(Vec::new()), // No pre-tokenizer is valid
    };

    let pre_tokenizer_obj = pre_tokenizer_val.as_object().ok_or_else(|| {
        refuse(
            "vocabulary.pre_tokenizer",
            "must be an object",
            "got=non_object",
        )
    })?;

    // Check type
    let type_val = pre_tokenizer_obj
        .get("type")
        .ok_or_else(|| refuse("vocabulary.pre_tokenizer.type", "missing", "key=type"))?;
    let type_str = as_str("pre_tokenizer.type", type_val)?;

    match type_str {
        "Sequence" => read_pre_tokenizer_sequence(pre_tokenizer_obj),
        "Split" => read_pre_tokenizer_split(pre_tokenizer_obj),
        "ByteLevel" => Ok(vec![PreTokenizerStep::ByteLevel]),
        "WordLevel" => Ok(vec![PreTokenizerStep::WordLevel]),
        "Whitespace" => Ok(vec![PreTokenizerStep::Whitespace]),
        "Char" => Ok(vec![PreTokenizerStep::Char]),
        "Punctuation" => Ok(vec![PreTokenizerStep::Punctuation]),
        "Digits" => Ok(vec![PreTokenizerStep::Digits]),
        "Metaspace" => Ok(vec![PreTokenizerStep::Metaspace]),
        _ => Err(refuse(
            "vocabulary.pre_tokenizer.type",
            "unsupported pre-tokenizer type",
            format!("got={type_str}, supported=Sequence,Split,ByteLevel,WordLevel,Whitespace,Char,Punctuation,Digits,Metaspace"),
        )),
    }
}

/// Reads a Sequence pre-tokenizer.
fn read_pre_tokenizer_sequence(obj: &Obj) -> Result<Vec<PreTokenizerStep>, OmError> {
    let pre_tokenizers_val = obj.get("pre_tokenizers").ok_or_else(|| {
        refuse(
            "vocabulary.pre_tokenizer.pre_tokenizers",
            "missing",
            "key=pre_tokenizers",
        )
    })?;
    let pre_tokenizers_arr = as_array("pre_tokenizer.pre_tokenizers", pre_tokenizers_val)?;

    let mut steps = Vec::with_capacity(pre_tokenizers_arr.len());
    for (i, pt_val) in pre_tokenizers_arr.iter().enumerate() {
        let _pt_obj = pt_val.as_object().ok_or_else(|| {
            refuse(
                "vocabulary.pre_tokenizer.pre_tokenizers",
                "pre-tokenizer must be an object",
                format!("index={i}"),
            )
        })?;

        let type_val = pt_val.get("type").ok_or_else(|| {
            refuse(
                "vocabulary.pre_tokenizer.pre_tokenizers.type",
                "missing",
                format!("index={i}"),
            )
        })?;
        let type_str = as_str("pre_tokenizer.type", type_val)?;

        let step = PreTokenizerStep::from_name(type_str).ok_or_else(|| {
            refuse(
                "vocabulary.pre_tokenizer.pre_tokenizers",
                "unsupported pre-tokenizer in sequence",
                format!("index={i}, got={type_str}"),
            )
        })?;

        steps.push(step);
    }

    Ok(steps)
}

/// Reads a Split pre-tokenizer.
/// Qwen3.5 uses Split with pattern `\s+(?!\S)` (whitespace with negative lookahead).
fn read_pre_tokenizer_split(obj: &Obj) -> Result<Vec<PreTokenizerStep>, OmError> {
    // Check the pattern - Qwen3.5 uses `\s+(?!\S)`
    let pattern_val = obj
        .get("pattern")
        .or_else(|| obj.get("regex"))
        .ok_or_else(|| {
            refuse(
                "vocabulary.pre_tokenizer.pattern",
                "missing pattern or regex",
                "keys=pattern,regex",
            )
        })?;
    let pattern = as_str("pre_tokenizer.pattern", pattern_val)?;

    // We only support the specific Qwen3.5 pattern for now
    if pattern == r"\s+(?!\S)" {
        Ok(vec![PreTokenizerStep::SplitWhitespaceLookahead])
    } else {
        Err(refuse(
            "vocabulary.pre_tokenizer.pattern",
            "unsupported split pattern",
            format!("got={pattern}, supported=\\s+(?!\\S)"),
        ))
    }
}

/// Reads added tokens.
fn read_added_tokens(obj: &Obj) -> Result<Vec<AddedToken>, OmError> {
    let added_tokens_val = match obj.get("added_tokens") {
        Some(v) => v,
        None => return Ok(Vec::new()),
    };

    let added_tokens_arr = as_array("vocabulary.added_tokens", added_tokens_val)?;

    let mut added_tokens = Vec::with_capacity(added_tokens_arr.len());
    for (i, token_val) in added_tokens_arr.iter().enumerate() {
        let token_obj = token_val.as_object().ok_or_else(|| {
            refuse(
                "vocabulary.added_tokens",
                "added token must be an object",
                format!("index={i}"),
            )
        })?;

        let content_val = token_obj.get("content").ok_or_else(|| {
            refuse(
                "vocabulary.added_tokens.content",
                "missing",
                format!("index={i}"),
            )
        })?;
        let content = as_str("added_tokens.content", content_val)?;
        let id_val = token_obj.get("id").ok_or_else(|| {
            refuse(
                "vocabulary.added_tokens.id",
                "missing",
                format!("index={i}"),
            )
        })?;
        let id = as_u32("added_tokens.id", id_val)?;

        // Read flags (all optional, default to false except normalized defaults to true for non-special)
        let special = token_obj
            .get("special")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let single_word = token_obj
            .get("single_word")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let lstrip = token_obj
            .get("lstrip")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let rstrip = token_obj
            .get("rstrip")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let normalized = token_obj
            .get("normalized")
            .and_then(|v| v.as_bool())
            .unwrap_or(!special); // Default: normalized for non-special tokens

        let flags = AddedTokenFlags::new(special, single_word, lstrip, rstrip, normalized);

        added_tokens.push(AddedToken {
            content: content.as_bytes().to_vec(),
            id,
            flags,
        });
    }

    // Sort by id for canonical ordering
    added_tokens.sort_by_key(|t| t.id);

    Ok(added_tokens)
}

/// Reads special token ids from tokenizer_config.json.
fn read_special_token_ids(
    config_json: Option<&Value>,
    pieces: &[Vec<u8>],
    added_tokens: &[AddedToken],
) -> Result<(Option<u32>, Option<u32>, Option<u32>), OmError> {
    let config = match config_json {
        Some(c) => c,
        None => return Ok((None, None, None)),
    };

    let config_obj = config.as_object().ok_or_else(|| {
        refuse(
            "vocabulary.tokenizer_config",
            "must be an object",
            "got=non_object",
        )
    })?;

    // Helper to resolve a token string to an id
    let resolve_token = |key: &str| -> Result<Option<u32>, OmError> {
        let token_str = match config_obj.get(key).and_then(|v| v.as_str()) {
            Some(s) => s,
            None => return Ok(None),
        };

        // First check pieces
        for (i, piece) in pieces.iter().enumerate() {
            if piece == token_str.as_bytes() {
                return Ok(Some(i as u32));
            }
        }

        // Then check added tokens
        for at in added_tokens {
            if at.content == token_str.as_bytes() {
                return Ok(Some(at.id));
            }
        }

        // Token not found in vocabulary - return None (config may reference tokens not in vocab)
        Ok(None)
    };

    let bos_id = resolve_token("bos_token")?;
    let eos_id = resolve_token("eos_token")?;
    let pad_id = resolve_token("pad_token")?;

    Ok((bos_id, eos_id, pad_id))
}

/// Computes a SHA-256 digest of the tokenizer.json file for provenance.
pub fn tokenizer_json_digest(dir: &Path) -> Result<VocabularyDigest, OmError> {
    let tokenizer_path = dir.join("tokenizer.json");
    let bytes = fs::read(&tokenizer_path).map_err(|e| {
        refuse(
            "vocabulary.tokenizer_json_digest",
            "cannot read tokenizer.json",
            format!("path={}, error={}", tokenizer_path.display(), e),
        )
    })?;

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let result = hasher.finalize();
    let mut digest_bytes = [0u8; 32];
    digest_bytes.copy_from_slice(&result);
    Ok(VocabularyDigest::new(digest_bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use om_ir::text::{AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep};
    use std::fs;
    use std::path::PathBuf;

    // Minimal BPE tokenizer.json for testing
    const MINIMAL_BPE_TOKENIZER: &str = r#"{
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
                "a": 0,
                "b": 1,
                "ab": 2
            },
            "merges": ["a b"]
        },
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Whitespace"},
        "added_tokens": []
    }"#;

    fn write_test_dir(files: &[(&str, &str)]) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let counter = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let thread_id = std::thread::current().id();
        let dir = std::env::temp_dir().join(format!(
            "om-vocab-test-{}-{:?}-{}",
            std::process::id(),
            thread_id,
            counter
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (name, content) in files {
            fs::write(dir.join(name), content).unwrap();
        }
        dir
    }

    #[test]
    fn reads_minimal_bpe_vocabulary() {
        let dir = write_test_dir(&[("tokenizer.json", MINIMAL_BPE_TOKENIZER)]);
        let vocab = vocabulary(&dir).unwrap();

        assert_eq!(vocab.model_type, ModelType::Bpe);
        assert_eq!(vocab.vocab_size(), 3);
        assert_eq!(vocab.merge_count(), 1);
        assert_eq!(vocab.pieces[0], b"a");
        assert_eq!(vocab.pieces[1], b"b");
        assert_eq!(vocab.pieces[2], b"ab");
        assert_eq!(
            vocab.merges[0],
            Merge {
                first: 0,
                second: 1,
                merged: 3
            }
        );
        assert_eq!(vocab.normalizer, vec![NormalizerStep::Nfc]);
        assert_eq!(vocab.pre_tokenizer, vec![PreTokenizerStep::Whitespace]);
        assert!(vocab.added_tokens.is_empty());
        assert_eq!(vocab.bos_id, None);
        assert_eq!(vocab.eos_id, None);
        assert_eq!(vocab.pad_id, None);

        // Digest should be valid
        vocab.validate_digest().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_unsupported_model_type() {
        let tokenizer = r#"{"model": {"type": "Unigram", "vocab": {}, "merges": []}}"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let err = vocabulary(&dir).unwrap_err();
        let err_str = err.to_string();
        eprintln!("ERROR: {}", err_str);
        assert!(
            err_str.contains("Unigram not yet implemented"),
            "expected Unigram not yet implemented in: {}",
            err_str
        );
        assert!(err.to_string().contains("Unigram"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_unsupported_normalizer() {
        let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "normalizer": {"type": "CustomNormalizer"}}"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let err = vocabulary(&dir).unwrap_err();
        assert!(err.to_string().contains("vocabulary.normalizer.type"));
        assert!(err.to_string().contains("CustomNormalizer"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_unsupported_pre_tokenizer() {
        let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "pre_tokenizer": {"type": "CustomPreTokenizer"}}"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let err = vocabulary(&dir).unwrap_err();
        assert!(err.to_string().contains("vocabulary.pre_tokenizer.type"));
        assert!(err.to_string().contains("CustomPreTokenizer"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn refuses_unsupported_split_pattern() {
        let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}, "pre_tokenizer": {"type": "Split", "pattern": "\\s+"}}"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let err = vocabulary(&dir).unwrap_err();
        assert!(err.to_string().contains("vocabulary.pre_tokenizer.pattern"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_added_tokens_with_flags() {
        let tokenizer = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "added_tokens": [
                {"content": "<bos>", "id": 100, "special": true},
                {"content": "<eos>", "id": 101, "special": true, "single_word": true}
            ]
        }"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let vocab = vocabulary(&dir).unwrap();

        assert_eq!(vocab.added_token_count(), 2);
        assert_eq!(vocab.added_tokens[0].content, b"<bos>");
        assert_eq!(vocab.added_tokens[0].id, 100);
        assert_eq!(
            vocab.added_tokens[0].flags,
            AddedTokenFlags::new(true, false, false, false, false)
        );
        assert_eq!(vocab.added_tokens[1].content, b"<eos>");
        assert_eq!(vocab.added_tokens[1].id, 101);
        assert_eq!(
            vocab.added_tokens[1].flags,
            AddedTokenFlags::new(true, true, false, false, false)
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn reads_special_token_ids_from_config() {
        let tokenizer =
            r#"{"model": {"type": "BPE", "vocab": {"<bos>": 0, "<eos>": 1}, "merges": []}}"#;
        let config = r#"{"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>"}"#;
        let dir = write_test_dir(&[
            ("tokenizer.json", tokenizer),
            ("tokenizer_config.json", config),
        ]);
        let vocab = vocabulary(&dir).unwrap();

        assert_eq!(vocab.bos_id, Some(0));
        assert_eq!(vocab.eos_id, Some(1));
        assert_eq!(vocab.pad_id, None); // <pad> not in vocab

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_special_token_in_config_returns_none() {
        let tokenizer = r#"{"model": {"type": "BPE", "vocab": {"<bos>": 0}, "merges": []}}"#;
        let config = r#"{"bos_token": "<bos>", "eos_token": "<missing>"}"#;
        let dir = write_test_dir(&[
            ("tokenizer.json", tokenizer),
            ("tokenizer_config.json", config),
        ]);
        let vocab = vocabulary(&dir).unwrap();
        assert_eq!(vocab.bos_id, Some(0));
        assert_eq!(vocab.eos_id, None); // <missing> not in vocab
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vocabulary_digest_is_stable() {
        let dir = write_test_dir(&[("tokenizer.json", MINIMAL_BPE_TOKENIZER)]);
        let vocab1 = vocabulary(&dir).unwrap();
        let vocab2 = vocabulary(&dir).unwrap();
        assert_eq!(vocab1.digest, vocab2.digest);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen35_pre_tokenizer_pattern() {
        // Qwen3.5 uses `\s+(?!\S)` pattern
        let tokenizer = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "pre_tokenizer": {"type": "Split", "pattern": "\\s+(?!\\S)"}
        }"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let vocab = vocabulary(&dir).unwrap();
        assert_eq!(
            vocab.pre_tokenizer,
            vec![PreTokenizerStep::SplitWhitespaceLookahead]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn normalizer_sequence() {
        let tokenizer = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "normalizer": {"type": "Sequence", "normalizers": [{"type": "NFC"}, {"type": "Lowercase"}]}
        }"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let vocab = vocabulary(&dir).unwrap();
        assert_eq!(
            vocab.normalizer,
            vec![NormalizerStep::Nfc, NormalizerStep::Lowercase]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pre_tokenizer_sequence() {
        let tokenizer = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
            "pre_tokenizer": {"type": "Sequence", "pre_tokenizers": [{"type": "Whitespace"}, {"type": "Punctuation"}]}
        }"#;
        let dir = write_test_dir(&[("tokenizer.json", tokenizer)]);
        let vocab = vocabulary(&dir).unwrap();
        assert_eq!(
            vocab.pre_tokenizer,
            vec![PreTokenizerStep::Whitespace, PreTokenizerStep::Punctuation]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen35_tokenizer_structure() {
        // Test a tokenizer structure that mimics Qwen3.5-0.8B
        let tokenizer = r#"{
            "version": "1.0",
            "model": {
                "type": "BPE",
                "vocab": {
                    "<|endoftext|>": 0,
                    "▁": 1,
                    "▁▁": 2,
                    "a": 3,
                    "b": 4,
                    "ab": 5
                },
                "merges": ["a b"]
            },
            "normalizer": {
                "type": "Sequence",
                "normalizers": [{"type": "NFC"}]
            },
            "pre_tokenizer": {
                "type": "Split",
                "pattern": "\\s+(?!\\S)"
            },
            "added_tokens": [
                {"content": "<|endoftext|>", "id": 0, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"content": "▁", "id": 1, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"content": "▁▁", "id": 2, "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ]
        }"#;
        let config = r#"{
            "bos_token": "▁",
            "eos_token": "▁▁",
            "pad_token": "<|endoftext|>"
        }"#;
        let dir = write_test_dir(&[
            ("tokenizer.json", tokenizer),
            ("tokenizer_config.json", config),
        ]);
        let vocab = vocabulary(&dir).unwrap();

        assert_eq!(vocab.model_type, ModelType::Bpe);
        assert_eq!(vocab.vocab_size(), 6);
        assert_eq!(vocab.merge_count(), 1);
        assert_eq!(vocab.normalizer, vec![NormalizerStep::Nfc]);
        assert_eq!(
            vocab.pre_tokenizer,
            vec![PreTokenizerStep::SplitWhitespaceLookahead]
        );
        assert_eq!(vocab.added_token_count(), 3);
        assert_eq!(vocab.bos_id, Some(1));
        assert_eq!(vocab.eos_id, Some(2));
        assert_eq!(vocab.pad_id, Some(0));

        // Digest should be valid
        vocab.validate_digest().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }
}
