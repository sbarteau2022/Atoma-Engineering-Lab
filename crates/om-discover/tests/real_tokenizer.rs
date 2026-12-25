//! The vocabulary reader on a real checkpoint's tokenizer files, whole and
//! edited.
//!
//! Needs the files of Qwen3.5-0.8B, which are not on the main branch (20 MB).
//! Set `OM_TOKENIZER_DIR` to a folder holding `tokenizer.json` and
//! `tokenizer_config.json` (branch `fixtures/qwen35-tokenizer`, folder
//! `tokenizer/qwen3.5-0.8b`) and run
//! `cargo test -p om-discover -- --include-ignored`. The tests are marked
//! ignored so that a plain `cargo test` reports them as not run; run with the
//! variable unset, they fail.
//!
//! Provenance: written in this repository (first added in commit 5d323fb,
//! 2026-12-13, "P2-29, P2-30: typed vocabulary at the edge and the boundary
//! transducer").

use std::path::PathBuf;

use om_discover::{vocabulary, vocabulary_from_json};
use om_ir::text::{NormalizerStep, PreTokenizerStep, SplitPattern};
use om_ir::OmError;
use serde_json::{json, Value};

fn dir() -> PathBuf {
    std::env::var_os("OM_TOKENIZER_DIR")
        .map(PathBuf::from)
        .expect(
            "OM_TOKENIZER_DIR is not set: point it at a folder holding tokenizer.json and \
         tokenizer_config.json of Qwen3.5-0.8B",
        )
}

fn files() -> (Value, String) {
    let read = |name: &str| std::fs::read_to_string(dir().join(name)).unwrap();
    (
        serde_json::from_str(&read("tokenizer.json")).unwrap(),
        read("tokenizer_config.json"),
    )
}

/// The refusal the reader gives for the real file after `edit`.
fn refused_after(edit: impl FnOnce(&mut Value)) -> String {
    let (mut tok, cfg) = files();
    edit(&mut tok);
    match vocabulary_from_json(&tok.to_string(), &cfg) {
        Err(OmError::Refused(why)) => why,
        other => panic!("expected a refusal, got {:?}", other.map(|v| v.id_count())),
    }
}

type Edit = Box<dyn FnOnce(&mut Value)>;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn the_real_files_read_to_the_counts_roles_and_digest_of_the_checkpoint() {
    let v = vocabulary(&dir()).unwrap();
    assert_eq!(v.piece_count(), 248_044);
    assert_eq!(v.merges().len(), 247_587);
    assert_eq!(v.added().len(), 33);
    assert_eq!(v.id_count(), 248_077);
    assert_eq!(v.normalizer(), [NormalizerStep::Nfc]);
    assert_eq!(
        v.pre_tokenizer(),
        [
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel
        ]
    );
    assert_eq!(
        (v.bos(), v.eos(), v.pad()),
        (None, Some(248_046), Some(248_044))
    );
    assert_eq!(v.added()[1].content, b"<|im_start|>");
    assert!(v.added()[1].special);
    assert_eq!(v.added()[24].content, b"<think>");
    assert!(!v.added()[24].special);
    // Pieces are raw bytes: the file writes a leading space as U+0120.
    assert_eq!(v.piece(220), Some(&b" "[..]));
    assert_eq!(v.piece(198), Some(&b"\n"[..]));
    // The first merge joins two spaces into the piece that is two spaces.
    let m = v.merges()[0];
    assert_eq!(
        (v.piece(m.first), v.piece(m.second), v.piece(m.merged)),
        (Some(&b" "[..]), Some(&b" "[..]), Some(&b"  "[..]))
    );
    assert_eq!(
        hex(v.digest()),
        "dbd5f7d743eafcf8d604c3dc7ceda933d350e79493e1a313d865a89916317cc3"
    );
    assert_eq!(
        vocabulary(&dir()).unwrap(),
        v,
        "reading twice gives the same vocabulary"
    );
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn each_step_the_build_does_not_implement_is_refused_by_name() {
    let rule = SplitPattern::ContractionWordDigitPunctSpace.source_text();
    let cases: Vec<(Edit, String)> = vec![
        (
            Box::new(|t| t["normalizer"] = json!({"type": "NFKC"})),
            "discover.tokenizer.normalizer.type: is a normalizer this build does not implement (got=NFKC, implemented=NFC)".into(),
        ),
        (
            Box::new(|t| t["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = json!(r"\s+(?!\S)")),
            r"discover.tokenizer.pre_tokenizer.pretokenizers[0].pattern.Regex: is a split rule this build does not implement (got=\s+(?!\S))".into(),
        ),
        (
            Box::new(|t| t["pre_tokenizer"]["pretokenizers"][0]["behavior"] = json!("Removed")),
            "discover.tokenizer.pre_tokenizer.pretokenizers[0].behavior: has a value this build does not implement (got=\"Removed\", implemented=\"Isolated\")".into(),
        ),
        (
            Box::new(|t| t["pre_tokenizer"]["pretokenizers"][1]["add_prefix_space"] = json!(true)),
            "discover.tokenizer.pre_tokenizer.pretokenizers[1].add_prefix_space: has a value this build does not implement (got=true, implemented=false)".into(),
        ),
        (
            Box::new(|t| t["pre_tokenizer"]["pretokenizers"][1] = json!({"type": "Whitespace"})),
            "discover.tokenizer.pre_tokenizer.pretokenizers[1].type: is a pre-tokenizer this build does not implement (got=Whitespace, implemented=Split, ByteLevel, Sequence)".into(),
        ),
        (
            Box::new(|t| t["decoder"] = json!({"type": "WordPiece"})),
            "discover.tokenizer.decoder.type: is a step this build does not implement (got=WordPiece, implemented=ByteLevel)".into(),
        ),
        (
            Box::new(|t| t["post_processor"] = json!({"type": "TemplateProcessing"})),
            "discover.tokenizer.post_processor.type: is a step this build does not implement (got=TemplateProcessing, implemented=ByteLevel)".into(),
        ),
        (
            Box::new(|t| t["model"]["type"] = json!("WordPiece")),
            "discover.tokenizer.model.type: is a model this build does not implement (got=WordPiece, implemented=BPE)".into(),
        ),
        (
            Box::new(|t| t["model"]["dropout"] = json!(0.1)),
            "discover.tokenizer.model.dropout: has a value this build does not implement (got=0.1, implemented=null)".into(),
        ),
        (
            Box::new(|t| t["model"]["byte_fallback"] = json!(true)),
            "discover.tokenizer.model.byte_fallback: has a value this build does not implement (got=true, implemented=false)".into(),
        ),
        (
            Box::new(|t| t["model"]["ignore_merges"] = json!(true)),
            "discover.tokenizer.model.ignore_merges: has a value this build does not implement (got=true, implemented=false)".into(),
        ),
        (
            Box::new(|t| t["model"]["unk_token"] = json!("<unk>")),
            "discover.tokenizer.model.unk_token: has a value this build does not implement (got=\"<unk>\", implemented=null)".into(),
        ),
        (
            Box::new(|t| t["model"]["end_of_word_suffix"] = json!("</w>")),
            "discover.tokenizer.model.end_of_word_suffix: has a value this build does not implement (got=\"</w>\", implemented=\"\")".into(),
        ),
        (
            Box::new(|t| t["added_tokens"][3]["lstrip"] = json!(true)),
            "discover.tokenizer.added_tokens[3].lstrip: is an added-token flag this build does not implement (token=<|object_ref_start|>, got=true, implemented=false)".into(),
        ),
        (
            Box::new(|t| t["added_tokens"][0]["normalized"] = json!(true)),
            "discover.tokenizer.added_tokens[0].normalized: is an added-token flag this build does not implement (token=<|endoftext|>, got=true, implemented=false)".into(),
        ),
        (
            Box::new(|t| t["truncation"] = json!({"max_length": 8})),
            "discover.tokenizer.truncation: has a value this build does not implement (got={\"max_length\":8}, implemented=null)".into(),
        ),
        (
            Box::new(|t| t["experimental"] = json!(1)),
            "discover.tokenizer.experimental: is a key this build does not read (value=1)".into(),
        ),
        (
            Box::new(|t| t["model"]["merges"][5] = json!("a b")),
            "discover.tokenizer.model.merges: a merge must be a pair of two pieces; the one-string form is not implemented (rank=5, got=\"a b\")".into(),
        ),
        (
            // 'q' followed by U+0120 'q' U+0120: no such piece in this vocabulary.
            Box::new(|t| t["model"]["merges"][7] = json!(["q\u{120}q", "\u{120}q\u{120}q"])),
            "discover.tokenizer.model.merges: a merge names bytes that are not a piece (rank=7, bytes=[71, 20, 71])".into(),
        ),
        (
            Box::new(|t| t["added_tokens"][2]["id"] = json!(300_000)),
            "vocabulary: added token ids must follow the pieces without a gap (id=300000, expected=248046)".into(),
        ),
    ];
    assert_eq!(rule.len(), 122, "the rule text the edge compares against");
    for (edit, want) in cases {
        assert_eq!(refused_after(edit), want);
    }
}

#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn a_config_that_disagrees_with_the_tokenizer_file_is_refused() {
    let (tok, cfg) = files();
    let mut cfg: Value = serde_json::from_str(&cfg).unwrap();
    cfg["pretokenize_regex"] = json!(r"\s+");
    let got = vocabulary_from_json(&tok.to_string(), &cfg.to_string());
    assert_eq!(
        got.unwrap_err(),
        OmError::Refused(
            r"discover.tokenizer_config.pretokenize_regex: differs from the split rule of tokenizer.json (got=\s+)".into()
        )
    );
    cfg["pretokenize_regex"] = json!(SplitPattern::ContractionWordDigitPunctSpace.source_text());
    cfg["eos_token"] = json!("<|no_such_token|>");
    let got = vocabulary_from_json(&tok.to_string(), &cfg.to_string());
    assert_eq!(
        got.unwrap_err(),
        OmError::Refused(
            "discover.tokenizer_config.eos_token: names a token that is not an added token (got=<|no_such_token|>)".into()
        )
    );
}

/// DIS-5 for the second JSON file of the vocabulary: the later value of a repeated key would
/// otherwise replace the earlier one without a word.
#[test]
#[ignore = "needs OM_TOKENIZER_DIR (branch fixtures/qwen35-tokenizer)"]
fn a_repeated_key_in_either_file_is_refused_by_name() {
    let (_, cfg) = files();
    let tok = std::fs::read_to_string(dir().join("tokenizer.json")).unwrap();
    let twice = |text: &str, key: &str| text.replacen('{', &format!("{{\"{key}\": null, "), 1);
    for (tok, cfg, field, key) in [
        (
            tok.clone(),
            twice(&cfg, "eos_token"),
            "tokenizer_config",
            "eos_token",
        ),
        (twice(&tok, "model"), cfg.clone(), "tokenizer", "model"),
    ] {
        let Err(OmError::Refused(why)) = vocabulary_from_json(&tok, &cfg) else {
            panic!("{field}: a repeated {key} was accepted");
        };
        assert!(
            why.starts_with(&format!("discover.{field}"))
                && why.contains(&format!("the key \"{key}\" occurs twice")),
            "{why}"
        );
    }
}
