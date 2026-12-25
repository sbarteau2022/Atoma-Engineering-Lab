//! The vocabulary reader on a small tokenizer file made here: the 256 byte
//! pieces, three joined pieces and two added tokens. It is no real model's
//! file; the real one is read in `real_tokenizer.rs`, which needs 20 MB that are
//! not on the main branch.
//!
//! The digest was computed with Python's hashlib from the scheme as written
//! at the head of `src/vocabulary.rs`, not by this crate.
//!
//! Provenance: written in this repository (packets DIS-8 and DIS-10,
//! `evidence/crate-audit/om-discover/PREREG-FIX.txt`).

use om_discover::vocabulary_from_json;
use om_ir::text::{NormalizerStep, PreTokenizerStep, SplitPattern};
use serde_json::{json, Map, Value};

/// The byte-level spelling of a byte, by the rule of the file format.
fn spelled(b: u8) -> char {
    let prints = |b: u8| matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF);
    if prints(b) {
        return char::from(b);
    }
    let before = (0..b).filter(|&x| !prints(x)).count() as u32;
    char::from_u32(0x100 + before).unwrap()
}

fn tokenizer() -> Value {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(spelled(b).to_string(), json!(b));
    }
    // Joined pieces: "ab", " a", " ab".
    vocab.insert("ab".into(), json!(256));
    vocab.insert("\u{120}a".into(), json!(257));
    vocab.insert("\u{120}ab".into(), json!(258));
    let byte_level = json!({
        "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false
    });
    let added = |id: u32, content: &str, special: bool| {
        json!({
            "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
            "normalized": false, "special": special
        })
    };
    json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [added(259, "<end>", true), added(260, "<think>", false)],
        "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {
                "type": "Split", "behavior": "Isolated", "invert": false,
                "pattern": {"Regex": SplitPattern::ContractionWordDigitPunctSpace.source_text()}
            },
            byte_level
        ]},
        "post_processor": byte_level,
        "decoder": byte_level,
        "model": {
            "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": "",
            "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false,
            "ignore_merges": false, "vocab": vocab,
            "merges": [["a", "b"], ["\u{120}", "a"], ["\u{120}", "ab"]]
        }
    })
}

fn config() -> Value {
    json!({"eos_token": "<end>", "pad_token": "<think>", "bos_token": null, "add_prefix_space": false})
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn a_small_file_reads_to_its_pieces_merges_tokens_roles_and_digest() {
    let v = vocabulary_from_json(&tokenizer().to_string(), &config().to_string()).unwrap();
    assert_eq!((v.piece_count(), v.id_count()), (259, 261));
    for b in 0..=255u8 {
        assert_eq!(v.piece(b.into()), Some(&[b][..]));
    }
    assert_eq!(v.piece(258), Some(&b" ab"[..]));
    let merges: Vec<_> = v
        .merges()
        .iter()
        .map(|m| (m.first, m.second, m.merged))
        .collect();
    let (a, b, space) = (b'a'.into(), b'b'.into(), b' '.into());
    assert_eq!(merges, [(a, b, 256), (space, a, 257), (space, 256, 258)]);
    assert_eq!(v.normalizer(), [NormalizerStep::Nfc]);
    assert_eq!(
        v.pre_tokenizer(),
        [
            PreTokenizerStep::SplitIsolated(SplitPattern::ContractionWordDigitPunctSpace),
            PreTokenizerStep::ByteLevel
        ]
    );
    let added: Vec<_> = v
        .added()
        .iter()
        .map(|a| (a.id, a.content.as_slice(), a.special))
        .collect();
    assert_eq!(
        added,
        [(259, &b"<end>"[..], true), (260, b"<think>", false)]
    );
    assert_eq!((v.bos(), v.eos(), v.pad()), (None, Some(259), Some(260)));
    assert_eq!(
        hex(v.digest()),
        "255e028a566b4f1bc060a20978a56a1134c1222aa34145eb65b5bf1fe1a03b45"
    );
}

/// Each edit of the tokenizer file or its configuration, and the refusal.
#[test]
fn what_the_reader_does_not_implement_is_refused_by_name() {
    let cases = [
        ("/normalizer", json!({"type": "NFKC"}), "normalizer.type: is a normalizer this build does not implement (got=NFKC, implemented=NFC)"),
        ("/normalizer", json!({}), "normalizer.type: is not stated by the tokenizer file (missing)"),
        ("/normalizer/form", json!(1), "normalizer.form: is a key this build does not read (value=1)"),
        ("/truncation", json!({}), "truncation: has a value this build does not implement (got={}, implemented=null)"),
        ("/padding", json!({}), "padding: has a value this build does not implement (got={}, implemented=null)"),
        ("/extra", json!(1), "extra: is a key this build does not read (value=1)"),
        ("/pre_tokenizer/extra", json!(1), "pre_tokenizer.extra: is a key this build does not read (value=1)"),
        ("/pre_tokenizer/pretokenizers/0/pattern/Regex", json!("x"), "pre_tokenizer.pretokenizers[0].pattern.Regex: is a split rule this build does not implement (got=x)"),
        ("/pre_tokenizer/pretokenizers/0/behavior", json!("Removed"), "pre_tokenizer.pretokenizers[0].behavior: has a value this build does not implement (got=\"Removed\", implemented=\"Isolated\")"),
        ("/pre_tokenizer/pretokenizers/0/invert", json!(true), "pre_tokenizer.pretokenizers[0].invert: has a value this build does not implement (got=true, implemented=false)"),
        ("/pre_tokenizer/pretokenizers/1/use_regex", json!(true), "pre_tokenizer.pretokenizers[1].use_regex: has a value this build does not implement (got=true, implemented=false)"),
        ("/pre_tokenizer/pretokenizers/1", json!({"type": "ByteLevel", "use_regex": false}), "pre_tokenizer.pretokenizers[1].add_prefix_space: is not stated by the tokenizer file (missing)"),
        ("/pre_tokenizer/pretokenizers/1", json!({"type": "Whitespace"}), "pre_tokenizer.pretokenizers[1].type: is a pre-tokenizer this build does not implement (got=Whitespace, implemented=Split, ByteLevel, Sequence)"),
        ("/post_processor", json!({"type": "TemplateProcessing"}), "post_processor.type: is a step this build does not implement (got=TemplateProcessing, implemented=ByteLevel)"),
        ("/decoder/add_prefix_space", json!(true), "decoder.add_prefix_space: has a value this build does not implement (got=true, implemented=false)"),
        ("/model/type", json!("WordPiece"), "model.type: is a model this build does not implement (got=WordPiece, implemented=BPE)"),
        ("/model/extra", json!(1), "model.extra: is a key this build does not read (value=1)"),
        ("/model/dropout", json!(0.1), "model.dropout: has a value this build does not implement (got=0.1, implemented=null)"),
        ("/model/continuing_subword_prefix", json!("##"), "model.continuing_subword_prefix: has a value this build does not implement (got=\"##\", implemented=\"\")"),
        ("/model/end_of_word_suffix", json!("</w>"), "model.end_of_word_suffix: has a value this build does not implement (got=\"</w>\", implemented=\"\")"),
        ("/model/vocab/ab", json!("256"), "model.vocab[ab]: must be a non-negative integer that fits 32 bits (got=\"256\")"),
        ("/model/vocab/ab", json!(4_294_967_296u64), "model.vocab[ab]: must be a non-negative integer that fits 32 bits (got=4294967296)"),
        ("/model/vocab/ab", json!(4_294_967_295u64), "model.vocab: ids must run from 0 without a gap (id=4294967295, pieces=259)"),
        ("/model/vocab/ab", json!(259), "model.vocab: ids must run from 0 without a gap (id=259, pieces=259)"),
        ("/model/vocab/ab", json!(0), "model.vocab: two pieces share an id (id=0)"),
        ("/model/vocab/a b", json!(259), "model.vocab: a piece holds a character outside the byte-level alphabet (id=259, character=U+0020)"),
        ("/model/merges/1", json!("a b"), "model.merges: a merge must be a pair of two pieces; the one-string form is not implemented (rank=1, got=\"a b\")"),
        ("/model/merges/1", json!(["a"]), "model.merges: a merge must be a pair of two pieces; the one-string form is not implemented (rank=1, got=[\"a\"])"),
        ("/model/merges/1", json!(["a", "b", "a"]), "model.merges: a merge must be a pair of two pieces; the one-string form is not implemented (rank=1, got=[\"a\",\"b\",\"a\"])"),
        ("/model/merges/1", json!(["a", 5]), "model.merges[1]: must be a string (got=5)"),
        ("/model/merges/1", json!(["a", "\u{144}"]), "model.merges: a merge holds a character outside the byte-level alphabet (rank=1, character=U+0144)"),
        ("/model/merges/1", json!(["b", "a"]), "model.merges: a merge names bytes that are not a piece (rank=1, bytes=[62, 61])"),
        ("/added_tokens/1/rstrip", json!(true), "added_tokens[1].rstrip: is an added-token flag this build does not implement (token=<think>, got=true, implemented=false)"),
        ("/added_tokens/1/extra", json!(1), "added_tokens[1].extra: is a key this build does not read (value=1)"),
    ];
    for (path, value, want) in cases {
        assert_eq!(
            refused(&tokenizer(), path, value, &config()),
            format!("discover.tokenizer.{want}"),
            "{path}"
        );
    }
    let rule = SplitPattern::ContractionWordDigitPunctSpace.source_text();
    let cases = [
        ("/eos_token", json!("<no>"), "eos_token: names a token that is not an added token (got=<no>)"),
        ("/pretokenize_regex", json!("x"), "pretokenize_regex: differs from the split rule of tokenizer.json (got=x)"),
        ("/add_prefix_space", json!(true), "add_prefix_space: has a value this build does not implement (got=true, implemented=false)"),
        ("/add_bos_token", json!(true), "add_bos_token: has a value this build does not implement (got=true, implemented=false)"),
        ("/add_eos_token", json!(true), "add_eos_token: has a value this build does not implement (got=true, implemented=false)"),
        ("/split_special_tokens", json!(true), "split_special_tokens: has a value this build does not implement (got=true, implemented=false)"),
    ];
    for (path, value, want) in cases {
        let cfg = put(&config(), path, value);
        let got = vocabulary_from_json(&tokenizer().to_string(), &cfg.to_string());
        assert_eq!(
            got.unwrap_err().to_string(),
            format!("discover.tokenizer_config.{want}")
        );
    }
    let same = put(&config(), "/pretokenize_regex", json!(rule));
    vocabulary_from_json(&tokenizer().to_string(), &same.to_string()).unwrap();
}

/// What a file may leave out or state another way without another meaning.
#[test]
fn a_file_without_a_normalizer_and_with_one_split_step_reads_as_that() {
    let split = tokenizer()["pre_tokenizer"]["pretokenizers"][1].clone();
    let t = put(
        &put(&tokenizer(), "/normalizer", Value::Null),
        "/pre_tokenizer",
        split,
    );
    let v = vocabulary_from_json(&t.to_string(), &config().to_string()).unwrap();
    assert_eq!(v.normalizer(), []);
    assert_eq!(v.pre_tokenizer(), [PreTokenizerStep::ByteLevel]);
}

fn put(v: &Value, path: &str, value: Value) -> Value {
    let mut v = v.clone();
    let (parent, key) = path.rsplit_once('/').unwrap();
    match v.pointer_mut(parent).unwrap() {
        Value::Array(items) => items[key.parse::<usize>().unwrap()] = value,
        object => object[key] = value,
    }
    v
}

fn refused(tokenizer: &Value, path: &str, value: Value, config: &Value) -> String {
    vocabulary_from_json(
        &put(tokenizer, path, value).to_string(),
        &config.to_string(),
    )
    .map(|v| v.id_count())
    .expect_err(path)
    .to_string()
}
