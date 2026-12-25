//! Reads a checkpoint's `tokenizer.json` and `tokenizer_config.json` into the
//! typed [`Vocabulary`] (ONE_MIND.md section 3.4.6, items 1 and 2).
//!
//! This is the only place those files are parsed. Every key of
//! `tokenizer.json` is either understood or refused: a normalizer,
//! pre-tokenizer, model option or added-token flag the build does not
//! implement is a refusal that names it, and so is a key this reader has never
//! seen. Of `tokenizer_config.json` only the keys this reader names are read;
//! its other keys are ignored.
//!
//! Provenance: ours. The file format is that of the Hugging Face `tokenizers`
//! library; the reference in `sandbox/tokenizer/reference/` is what the ids
//! are compared against.
//!
//! The digest scheme, `om-vocab-digest-v1`. Every integer is a u64,
//! little-endian.
//!
//! ```text
//! SHA-256(
//!   "om-vocab-digest-v1" 0x00
//!   piece_count  for each piece: len bytes
//!   merge_count  for each merge in rank order: first second merged
//!   normalizer_count  one tag per step
//!   pre_tokenizer_count  one tag per step (a split rule adds len text of its rule)
//!   model tag
//!   added_count  for each: id special len content
//!   bos eos pad, each as (0) or (1 id)
//! )
//! ```

use std::collections::HashMap;
use std::path::Path;

use om_ir::text::{
    AddedToken, Merge, ModelKind, NormalizerStep, PreTokenizerStep, SplitPattern, TokenId,
    Vocabulary, VocabularyParts,
};
use om_ir::OmError;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::cfg::{as_array, as_bool, as_object, as_str, as_u32, parse, refuse, show, Obj};
use crate::checkpoint::{read_text, TOKENIZER, TOKENIZER_CONFIG};

/// The name of the digest scheme a [`Vocabulary`] from this reader carries.
pub const VOCAB_DIGEST_SCHEME: &str = "om-vocab-digest-v1";

fn key<'a>(obj: &'a Obj, field: &str, name: &str) -> Result<&'a Value, OmError> {
    obj.get(name)
        .ok_or_else(|| refuse(field, "is not stated by the tokenizer file", "missing"))
}

/// Refuses any key of `obj` that is not in `known`.
fn only_keys(obj: &Obj, field: &str, known: &[&str]) -> Result<(), OmError> {
    for k in obj.keys() {
        if !known.contains(&k.as_str()) {
            return Err(refuse(
                &format!("{field}.{k}"),
                "is a key this build does not read",
                format!("value={}", show(&obj[k])),
            ));
        }
    }
    Ok(())
}

/// Refuses unless the key is absent or holds exactly `want`.
fn must_be(obj: &Obj, field: &str, name: &str, want: &Value) -> Result<(), OmError> {
    match obj.get(name) {
        None => Ok(()),
        Some(v) if v == want => Ok(()),
        Some(v) => Err(refuse(
            &format!("{field}.{name}"),
            "has a value this build does not implement",
            format!("got={}, implemented={}", show(v), show(want)),
        )),
    }
}

/// Like [`must_be`], and also accepts `null`.
fn must_be_or_null(obj: &Obj, field: &str, name: &str, want: &Value) -> Result<(), OmError> {
    match obj.get(name) {
        Some(Value::Null) => Ok(()),
        _ => must_be(obj, field, name, want),
    }
}

fn type_of<'a>(obj: &'a Obj, field: &str) -> Result<&'a str, OmError> {
    as_str(
        &format!("{field}.type"),
        key(obj, &format!("{field}.type"), "type")?,
    )
}

/// The byte-level alphabet, as a table by code point. Bytes that print (0x21
/// to 0x7E, 0xA1 to 0xAC, 0xAE to 0xFF) are written as the character with the
/// same code; the other 68 are written as U+0100 to U+0143, in byte order.
struct Alphabet([Option<u8>; 0x144]);

impl Alphabet {
    fn new() -> Self {
        let mut table = [None; 0x144];
        let mut next = 0x100;
        for b in 0..=255u8 {
            if matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..) {
                table[usize::from(b)] = Some(b);
            } else {
                table[next] = Some(b);
                next += 1;
            }
        }
        Self(table)
    }

    /// Appends the bytes `text` stands for to `out`. The error is the first
    /// character outside the alphabet.
    fn append(&self, text: &str, out: &mut Vec<u8>) -> Result<(), char> {
        for c in text.chars() {
            out.push(self.0.get(c as usize).copied().flatten().ok_or(c)?);
        }
        Ok(())
    }
}

fn read_normalizer(v: &Value) -> Result<Vec<NormalizerStep>, OmError> {
    if v.is_null() {
        return Ok(Vec::new());
    }
    let obj = as_object("tokenizer.normalizer", v)?;
    match type_of(obj, "tokenizer.normalizer")? {
        "NFC" => {
            only_keys(obj, "tokenizer.normalizer", &["type"])?;
            Ok(vec![NormalizerStep::Nfc])
        }
        other => Err(refuse(
            "tokenizer.normalizer.type",
            "is a normalizer this build does not implement",
            format!("got={other}, implemented=NFC"),
        )),
    }
}

fn read_split(obj: &Obj, field: &str) -> Result<PreTokenizerStep, OmError> {
    only_keys(obj, field, &["type", "pattern", "behavior", "invert"])?;
    let pattern = as_object(
        &format!("{field}.pattern"),
        key(obj, &format!("{field}.pattern"), "pattern")?,
    )?;
    only_keys(pattern, &format!("{field}.pattern"), &["Regex"])?;
    let text = as_str(
        &format!("{field}.pattern.Regex"),
        key(pattern, &format!("{field}.pattern.Regex"), "Regex")?,
    )?;
    must_be(obj, field, "behavior", &Value::from("Isolated"))?;
    key(obj, &format!("{field}.behavior"), "behavior")?;
    must_be(obj, field, "invert", &Value::from(false))?;
    for p in SplitPattern::ALL {
        if p.source_text() == text {
            return Ok(PreTokenizerStep::SplitIsolated(*p));
        }
    }
    Err(refuse(
        &format!("{field}.pattern.Regex"),
        "is a split rule this build does not implement",
        format!("got={text}"),
    ))
}

fn read_byte_level(obj: &Obj, field: &str) -> Result<(), OmError> {
    only_keys(
        obj,
        field,
        &["type", "add_prefix_space", "trim_offsets", "use_regex"],
    )?;
    // `trim_offsets` changes reported character offsets only, never an id.
    must_be(obj, field, "add_prefix_space", &Value::from(false))?;
    must_be(obj, field, "use_regex", &Value::from(false))?;
    for name in ["add_prefix_space", "use_regex"] {
        key(obj, &format!("{field}.{name}"), name)?;
    }
    Ok(())
}

fn read_pre_tokenizer(v: &Value) -> Result<Vec<PreTokenizerStep>, OmError> {
    let field = "tokenizer.pre_tokenizer";
    let obj = as_object(field, v)?;
    let one = |obj: &Obj, field: &str| -> Result<PreTokenizerStep, OmError> {
        match type_of(obj, field)? {
            "Split" => read_split(obj, field),
            "ByteLevel" => read_byte_level(obj, field).map(|()| PreTokenizerStep::ByteLevel),
            other => Err(refuse(
                &format!("{field}.type"),
                "is a pre-tokenizer this build does not implement",
                format!("got={other}, implemented=Split, ByteLevel, Sequence"),
            )),
        }
    };
    if type_of(obj, field)? == "Sequence" {
        only_keys(obj, field, &["type", "pretokenizers"])?;
        let items = as_array(
            &format!("{field}.pretokenizers"),
            key(obj, &format!("{field}.pretokenizers"), "pretokenizers")?,
        )?;
        let mut steps = Vec::new();
        for (i, item) in items.iter().enumerate() {
            let f = format!("{field}.pretokenizers[{i}]");
            steps.push(one(as_object(&f, item)?, &f)?);
        }
        Ok(steps)
    } else {
        Ok(vec![one(obj, field)?])
    }
}

/// The post-processor and the decoder must both be the byte-level ones: that
/// post-processor adds no token, and that decoder is the reverse of the piece
/// bytes this reader stores.
fn require_byte_level(root: &Obj, name: &str) -> Result<(), OmError> {
    let field = format!("tokenizer.{name}");
    let obj = as_object(&field, key(root, &field, name)?)?;
    match type_of(obj, &field)? {
        "ByteLevel" => read_byte_level(obj, &field),
        other => Err(refuse(
            &format!("{field}.type"),
            "is a step this build does not implement",
            format!("got={other}, implemented=ByteLevel"),
        )),
    }
}

struct Pieces<'a> {
    bytes: Vec<u8>,
    ends: Vec<u32>,
    /// By the text of the file. Two texts never stand for the same bytes,
    /// because every byte has one character.
    id_of: HashMap<&'a str, TokenId>,
}

fn read_pieces<'a>(model: &'a Obj, alphabet: &Alphabet) -> Result<Pieces<'a>, OmError> {
    let field = "tokenizer.model.vocab";
    let vocab = as_object(field, key(model, field, "vocab")?)?;
    let mut by_id: Vec<Option<&str>> = vec![None; vocab.len()];
    let mut id_of = HashMap::with_capacity(vocab.len());
    for (text, id) in vocab {
        // The field name is built only for a refusal: there are 250,000 pieces.
        let id = match id.as_u64().map(TokenId::try_from) {
            Some(Ok(id)) => id,
            _ => as_u32(&format!("{field}[{text}]"), id)?,
        };
        let slot = by_id.get_mut(id as usize).ok_or_else(|| {
            refuse(
                field,
                "ids must run from 0 without a gap",
                format!("id={id}, pieces={}", vocab.len()),
            )
        })?;
        if slot.replace(text).is_some() {
            return Err(refuse(field, "two pieces share an id", format!("id={id}")));
        }
        id_of.insert(text.as_str(), id);
    }
    let mut bytes = Vec::new();
    let mut ends = Vec::with_capacity(by_id.len());
    for (id, text) in by_id.into_iter().enumerate() {
        // Every slot is filled: there are as many ids as slots, each id is
        // below that count, and no id was used twice.
        let text = text.expect("each id below the piece count was assigned exactly once");
        alphabet.append(text, &mut bytes).map_err(|c| {
            refuse(
                field,
                "a piece holds a character outside the byte-level alphabet",
                format!("id={id}, character=U+{:04X}", c as u32),
            )
        })?;
        ends.push(bytes.len() as u32);
    }
    Ok(Pieces { bytes, ends, id_of })
}

fn read_merges<'a>(
    model: &'a Obj,
    alphabet: &Alphabet,
    pieces: &Pieces,
) -> Result<Vec<Merge>, OmError> {
    let field = "tokenizer.model.merges";
    let list = as_array(field, key(model, field, "merges")?)?;
    // The field name and the bytes are built only for a refusal.
    let text = |rank: usize, v: &'a Value| match v {
        Value::String(text) => Ok(text.as_str()),
        _ => as_str(&format!("{field}[{rank}]"), v),
    };
    let id = |rank: usize, text: &str| -> Result<TokenId, OmError> {
        pieces.id_of.get(text).copied().ok_or_else(|| {
            let mut bytes = Vec::new();
            match alphabet.append(text, &mut bytes) {
                Err(c) => refuse(
                    field,
                    "a merge holds a character outside the byte-level alphabet",
                    format!("rank={rank}, character=U+{:04X}", c as u32),
                ),
                Ok(()) => refuse(
                    field,
                    "a merge names bytes that are not a piece",
                    format!("rank={rank}, bytes={bytes:02x?}"),
                ),
            }
        })
    };
    let mut merges = Vec::with_capacity(list.len());
    let mut joined = String::new();
    for (rank, item) in list.iter().enumerate() {
        let pair =
            match item {
                Value::Array(pair) if pair.len() == 2 => pair,
                other => return Err(refuse(
                    field,
                    "a merge must be a pair of two pieces; the one-string form is not implemented",
                    format!("rank={rank}, got={}", show(other)),
                )),
            };
        let (a, b) = (text(rank, &pair[0])?, text(rank, &pair[1])?);
        joined.clear();
        joined.push_str(a);
        joined.push_str(b);
        merges.push(Merge {
            first: id(rank, a)?,
            second: id(rank, b)?,
            merged: id(rank, &joined)?,
        });
    }
    Ok(merges)
}

fn read_model(v: &Value) -> Result<(Pieces<'_>, Vec<Merge>), OmError> {
    let field = "tokenizer.model";
    let model = as_object(field, v)?;
    match type_of(model, field)? {
        "BPE" => {}
        other => {
            return Err(refuse(
                "tokenizer.model.type",
                "is a model this build does not implement",
                format!("got={other}, implemented=BPE"),
            ))
        }
    }
    only_keys(
        model,
        field,
        &[
            "type",
            "dropout",
            "unk_token",
            "continuing_subword_prefix",
            "end_of_word_suffix",
            "fuse_unk",
            "byte_fallback",
            "ignore_merges",
            "vocab",
            "merges",
        ],
    )?;
    must_be(model, field, "dropout", &Value::Null)?;
    must_be(model, field, "unk_token", &Value::Null)?;
    must_be_or_null(model, field, "continuing_subword_prefix", &Value::from(""))?;
    must_be_or_null(model, field, "end_of_word_suffix", &Value::from(""))?;
    must_be(model, field, "fuse_unk", &Value::from(false))?;
    must_be(model, field, "byte_fallback", &Value::from(false))?;
    must_be(model, field, "ignore_merges", &Value::from(false))?;
    let alphabet = Alphabet::new();
    let pieces = read_pieces(model, &alphabet)?;
    let merges = read_merges(model, &alphabet, &pieces)?;
    Ok((pieces, merges))
}

fn read_added(v: &Value) -> Result<Vec<AddedToken>, OmError> {
    let field = "tokenizer.added_tokens";
    let mut out = Vec::new();
    for (i, item) in as_array(field, v)?.iter().enumerate() {
        let f = format!("{field}[{i}]");
        let obj = as_object(&f, item)?;
        only_keys(
            obj,
            &f,
            &[
                "id",
                "content",
                "single_word",
                "lstrip",
                "rstrip",
                "normalized",
                "special",
            ],
        )?;
        let content = as_str(
            &format!("{f}.content"),
            key(obj, &format!("{f}.content"), "content")?,
        )?;
        for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
            let name = format!("{f}.{flag}");
            if as_bool(&name, key(obj, &name, flag)?)? {
                return Err(refuse(
                    &name,
                    "is an added-token flag this build does not implement",
                    format!("token={content}, got=true, implemented=false"),
                ));
            }
        }
        out.push(AddedToken {
            id: as_u32(&format!("{f}.id"), key(obj, &format!("{f}.id"), "id")?)?,
            content: content.as_bytes().to_vec(),
            special: as_bool(
                &format!("{f}.special"),
                key(obj, &format!("{f}.special"), "special")?,
            )?,
        });
    }
    Ok(out)
}

/// The id of the token a role names in `tokenizer_config.json`: a string that
/// must be an added token, or `null`.
fn role(cfg: &Obj, name: &str, added: &[AddedToken]) -> Result<Option<TokenId>, OmError> {
    let field = format!("tokenizer_config.{name}");
    match cfg.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            let text = as_str(&field, v)?;
            added
                .iter()
                .find(|a| a.content == text.as_bytes())
                .map(|a| Some(a.id))
                .ok_or_else(|| {
                    refuse(
                        &field,
                        "names a token that is not an added token",
                        format!("got={text}"),
                    )
                })
        }
    }
}

fn put(h: &mut Sha256, n: u64) {
    h.update(n.to_le_bytes());
}

fn put_bytes(h: &mut Sha256, b: &[u8]) {
    put(h, b.len() as u64);
    h.update(b);
}

/// The digest of a vocabulary's content under `om-vocab-digest-v1`.
pub fn vocab_digest(p: &VocabularyParts) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(VOCAB_DIGEST_SCHEME.as_bytes());
    h.update([0u8]);
    put(&mut h, p.piece_ends.len() as u64);
    let mut start = 0usize;
    for &end in &p.piece_ends {
        put_bytes(&mut h, &p.piece_bytes[start..end as usize]);
        start = end as usize;
    }
    put(&mut h, p.merges.len() as u64);
    for m in &p.merges {
        put(&mut h, m.first.into());
        put(&mut h, m.second.into());
        put(&mut h, m.merged.into());
    }
    put(&mut h, p.normalizer.len() as u64);
    for step in &p.normalizer {
        match step {
            NormalizerStep::Nfc => put(&mut h, 1),
        }
    }
    put(&mut h, p.pre_tokenizer.len() as u64);
    for step in &p.pre_tokenizer {
        match step {
            PreTokenizerStep::SplitIsolated(rule) => {
                put(&mut h, 1);
                put_bytes(&mut h, rule.source_text().as_bytes());
            }
            PreTokenizerStep::ByteLevel => put(&mut h, 2),
        }
    }
    match p.model {
        ModelKind::BytePairOverBytes => put(&mut h, 1),
    }
    put(&mut h, p.added.len() as u64);
    for a in &p.added {
        put(&mut h, a.id.into());
        put(&mut h, a.special.into());
        put_bytes(&mut h, &a.content);
    }
    for id in [p.bos, p.eos, p.pad] {
        match id {
            None => put(&mut h, 0),
            Some(id) => {
                put(&mut h, 1);
                put(&mut h, id.into());
            }
        }
    }
    h.finalize().into()
}

/// Builds the vocabulary from the text of `tokenizer.json` and
/// `tokenizer_config.json`.
pub fn vocabulary_from_json(tokenizer: &str, config: &str) -> Result<Vocabulary, OmError> {
    let tok = parse(TOKENIZER.name, tokenizer)?;
    let root = as_object("tokenizer", &tok)?;
    only_keys(
        root,
        "tokenizer",
        &[
            "version",
            "truncation",
            "padding",
            "added_tokens",
            "normalizer",
            "pre_tokenizer",
            "post_processor",
            "decoder",
            "model",
        ],
    )?;
    must_be(root, "tokenizer", "truncation", &Value::Null)?;
    must_be(root, "tokenizer", "padding", &Value::Null)?;
    let normalizer = read_normalizer(root.get("normalizer").unwrap_or(&Value::Null))?;
    let pre_tokenizer = read_pre_tokenizer(key(root, "tokenizer.pre_tokenizer", "pre_tokenizer")?)?;
    require_byte_level(root, "post_processor")?;
    require_byte_level(root, "decoder")?;
    let (pieces, merges) = read_model(key(root, "tokenizer.model", "model")?)?;
    let added = read_added(key(root, "tokenizer.added_tokens", "added_tokens")?)?;

    let cfg_value = parse(TOKENIZER_CONFIG.name, config)?;
    let cfg = as_object("tokenizer_config", &cfg_value)?;
    // The config repeats the split rule; a file pair that disagrees is refused.
    if let Some(v) = cfg.get("pretokenize_regex") {
        let text = as_str("tokenizer_config.pretokenize_regex", v)?;
        let stated = pre_tokenizer.iter().any(|s| match s {
            PreTokenizerStep::SplitIsolated(rule) => rule.source_text() == text,
            PreTokenizerStep::ByteLevel => false,
        });
        if !stated {
            return Err(refuse(
                "tokenizer_config.pretokenize_regex",
                "differs from the split rule of tokenizer.json",
                format!("got={text}"),
            ));
        }
    }
    must_be(
        cfg,
        "tokenizer_config",
        "add_prefix_space",
        &Value::from(false),
    )?;
    // The last two would add a token around every text, which nothing here does.
    for key in ["split_special_tokens", "add_bos_token", "add_eos_token"] {
        must_be(cfg, "tokenizer_config", key, &Value::from(false))?;
    }

    let parts = VocabularyParts {
        piece_bytes: pieces.bytes,
        piece_ends: pieces.ends,
        merges,
        normalizer,
        pre_tokenizer,
        model: ModelKind::BytePairOverBytes,
        bos: role(cfg, "bos_token", &added)?,
        eos: role(cfg, "eos_token", &added)?,
        pad: role(cfg, "pad_token", &added)?,
        added,
    };
    let digest = vocab_digest(&parts);
    Vocabulary::new(parts, digest)
}

/// Reads the tokenizer files of the checkpoint in `dir`.
pub fn vocabulary(dir: &Path) -> Result<Vocabulary, OmError> {
    vocabulary_from_json(
        &read_text(dir, &TOKENIZER)?.0,
        &read_text(dir, &TOKENIZER_CONFIG)?.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_byte_level_alphabet_covers_every_byte_once() {
        let a = Alphabet::new();
        let mut bytes: Vec<u8> = a.0.iter().copied().flatten().collect();
        bytes.sort_unstable();
        assert_eq!(bytes, (0..=255).collect::<Vec<u8>>());
        // The space, the line feed, the first and the last remapped byte (the
        // soft hyphen), and two that stand for themselves.
        let mut out = vec![7];
        let text = "\u{120}\u{10a}\u{100}\u{143}!\u{ff}";
        assert_eq!(a.append(text, &mut out), Ok(()));
        assert_eq!(out, [7, 0x20, 0x0A, 0x00, 0xAD, 0x21, 0xFF]);
        for outside in [' ', '\u{7f}', '\u{ad}', '\u{144}'] {
            assert_eq!(a.append(&format!("a{outside}"), &mut out), Err(outside));
        }
    }

    #[test]
    fn a_missing_tokenizer_file_is_refused_with_its_path() {
        let dir = Path::new("/nonexistent/om-discover-vocabulary");
        match vocabulary(dir) {
            Err(OmError::Refused(why)) => assert!(
                why.starts_with("discover.tokenizer.json: cannot be read (path=/nonexistent/om-discover-vocabulary/tokenizer.json, error="),
                "{why}"
            ),
            other => panic!("expected a refusal, got {:?}", other.map(|v| v.id_count())),
        }
    }
}
