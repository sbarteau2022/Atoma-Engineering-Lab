//! Towers beside the text model, read from a checkpoint's own files (packet
//! B1-FACTS, ONE_MIND.md §8.4.15).
//!
//! `config.json` is the real Qwen3.6 extract in `testdata/` (architecture
//! fields only: it states no tower). Where a case needs a declared tower the
//! test adds the key to that text and says so; the repository holds no
//! configuration of a multimodal checkpoint. The weight files are a few
//! bytes each, written here by the format's published layout, as in
//! `checkpoint_dir.rs`.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-FACTS).

use om_discover::{discover, towers_from_config, Towers, TOWER_KEYS};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const TEXT: &str = "language_model.";

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// The real extract with `key` set to `value` at the root.
fn with_root(key: &str, value: Value) -> String {
    let mut v: Value = serde_json::from_str(QWEN36).unwrap();
    v.as_object_mut().unwrap().insert(key.to_string(), value);
    v.to_string()
}

fn refusal(config: &str, list: &[&str], text_prefix: &str) -> String {
    towers_from_config(config, &names(list), text_prefix)
        .unwrap_err()
        .to_string()
}

const TEXT_NAMES: &[&str] = &[
    "language_model.model.embed_tokens.weight",
    "language_model.model.layers.0.input_layernorm.weight",
];

#[test]
fn the_real_extract_with_text_tensors_only_has_no_tower() {
    let t = towers_from_config(QWEN36, &names(TEXT_NAMES), TEXT).unwrap();
    assert_eq!(
        t,
        Towers {
            text_prefix: TEXT.to_string(),
            declared: vec![],
            prefixes: vec![],
        }
    );
}

#[test]
fn tensors_outside_the_text_prefix_with_no_tower_declared_are_refused_by_name() {
    let mut list = TEXT_NAMES.to_vec();
    list.push("vision_tower.blocks.0.attn.qkv.weight");
    assert_eq!(
        refusal(QWEN36, &list, TEXT),
        "discover.towers: tensors lie outside the text prefix and the configuration declares no \
         model beside the text one, so nothing says they may be left unread \
         (prefixes=vision_tower., text_prefix=\"language_model.\", file=config.json, \
         looked_for=vision_config|audio_config)"
    );
}

#[test]
fn a_declared_tower_lets_its_prefixes_be_named_sorted_and_once_each() {
    // The extract states no tower; the key is added here (see the module text).
    let config = with_root("vision_config", json!({"depth": 2}));
    let mut list = TEXT_NAMES.to_vec();
    list.extend([
        "vision_tower.blocks.1.mlp.weight",
        "audio_tower.conv.weight",
        "vision_tower.blocks.0.mlp.weight",
    ]);
    let t = towers_from_config(&config, &names(&list), TEXT).unwrap();
    assert_eq!(t.declared, vec!["vision_config"]);
    assert_eq!(t.prefixes, vec!["audio_tower.", "vision_tower."]);
    // Both keys, in the table's order.
    let mut both: Value = serde_json::from_str(&config).unwrap();
    both.as_object_mut()
        .unwrap()
        .insert("audio_config".into(), json!({}));
    let t = towers_from_config(&both.to_string(), &names(&list), TEXT).unwrap();
    assert_eq!(t.declared, TOWER_KEYS.to_vec());
    // A declared tower with no tensor outside the prefix ignores nothing.
    let t = towers_from_config(&config, &names(TEXT_NAMES), TEXT).unwrap();
    assert_eq!((t.declared.len(), t.prefixes.len()), (1, 0));
}

#[test]
fn a_tower_key_of_the_wrong_type_is_refused_not_read_as_absent() {
    for bad in [json!(3), json!("yes"), json!([])] {
        let e = refusal(&with_root("vision_config", bad.clone()), TEXT_NAMES, TEXT);
        assert!(
            e.starts_with("discover.vision_config: must be an object (got="),
            "{e}"
        );
    }
    // Null is absent, as everywhere in discovery.
    let t = towers_from_config(
        &with_root("vision_config", Value::Null),
        &names(TEXT_NAMES),
        TEXT,
    )
    .unwrap();
    assert!(t.declared.is_empty());
}

#[test]
fn an_undotted_name_outside_the_text_prefix_names_no_tower() {
    let config = with_root("vision_config", json!({}));
    let mut list = TEXT_NAMES.to_vec();
    list.push("pos_embed");
    assert_eq!(
        refusal(&config, &list, TEXT),
        "discover.towers: a tensor outside the text prefix has no dotted name, so it names no \
         tower (tensor=\"pos_embed\", text_prefix=\"language_model.\")"
    );
}

#[test]
fn with_an_empty_text_prefix_every_name_is_inside_it() {
    let list = [
        "model.layers.0.input_layernorm.weight",
        "vision_tower.x.weight",
    ];
    let t = towers_from_config(QWEN36, &names(&list), "").unwrap();
    assert!(t.prefixes.is_empty() && t.declared.is_empty());
}

#[test]
fn a_configuration_that_is_not_an_object_is_refused() {
    assert!(refusal("[]", TEXT_NAMES, TEXT).starts_with("discover.config: must be an object"));
    assert!(refusal("{", TEXT_NAMES, TEXT).starts_with("discover.config: not valid JSON"));
}

/// A directory in cargo's scratch space for tests, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-towers-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Dir(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A safetensors file of 2-byte tensors with these names.
fn safetensors(list: &[&str]) -> Vec<u8> {
    let mut header = Map::new();
    for (i, name) in list.iter().enumerate() {
        header.insert(
            name.to_string(),
            json!({"dtype": "BF16", "shape": [1], "data_offsets": [2 * i, 2 * i + 2]}),
        );
    }
    let text = Value::Object(header).to_string();
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.resize(out.len() + 2 * list.len(), 0);
    out
}

#[test]
fn a_directory_s_towers_come_from_every_weight_file_and_the_refusal_names_its_path() {
    let dir = Dir::new("dir");
    fs::write(
        dir.0.join("model-00001.safetensors"),
        safetensors(TEXT_NAMES),
    )
    .unwrap();
    fs::write(
        dir.0.join("model-00002.safetensors"),
        safetensors(&["vision_tower.patch_embed.weight"]),
    )
    .unwrap();
    fs::write(dir.0.join("config.json"), QWEN36).unwrap();
    let e = discover(&dir.0)
        .and_then(|c| c.towers(TEXT))
        .unwrap_err()
        .to_string();
    let path = dir.0.join("config.json");
    assert!(
        e.contains("prefixes=vision_tower.") && e.contains(&format!("file={}", path.display())),
        "{e}"
    );
    fs::write(&path, with_root("vision_config", json!({}))).unwrap();
    let t = discover(&dir.0).unwrap().towers(TEXT).unwrap();
    assert_eq!(t.prefixes, vec!["vision_tower."]);
    // No config.json: refused by discovery's own reader, with the path.
    fs::remove_file(&path).unwrap();
    let e = discover(&dir.0)
        .and_then(|c| c.towers(TEXT))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("discover.config.json: cannot be read (path="),
        "{e}"
    );
}
