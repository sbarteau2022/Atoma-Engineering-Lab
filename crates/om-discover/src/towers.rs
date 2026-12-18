//! The towers of a checkpoint beside its text model: which weight prefixes
//! belong to a model the text executor does not run, read from the
//! checkpoint's own files.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-FACTS,
//! ONE_MIND.md §8.4.15). No source file is carried.
//!
//! A multimodal checkpoint keeps its text model under one tensor-name prefix
//! (the weights descriptor's `prefix`, e.g. `language_model.`) and its other
//! models beside it (a vision tower under `vision_tower.`, say). The MLX
//! executor refuses a tensor outside the text prefix unless the caller names
//! its prefix as ignored (`native/rt/rt_mlx_model_executor.cpp`, S8). Which
//! prefixes those are is a fact of the checkpoint, so it is read here:
//!
//! - the prefixes are the first dotted segments of the tensor names outside
//!   the text prefix, each with its dot, in name order;
//! - they may be ignored only when `config.json` declares a model beside the
//!   text one under a key of [`TOWER_KEYS`]; tensors outside the text prefix
//!   with no tower declared are refused, naming the prefixes and the file.
//!
//! Which prefix belongs to which declared tower is not read: the files do
//! not say it. The served path pins the whole set against the PR-MLX-3 row
//! that admits the checkpoint (`om-server/src/mlx.rs`).

use crate::cfg::{as_object, parse, present, refuse, Obj};
use crate::checkpoint::{read_text, weight_files};
use crate::safetensors::read_header;
use om_ir::OmError;
use std::path::Path;

/// Root keys under which a Hugging Face configuration states a model beside
/// the text one (its sub-model configurations). A format fact, not a fact of
/// any one model.
pub const TOWER_KEYS: &[&str] = &["vision_config", "audio_config"];

/// The towers a checkpoint holds beside its text model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Towers {
    /// The tensor-name prefix of the text model the towers are outside of.
    pub text_prefix: String,
    /// The keys of [`TOWER_KEYS`] the configuration states as objects, in
    /// that order.
    pub declared: Vec<&'static str>,
    /// The first dotted segment, with its dot, of every tensor name outside
    /// the text prefix; sorted, each once. Empty when the text prefix is
    /// empty (every name is then inside it).
    pub prefixes: Vec<String>,
}

/// The towers from `config.json` text, the checkpoint's tensor names and
/// its text prefix. No file is read.
///
/// Refuses, naming the field: a configuration that is not a JSON object; a
/// tower key whose value is not an object; a tensor outside the text prefix
/// whose name has no dot (it names no tower); and tensors outside the text
/// prefix when the configuration declares no tower.
pub fn towers_from_config(
    config_json: &str,
    tensor_names: &[String],
    text_prefix: &str,
) -> Result<Towers, OmError> {
    towers(config_json, tensor_names, text_prefix, "config.json")
}

/// [`towers_from_config`], with `file` the name the refusals give the
/// configuration.
fn towers(
    config_json: &str,
    tensor_names: &[String],
    text_prefix: &str,
    file: &str,
) -> Result<Towers, OmError> {
    let root = parse(config_json)?;
    let root: &Obj = as_object("config", &root)?;
    let mut declared = Vec::new();
    for key in TOWER_KEYS {
        if let Some(v) = present(root, key) {
            as_object(key, v)?;
            declared.push(*key);
        }
    }
    // An empty text prefix starts every name, so it leaves none outside.
    let mut prefixes: Vec<String> = Vec::new();
    for name in tensor_names.iter().filter(|n| !n.starts_with(text_prefix)) {
        let Some(dot) = name.find('.') else {
            return Err(refuse(
                "towers",
                "a tensor outside the text prefix has no dotted name, so it names no tower",
                format!("tensor={name:?}, text_prefix={text_prefix:?}"),
            ));
        };
        let prefix = &name[..=dot];
        if !prefixes.iter().any(|p| p == prefix) {
            prefixes.push(prefix.to_string());
        }
    }
    prefixes.sort();
    if !prefixes.is_empty() && declared.is_empty() {
        return Err(refuse(
            "towers",
            "tensors lie outside the text prefix and the configuration declares no model beside \
             the text one, so nothing says they may be left unread",
            format!(
                "prefixes={}, text_prefix={text_prefix:?}, file={file}, looked_for={}",
                prefixes.join("|"),
                TOWER_KEYS.join("|")
            ),
        ));
    }
    Ok(Towers {
        text_prefix: text_prefix.to_string(),
        declared,
        prefixes,
    })
}

/// Read `config.json` and the tensor names of every weight file's header in
/// `dir`, and the towers outside `text_prefix` ([`towers_from_config`]).
/// The refusal for undeclared towers names the configuration's path.
pub fn discover_towers(dir: &Path, text_prefix: &str) -> Result<Towers, OmError> {
    let path = dir.join("config.json");
    let (_, config) = read_text(&path)?;
    let mut names = Vec::new();
    for (file, _) in weight_files(dir)? {
        names.extend(
            read_header(&dir.join(&file))?
                .tensors
                .into_iter()
                .map(|t| t.name),
        );
    }
    towers(&config, &names, text_prefix, &path.display().to_string())
}
