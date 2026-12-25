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
use crate::checkpoint::Checkpoint;
use om_ir::OmError;
use serde_json::Value;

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
    let names = tensor_names.iter().map(String::as_str);
    let config = parse("config", config_json)?;
    towers(&config, names, text_prefix, "config.json")
}

/// [`towers_from_config`], with `file` the name the refusals give the
/// configuration.
fn towers<'a>(
    config: &Value,
    tensor_names: impl Iterator<Item = &'a str>,
    text_prefix: &str,
    file: &str,
) -> Result<Towers, OmError> {
    let root: &Obj = as_object("config", config)?;
    let mut declared = Vec::new();
    for key in TOWER_KEYS {
        if let Some(v) = present(root, key) {
            as_object(key, v)?;
            declared.push(*key);
        }
    }
    // An empty text prefix starts every name, so it leaves none outside.
    let mut prefixes = std::collections::BTreeSet::new();
    for name in tensor_names.filter(|n| !n.starts_with(text_prefix)) {
        let Some(dot) = name.find('.') else {
            return Err(refuse(
                "towers",
                "a tensor outside the text prefix has no dotted name, so it names no tower",
                format!("tensor={name:?}, text_prefix={text_prefix:?}"),
            ));
        };
        let prefix = &name[..=dot];
        if !prefixes.contains(prefix) {
            prefixes.insert(prefix.to_string());
        }
    }
    let prefixes: Vec<String> = prefixes.into_iter().collect();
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

impl Checkpoint {
    /// The towers outside `text_prefix`, from the same reading as the rest of
    /// this checkpoint ([`towers_from_config`]). The refusal for undeclared
    /// towers names the configuration's path.
    pub fn towers(&self, text_prefix: &str) -> Result<Towers, OmError> {
        let tensors = self.shards.iter().flat_map(|s| &s.header.tensors);
        let file = self.dir.join("config.json");
        towers(
            &self.config,
            tensors.map(|t| t.name.as_str()),
            text_prefix,
            &file.display().to_string(),
        )
    }
}
