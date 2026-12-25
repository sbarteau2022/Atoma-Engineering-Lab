//! A checkpoint directory: its configuration, its weight files and its
//! manifest fingerprint.
//!
//! Provenance: rebuilt from `discover` and `identity_bytes` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//!
//! The fingerprint is the source's, bit for bit, on a directory of regular
//! files: SHA-256 over the `config.json` bytes, then, for each
//! `*.safetensors` file in name order, the name's bytes, one zero byte and
//! the file size as a little-endian `u64`. **It is not a hash of the
//! weights** (audit finding D13): it changes when the configuration changes
//! or a weight file is renamed, added, removed or resized, and it does not
//! change when weight bytes change in place.
//!
//! What changed from the source: a weight file reached through a symbolic
//! link is counted (the source skipped it, so a checkpoint in the Hugging
//! Face cache layout had the fingerprint of a directory with no weights,
//! finding D24); a `.safetensors` entry that is not a file, or whose name is
//! not UTF-8, is refused; and every weight file's header is read and checked,
//! which gives the bytes of tensor data the checkpoint holds.

use crate::cfg::refuse;
use crate::describe::{describe, FamilyNote};
use crate::safetensors::{read_header, Header};
use om_engine_ir::model::ModelDescription;
use om_ir::digest::unhex;
use om_ir::OmError;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// One weight file of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shard {
    /// File name inside the checkpoint directory.
    pub name: String,
    pub file_bytes: u64,
    pub header: Header,
}

/// What discovery read from a checkpoint directory.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    pub dir: PathBuf,
    pub description: ModelDescription,
    pub family: FamilyNote,
    /// See the module text: a fingerprint of the manifest, not of the weights.
    pub manifest_fingerprint: [u8; 32],
    /// In name order. Empty when the directory holds no weight file.
    pub shards: Vec<Shard>,
}

/// Tensor count and data bytes of one element type across a checkpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DtypeTotal {
    pub tensors: u64,
    pub bytes: u64,
}

impl Checkpoint {
    /// Bytes of tensor data in every weight file: each file's size less its
    /// 8-byte length and its header. Towers the executor leaves unread are in
    /// it; what is held in memory is [`Checkpoint::read_bytes`].
    pub fn tensor_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.header.data_bytes).sum()
    }

    /// Bytes of the tensors the executor reads: every tensor whose name starts
    /// with none of `ignored_prefixes`. This is the executor's own rule
    /// (`rt_mlx_model_executor.cpp`, S8), so the prefixes must be the ones it
    /// is given.
    pub fn read_bytes(&self, ignored_prefixes: &[String]) -> u64 {
        self.shards
            .iter()
            .flat_map(|s| &s.header.tensors)
            .filter(|t| !ignored_prefixes.iter().any(|p| t.name.starts_with(p)))
            .map(|t| t.bytes)
            .sum()
    }

    /// Tensor count and bytes per element type, as the weight files' headers
    /// state them, in name order.
    pub fn tensor_dtypes(&self) -> BTreeMap<&str, DtypeTotal> {
        let mut out: BTreeMap<&str, DtypeTotal> = BTreeMap::new();
        for t in self.shards.iter().flat_map(|s| &s.header.tensors) {
            let total = out.entry(t.dtype.as_str()).or_default();
            total.tensors += 1;
            total.bytes += t.bytes;
        }
        out
    }
}

/// The `*.safetensors` entries of `dir` as `(name, size)`, in name order.
/// Symbolic links are followed.
pub(crate) fn weight_files(dir: &Path) -> Result<Vec<(String, u64)>, OmError> {
    let list = |e: std::io::Error| {
        refuse(
            "checkpoint",
            "cannot list the directory",
            format!("path={}, error=\"{e}\"", dir.display()),
        )
    };
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(list)? {
        let entry = entry.map_err(list)?;
        let os_name = entry.file_name();
        if !os_name.to_string_lossy().ends_with(".safetensors") {
            continue;
        }
        let Some(name) = os_name.to_str() else {
            return Err(refuse(
                "checkpoint.shards",
                "a weight file's name is not UTF-8, so it cannot enter the fingerprint unchanged",
                format!("path={}", entry.path().display()),
            ));
        };
        let path = entry.path();
        let meta = std::fs::metadata(&path).map_err(|e| {
            refuse(
                "checkpoint.shards",
                "cannot stat a weight file (a symbolic link whose target is missing reads so)",
                format!("path={}, error=\"{e}\"", path.display()),
            )
        })?;
        if !meta.is_file() {
            return Err(refuse(
                "checkpoint.shards",
                "an entry named as a weight file is not a file",
                format!("path={}", path.display()),
            ));
        }
        files.push((name.to_string(), meta.len()));
    }
    files.sort();
    Ok(files)
}

pub(crate) fn read_text(path: &Path) -> Result<(Vec<u8>, String), OmError> {
    let bytes = std::fs::read(path).map_err(|e| {
        refuse(
            "checkpoint",
            "cannot read a file of the checkpoint",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let text = String::from_utf8(bytes.clone()).map_err(|e| {
        refuse(
            "checkpoint",
            "a file of the checkpoint is not UTF-8",
            format!(
                "path={}, valid_up_to_byte={}",
                path.display(),
                e.utf8_error().valid_up_to()
            ),
        )
    })?;
    Ok((bytes, text))
}

/// The manifest fingerprint of a configuration and its weight files.
pub fn manifest_fingerprint(config_bytes: &[u8], files: &[(String, u64)]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(config_bytes);
    for (name, size) in files {
        hasher.update(name.as_bytes());
        hasher.update([0u8]);
        hasher.update(size.to_le_bytes());
    }
    hasher.finalize().into()
}

/// Read a checkpoint directory: `config.json`, the list of weight files and
/// the header of each.
pub fn discover(dir: &Path) -> Result<Checkpoint, OmError> {
    let (config_bytes, config_text) = read_text(&dir.join("config.json"))?;
    let described = describe(&config_text)?;
    let files = weight_files(dir)?;
    let manifest_fingerprint = manifest_fingerprint(&config_bytes, &files);
    let mut shards = Vec::with_capacity(files.len());
    for (name, file_bytes) in files {
        let header = read_header(&dir.join(&name))?;
        shards.push(Shard {
            name,
            file_bytes,
            header,
        });
    }
    let mut description = described.description;
    let tensors: Vec<&crate::safetensors::Tensor> =
        shards.iter().flat_map(|s| &s.header.tensors).collect();
    crate::numerics::apply_headers(
        &mut description,
        described.stated_tie,
        described.quantization.as_ref(),
        &tensors,
    )?;
    Ok(Checkpoint {
        dir: dir.to_path_buf(),
        description,
        family: described.family,
        manifest_fingerprint,
        shards,
    })
}

/// Decode a 64-character hexadecimal SHA-256 identity, of either case.
pub fn identity_bytes(hex: &str) -> Result<[u8; 32], OmError> {
    let bytes = hex.as_bytes();
    match bytes.iter().position(|b| !b.is_ascii_hexdigit()) {
        Some(at) if bytes.len() == 64 => Err(refuse(
            "identity",
            "holds a byte that is not a hexadecimal digit",
            format!("byte={:#04x}, at={at}", bytes[at]),
        )),
        _ => unhex(&hex.to_ascii_lowercase()).ok_or_else(|| {
            refuse(
                "identity",
                "must be 64 hexadecimal characters",
                format!("characters={}", bytes.len()),
            )
        }),
    }
}
