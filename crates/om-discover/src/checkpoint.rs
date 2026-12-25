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
//!
//! One reading ([`discover`]) opens the configuration, the index and each
//! weight file once. The description, the weights descriptor
//! ([`Checkpoint::weights`]) and the towers ([`Checkpoint::towers`]) all come
//! from it, and [`Checkpoint::files`] says which files they were.

use crate::cfg::{as_object, as_str, parse, present, refuse};
use crate::describe::{describe, FamilyNote};
use crate::safetensors::{open_shard, Header, MAX_HEADER_BYTES};
use om_engine_ir::model::ModelDescription;
use om_engine_sys::weights::FileSeen;
use om_ir::digest::unhex;
use om_ir::OmError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileTypeExt;
use std::path::{Path, PathBuf};

/// One weight file of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shard {
    /// The file itself, by its real path: what is hashed and what is loaded.
    pub seen: FileSeen,
    /// File name inside the checkpoint directory.
    pub name: String,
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
    /// Every file this was read from, as it stood then: the configuration,
    /// the index if there is one, and the weight files.
    pub files: Vec<FileSeen>,
    pub(crate) config: Value,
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

/// The names of the `*.safetensors` entries of `dir`, in name order.
fn weight_files(dir: &Path) -> Result<Vec<String>, OmError> {
    let list = |e: std::io::Error| {
        refuse(
            "checkpoint",
            "cannot list the directory",
            format!("path={}, error=\"{e}\"", dir.display()),
        )
    };
    let mut names = Vec::new();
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
        names.push(name.to_string());
    }
    names.sort();
    Ok(names)
}

/// A text file of a checkpoint and the most bytes of it that are read.
pub(crate) struct TextFile {
    pub name: &'static str,
    limit: u64,
}

/// 3 KB in the checkpoints served. A block that states the quantization of
/// every module of a mixture of experts is under 1 MB.
const CONFIG: TextFile = text_file("config.json", 8);
/// About 100 bytes a tensor: 71 KB for 847 tensors, some 20 MB for the 200,000
/// of a quantized checkpoint of a trillion parameters.
const INDEX: TextFile = text_file("model.safetensors.index.json", 64);
/// 20 MB for the 248,000 pieces and their merges of the checkpoints served.
pub(crate) const TOKENIZER: TextFile = text_file("tokenizer.json", 128);
/// 1 KB here; one that lists every added token has some thousands, about 1 MB.
pub(crate) const TOKENIZER_CONFIG: TextFile = text_file("tokenizer_config.json", 16);
/// 8 KB here. A template is written by hand.
pub(crate) const CHAT_TEMPLATE: TextFile = text_file("chat_template.jinja", 1);

const fn text_file(name: &'static str, mebibytes: u64) -> TextFile {
    TextFile {
        name,
        limit: mebibytes << 20,
    }
}

/// Opens a regular file, through symbolic links (the Hugging Face cache is
/// made of them). Anything else is refused before it is opened: opening a
/// pipe waits for a writer, and a device may never end. The path kept is the
/// real one, so a link turned later leads nobody elsewhere.
pub(crate) fn open_file(field: &str, path: &Path) -> Result<(File, FileSeen), OmError> {
    let io = |e: std::io::Error| {
        refuse(
            field,
            "cannot be read",
            format!("path={}, error={e}", path.display()),
        )
    };
    let regular = |m: std::fs::Metadata| {
        if m.is_file() {
            return Ok(m);
        }
        let t = m.file_type();
        let found = [
            (t.is_dir(), "directory"),
            (t.is_fifo(), "pipe"),
            (t.is_socket(), "socket"),
        ];
        let found = found.iter().find(|f| f.0).map_or("device", |f| f.1);
        Err(refuse(
            field,
            "is not a regular file",
            format!("path={}, found={found}", path.display()),
        ))
    };
    let real = std::fs::canonicalize(path).map_err(io)?;
    regular(std::fs::metadata(&real).map_err(io)?)?;
    let file = File::open(&real).map_err(io)?;
    let seen = FileSeen::of(&real, &regular(file.metadata().map_err(io)?)?);
    Ok((file, seen))
}

/// The text of a file of `dir`. The limit holds for the bytes that come, not
/// only for the size the file system states.
pub(crate) fn read_text(dir: &Path, what: &TextFile) -> Result<(String, FileSeen), OmError> {
    let path = dir.join(what.name);
    let (file, seen) = open_file(what.name, &path)?;
    let mut bytes = Vec::new();
    if seen.bytes <= what.limit {
        file.take(what.limit + 1)
            .read_to_end(&mut bytes)
            .map_err(|e| {
                refuse(
                    what.name,
                    "cannot be read",
                    format!("path={}, error={e}", path.display()),
                )
            })?;
    }
    let found = seen.bytes.max(bytes.len() as u64);
    if found > what.limit {
        return Err(refuse(
            what.name,
            "is larger than any such file this build reads",
            format!(
                "path={}, bytes={found}, limit={}",
                path.display(),
                what.limit
            ),
        ));
    }
    let text = String::from_utf8(bytes).map_err(|e| {
        refuse(
            what.name,
            "is not UTF-8",
            format!(
                "path={}, valid_up_to_byte={}",
                path.display(),
                e.utf8_error().valid_up_to()
            ),
        )
    })?;
    Ok((text, seen))
}

/// Refuses an index that does not name exactly the weight files of the
/// folder, and in each exactly the tensors its header holds: the folder is
/// what is hashed, and the index is what other loaders follow.
fn check_index(path: &Path, text: &str, shards: &[Shard]) -> Result<(), OmError> {
    let index = parse(INDEX.name, text)?;
    let map = as_object("index", &index)?;
    let map = present(map, "weight_map").ok_or_else(|| {
        refuse(
            "index.weight_map",
            "required, and the index does not state it",
            format!("path={}", path.display()),
        )
    })?;
    let mut indexed = Vec::new();
    for (tensor, file) in as_object("index.weight_map", map)? {
        let file = as_str(&format!("index.weight_map[{tensor:?}]"), file)?;
        indexed.push((file, tensor.as_str()));
    }
    indexed.sort_unstable();
    let folder: BTreeSet<&str> = shards.iter().map(|s| &*s.name).collect();
    let named: BTreeSet<&str> = indexed.iter().map(|(file, _)| *file).collect();
    let differ = |what: &str, found: String| {
        Err(refuse(
            "index.weight_map",
            what,
            format!("path={}, {found}", path.display()),
        ))
    };
    if let Some((file, _)) = indexed.iter().find(|(file, _)| !folder.contains(file)) {
        return differ(
            "a weight file the index names is missing from the folder",
            format!("file={file:?}"),
        );
    }
    if let Some(shard) = shards.iter().find(|s| !named.contains(&*s.name)) {
        return differ(
            "the folder holds a weight file the index does not name",
            format!("file={:?}", shard.name),
        );
    }
    let mut held: Vec<(&str, &str)> = shards
        .iter()
        .flat_map(|s| s.header.tensors.iter().map(|t| (&*s.name, &*t.name)))
        .collect();
    held.sort_unstable();
    if indexed != held {
        let only = |a: &[(&str, &str)], b: &[(&str, &str)]| {
            let first = a.iter().find(|e| b.binary_search(e).is_err());
            first.map_or("none".to_string(), |(f, t)| format!("{t:?} in {f:?}"))
        };
        return differ(
            "the index and the shard headers disagree on which tensor is in which file",
            format!(
                "indexed_not_held={}, held_not_indexed={}",
                only(&indexed, &held),
                only(&held, &indexed)
            ),
        );
    }
    Ok(())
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

/// Read a checkpoint directory: `config.json`, the index when there is one,
/// and the header of every weight file, each opened once.
pub fn discover(dir: &Path) -> Result<Checkpoint, OmError> {
    let (config_text, seen) = read_text(dir, &CONFIG)?;
    let config = parse("config", &config_text)?;
    let described = describe(&config)?;
    let mut files = vec![seen];
    // Only a name that is not there means no index.
    let index = match std::fs::symlink_metadata(dir.join(INDEX.name)) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        _ => Some(read_text(dir, &INDEX)?),
    };
    let mut shards = Vec::new();
    let mut listed = Vec::new();
    let mut header_bytes = 0;
    for name in weight_files(dir)? {
        let (_, header, seen) = open_shard(&dir.join(&name))?;
        // The format's limit for one file holds here for the folder.
        header_bytes += header.header_bytes;
        if header_bytes > MAX_HEADER_BYTES {
            return Err(refuse(
                "safetensors.header",
                "the headers of the folder's weight files are together above the limit",
                format!("header_bytes={header_bytes}, limit={MAX_HEADER_BYTES}, up_to={name:?}"),
            ));
        }
        listed.push((name.clone(), seen.bytes));
        shards.push(Shard {
            seen: seen.clone(),
            name,
            header,
        });
        files.push(seen);
    }
    if let Some((text, seen)) = index {
        check_index(&seen.path, &text, &shards)?;
        files.push(seen);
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
        manifest_fingerprint: manifest_fingerprint(config_text.as_bytes(), &listed),
        shards,
        files,
        config,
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
