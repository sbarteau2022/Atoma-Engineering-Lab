//! A digest of the weights of a checkpoint: a SHA-256 over the tensor data
//! the weight files hold, in a stable order. This is the digest a persistent
//! store can trust as the identity of a set of weights, unlike
//! `manifest_fingerprint`, which hashes only configuration bytes, file names
//! and file sizes (audit finding D13; ONE_MIND.md §3.4.5, §4.6).
//!
//! Created by packet P2-22.

use crate::cfg::refuse;
use crate::checkpoint::Checkpoint;
use om_ir::OmError;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const CHUNK: usize = 64 * 1024;

pub fn weights_digest(dir: &Path) -> Result<[u8; 32], OmError> {
    let checkpoint = crate::checkpoint::discover(dir)?;
    checkpoint.weights_digest()
}

pub fn weights_digest_checkpoint(checkpoint: &Checkpoint) -> Result<[u8; 32], OmError> {
    checkpoint.weights_digest()
}

pub fn digest_weights(dir: &Path) -> Result<[u8; 32], OmError> {
    weights_digest(dir)
}
pub fn weights_hash(dir: &Path) -> Result<[u8; 32], OmError> {
    weights_digest(dir)
}
pub fn hash_weights(dir: &Path) -> Result<[u8; 32], OmError> {
    weights_digest(dir)
}
pub fn digest(dir: &Path) -> Result<[u8; 32], OmError> {
    weights_digest(dir)
}
pub fn digest_checkpoint(checkpoint: &Checkpoint) -> Result<[u8; 32], OmError> {
    weights_digest_checkpoint(checkpoint)
}
pub fn hash_checkpoint(checkpoint: &Checkpoint) -> Result<[u8; 32], OmError> {
    weights_digest_checkpoint(checkpoint)
}

pub fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn weights_digest_hex(dir: &Path) -> Result<String, OmError> {
    Ok(hex(&weights_digest(dir)?))
}

impl Checkpoint {
    pub fn weights_digest(&self) -> Result<[u8; 32], OmError> {
        let mut hasher = Sha256::new();
        for shard in &self.shards {
            let path = self.dir.join(&shard.name);
            let mut ranges = tensor_ranges(&path, shard.header.header_bytes)?;
            ranges.sort_by(|a, b| a.0.cmp(&b.0));
            for (_name, begin, end) in &ranges {
                let mut file = File::open(&path).map_err(|e| {
                    refuse(
                        "weights_digest",
                        "cannot open a weight file",
                        format!("path={}, error=\"{e}\"", path.display()),
                    )
                })?;
                file.seek(SeekFrom::Start(shard.header.header_bytes + 8 + *begin))
                    .map_err(|e| {
                        refuse(
                            "weights_digest",
                            "cannot seek a weight file",
                            format!("path={}, error=\"{e}\"", path.display()),
                        )
                    })?;
                let mut remaining = *end - *begin;
                let mut buf = [0u8; CHUNK];
                while remaining > 0 {
                    let want = remaining.min(CHUNK as u64) as usize;
                    let n = file.read(&mut buf[..want]).map_err(|e| {
                        refuse(
                            "weights_digest",
                            "cannot read a weight file",
                            format!("path={}, error=\"{e}\"", path.display()),
                        )
                    })?;
                    if n == 0 {
                        return Err(refuse(
                            "weights_digest",
                            "a weight file ended before the tensor data it names",
                            format!("path={}, remaining_bytes={remaining}", path.display()),
                        ));
                    }
                    hasher.update(&buf[..n]);
                    remaining -= n as u64;
                }
            }
        }
        Ok(hasher.finalize().into())
    }
}

fn tensor_ranges(path: &Path, header_bytes: u64) -> Result<Vec<(String, u64, u64)>, OmError> {
    let mut file = File::open(path).map_err(|e| {
        refuse(
            "weights_digest",
            "cannot open a weight file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let mut length = [0u8; 8];
    file.read_exact(&mut length).map_err(|e| {
        refuse(
            "weights_digest",
            "cannot read the header length of a weight file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let stated = u64::from_le_bytes(length);
    if stated != header_bytes {
        return Err(refuse(
            "weights_digest",
            "the weight file's header length changed between reads",
            format!("path={}, expected={header_bytes}, stated={stated}", path.display()),
        ));
    }
    let mut header = vec![0u8; header_bytes as usize];
    file.read_exact(&mut header).map_err(|e| {
        refuse(
            "weights_digest",
            "cannot read the header of a weight file",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let value: Value = serde_json::from_slice(&header).map_err(|e| {
        refuse(
            "weights_digest",
            "the header of a weight file is not JSON",
            format!("path={}, error=\"{e}\"", path.display()),
        )
    })?;
    let entries = value.as_object().ok_or_else(|| {
        refuse(
            "weights_digest",
            "the header of a weight file is not a JSON object",
            format!("path={}", path.display()),
        )
    })?;
    let mut out = Vec::with_capacity(entries.len());
    for (name, v) in entries {
        if name == "__metadata__" {
            continue;
        }
        let entry = v.as_object().ok_or_else(|| {
            refuse(
                "weights_digest",
                "a tensor entry is not an object",
                format!("path={}, tensor={name:?}", path.display()),
            )
        })?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                refuse(
                    "weights_digest",
                    "a tensor entry needs data_offsets",
                    format!("path={}, tensor={name:?}", path.display()),
                )
            })?;
        if offsets.len() != 2 {
            return Err(refuse(
                "weights_digest",
                "data_offsets must be [begin, end]",
                format!("path={}, tensor={name:?}, entries={}", path.display(), offsets.len()),
            ));
        }
        let begin = offsets[0].as_u64().ok_or_else(|| {
            refuse(
                "weights_digest",
                "data_offsets must contain non-negative integers",
                format!("path={}, tensor={name:?}", path.display()),
            )
        })?;
        let end = offsets[1].as_u64().ok_or_else(|| {
            refuse(
                "weights_digest",
                "data_offsets must contain non-negative integers",
                format!("path={}, tensor={name:?}", path.display()),
            )
        })?;
        if begin > end {
            return Err(refuse(
                "weights_digest",
                "a tensor's data range is reversed",
                format!("path={}, tensor={name:?}, begin={begin}, end={end}", path.display()),
            ));
        }
        out.push((name.clone(), begin, end));
    }
    Ok(out)
}
