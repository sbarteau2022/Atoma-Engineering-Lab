//! The header of a safetensors file: tensor names, element types and sizes.
//! No tensor data is read.
//!
//! Provenance: rebuilt from `safetensors_names` in
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc524`,
//! `src/rt/discover.rs`; intake record IR-A-ADAPT-01 (ONE_MIND.md §4.6).
//! The source read names only and answered an empty list for a header that
//! is not a JSON object (audit finding D12). The checks here are the format's
//! own published rules (`FRONTIER.md` LIT-A-ADAPT-02): the header length is
//! bounded and inside the file, the header is a JSON object that begins with
//! `{`, no name occurs twice, every tensor's byte range lies inside the data
//! that follows the header, and the ranges cover that data exactly, with no
//! hole and no overlap.
//!
//! Not checked: a tensor's byte length against its shape and element type.
//! The format description read for this intake gives no table of element
//! sizes, and none is written here from memory.

use crate::cfg::{as_array, as_object, as_str, refuse, show};
use om_ir::OmError;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt;
use std::io::Read;
use std::path::Path;

/// The format's limit on the header, in bytes (LIT-A-ADAPT-02).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// One tensor as its file's header states it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    /// The format's element-type name, for example `BF16` or `U32`.
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Where the tensor's data begins, counted from the first byte after the
    /// header.
    pub offset: u64,
    /// Bytes of data: the length of the tensor's range in the file.
    pub bytes: u64,
}

/// The header of one file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// Length of the JSON header, as the first 8 bytes state it.
    pub header_bytes: u64,
    /// Bytes after the header: everything the tensors may occupy.
    pub data_bytes: u64,
    /// In name order.
    pub tensors: Vec<Tensor>,
}

/// The top-level entries of a header, in file order, with repeats kept so
/// that they can be refused. A plain JSON map would keep the last silently.
struct Entries(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for Entries {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Collect;
        impl<'de> Visitor<'de> for Collect {
            type Value = Entries;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries, A::Error> {
                let mut out = Vec::new();
                while let Some(entry) = map.next_entry::<String, Value>()? {
                    out.push(entry);
                }
                Ok(Entries(out))
            }
        }
        d.deserialize_map(Collect)
    }
}

fn unsigned(field: &str, v: &Value) -> Result<u64, OmError> {
    v.as_u64().ok_or_else(|| {
        refuse(
            field,
            "must be a non-negative integer",
            format!("got={}", show(v)),
        )
    })
}

/// Read and check the header of the safetensors file at `path`.
pub fn read_header(path: &Path) -> Result<Header, OmError> {
    let shown = path.display().to_string();
    let io = |what: &str, e: std::io::Error| {
        refuse(
            "safetensors",
            &format!("cannot {what} the file"),
            format!("path={shown}, error=\"{e}\""),
        )
    };
    let mut file = std::fs::File::open(path).map_err(|e| io("open", e))?;
    let file_bytes = file.metadata().map_err(|e| io("stat", e))?.len();
    let mut length = [0u8; 8];
    file.read_exact(&mut length).map_err(|e| {
        refuse(
            "safetensors",
            "the file is shorter than the 8-byte header length every safetensors file begins with",
            format!("path={shown}, file_bytes={file_bytes}, error=\"{e}\""),
        )
    })?;
    let header_bytes = u64::from_le_bytes(length);
    if header_bytes > MAX_HEADER_BYTES || header_bytes > file_bytes.saturating_sub(8) {
        return Err(refuse(
            "safetensors.header",
            "the stated header length is above the format's limit or runs past the end of the file",
            format!(
                "path={shown}, header_bytes={header_bytes}, limit={MAX_HEADER_BYTES}, \
                 file_bytes={file_bytes}"
            ),
        ));
    }
    let mut header = vec![0u8; header_bytes as usize];
    file.read_exact(&mut header)
        .map_err(|e| io("read the header of", e))?;
    parse_header(&shown, file_bytes, &header)
}

/// Check header bytes already read from a file of `file_bytes` bytes.
///
/// `read_header` uses this, and so does the weights digest, so the digest
/// refuses a file whose header is no longer the one discovery stored.
pub(crate) fn parse_header(shown: &str, file_bytes: u64, header: &[u8]) -> Result<Header, OmError> {
    let header_bytes = header.len() as u64;
    if header_bytes > MAX_HEADER_BYTES || header_bytes > file_bytes.saturating_sub(8) {
        return Err(refuse(
            "safetensors.header",
            "the stated header length is above the format's limit or runs past the end of the file",
            format!(
                "path={shown}, header_bytes={header_bytes}, limit={MAX_HEADER_BYTES}, \
                 file_bytes={file_bytes}"
            ),
        ));
    }
    if header.first() != Some(&b'{') {
        return Err(refuse(
            "safetensors.header",
            "must begin with `{`",
            format!(
                "path={shown}, first_byte={}",
                header
                    .first()
                    .map_or("none".to_string(), |b| format!("{b:#04x}"))
            ),
        ));
    }
    let Entries(entries) = serde_json::from_slice(header).map_err(|e| {
        refuse(
            "safetensors.header",
            "not a JSON object",
            format!("path={shown}, error=\"{e}\""),
        )
    })?;
    let data_bytes = file_bytes.saturating_sub(8) - header_bytes;

    let mut names = BTreeSet::new();
    let mut tensors = Vec::with_capacity(entries.len());
    let mut ranges: Vec<(u64, u64, String)> = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        if !names.insert(name.clone()) {
            return Err(refuse(
                "safetensors.header",
                "a name occurs twice",
                format!("path={shown}, name={name:?}"),
            ));
        }
        if name == "__metadata__" {
            continue;
        }
        let field = format!("safetensors.header[{name:?}]");
        let entry = as_object(&field, &value)?;
        let get = |key: &str| {
            entry.get(key).ok_or_else(|| {
                refuse(
                    &field,
                    "a tensor entry needs dtype, shape and data_offsets",
                    format!("path={shown}, missing={key}"),
                )
            })
        };
        let dtype = as_str(&format!("{field}.dtype"), get("dtype")?)?.to_string();
        let shape = as_array(&format!("{field}.shape"), get("shape")?)?
            .iter()
            .map(|v| unsigned(&format!("{field}.shape"), v))
            .collect::<Result<Vec<u64>, OmError>>()?;
        let offsets = as_array(&format!("{field}.data_offsets"), get("data_offsets")?)?;
        let range = match offsets {
            [begin, end] => (
                unsigned(&format!("{field}.data_offsets"), begin)?,
                unsigned(&format!("{field}.data_offsets"), end)?,
            ),
            _ => {
                return Err(refuse(
                    &format!("{field}.data_offsets"),
                    "must be [begin, end]",
                    format!("path={shown}, entries={}", offsets.len()),
                ))
            }
        };
        if range.0 > range.1 || range.1 > data_bytes {
            return Err(refuse(
                &format!("{field}.data_offsets"),
                "the tensor's byte range must lie inside the data that follows the header",
                format!(
                    "path={shown}, begin={}, end={}, data_bytes={data_bytes}",
                    range.0, range.1
                ),
            ));
        }
        ranges.push((range.0, range.1, name.clone()));
        tensors.push(Tensor {
            name,
            dtype,
            shape,
            offset: range.0,
            bytes: range.1 - range.0,
        });
    }
    ranges.sort();
    let mut covered = 0u64;
    for (begin, end, name) in &ranges {
        if *begin != covered {
            return Err(refuse(
                &format!("safetensors.header[{name:?}].data_offsets"),
                "the tensors must cover the data in order, with no hole and no overlap",
                format!("path={shown}, begin={begin}, expected_begin={covered}"),
            ));
        }
        covered = *end;
    }
    if covered != data_bytes {
        return Err(refuse(
            "safetensors.header",
            "the tensors do not cover all the data that follows the header",
            format!("path={shown}, covered_bytes={covered}, data_bytes={data_bytes}"),
        ));
    }
    tensors.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(Header {
        header_bytes,
        data_bytes,
        tensors,
    })
}
