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
//!
//! A tensor's byte length is checked against its shape and element type
//! (outside audit 2026-12-19, ONE_MIND.md §8.4.21). The table of element
//! widths and the rule are the reference implementation's
//! (`FRONTIER.md` LIT-A-ADAPT-24: `huggingface/safetensors`,
//! `safetensors/src/tensor.rs`, `Dtype::bitsize` and `Metadata::validate`,
//! read 2026-12-19): a tensor's bits are its element width times the product
//! of its dimensions, that count must be a whole number of bytes, and it
//! must equal the length of the tensor's byte range. A product that does not
//! fit is refused, and so is an element type the table does not name.
//! Before this check a header could state a shape of any size over a range
//! of any length, and a reader that sized its work from the shape would read
//! past the range.

use crate::cfg::refuse;
use crate::checkpoint::open_file;
use om_engine_sys::weights::FileSeen;
use om_ir::OmError;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use std::borrow::Cow;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// The format's limit on the header, in bytes (LIT-A-ADAPT-02).
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Bits of one element of each element type the format names
/// (LIT-A-ADAPT-24, `Dtype::bitsize`). `None` for a name the format does not
/// have.
pub fn dtype_bits(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" | "F8_E4M3FNUZ"
        | "F8_E5M2FNUZ" => 8,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "I64" | "U64" | "F64" | "C64" => 64,
        _ => return None,
    })
}

/// The bytes a tensor of `dtype` and `shape` occupies, by the reference
/// rule: element bits times the product of the dimensions, a whole number
/// of bytes. A scalar (no dimensions) is one element.
fn expected_bytes(field: &str, shown: &str, dtype: &str, shape: &[u64]) -> Result<u64, OmError> {
    let bits = dtype_bits(dtype).ok_or_else(|| {
        refuse(
            &format!("{field}.dtype"),
            "is not an element type of the safetensors format",
            format!("path={shown}, dtype={dtype:?}"),
        )
    })?;
    let overflow = || {
        refuse(
            &format!("{field}.shape"),
            "the tensor's size in bits does not fit in 64 bits",
            format!("path={shown}, dtype={dtype}, shape={shape:?}"),
        )
    };
    let mut elements = 1u64;
    for dim in shape {
        elements = elements.checked_mul(*dim).ok_or_else(overflow)?;
    }
    let total_bits = elements.checked_mul(bits).ok_or_else(overflow)?;
    if total_bits % 8 != 0 {
        return Err(refuse(
            &format!("{field}.shape"),
            "the tensor's size is not a whole number of bytes",
            format!("path={shown}, dtype={dtype}, shape={shape:?}, bits={total_bits}"),
        ));
    }
    Ok(total_bits / 8)
}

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

/// A tensor's entry as the header writes it.
struct Entry {
    dtype: String,
    shape: Vec<u64>,
    range: (u64, u64),
}

/// The entries of a header in file order, repeats included.
struct Entries(Vec<(String, Entry)>);

/// Most dimensions of a shape. NumPy, the widest of the libraries that write
/// the format, holds 64. A header can state millions in a few megabytes.
const MAX_RANK: usize = 64;

/// A string that stays in the header's own bytes where it can.
struct Text<'de>(Cow<'de, str>);

impl<'de> Deserialize<'de> for Text<'de> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Text<'de>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a string")
            }
            fn visit_borrowed_str<E>(self, v: &'de str) -> Result<Text<'de>, E> {
                Ok(Text(Cow::Borrowed(v)))
            }
            fn visit_str<E>(self, v: &str) -> Result<Text<'de>, E> {
                Ok(Text(Cow::Owned(v.to_string())))
            }
        }
        d.deserialize_str(Read)
    }
}

struct Dims(Vec<u64>);

impl<'de> Deserialize<'de> for Dims {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Dims;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                write!(f, "an array of at most {MAX_RANK} dimensions")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Dims, A::Error> {
                let mut out = Vec::new();
                while let Some(dim) = seq.next_element()? {
                    if out.len() == MAX_RANK {
                        return Err(A::Error::invalid_length(MAX_RANK + 1, &self));
                    }
                    out.push(dim);
                }
                Ok(Dims(out))
            }
        }
        d.deserialize_seq(Read)
    }
}

/// The value of the key just read; a refusal of it names the key.
fn value<'de, T: Deserialize<'de>, A: MapAccess<'de>>(
    map: &mut A,
    key: impl fmt::Display,
) -> Result<T, A::Error> {
    map.next_value()
        .map_err(|e| A::Error::custom(format!("{key}: {e}")))
}

impl<'de> Deserialize<'de> for Entry {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Entry;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of dtype, shape and data_offsets")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entry, A::Error> {
                let (mut dtype, mut shape, mut range) = (None, None, None);
                while let Some(Text(key)) = map.next_key()? {
                    let again = match &*key {
                        "dtype" => dtype.replace(value(&mut map, "dtype")?).is_some(),
                        "shape" => shape
                            .replace(value::<Dims, _>(&mut map, "shape")?.0)
                            .is_some(),
                        "data_offsets" => range.replace(value(&mut map, "data_offsets")?).is_some(),
                        _ => {
                            let known = &["dtype", "shape", "data_offsets"];
                            return Err(A::Error::unknown_field(&key, known));
                        }
                    };
                    if again {
                        return Err(A::Error::custom(format!("the key {key:?} occurs twice")));
                    }
                }
                Ok(Entry {
                    dtype: dtype.ok_or_else(|| A::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| A::Error::missing_field("shape"))?,
                    range: range.ok_or_else(|| A::Error::missing_field("data_offsets"))?,
                })
            }
        }
        d.deserialize_map(Read)
    }
}

/// `__metadata__`: strings by name. Nothing reads them; a repeat is refused.
struct Metadata;

impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Metadata;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of strings")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Metadata, A::Error> {
                let mut keys = Vec::new();
                while let Some((Text(key), Text(_))) = map.next_entry()? {
                    keys.push(key);
                }
                keys.sort_unstable();
                match keys.windows(2).find(|w| w[0] == w[1]) {
                    Some(w) => Err(A::Error::custom(format!("the key {:?} occurs twice", w[0]))),
                    None => Ok(Metadata),
                }
            }
        }
        d.deserialize_map(Read)
    }
}

impl<'de> Deserialize<'de> for Entries {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Entries;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Entries, A::Error> {
                let (mut out, mut metadata) = (Vec::new(), None);
                while let Some(name) = map.next_key::<String>()? {
                    if name != "__metadata__" {
                        let entry = value(&mut map, format_args!("{name:?}"))?;
                        out.push((name, entry));
                    } else if metadata
                        .replace(value::<Metadata, _>(&mut map, &name)?)
                        .is_some()
                    {
                        return Err(A::Error::custom(format!("the key {name:?} occurs twice")));
                    }
                }
                Ok(Entries(out))
            }
        }
        d.deserialize_map(Read)
    }
}

/// Read and check the header of the safetensors file at `path`.
pub fn read_header(path: &Path) -> Result<Header, OmError> {
    open_shard(path).map(|(_, header, _)| header)
}

/// Opens a weight file and reads its header: the file, the header, and what
/// says later that the path still leads to it.
pub(crate) fn open_shard(path: &Path) -> Result<(File, Header, FileSeen), OmError> {
    let shown = path.display().to_string();
    let (mut file, seen) = open_file("safetensors", path)?;
    let file_bytes = seen.bytes;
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
    file.read_exact(&mut header).map_err(|e| {
        refuse(
            "safetensors",
            "cannot read the header of the file",
            format!("path={shown}, error=\"{e}\""),
        )
    })?;
    let header = parse_header(&shown, file_bytes - 8 - header_bytes, &header)?;
    Ok((file, header, seen))
}

/// Check the header bytes of a file that holds `data_bytes` after them.
fn parse_header(shown: &str, data_bytes: u64, header: &[u8]) -> Result<Header, OmError> {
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
            "is not the JSON object the format describes",
            format!("path={shown}, error=\"{e}\""),
        )
    })?;
    let mut tensors = Vec::with_capacity(entries.len());
    for (name, entry) in entries {
        let field = format!("safetensors.header[{name:?}]");
        let Entry {
            dtype,
            shape,
            range,
        } = entry;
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
        let want = expected_bytes(&field, shown, &dtype, &shape)?;
        if range.1 - range.0 != want {
            return Err(refuse(
                &format!("{field}.data_offsets"),
                "the tensor's byte range is not the size its shape and element type give",
                format!(
                    "path={shown}, dtype={dtype}, shape={shape:?}, range_bytes={}, \
                     expected_bytes={want}",
                    range.1 - range.0
                ),
            ));
        }
        tensors.push(Tensor {
            name,
            dtype,
            shape,
            offset: range.0,
            bytes: want,
        });
    }
    tensors
        .sort_unstable_by(|a, b| (a.offset, a.bytes, &a.name).cmp(&(b.offset, b.bytes, &b.name)));
    let mut covered = 0u64;
    for t in &tensors {
        if t.offset != covered {
            return Err(refuse(
                &format!("safetensors.header[{:?}].data_offsets", t.name),
                "the tensors must cover the data in order, with no hole and no overlap",
                format!("path={shown}, begin={}, expected_begin={covered}", t.offset),
            ));
        }
        covered += t.bytes;
    }
    if covered != data_bytes {
        return Err(refuse(
            "safetensors.header",
            "the tensors do not cover all the data that follows the header",
            format!("path={shown}, covered_bytes={covered}, data_bytes={data_bytes}"),
        ));
    }
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    if let Some(w) = tensors.windows(2).find(|w| w[0].name == w[1].name) {
        return Err(refuse(
            "safetensors.header",
            "a name occurs twice",
            format!("path={shown}, name={:?}", w[0].name),
        ));
    }
    Ok(Header {
        header_bytes: header.len() as u64,
        data_bytes,
        tensors,
    })
}
