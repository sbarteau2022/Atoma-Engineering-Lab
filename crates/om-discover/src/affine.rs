//! A quantized linear layer of a checkpoint read back as exact rows of `f64`
//! (packet TC-1, ONE_MIND.md §3.7.15).
//!
//! Provenance: written in this repository (2026-12-29, packet TC-1); no
//! source counterpart. Callers: `om-ffread score` (packet T-6) and
//! `crates/om-core/tests/mlx_real_model/ff_tap.rs`, which recompute a
//! feed-forward block from these rows and hold it against the engine's tapped
//! output.
//!
//! The affine format of MLX (`mode: affine`): a matrix of `out` rows and
//! `in` columns is stored as `<name>.weight`, `U32` of shape
//! `[out, in * bits / 32]` with the codes of each row packed from the lowest
//! bit of each word up, and `<name>.scales` and `<name>.biases`, `BF16` of
//! shape `[out, in / group]`. Element `(o, i)` is
//! `scales[o, i / group] * code(o, i) + biases[o, i / group]`.
//!
//! Every value of that formula is a `bf16` times a code of at most 8 bits
//! plus a `bf16`, so in `f64` it is exact: a `bf16` holds 8 significant bits,
//! the product at most 16, and the sum of two such values fits in the 53 bits
//! of an `f64` mantissa whenever their exponents are within 37 of each other,
//! which this reader checks for every element and refuses otherwise. The
//! rows are therefore the stored matrix itself, not an approximation of it.
//!
//! Only widths whose codes do not cross a word (1, 2, 4 and 8 bits) are
//! read; any other width is refused by name rather than guessed.

use crate::checkpoint::Checkpoint;
use crate::safetensors::Tensor;
use om_ir::OmError;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

fn refuse(what: &str, detail: String) -> OmError {
    crate::cfg::refuse("affine_rows", what, detail)
}

/// One matrix as rows of exact `f64` values, with the format it was read in.
#[derive(Clone, Debug, PartialEq)]
pub struct Rows {
    /// `out` rows of `in` values each.
    pub rows: Vec<Vec<f64>>,
    pub bits: u64,
    pub group: u64,
}

impl Rows {
    /// The matrix's columns as rows: column `j` becomes row `j`.
    pub fn transposed(&self) -> Vec<Vec<f64>> {
        let cols = self.rows.first().map_or(0, Vec::len);
        (0..cols)
            .map(|j| self.rows.iter().map(|r| r[j]).collect())
            .collect()
    }
}

/// The value of one `bf16`, exactly.
fn bf16(lo: u8, hi: u8) -> f64 {
    f64::from(f32::from_bits(
        u32::from(u16::from_le_bytes([lo, hi])) << 16,
    ))
}

impl Checkpoint {
    fn named_tensor(&self, name: &str) -> Result<(usize, &Tensor), OmError> {
        self.shards
            .iter()
            .enumerate()
            .find_map(|(at, s)| {
                s.header
                    .tensors
                    .iter()
                    .find(|t| t.name == name)
                    .map(|t| (at, t))
            })
            .ok_or_else(|| {
                refuse(
                    "the checkpoint has no tensor of that name",
                    format!("name={name:?}"),
                )
            })
    }

    fn tensor_data(&self, name: &str, dtype: &str, shape: &[u64]) -> Result<Vec<u8>, OmError> {
        let (at, t) = self.named_tensor(name)?;
        if t.dtype != dtype || t.shape != shape {
            return Err(refuse(
                "a tensor is not of the type and shape its matrix needs",
                format!(
                    "name={name:?}, dtype={}, shape={:?}, expected_dtype={dtype}, expected_shape={shape:?}",
                    t.dtype, t.shape
                ),
            ));
        }
        let shard = &self.shards[at];
        let path = &shard.seen.path;
        let io = |what: &str, e: std::io::Error| {
            refuse(
                &format!("cannot {what} the weight file"),
                format!("path={}, tensor={name:?}, error=\"{e}\"", path.display()),
            )
        };
        let mut file = File::open(path).map_err(|e| io("open", e))?;
        let seen = file
            .metadata()
            .map_err(|e| io("read the size of", e))?
            .len();
        if seen != shard.seen.bytes {
            return Err(refuse(
                "the weight file is not the size discovery read",
                format!(
                    "path={}, bytes={seen}, discovered_bytes={}",
                    path.display(),
                    shard.seen.bytes
                ),
            ));
        }
        file.seek(SeekFrom::Start(8 + shard.header.header_bytes + t.offset))
            .map_err(|e| io("seek in", e))?;
        let len = usize::try_from(t.bytes).map_err(|_| {
            refuse(
                "a tensor does not fit in memory",
                format!("name={name:?}, bytes={}", t.bytes),
            )
        })?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf).map_err(|e| io("read", e))?;
        Ok(buf)
    }

    /// The matrix stored under `name` (without `.weight`), of `out` rows and
    /// `in_features` columns, as exact rows. The width and group size are
    /// read off the stored shapes, and refused unless they are a width of 1,
    /// 2, 4 or 8 bits and a group that divides `in_features`.
    pub fn affine_rows(&self, name: &str, out: u64, in_features: u64) -> Result<Rows, OmError> {
        let (_, w) = self.named_tensor(&format!("{name}.weight"))?;
        let (_, sc) = self.named_tensor(&format!("{name}.scales"))?;
        let shape = |t: &Tensor| (t.shape.len() == 2).then(|| (t.shape[0], t.shape[1]));
        let (Some((w_out, words)), Some((s_out, groups))) = (shape(w), shape(sc)) else {
            return Err(refuse(
                "weight and scales must be matrices",
                format!("name={name:?}"),
            ));
        };
        if w_out != out || s_out != out || words == 0 || groups == 0 || in_features == 0 {
            return Err(refuse(
                "the stored rows are not the rows asked for",
                format!("name={name:?}, out={out}, weight_rows={w_out}, scale_rows={s_out}, words={words}, groups={groups}"),
            ));
        }
        let packed_bits = words * 32;
        if !packed_bits.is_multiple_of(in_features) || !in_features.is_multiple_of(groups) {
            return Err(refuse(
                "the stored shapes give no whole width and group size",
                format!("name={name:?}, in_features={in_features}, words={words}, groups={groups}"),
            ));
        }
        let bits = packed_bits / in_features;
        let group = in_features / groups;
        if ![1, 2, 4, 8].contains(&bits) {
            return Err(refuse(
                "only widths of 1, 2, 4 and 8 bits are read; their codes do not cross a word",
                format!("name={name:?}, bits={bits}"),
            ));
        }
        let wb = self.tensor_data(&format!("{name}.weight"), "U32", &[out, words])?;
        let sb = self.tensor_data(&format!("{name}.scales"), "BF16", &[out, groups])?;
        let bb = self.tensor_data(&format!("{name}.biases"), "BF16", &[out, groups])?;
        let (words, groups, inf) = (words as usize, groups as usize, in_features as usize);
        let (bits_u, group_u) = (bits as usize, group as usize);
        let mask = (1u32 << bits_u) - 1;
        let per_word = 32 / bits_u;
        let mut rows = Vec::with_capacity(out as usize);
        for o in 0..out as usize {
            let mut row = Vec::with_capacity(inf);
            for i in 0..inf {
                let at = 4 * (o * words + i / per_word);
                let word = u32::from_le_bytes([wb[at], wb[at + 1], wb[at + 2], wb[at + 3]]);
                let code = f64::from((word >> ((i % per_word) * bits_u)) & mask);
                let g = 2 * (o * groups + i / group_u);
                let (s, b) = (bf16(sb[g], sb[g + 1]), bf16(bb[g], bb[g + 1]));
                if !s.is_finite() || !b.is_finite() {
                    return Err(refuse(
                        "a scale or bias is not finite",
                        format!("name={name:?}, row={o}, group={}", i / group_u),
                    ));
                }
                let p = s * code;
                // Exactness: both terms hold at most 16 significant bits; their
                // sum is exact in f64 unless their exponents are over 37 apart.
                if p != 0.0 && b != 0.0 {
                    let gap = (p.abs().log2().floor() - b.abs().log2().floor()).abs();
                    if gap > 37.0 {
                        return Err(refuse(
                            "an element's two terms are too far apart in size to add exactly in f64",
                            format!("name={name:?}, row={o}, column={i}, scale_times_code={p:e}, bias={b:e}"),
                        ));
                    }
                }
                row.push(p + b);
            }
            rows.push(row);
        }
        Ok(Rows { rows, bits, group })
    }

    /// The `BF16` vector stored under `name`, exactly, of length `len`.
    pub fn bf16_vector(&self, name: &str, len: u64) -> Result<Vec<f64>, OmError> {
        let b = self.tensor_data(name, "BF16", &[len])?;
        Ok(b.as_chunks::<2>()
            .0
            .iter()
            .map(|p| bf16(p[0], p[1]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::bf16;

    #[test]
    fn a_bf16_reads_as_its_value() {
        assert_eq!(bf16(0x80, 0x3F), 1.0);
        assert_eq!(bf16(0x00, 0xC0), -2.0);
        assert_eq!(bf16(0x00, 0x00), 0.0);
        assert!(bf16(0x80, 0x7F).is_infinite());
    }
}
