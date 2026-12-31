//! `Checkpoint::affine_rows` and `Checkpoint::bf16_vector` on small weight
//! files written here by the MLX affine layout the reader documents
//! (`src/affine.rs`): codes packed from the lowest bit of each `U32` up,
//! `BF16` scales and biases, one of each per group of a row.
//!
//! These files are cases of the format, not a checkpoint. The reader's
//! agreement with a real checkpoint is `om-core`'s `mlx_real_model ff_tap`
//! test (TC-1), which needs the model and MLX; this file tests the unpacking,
//! the group index and every refusal without either. Each expected element
//! is `scale * code + bias` written out from the codes, scales and biases
//! the test itself chose.
//!
//! Provenance: written in this repository (2026-12-31, nightly review of
//! PR 339, which added the reader with only a `bf16` unit test).

use om_discover::discover;
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");
const M: &str = "language_model.model.layers.0.mlp.down_proj";

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-affine-{name}-{}", std::process::id()));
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

/// The `bf16` bits of an `f32` that a `bf16` holds exactly.
fn bf16_bits(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    assert_eq!(bits & 0xFFFF, 0, "{v} is not a bf16 value");
    ((bits >> 16) as u16).to_le_bytes()
}

fn bf16s(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| bf16_bits(*v)).collect()
}

/// `codes` (one row each) packed `32 / bits` to a word, lowest bits first.
fn pack(codes: &[Vec<u32>], bits: u32) -> Vec<u8> {
    let per = (32 / bits) as usize;
    let mut out = Vec::new();
    for row in codes {
        for chunk in row.chunks(per) {
            let mut w = 0u32;
            for (k, c) in chunk.iter().enumerate() {
                assert!(*c < (1 << bits));
                w |= c << (k as u32 * bits);
            }
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
    out
}

/// A directory with the extract's configuration and one weight file of
/// these tensors `(name, dtype, shape, bytes)`, laid end to end.
/// The configuration states the matrix's own width and group size for it,
/// as a per-module entry of its quantization block, because discovery holds
/// every quantized module's shapes against what the configuration states.
fn checkpoint(
    name: &str,
    tensors: &[(&str, &str, Vec<u64>, Vec<u8>)],
    bits: u32,
    group: u64,
) -> Dir {
    let dir = Dir::new(name);
    let mut v: Value = serde_json::from_str(QWEN36).unwrap();
    v["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine",
        M: {"group_size": group, "bits": bits}});
    fs::write(dir.0.join("config.json"), v.to_string()).unwrap();
    let mut header = Map::new();
    let mut data = Vec::new();
    for (n, dtype, shape, bytes) in tensors {
        let at = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            n.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    }
    let text = Value::Object(header).to_string();
    let mut file = (text.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(text.as_bytes());
    file.extend_from_slice(&data);
    fs::write(dir.0.join("model.safetensors"), file).unwrap();
    dir
}

/// A matrix of `out` rows and `inf` columns at `bits`, in `groups` groups a
/// row, with these codes, scales and biases (row-major, one a group).
fn matrix(
    codes: &[Vec<u32>],
    bits: u32,
    groups: u64,
    scales: &[f32],
    biases: &[f32],
) -> Vec<(&'static str, &'static str, Vec<u64>, Vec<u8>)> {
    let out = codes.len() as u64;
    let inf = codes[0].len() as u64;
    let words = inf * u64::from(bits) / 32;
    vec![
        (
            "language_model.model.layers.0.mlp.down_proj.weight",
            "U32",
            vec![out, words],
            pack(codes, bits),
        ),
        (
            "language_model.model.layers.0.mlp.down_proj.scales",
            "BF16",
            vec![out, groups],
            bf16s(scales),
        ),
        (
            "language_model.model.layers.0.mlp.down_proj.biases",
            "BF16",
            vec![out, groups],
            bf16s(biases),
        ),
    ]
}

fn refusal<T: std::fmt::Debug>(r: Result<T, om_ir::OmError>) -> String {
    r.expect_err("accepted").to_string()
}

#[test]
fn four_bit_rows_unpack_lowest_bits_first_with_one_scale_and_bias_a_group() {
    // 2 rows of 32 columns at 4 bits: 4 words a row, groups of 16.
    let codes: Vec<Vec<u32>> = (0..2)
        .map(|o| (0..32).map(|i| (o * 7 + i * 3) % 16).collect())
        .collect();
    let scales = [0.5f32, 0.25, -1.0, 2.0];
    let biases = [-3.0f32, 1.5, 0.125, -0.75];
    let dir = checkpoint("four", &matrix(&codes, 4, 2, &scales, &biases), 4, 16);
    let ck = discover(&dir.0).unwrap_or_else(|e| panic!("{e}"));
    let r = ck.affine_rows(M, 2, 32).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((r.bits, r.group), (4, 16));
    for o in 0..2 {
        for i in 0..32 {
            let g = o * 2 + i / 16;
            let want = f64::from(scales[g]) * f64::from(codes[o][i]) + f64::from(biases[g]);
            assert_eq!(r.rows[o][i], want, "row {o}, column {i}");
        }
    }
    let t = r.transposed();
    assert_eq!((t.len(), t[0].len()), (32, 2));
    assert_eq!(t[5][1], r.rows[1][5]);
}

#[test]
fn eight_and_two_bit_rows_unpack_too() {
    for bits in [8u32, 2] {
        let codes: Vec<Vec<u32>> = vec![(0..16).map(|i| (i * 5 + 1) % (1 << bits)).collect()];
        let dir = checkpoint(
            &format!("w{bits}"),
            &matrix(&codes, bits, 1, &[0.125], &[-1.0]),
            bits,
            16,
        );
        let ck = discover(&dir.0).unwrap_or_else(|e| panic!("{e}"));
        let r = ck.affine_rows(M, 1, 16).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((r.bits, r.group), (u64::from(bits), 16));
        let want: Vec<f64> = codes[0]
            .iter()
            .map(|c| 0.125 * f64::from(*c) - 1.0)
            .collect();
        assert_eq!(r.rows[0], want, "bits {bits}");
    }
}

#[test]
fn a_width_whose_codes_cross_a_word_is_refused_by_name() {
    // 32 columns in 3 words: 3 bits a code.
    let mut t = matrix(&[vec![0; 32]], 4, 1, &[1.0], &[0.0]);
    t[0].2 = vec![1, 3];
    t[0].3 = vec![0; 12];
    let dir = checkpoint("three", &t, 3, 32);
    let e = refusal(discover(&dir.0).unwrap().affine_rows(M, 1, 32));
    assert!(
        e.contains("only widths of 1, 2, 4 and 8 bits") && e.contains("bits=3"),
        "{e}"
    );
}

#[test]
fn rows_other_than_those_asked_for_are_refused() {
    let dir = checkpoint("rows", &matrix(&[vec![1; 8]], 4, 1, &[1.0], &[0.0]), 4, 8);
    let ck = discover(&dir.0).unwrap();
    let e = refusal(ck.affine_rows(M, 2, 8));
    assert!(e.contains("not the rows asked for"), "{e}");
    // 8 columns cannot be 3 a group.
    let e = refusal(ck.affine_rows(M, 1, 3));
    assert!(e.contains("no whole width and group size"), "{e}");
}

#[test]
fn a_scale_or_bias_that_is_not_finite_is_refused() {
    for (s, b) in [(f32::INFINITY, 0.0f32), (1.0, f32::NEG_INFINITY)] {
        let dir = checkpoint("inf", &matrix(&[vec![1; 8]], 4, 1, &[s], &[b]), 4, 8);
        let e = refusal(discover(&dir.0).unwrap().affine_rows(M, 1, 8));
        assert!(e.contains("not finite"), "{e}");
    }
}

#[test]
fn the_exactness_gap_is_refused_past_37_and_read_at_37() {
    // scale 2^27 times code 1 against a bias 2^-10 (gap 37) and 2^-11 (gap 38).
    let at = |bias: f32| {
        let dir = checkpoint(
            "gap",
            &matrix(&[vec![1; 8]], 4, 1, &[2f32.powi(27)], &[bias]),
            4,
            8,
        );
        discover(&dir.0).unwrap().affine_rows(M, 1, 8)
    };
    let r = at(2f32.powi(-10)).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(r.rows[0][0], 2f64.powi(27) + 2f64.powi(-10));
    let e = refusal(at(2f32.powi(-11)));
    assert!(e.contains("too far apart in size"), "{e}");
    // A zero term is exact whatever the other.
    let dir = checkpoint(
        "zero",
        &matrix(&[vec![0; 8]], 4, 1, &[2f32.powi(27)], &[2f32.powi(-100)]),
        4,
        8,
    );
    let r = discover(&dir.0).unwrap().affine_rows(M, 1, 8).unwrap();
    assert_eq!(r.rows[0][0], 2f64.powi(-100));
}

#[test]
fn a_missing_part_or_a_part_of_the_wrong_type_is_refused() {
    let mut t = matrix(&[vec![1; 8]], 4, 1, &[1.0], &[0.0]);
    t.pop();
    // Discovery itself refuses scales without biases, before any read.
    let dir = checkpoint("nobias", &t, 4, 8);
    let e = refusal(discover(&dir.0));
    assert!(e.contains("no biases tensor"), "{e}");
    let dir = checkpoint("some", &matrix(&[vec![1; 8]], 4, 1, &[1.0], &[0.0]), 4, 8);
    let e = refusal(discover(&dir.0).unwrap().affine_rows("model.no_such", 1, 8));
    assert!(e.contains("no tensor of that name"), "{e}");
    let mut t = matrix(&[vec![1; 8]], 4, 1, &[1.0], &[0.0]);
    t[1].1 = "F16";
    let dir = checkpoint("f16", &t, 4, 8);
    let e = refusal(discover(&dir.0).unwrap().affine_rows(M, 1, 8));
    assert!(e.contains("not of the type and shape"), "{e}");
}

#[test]
fn a_bf16_vector_reads_exactly_and_its_length_is_checked() {
    let n = "language_model.model.layers.0.input_layernorm.weight";
    let mut t = matrix(&[vec![1; 8]], 4, 1, &[1.0], &[0.0]);
    t.push((n, "BF16", vec![3], bf16s(&[1.0, -0.5, 3.0])));
    let dir = checkpoint("vec", &t, 4, 8);
    let ck = discover(&dir.0).unwrap();
    assert_eq!(ck.bf16_vector(n, 3).unwrap(), vec![1.0, -0.5, 3.0]);
    let e = refusal(ck.bf16_vector(n, 4));
    assert!(e.contains("not of the type and shape"), "{e}");
}
