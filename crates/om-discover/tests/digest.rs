//! The weights digest, scheme `om-weights-digest-v1`
//! (`crates/om-discover/src/digest.rs`).
//!
//! Provenance: written in this repository (first added in commit 087bb3b,
//! 2026-12-12, "P2-22: a real weights digest for checkpoint identity").

use om_discover::{discover, WEIGHTS_DIGEST_SCHEME};
use serde_json::{json, Map, Value};
use std::fs;
use std::path::{Path, PathBuf};

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");

/// A directory in cargo's scratch space for tests, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("om-discover-digest-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("config.json"), QWEN36).unwrap();
        Dir(path)
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }

    fn digest(&self) -> Result<String, String> {
        discover(&self.0)
            .and_then(|ck| ck.weights_digest())
            .map(|d| d.iter().map(|b| format!("{b:02x}")).collect())
            .map_err(|e| e.to_string())
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One tensor: name, element type, shape, data.
type T<'a> = (&'a str, &'a str, &'a [u64], &'a [u8]);

/// A safetensors file holding these tensors, data laid end to end in the
/// order given.
fn safetensors(tensors: &[T]) -> Vec<u8> {
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let begin = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
        );
    }
    let text = Value::Object(header).to_string();
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&data);
    out
}

const A: T = ("a.weight", "F16", &[1, 2], &[1, 2, 3, 4]);
const B: T = ("b.weight", "U32", &[2], &[5, 6, 7, 8, 9, 10, 11, 12]);

fn one(name: &str, tensors: &[T]) -> Result<String, String> {
    let dir = Dir::new(name);
    dir.write("model.safetensors", &safetensors(tensors));
    dir.digest()
}

#[test]
fn the_digest_of_a_known_checkpoint_is_the_value_the_scheme_gives() {
    // The preimage, written out by hand from the scheme and hashed with
    // sha256sum, outside this crate:
    //   "om-weights-digest-v1" 00, count 2,
    //   8 "a.weight" 3 "F16" rank 2 dims 1 2, 4 bytes 01 02 03 04,
    //   8 "b.weight" 3 "U32" rank 1 dim 2, 8 bytes 05 .. 0c
    assert_eq!(WEIGHTS_DIGEST_SCHEME, "om-weights-digest-v1");
    assert_eq!(
        one("known", &[B, A]).unwrap(),
        "c88f622f6cfb789bb8d95ccbfed6513ffbe095b4b16305b2dba0238a5b05789c"
    );
}

#[test]
fn the_same_weights_have_one_digest_however_the_files_lay_them_out() {
    let whole = one("layout-ba", &[B, A]).unwrap();
    assert_eq!(one("layout-ab", &[A, B]).unwrap(), whole);

    let split = Dir::new("layout-split");
    split.write("model-00001-of-00002.safetensors", &safetensors(&[B]));
    split.write("model-00002-of-00002.safetensors", &safetensors(&[A]));
    assert_eq!(split.digest().unwrap(), whole);
    assert_eq!(split.digest().unwrap(), whole, "a second read agrees");
}

#[test]
fn the_digest_changes_with_a_name_a_type_a_shape_a_boundary_or_a_byte() {
    let base = one("bind-base", &[A, B]).unwrap();
    let variants: [(&str, [T; 2]); 5] = [
        (
            "byte",
            [A, ("b.weight", "U32", &[2], &[5, 6, 7, 8, 9, 10, 11, 13])],
        ),
        // Renamed, and still after `a.weight` in name order.
        (
            "name",
            [A, ("c.weight", "U32", &[2], &[5, 6, 7, 8, 9, 10, 11, 12])],
        ),
        ("type", [("a.weight", "BF16", &[1, 2], &[1, 2, 3, 4]), B]),
        ("shape", [("a.weight", "F16", &[2, 1], &[1, 2, 3, 4]), B]),
        // The same twelve bytes back to back, cut after six instead of four.
        // A boundary cannot move alone since 2026-12-19: a tensor's bytes
        // are the size its shape and element type give (ONE_MIND.md §8.4.21),
        // so the shapes follow the cut (three F16 and three U16 elements).
        (
            "boundary",
            [
                ("a.weight", "F16", &[1, 3], &[1, 2, 3, 4, 5, 6]),
                ("b.weight", "U16", &[3], &[7, 8, 9, 10, 11, 12]),
            ],
        ),
    ];
    let mut seen = vec![base];
    for (what, tensors) in variants {
        let d = one(&format!("bind-{what}"), &tensors).unwrap();
        assert!(
            !seen.contains(&d),
            "a changed {what} must change the digest"
        );
        seen.push(d);
    }
}

#[test]
fn a_checkpoint_with_no_weight_file_is_refused_not_given_the_hash_of_nothing() {
    let dir = Dir::new("none");
    let e = dir.digest().unwrap_err();
    assert!(
        e.contains("discover.weights_digest: the checkpoint has no weight file"),
        "{e}"
    );
}

#[test]
fn a_tensor_name_in_two_files_is_refused() {
    let dir = Dir::new("twice");
    dir.write("model-00001-of-00002.safetensors", &safetensors(&[A, B]));
    dir.write("model-00002-of-00002.safetensors", &safetensors(&[A]));
    let e = dir.digest().unwrap_err();
    assert!(
        e.contains("a tensor name occurs in two weight files"),
        "{e}"
    );
    assert!(e.contains("a.weight"), "{e}");
}

#[test]
fn a_weight_file_replaced_after_discovery_is_refused() {
    let dir = Dir::new("replaced");
    dir.write("model.safetensors", &safetensors(&[A, B]));
    let ck = discover(&dir.0).unwrap();
    dir.write("model.safetensors", &safetensors(&[A]));
    let e = ck.weights_digest().unwrap_err().to_string();
    assert!(
        e.contains("is not the file whose header discovery read"),
        "{e}"
    );
}

#[test]
fn a_file_written_after_discovery_is_refused_and_a_new_reading_follows_its_bytes() {
    // "F16" and "I16" are names of one length and elements of one width, so
    // the file size, the header length and every byte range stay valid (a
    // retype to another width is refused earlier, by the size check of
    // ONE_MIND.md §8.4.21). The digest must not keep the old element type.
    let dir = Dir::new("retype");
    let original = safetensors(&[A, B]);
    dir.write("model.safetensors", &original);
    let ck = discover(&dir.0).unwrap();
    let before = ck.weights_digest().unwrap();

    let mut edited = original.clone();
    let header_len = u64::from_le_bytes(edited[..8].try_into().unwrap()) as usize;
    let header = &mut edited[8..8 + header_len];
    let at = header
        .windows(3)
        .position(|w| w == b"F16")
        .expect("the header names F16");
    header[at..at + 3].copy_from_slice(b"I16");
    dir.write("model.safetensors", &edited);
    let e = ck.weights_digest().unwrap_err().to_string();
    assert!(
        e.contains("is not the file whose header discovery read"),
        "{e}"
    );
    assert!(e.contains("header_matches=false"), "{e}");

    // The same header with one data byte changed is a different set of
    // weights: the old reading refuses it, a new one has another digest.
    let mut data = original;
    *data.last_mut().unwrap() ^= 0xff;
    dir.write("model.safetensors", &data);
    let e = ck.weights_digest().unwrap_err().to_string();
    assert!(e.contains("header_matches=true, same_file=false"), "{e}");
    assert_ne!(discover(&dir.0).unwrap().weights_digest().unwrap(), before);
}

#[test]
fn a_weight_file_with_no_tensor_is_refused() {
    let dir = Dir::new("metadata-only");
    let header = r#"{"__metadata__":{"format":"pt"}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    dir.write("model.safetensors", &bytes);
    let e = dir.digest().unwrap_err();
    assert!(
        e.contains("hold no tensor, so there are no weights to identify"),
        "{e}"
    );

    // An extra file that holds no tensor does not change the digest of the
    // weights that are there, and it does not count as an identity of nothing.
    let with = Dir::new("metadata-beside");
    with.write("model-00001-of-00002.safetensors", &safetensors(&[A, B]));
    with.write("model-00002-of-00002.safetensors", &bytes);
    assert_eq!(
        with.digest().unwrap(),
        one("metadata-beside-whole", &[A, B]).unwrap()
    );
}

#[test]
fn the_checkpoint_dir_format_cases_move_the_digest_and_not_the_manifest() {
    // The two shards in `tests/checkpoint_dir.rs` (`first_shard`, `second_shard`):
    // embed U32 of 64 bytes, scales and biases BF16 of 4, norm BF16 of 8,
    // read against the quantization block that file writes.
    const EMBED: &str = "language_model.model.embed_tokens.weight";
    const SCALES: &str = "language_model.model.embed_tokens.scales";
    const BIASES: &str = "language_model.model.embed_tokens.biases";
    const NORM: &str = "language_model.model.layers.0.input_layernorm.weight";
    let shard = |fill: u8| {
        (
            safetensors(&[
                (EMBED, "U32", &[2, 8], &[fill; 64]),
                (SCALES, "BF16", &[2, 1], &[fill; 4]),
                (BIASES, "BF16", &[2, 1], &[fill; 4]),
            ]),
            safetensors(&[(NORM, "BF16", &[4], &[fill; 8])]),
        )
    };
    let quantized = || {
        let mut v: Value = serde_json::from_str(QWEN36).unwrap();
        v["quantization"] = json!({"group_size": 64, "bits": 4, "mode": "affine"});
        v.to_string()
    };
    let (a, b) = shard(0);
    let split = Dir::new("format-split");
    split.write("config.json", quantized().as_bytes());
    split.write("model-00001-of-00002.safetensors", &a);
    split.write("model-00002-of-00002.safetensors", &b);
    let ck = discover(&split.0).unwrap();
    let digest = split.digest().unwrap();
    let fingerprint = ck.manifest_fingerprint;

    // One file, the same bytes laid out in a different order. Same digest.
    let whole = Dir::new("format-whole");
    whole.write("config.json", quantized().as_bytes());
    whole.write(
        "model.safetensors",
        &safetensors(&[
            (NORM, "BF16", &[4], &[0; 8]),
            (BIASES, "BF16", &[2, 1], &[0; 4]),
            (SCALES, "BF16", &[2, 1], &[0; 4]),
            (EMBED, "U32", &[2, 8], &[0; 64]),
        ]),
    );
    assert_eq!(whole.digest().unwrap(), digest);

    // The same sizes filled with another byte: D13 says the manifest
    // fingerprint does not move, and the weights digest must.
    let (a2, b2) = shard(0xA5);
    let filled = Dir::new("format-filled");
    filled.write("config.json", quantized().as_bytes());
    filled.write("model-00001-of-00002.safetensors", &a2);
    filled.write("model-00002-of-00002.safetensors", &b2);
    let ck2 = discover(&filled.0).unwrap();
    assert_eq!(ck2.manifest_fingerprint, fingerprint);
    assert_ne!(filled.digest().unwrap(), digest);
}
