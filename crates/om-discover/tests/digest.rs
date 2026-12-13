//! The weights digest, scheme `om-weights-digest-v1`
//! (`crates/om-discover/src/digest.rs`).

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
        (
            "boundary",
            [
                ("a.weight", "F16", &[1, 2], &[1, 2, 3, 4, 5, 6]),
                ("b.weight", "U32", &[2], &[7, 8, 9, 10, 11, 12]),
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
