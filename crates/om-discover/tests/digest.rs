//! Streaming digest of the weights of a checkpoint (packet P2-22).

use om_discover::{discover, weights_digest};
use serde_json::{json, Map, Value};
use std::fs;

const QWEN36: &str = include_str!("../testdata/qwen3_6_moe_text_config.json");

struct Dir(std::path::PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("om-discover-digest-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Dir(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safetensors(tensors: &[(&str, &str, &[u64], u64)], fill: u8) -> Vec<u8> {
    let mut header = Map::new();
    let mut at = 0u64;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            name.to_string(),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [at, at + bytes]}),
        );
        at += bytes;
    }
    let header_text = serde_json::to_string(&Value::Object(header)).unwrap();
    let mut out = (header_text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header_text.as_bytes());
    out.resize(out.len() + at as usize, fill);
    out
}

#[test]
fn a_digest_changes_when_weight_bytes_change() {
    let dir = Dir::new("changes");
    dir.write("config.json", QWEN36.as_bytes());
    dir.write(
        "model.safetensors",
        &safetensors(&[("b.weight", "U32", &[2], 8), ("a.weight", "U32", &[2], 8)], 0),
    );
    let before = weights_digest(dir.0.as_path()).unwrap();

    dir.write(
        "model.safetensors",
        &safetensors(&[("b.weight", "U32", &[2], 8), ("a.weight", "U32", &[2], 8)], 7),
    );
    let after = weights_digest(dir.0.as_path()).unwrap();
    assert_ne!(before, after);
}

#[test]
fn a_digest_is_stable_and_has_the_shape_of_a_sha256() {
    let dir = Dir::new("stable");
    dir.write("config.json", QWEN36.as_bytes());
    dir.write(
        "model.safetensors",
        &safetensors(&[("a.weight", "U32", &[2], 8)], 0),
    );
    let first = weights_digest(dir.0.as_path()).unwrap();
    let second = weights_digest(dir.0.as_path()).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), 32);

    // Discovery already ran; the digest is reachable from the checkpoint too.
    let ck = discover(dir.0.as_path()).unwrap();
    assert_eq!(ck.weights_digest().unwrap(), first);
}

#[test]
fn a_checkpoint_with_no_weight_file_has_the_digest_of_empty_input() {
    let dir = Dir::new("empty");
    dir.write("config.json", QWEN36.as_bytes());
    let d = weights_digest(dir.0.as_path()).unwrap();
    // SHA-256 of nothing.
    use sha2::{Digest, Sha256};
    let empty: [u8; 32] = Sha256::digest([]).into();
    assert_eq!(d, empty);
}
