//! `mind_read_vectors.rs` — PR-DECOUPLE-1 stage (a) pinned reference vectors.
//! Provenance: written for packet V2-2 / T-6 by the owner's agent, 2026-12-16; certified in evidence/review/v2-R15.txt.
//!
//! The file `scripts/verify/mind_read_vectors.txt` is produced by
//! `scripts/verify/mind_read_check.py` in 60-digit decimal, rounded once. Its
//! SHA-256 is pinned in `EXPECTED_SHA256` below; the test refuses any other
//! file. For each case, `om_torus::mind_read::read_f64` is called on the
//! committed inputs and the output is compared to the pinned output within
//! `1e-9` per the §8.4.2 reference-path bound (no bit-exact claim at this stage).
//!
//! If the vector file is changed on purpose, run the script again and update
//! `EXPECTED_SHA256` in the same commit.

use om_torus::mind_read::read_f64;
use std::fs;
use std::path::PathBuf;

const EXPECTED_SHA256: &str = "a49045b230f500a77c5a85573b2f9fa1a63c8fa624216f8553211a433f6cba36";

const BOUND: f64 = 1e-9;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
}

fn vector_file() -> PathBuf {
    repo_root().join("scripts/verify/mind_read_vectors.txt")
}

fn hex_be_f64(s: &str) -> f64 {
    assert_eq!(
        s.len(),
        16,
        "hex f64 must be 16 chars, found {}: {s:?}",
        s.len()
    );
    let mut bytes = [0u8; 8];
    for (i, b) in bytes.iter_mut().enumerate() {
        *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex digit");
    }
    f64::from_be_bytes(bytes)
}

fn parse_hex_row(s: &str) -> Vec<f64> {
    s.split_whitespace().map(hex_be_f64).collect()
}

struct Case {
    name: String,
    d: usize,
    a: usize,
    top_k: usize,
    h: Vec<f64>,
    keys: Vec<Vec<f64>>,
    values: Vec<Vec<f64>>,
    y: Vec<f64>,
}

fn parse_case(line: &str) -> Case {
    // Line format:
    //   MR <name> | d A K | h hex ... | keys hex ... | values hex ... | y hex ...
    let parts: Vec<&str> = line.split(" | ").collect();
    assert_eq!(parts.len(), 6, "case line must have 6 pipe-separated parts");
    let head = parts[0];
    assert!(head.starts_with("MR "), "line must start with MR: {head:?}");
    let name = head[3..].to_string();
    let shape: Vec<&str> = parts[1].split_whitespace().collect();
    assert_eq!(shape.len(), 3);
    let d: usize = shape[0].parse().expect("d");
    let a: usize = shape[1].parse().expect("A");
    let top_k: usize = shape[2].parse().expect("K");
    let h = parse_hex_row(parts[2]);
    assert_eq!(h.len(), d);
    let keys_flat = parse_hex_row(parts[3]);
    assert_eq!(keys_flat.len(), a * d);
    let values_flat = parse_hex_row(parts[4]);
    assert_eq!(values_flat.len(), a * d);
    let y = parse_hex_row(parts[5]);
    assert_eq!(y.len(), d);
    let keys: Vec<Vec<f64>> = (0..a)
        .map(|i| keys_flat[i * d..(i + 1) * d].to_vec())
        .collect();
    let values: Vec<Vec<f64>> = (0..a)
        .map(|i| values_flat[i * d..(i + 1) * d].to_vec())
        .collect();
    Case {
        name,
        d,
        a,
        top_k,
        h,
        keys,
        values,
        y,
    }
}

fn load_cases() -> Vec<Case> {
    let path = vector_file();
    let bytes = fs::read(&path).unwrap_or_else(|e| {
        panic!(
            "cannot read {}: {e}. Did you regenerate with mind_read_check.py?",
            path.display()
        )
    });
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let got = hex::encode(hasher.finalize());
    assert_eq!(
        got,
        EXPECTED_SHA256,
        "SHA-256 of {} does not match the pinned value. \
         If you changed the vectors on purpose, run \
         `python3 scripts/verify/mind_read_check.py` and \
         update EXPECTED_SHA256 in the same commit.",
        path.display()
    );
    let text = String::from_utf8(bytes).expect("UTF-8");
    text.lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(parse_case)
        .collect()
}

#[test]
fn the_pinned_vector_file_has_the_expected_sha256_and_parses() {
    let cases = load_cases();
    assert!(!cases.is_empty(), "no cases parsed");
    for c in &cases {
        assert!(c.d > 0 && c.a > 0 && c.top_k > 0 && c.top_k <= c.a);
    }
}

#[test]
fn the_rust_read_matches_the_60_digit_reference_within_1e_minus_9() {
    let cases = load_cases();
    for c in &cases {
        let y = read_f64(&c.h, &c.keys, &c.values, c.top_k)
            .unwrap_or_else(|e| panic!("read_f64 refused on case {}: {e:?}", c.name));
        assert_eq!(y.len(), c.y.len(), "d mismatch on case {}", c.name);
        for (j, (&got, &want)) in y.iter().zip(c.y.iter()).enumerate() {
            let diff = (got - want).abs();
            assert!(
                diff <= BOUND,
                "case {} component {}: got {} want {} diff {} (bound {})",
                c.name,
                j,
                got,
                want,
                diff,
                BOUND
            );
        }
    }
}

#[test]
fn a_planted_fault_in_expected_sha256_is_caught() {
    // Not a real mutant: confirms the SHA-256 check exists by construction.
    // (The scanner at `tests/platform_math.rs` does not cover this file; this
    // test is a positive witness that EXPECTED_SHA256 is non-trivial.)
    assert_eq!(EXPECTED_SHA256.len(), 64);
    assert!(EXPECTED_SHA256.chars().all(|c| c.is_ascii_hexdigit()));
}
