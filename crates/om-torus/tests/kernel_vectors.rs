//! Packet T-B. The vector file is generated from `RunningQ` alone.
//!
//! Provenance: ONE_MIND.md §8.4.12 T-B. Caller: `cargo test -p om-torus
//! --test kernel_vectors`. T-K1 reads the file.
//!
//! The script below is the vector protocol. It is not a default of the
//! kernel. ε = 1e-3 is the Part K check's floor. The leaks are the two the
//! packet names: 0 and 2^-10. Degrees are 1, 2, 4, 8 and 32.

use om_torus::kernel::{Kernel, Refuse, RunningQ};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// SHA-256 of `scripts/verify/torus_kernel_vectors.txt`. Filled after the
/// first regeneration; the test refuses any other bytes.
const PIN: &str = "946bf7342b0d6a5aa86b2b6c55096ec5f62ff2ecd3665cfd5899f0a89d741ec9";

fn file() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("scripts")
        .join("verify")
        .join("torus_kernel_vectors.txt")
}

fn sha256(bytes: &[u8]) -> String {
    let dig = Sha256::digest(bytes);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for b in dig {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0xf) as usize] as char);
    }
    s
}

/// The pushes. Weights, phases and values are the protocol, written here.
fn pushes() -> [(f64, f64, f64); 3] {
    [(1.0, 0.0, 1.0), (1.0, 0.4, -0.5), (0.5, 1.0, 0.25)]
}

fn render() -> String {
    let mut out = String::new();
    out.push_str("om-torus-kernel-vectors 1\n");
    out.push_str("eps 0.001\n");
    out.push_str("pushes 1 0 1\n");
    out.push_str("pushes 1 0.4 -0.5\n");
    out.push_str("pushes 0.5 1 0.25\n");
    out.push_str("readout_phases 0 0.4\n");
    let eps = 1e-3;
    for degree in [1u32, 2, 4, 8, 32] {
        for leak in [0.0_f64, 2f64.powi(-10)] {
            let kernel = Kernel::new(degree, eps, leak).unwrap();
            let mut state = kernel.start_q();
            out.push_str(&format!(
                "case degree {degree} leak_raw {}\n",
                om_fixed_leak(leak)
            ));
            for (i, (weight, phase, value)) in pushes().iter().copied().enumerate() {
                match state.push(kernel, weight, phase, value) {
                    Ok(()) => {
                        dump(&mut out, &format!("after {i}"), &state);
                        for q in [0.0_f64, 0.4] {
                            match state.readout_q(kernel, q) {
                                Ok(word) => {
                                    out.push_str(&format!("readout {i} phase {q} raw {}\n", word.0))
                                }
                                Err(err) => {
                                    out.push_str(&format!("readout {i} phase {q} status {err:?}\n"))
                                }
                            }
                        }
                    }
                    Err(Refuse::Overflow) => {
                        out.push_str(&format!("push {i} status overflow\n"));
                        dump(&mut out, "unchanged", &state);
                        break;
                    }
                    Err(err) => panic!("degree {degree} push {i}: {err:?}"),
                }
            }
        }
    }
    let kernel = Kernel::new(2, eps, 0.0).unwrap();
    let mut state = kernel.start_q();
    out.push_str("case degree 2 leak_raw 0 overflow\n");
    let big = 1.5e9;
    state.push(kernel, big, 0.1, 1.0).unwrap();
    dump(&mut out, "after 0", &state);
    state.push(kernel, big, 0.1, 1.0).unwrap();
    dump(&mut out, "after 1", &state);
    let before = state.clone();
    let err = state.push(kernel, big, 0.1, 1.0).unwrap_err();
    assert_eq!(err, Refuse::Overflow);
    assert_eq!(state, before);
    out.push_str("push 2 status overflow\n");
    dump(&mut out, "unchanged", &state);
    out
}

fn om_fixed_leak(leak: f64) -> i64 {
    om_fixed::cordic::from_f64(leak).0
}

fn dump(out: &mut String, label: &str, state: &RunningQ) {
    out.push_str(label);
    out.push_str(" z");
    for word in state.z() {
        out.push(' ');
        out.push_str(&word.0.to_string());
    }
    out.push('\n');
    out.push_str(label);
    out.push_str(" s");
    for word in state.s() {
        out.push(' ');
        out.push_str(&word.0.to_string());
    }
    out.push('\n');
    out.push_str(&format!(
        "{label} w {} wv {}\n",
        state.weight_sum().0,
        state.value_sum().0
    ));
}

fn first_differing_word(left: &str, right: &str) -> String {
    let a: Vec<&str> = left.split_whitespace().collect();
    let b: Vec<&str> = right.split_whitespace().collect();
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        if x != y {
            return format!("word {i} is {y}, the oracle has {x}");
        }
    }
    if a.len() != b.len() {
        return format!("word count {} against {}", b.len(), a.len());
    }
    "the file matches".to_string()
}

#[test]
fn the_vector_file_regenerates_and_its_hash_is_pinned() {
    let fresh = render();
    let path = file();
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    if committed != fresh {
        let _ = std::fs::write("/tmp/torus_kernel_vectors.txt", &fresh);
        panic!(
            "vector file differs ({}); fresh sha256 {}",
            first_differing_word(&fresh, &committed),
            sha256(fresh.as_bytes())
        );
    }
    let got = sha256(fresh.as_bytes());
    assert_eq!(got, PIN, "sha256 {got}");
}

#[test]
fn a_one_word_change_is_refused() {
    let fresh = render();
    let mut words: Vec<String> = fresh.split_whitespace().map(str::to_string).collect();
    let at = words
        .iter()
        .position(|w| w.starts_with('-') || w.chars().all(|c| c.is_ascii_digit()))
        .unwrap();
    let old = words[at].clone();
    words[at] = format!("{}9", old.trim_end_matches('9'));
    let mutated = words.join(" ");
    let reason = first_differing_word(&fresh, &mutated);
    assert!(
        reason.contains("word") && reason.contains(&old) && !reason.contains("matches"),
        "{reason}"
    );
}
