//! Packet BLOCK-1. The block-kernel vector file is generated from
//! `BlockRunningQ` alone.
//!
//! Provenance: written in this repository (packet BLOCK-1, 2026-12-23,
//! ONE_MIND.md §3.7.11 and §8.4.45). Caller: `cargo test -p om-torus --test
//! block_vectors`. It follows `tests/kernel_vectors.rs` (packet T-B).
//!
//! The script below is the vector protocol. It is not a default of the
//! kernel. ε = 1e-3 is the Part K check's floor. The leaks are 0 and 2^-10,
//! and 0.4 in one case.
//! The cases cover order 1 (the sum over pairs), order P (the product over
//! the head) and a head of two blocks.
//!
//! Version 2 (packet BLOCK-1c): the state words are exact sums in units of
//! 2^-93 with a common gain and its lag beside them, so every state word of
//! version 1 moved. One case has a leak of 0.4, at which the sums are halved.
//! A case has a key of weight 0 after its last key, which moves the gain
//! alone. Version 3 (after the third R15 read, F3) writes `w` and `wv` as the
//! state holds them and the leaked sums beside them; version 2 had the leaked
//! sums under the unit of the state. No word of the module moved.

use om_torus::block::{BlockKernel, BlockRunningQ, Refuse};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

/// SHA-256 of `scripts/verify/block_kernel_vectors.txt`. The test refuses
/// any other bytes.
const PIN: &str = "c02a081076afa6116d3dbc8c4234fe13dc3dfd10d015031b24c18f2b9598a424";

fn file() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("scripts")
        .join("verify")
        .join("block_kernel_vectors.txt")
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

/// (degree, order, pairs). Written here, not derived.
fn cases() -> [(u32, u32, u32); 6] {
    [
        (1, 1, 2),
        (1, 2, 2),
        (2, 2, 4),
        (1, 3, 3),
        (2, 3, 3),
        (4, 2, 2),
    ]
}

/// Key `i` of the protocol: weight, base phase, phase step per pair, value.
fn pushes() -> [(f64, f64, f64, f64); 3] {
    [
        (1.0, 0.0, 0.25, 1.0),
        (1.0, 0.4, 0.5, -0.5),
        (0.5, 1.0, -0.125, 0.25),
    ]
}

/// Query `q` of the protocol: base phase and phase step per pair.
fn queries() -> [(f64, f64); 2] {
    [(0.0, 0.25), (0.4, 0.0)]
}

fn phases(base: f64, step: f64, pairs: u32) -> Vec<f64> {
    (0..pairs).map(|p| base + step * f64::from(p)).collect()
}

fn render() -> String {
    let mut out = String::new();
    out.push_str("om-torus-block-kernel-vectors 3\n");
    out.push_str("eps 0.001\n");
    out.push_str("unit z s w wv 2^-93 gain 2^-62 leaked_w leaked_wv 2^-31\n");
    out.push_str("key 1 base 0 step 0.25 value 1\n");
    out.push_str("key 1 base 0.4 step 0.5 value -0.5\n");
    out.push_str("key 0.5 base 1 step -0.125 value 0.25\n");
    out.push_str("query base 0 step 0.25\n");
    out.push_str("query base 0.4 step 0\n");
    let eps = 1e-3;
    for (degree, order, pairs) in cases() {
        // One case has a leak that halves the sums within three keys.
        let last = if (degree, order) == (1, 2) { 3 } else { 2 };
        for leak in &[0.0_f64, 2f64.powi(-10), 0.4][..last] {
            let leak = *leak;
            let kernel = BlockKernel::new(degree, order, pairs, eps, leak).unwrap();
            let mut state = kernel.start_q().unwrap();
            out.push_str(&format!(
                "case degree {degree} order {order} pairs {pairs} slots {} leak_raw {}\n",
                kernel.slots(),
                om_fixed::cordic::from_f64(leak).0
            ));
            for (i, (weight, base, step, value)) in pushes().iter().copied().enumerate() {
                match state.push(kernel, weight, &phases(base, step, pairs), value) {
                    Ok(()) => {
                        dump(&mut out, &format!("after {i}"), &state);
                        for (q, (qbase, qstep)) in queries().iter().copied().enumerate() {
                            match state.readout_q(kernel, &phases(qbase, qstep, pairs)) {
                                Ok(word) => {
                                    out.push_str(&format!("readout {i} query {q} raw {}\n", word.0))
                                }
                                Err(err) => {
                                    out.push_str(&format!("readout {i} query {q} status {err:?}\n"))
                                }
                            }
                        }
                    }
                    Err(err) => panic!("degree {degree} order {order} push {i}: {err:?}"),
                }
            }
            state
                .push(kernel, 0.0, &phases(0.3, 0.1, pairs), 1.0)
                .unwrap();
            let (gain, lag) = state.gain();
            out.push_str(&format!("after weight 0 gain {gain} lag {lag}\n"));
        }
    }
    let kernel = BlockKernel::new(2, 2, 2, eps, 0.0).unwrap();
    let mut state = kernel.start_q().unwrap();
    out.push_str("case degree 2 order 2 pairs 2 leak_raw 0 overflow\n");
    let big = 1.5e9;
    let at = [0.1, 0.2];
    state.push(kernel, big, &at, 1.0).unwrap();
    dump(&mut out, "after 0", &state);
    let before = state.clone();
    let err = state.push(kernel, big, &at, 1.0).unwrap_err();
    assert_eq!(err, Refuse::Overflow);
    assert_eq!(state, before);
    out.push_str("push 1 status overflow\n");
    dump(&mut out, "unchanged", &state);
    out
}

fn dump(out: &mut String, label: &str, state: &BlockRunningQ) {
    out.push_str(label);
    out.push_str(" z");
    for word in state.z() {
        out.push(' ');
        out.push_str(&word.to_string());
    }
    out.push('\n');
    out.push_str(label);
    out.push_str(" s");
    for word in state.s() {
        out.push(' ');
        out.push_str(&word.to_string());
    }
    out.push('\n');
    let ((w, wv), (gain, lag)) = (state.floor_sums(), state.gain());
    out.push_str(&format!(
        "{label} w {w} wv {wv} gain {gain} lag {lag} leaked_w {} leaked_wv {}\n",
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
        let _ = std::fs::write("/tmp/block_kernel_vectors.txt", &fresh);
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

/// Order 1 over one pair is the pair kernel with another rounding. The leaked
/// sum a block word stands for is the pair kernel's word for the same pushes
/// to within what that kernel loses on them: a feature of size `c` is off by
/// at most `5 c + 2` units of 2^-31 there (an angle cut by up to pi units, and
/// a cut for the cosine, the root and the product), the product with the
/// weight and the one with the value by one each. Three pushes, weights of
/// 2.5 in all. They are not equal, and the scalars differ by cuts alone.
#[test]
fn order_one_words_are_the_pair_kernels_words_less_its_losses() {
    use om_torus::kernel::{coeffs, Kernel};
    let mut most = 0i64;
    for degree in [1u32, 2, 4, 8] {
        let bk = BlockKernel::new(degree, 1, 1, 1e-3, 0.0).unwrap();
        let pk = Kernel::new(degree, 1e-3, 0.0).unwrap();
        let (mut b, mut p) = (bk.start_q().unwrap(), pk.start_q());
        for (weight, base, _step, value) in pushes() {
            b.push(bk, weight, &[base], value).unwrap();
            p.push(pk, weight, base, value).unwrap();
        }
        let root = coeffs(degree)
            .unwrap()
            .iter()
            .fold(0.0f64, |m, c| m.max(c.sqrt()));
        let slack = (2.5 * (5.0 * root + 2.0) + 6.0).ceil() as i64;
        let all = b.z().iter().zip(p.z()).chain(b.s().iter().zip(p.s()));
        for (ours, theirs) in all {
            let off = (b.leaked(*ours).0 - theirs.0).abs();
            assert!(off <= slack, "degree {degree}: {off} units, slack {slack}");
            most = most.max(off);
        }
        assert!((b.weight_sum().0 - p.weight_sum().0).abs() <= 3);
        assert!((b.value_sum().0 - p.value_sum().0).abs() <= 3);
    }
    println!("largest difference from the pair kernel's words: {most} units of 2^-31");
    assert!(most > 0, "the two roundings are the same");
}
