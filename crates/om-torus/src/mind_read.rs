//! The mind-read operator (ONE_MIND.md §3.7.10 part 2, packet T-6 PR-DECOUPLE-1).
//! Provenance: written for packet V2-2 / T-6 by the owner's agent, 2026-12-16; certified in evidence/review/v2-R15.txt. Callers: tests only
//! (tests/mind_read_vectors.rs, tests/ff_read.rs, and as the oracle of
//! [`crate::mind_read_scaled`]).
//!
//! The §3.7.10 end state reads a feed-forward block as a soft top-K attention
//! over key-value atoms: the rows of the layer's input projection `W_in` act as
//! keys and the columns of the output projection `W_out` act as values, and
//! `y = softmax(top_K(h · K^T / sqrt(d))) · V` replaces `W_out · σ(W_in · h)`.
//! The stage (a) reference in PR-DECOUPLE-1 reads `(W_in, W_out)` directly from
//! the teacher's checkpoint and performs no fit; T-3's distillation protocol
//! may replace these atoms, and the mint commit then enters the receipt.
//!
//! This module is CPU-only, f64. The pinned reference vectors live at
//! `scripts/verify/mind_read_vectors.txt`, produced by
//! `scripts/verify/mind_read_check.py` in 60-digit decimal, rounded once.
//! Cross-machine comparison is bounded at `1e-9` as §8.4.2 says of reference
//! paths; no bit-exact claim at this stage. The integer path beside it is
//! [`crate::mind_read_scaled`]; no served executor calls either.

#![forbid(unsafe_code)]

/// Why a call was refused. The name is the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// The hidden state had length 0, or the atom count was 0.
    Empty,
    /// A row's length did not match the hidden state's length, or `keys`
    /// and `values` disagreed on the atom count.
    DimMismatch,
    /// `top_k` was 0 or above the atom count.
    TopK,
    /// A scalar or a score was not finite.
    Input,
}

/// Read a mind of `A` atoms with a soft top-`K` attention.
///
/// `h` is the hidden state in `R^d`. `keys` and `values` each hold `A` rows,
/// one per atom; every row has length `d`. The score of atom `i` is
/// `h · keys[i] / sqrt(d)`. The `top_k` indices with the largest scores enter
/// the softmax; the rest have weight zero. The return is `Σ w_i · values[i]`
/// in `R^d`, with `w_i` normalised over the top-`K` indices only.
///
/// Ties on the score are broken by the lower atom index. No fit: the caller
/// supplies `keys` and `values` as read from the teacher's checkpoint or
/// minted by T-3's protocol.
///
/// Numerical rule: softmax subtracts the top-`K` maximum before exponentiating
/// (so `exp(0)` is always in the sum and the result is independent of a shift
/// of every score by the same constant). Sums are in f64 with no
/// re-association: each dot product runs in index order, and the softmax and
/// output sums run over the kept atoms from the largest score down, ties by
/// the lower index. `sqrt(d)` is `f64::sqrt`, which is
/// correctly rounded on IEEE-754 implementations (including Linux x86_64 and
/// Apple arm64).
pub fn read_f64(
    h: &[f64],
    keys: &[Vec<f64>],
    values: &[Vec<f64>],
    top_k: usize,
) -> Result<Vec<f64>, Refuse> {
    let d = h.len();
    if d == 0 {
        return Err(Refuse::Empty);
    }
    let a = keys.len();
    if a == 0 {
        return Err(Refuse::Empty);
    }
    if values.len() != a {
        return Err(Refuse::DimMismatch);
    }
    if top_k == 0 || top_k > a {
        return Err(Refuse::TopK);
    }
    for k in keys {
        if k.len() != d {
            return Err(Refuse::DimMismatch);
        }
    }
    for v in values {
        if v.len() != d {
            return Err(Refuse::DimMismatch);
        }
    }
    for x in h
        .iter()
        .chain(keys.iter().flatten())
        .chain(values.iter().flatten())
    {
        if !x.is_finite() {
            return Err(Refuse::Input);
        }
    }

    let scale = (d as f64).sqrt();
    let mut scores: Vec<(usize, f64)> = (0..a).map(|i| (i, dot(h, &keys[i]) / scale)).collect();
    for (_, s) in scores.iter() {
        if !s.is_finite() {
            return Err(Refuse::Input);
        }
    }

    // Stable partial sort: largest score first; ties broken by the smaller index.
    scores.sort_by(|lhs, rhs| {
        rhs.1
            .partial_cmp(&lhs.1)
            .unwrap_or(core::cmp::Ordering::Equal)
            .then(lhs.0.cmp(&rhs.0))
    });
    scores.truncate(top_k);

    let m = scores
        .iter()
        .map(|(_, s)| *s)
        .fold(f64::NEG_INFINITY, f64::max);
    if !m.is_finite() {
        return Err(Refuse::Input);
    }
    let mut weights: Vec<f64> = scores.iter().map(|(_, s)| (s - m).exp()).collect();
    let z: f64 = weights.iter().sum();
    if !(z > 0.0 && z.is_finite()) {
        return Err(Refuse::Input);
    }
    for w in weights.iter_mut() {
        *w /= z;
    }

    let mut y = vec![0.0f64; d];
    for ((idx, _), w) in scores.iter().zip(weights.iter()) {
        let v = &values[*idx];
        for j in 0..d {
            y[j] += w * v[j];
        }
    }
    Ok(y)
}

/// Dot product in natural index order, f64.
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s = 0.0f64;
    for i in 0..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Bytes read per token by a mind read over an atom store with no index.
///
/// This is the stage (a) reference count (PR-DECOUPLE-1): the executor must
/// read every one of `atoms` keys to score them, then the `top_k` values.
/// Scores and softmax weights are `top_k` scalars each. Keys and values are
/// f64 in this reference; a real executor at bf16 or int8 reports its own
/// bytes under its own precision.
///
/// ```text
/// bytes = atoms · d · 8          // read every key (full search)
///       + top_k · d · 8          // read the top-K values
///       + top_k · 8              // scores
///       + top_k · 8              // softmax weights
/// ```
pub fn bytes_read_per_token_full_search(d: usize, atoms: usize, top_k: usize) -> usize {
    atoms * d * 8 + top_k * d * 8 + top_k * 8 * 2
}

/// Bytes read per token by a mind read with an index that returns the top-`K`
/// directly (no full-A scan). This is the lower-bound count the §3.7.10 kill
/// line is compared against when an index is wired in.
pub fn bytes_read_per_token_indexed(d: usize, top_k: usize) -> usize {
    top_k * d * 8 * 2 + top_k * 8 * 2
}

/// Bytes read per token by a layer's own feed-forward weights `W_in` and
/// `W_out` at f64 (`d_ff` activation units, hidden dimension `d`).
///
/// A feed-forward step reads every entry of `W_in` once to compute `W_in · h`
/// and every entry of `W_out` once to compute `W_out · σ(W_in · h)`. Both are
/// `d_ff · d` scalars at f64. The result is this function; a real teacher's
/// weights at bf16 or int8 report under their own precision.
pub fn bytes_read_per_token_ff(d: usize, d_ff: usize) -> usize {
    d_ff * d * 8 * 2
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TinyCase {
        h: Vec<f64>,
        keys: Vec<Vec<f64>>,
        values: Vec<Vec<f64>>,
    }

    fn tiny_case() -> TinyCase {
        TinyCase {
            h: vec![1.0, -0.5, 0.25, 0.125],
            keys: vec![
                vec![1.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![0.5, 0.5, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0],
            ],
            values: vec![
                vec![10.0, 0.0, 0.0, 0.0],
                vec![0.0, 10.0, 0.0, 0.0],
                vec![5.0, 5.0, 0.0, 0.0],
                vec![0.0, 0.0, 10.0, 0.0],
            ],
        }
    }

    #[test]
    fn empty_h_refuses() {
        assert_eq!(
            read_f64(&[], &[vec![1.0]], &[vec![1.0]], 1),
            Err(Refuse::Empty)
        );
    }

    #[test]
    fn zero_atoms_refuses() {
        assert_eq!(read_f64(&[1.0], &[], &[], 1), Err(Refuse::Empty));
    }

    #[test]
    fn key_value_count_mismatch_refuses() {
        assert_eq!(
            read_f64(&[1.0, 0.0], &[vec![1.0, 0.0]], &[], 1),
            Err(Refuse::DimMismatch)
        );
    }

    #[test]
    fn key_row_length_mismatch_refuses() {
        let r = read_f64(&[1.0, 0.0], &[vec![1.0]], &[vec![1.0, 0.0]], 1);
        assert_eq!(r, Err(Refuse::DimMismatch));
    }

    #[test]
    fn top_k_zero_refuses() {
        assert_eq!(
            read_f64(&[1.0], &[vec![1.0]], &[vec![1.0]], 0),
            Err(Refuse::TopK)
        );
    }

    #[test]
    fn top_k_above_atoms_refuses() {
        assert_eq!(
            read_f64(&[1.0], &[vec![1.0]], &[vec![1.0]], 2),
            Err(Refuse::TopK)
        );
    }

    #[test]
    fn not_finite_refuses() {
        assert_eq!(
            read_f64(&[f64::NAN], &[vec![1.0]], &[vec![1.0]], 1),
            Err(Refuse::Input)
        );
        assert_eq!(
            read_f64(&[1.0], &[vec![f64::INFINITY]], &[vec![1.0]], 1),
            Err(Refuse::Input)
        );
    }

    #[test]
    fn full_top_k_equals_full_softmax() {
        // When top_k = A, the mind read is the exact softmax attention.
        let t = tiny_case();
        let a = t.keys.len();
        let y_full = read_f64(&t.h, &t.keys, &t.values, a).unwrap();

        // Independent full-softmax: score = h·k / sqrt(d), softmax over all, matmul V.
        let d = t.h.len();
        let scale = (d as f64).sqrt();
        let scores: Vec<f64> = t
            .keys
            .iter()
            .map(|k| t.h.iter().zip(k.iter()).map(|(a, b)| a * b).sum::<f64>() / scale)
            .collect();
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = w.iter().sum();
        let w: Vec<f64> = w.iter().map(|x| x / z).collect();
        let mut y_ref = vec![0.0f64; d];
        for (i, wi) in w.iter().enumerate() {
            for (yj, vj) in y_ref.iter_mut().zip(&t.values[i]) {
                *yj += wi * vj;
            }
        }
        for j in 0..d {
            assert!(
                (y_full[j] - y_ref[j]).abs() <= 1e-15,
                "y_full[{j}]={} vs y_ref[{j}]={}",
                y_full[j],
                y_ref[j]
            );
        }
    }

    #[test]
    fn top_k_truncates_to_the_largest() {
        // With top_k = 1 and distinguishing scores, the result equals the
        // value of the top-scoring atom (softmax weight is 1).
        // atom 0 score = h[0]*1/sqrt(4) = 0.5
        // atom 1 score = h[1]*1/sqrt(4) = -0.25
        // atom 2 score = (h[0]+h[1])*0.5/sqrt(4) = 0.125
        // atom 3 score = h[2]/sqrt(4) = 0.125
        // top is atom 0.
        let t = tiny_case();
        let y = read_f64(&t.h, &t.keys, &t.values, 1).unwrap();
        assert_eq!(y, t.values[0]);
    }

    #[test]
    fn tie_broken_by_lower_index() {
        // Two atoms with identical scores; top_k = 1 must pick the one at
        // the smaller index.
        let h = vec![1.0, 0.0];
        let keys = vec![vec![0.5, 0.5], vec![0.5, 0.5], vec![0.0, 0.0]];
        let values = vec![vec![1.0, 0.0], vec![2.0, 0.0], vec![3.0, 0.0]];
        let y = read_f64(&h, &keys, &values, 1).unwrap();
        assert_eq!(y, values[0]);
    }

    #[test]
    fn bytes_full_search_is_the_atom_count_times_d() {
        assert_eq!(
            bytes_read_per_token_full_search(4, 8, 2),
            8 * 4 * 8 + 2 * 4 * 8 + 2 * 8 * 2
        );
    }

    #[test]
    fn bytes_indexed_is_two_k_d() {
        assert_eq!(
            bytes_read_per_token_indexed(4, 2),
            2 * 4 * 8 * 2 + 2 * 8 * 2
        );
    }

    #[test]
    fn bytes_ff_is_two_d_ff_d() {
        assert_eq!(bytes_read_per_token_ff(4, 8), 8 * 4 * 8 * 2);
    }
}
