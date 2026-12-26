//! Four-point hyperbolicity figure `h` of PR-MEM-3.
//!
//! Called by [`crate::run_mem3_measure`] (packet P8-01, ONE_MIND.md §6,
//! §8.4.4). [`SplitMix64`] also draws for the controls and the fits.
//!
//! Provenance: formulas and sampling rule from PR-MEM-3 in §6 (blocks
//! "Quantity" and "Sampling"). SplitMix64 is written here so the crate owns
//! its generator; the mixing constants are Vigna's standard ones.
//!
//! Values are kept as integers until the two divisions that produce `h`: the
//! four-point value is `(largest − middle) / 2` where the largest and the
//! middle are integer sums of integer shortest-path distances. The mean of a
//! batch is the exact integer `sum_of_doubled_values` divided by `2 · count`
//! in `f64`, and `h` is that mean over the component's mean distance. This module trains nothing and measures no quality.

use crate::graph::Component;
use sha2::{Digest, Sha256};

/// Batch count for `h`.
pub const BATCH_COUNT: usize = 20;

/// Quadruples per sampled batch.
pub const BATCH_SIZE: u32 = 100_000;

/// Deterministic reading of the twenty batches.
#[derive(Clone, Debug)]
pub struct BatchReading {
    /// `h` of each of the twenty batches, in order 1..=20.
    pub h: [f64; BATCH_COUNT],
    /// Twice the largest four-point value seen across the whole run. Doubled
    /// to stay in integer arithmetic until the printer halves it.
    pub largest_doubled: u32,
    /// `true` when the run was by full enumeration because `C(n,4) ≤ 100_000`.
    pub enumerated: bool,
    /// Quadruples evaluated per batch. Under enumeration this is `C(n,4)` and
    /// every batch is equal.
    pub per_batch: u64,
}

/// A 64-bit PRNG written in the crate.
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// A uniform integer in `0..n`, as PR-MEM-3 Amendment 1 states it: the
    /// top `k` bits of one output, `k` the bit length of `n - 1`, drawn again
    /// while the value is `>= n`. No modulo is taken. `n` must be `> 0`.
    pub fn below(&mut self, n: u64) -> u64 {
        assert!(n > 0, "SplitMix64::below(0)");
        let k = 64 - (n - 1).leading_zeros();
        if k == 0 {
            return 0;
        }
        loop {
            let r = self.next_u64() >> (64 - k);
            if r < n {
                return r;
            }
        }
    }
}

/// Twice the four-point value of one quadruple of distinct component-local
/// indices.
///
/// The three sums are `d(a,b)+d(c,d)`, `d(a,c)+d(b,d)`, `d(a,d)+d(b,c)`. The
/// doubled value is `max − mid` (the median of the three sums). Caller must
/// pass four distinct indices.
pub fn four_point_doubled(comp: &Component, a: usize, b: usize, c: usize, d: usize) -> u32 {
    let s1 = comp.distance(a, b) as u32 + comp.distance(c, d) as u32;
    let s2 = comp.distance(a, c) as u32 + comp.distance(b, d) as u32;
    let s3 = comp.distance(a, d) as u32 + comp.distance(b, c) as u32;
    let max = s1.max(s2).max(s3);
    let min = s1.min(s2).min(s3);
    let mid = s1 + s2 + s3 - max - min;
    max - mid
}

/// `true` iff the four local indices are pairwise distinct.
pub fn is_distinct_quad(a: usize, b: usize, c: usize, d: usize) -> bool {
    a != b && a != c && a != d && b != c && b != d && c != d
}

/// `C(n, 4)` as `u128` so the overflow check for the 100,000 threshold cannot
/// wrap. Returns `0` when `n < 4`.
pub fn choose4(n: usize) -> u128 {
    if n < 4 {
        return 0;
    }
    let n = n as u128;
    n * (n - 1) * (n - 2) * (n - 3) / 24
}

/// Run twenty batches on the component, each seeded by [`batch_seed`]. A
/// component with no more than [`BATCH_SIZE`] quadruples is enumerated
/// instead: nothing is drawn and the twenty values are equal.
pub fn twenty_batches(comp: &Component, edge_file_sha256: &[u8; 32]) -> BatchReading {
    let total = choose4(comp.n);

    if total <= BATCH_SIZE as u128 {
        enumerated_run(comp, total as u64)
    } else {
        sampled_run(comp, edge_file_sha256)
    }
}

fn enumerated_run(comp: &Component, total: u64) -> BatchReading {
    let n = comp.n;
    let mut sum_doubled: u128 = 0;
    let mut largest_doubled: u32 = 0;
    for a in 0..n {
        for b in (a + 1)..n {
            for c in (b + 1)..n {
                for d in (c + 1)..n {
                    let v = four_point_doubled(comp, a, b, c, d);
                    sum_doubled += v as u128;
                    if v > largest_doubled {
                        largest_doubled = v;
                    }
                }
            }
        }
    }
    let mean_v = (sum_doubled as f64) / (2.0 * total as f64);
    let h = mean_v / comp.mean_distance();
    BatchReading {
        h: [h; BATCH_COUNT],
        largest_doubled,
        enumerated: true,
        per_batch: total,
    }
}

/// The seed of batch `batch` (1 to 20), PR-MEM-3 Amendment 1: the first eight
/// bytes, little-endian, of SHA-256(the 32 bytes of the edge file's SHA-256
/// followed by the batch number as eight little-endian bytes).
pub fn batch_seed(edge_file_sha256: &[u8; 32], batch: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(edge_file_sha256);
    h.update(batch.to_le_bytes());
    let digest = h.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(first)
}

/// The seed of control realisation `r` (1 to 20), PR-MEM-3 Amendment 1: the
/// hashed input of [`batch_seed`] with the ASCII bytes `control` and `r` as
/// eight little-endian bytes added. A control has no batch number, so the
/// input is the 32 bytes of the edge file's SHA-256, then `control`, then `r`;
/// the seed is the first eight bytes of its SHA-256, little-endian. This is
/// the one seed function of the controls (packet P8-02 uses it and no other).
pub fn control_seed(edge_file_sha256: &[u8; 32], r: u64) -> u64 {
    let mut h = Sha256::new();
    h.update(edge_file_sha256);
    h.update(b"control");
    h.update(r.to_le_bytes());
    let digest = h.finalize();
    let mut first = [0u8; 8];
    first.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(first)
}

fn sampled_run(comp: &Component, edge_file_sha256: &[u8; 32]) -> BatchReading {
    let n_u64 = comp.n as u64;
    let mut h = [0.0_f64; BATCH_COUNT];
    let mut largest_doubled: u32 = 0;
    let mean_distance = comp.mean_distance();
    for (batch_idx, h_slot) in h.iter_mut().enumerate() {
        let seed = batch_seed(edge_file_sha256, batch_idx as u64 + 1);
        let mut rng = SplitMix64::new(seed);
        let mut sum_doubled: u128 = 0;
        for _ in 0..BATCH_SIZE {
            let (a, b, c, d) = loop {
                let a = rng.below(n_u64) as usize;
                let b = rng.below(n_u64) as usize;
                let c = rng.below(n_u64) as usize;
                let d = rng.below(n_u64) as usize;
                if is_distinct_quad(a, b, c, d) {
                    break (a, b, c, d);
                }
            };
            let v = four_point_doubled(comp, a, b, c, d);
            sum_doubled += v as u128;
            if v > largest_doubled {
                largest_doubled = v;
            }
        }
        let mean_v = (sum_doubled as f64) / (2.0 * BATCH_SIZE as f64);
        *h_slot = mean_v / mean_distance;
    }
    BatchReading {
        h,
        largest_doubled,
        enumerated: false,
        per_batch: BATCH_SIZE as u64,
    }
}
