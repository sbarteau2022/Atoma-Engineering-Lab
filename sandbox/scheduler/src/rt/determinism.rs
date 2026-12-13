//! Determinism mode and per-step sampling seed derivation. Evidence label: PROPOSED.
//!
//! The scheduler decides every sampling seed before a plan is submitted, so a
//! step is replayable from its plan alone. Seeds are derived with SplitMix64
//! (Steele, Lea & Flood 2014; the `splitmix64` finaliser used by Java's
//! `SplittableRandom` and by xoshiro seeding), chained over the three inputs:
//!
//! ```text
//! splitmix64(x):
//!     z = x + 0x9E3779B97F4A7C15            (wrapping)
//!     z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9 (wrapping)
//!     z = (z ^ (z >> 27)) * 0x94D049BB133111EB (wrapping)
//!     return z ^ (z >> 31)
//!
//! derive_seed(request_seed, seq_id, step) =
//!     splitmix64( splitmix64( splitmix64(request_seed) ^ seq_id ) ^ step )
//! ```
//!
//! The formula is part of the replay contract: changing it changes every
//! seeded output, so the golden values in the tests are pinned.

use super::abi;

/// Determinism mode of a step plan. Maps 1:1 onto `RT_MODE_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Batch-invariant kernels; identical outputs across batch shapes.
    Deterministic,
    /// Engine may pick faster, batch-shape-dependent kernels.
    Fast,
}

impl Mode {
    /// The `RT_MODE_*` value placed in `rt_step_plan::mode`.
    pub fn raw(self) -> u32 {
        match self {
            Mode::Deterministic => abi::RT_MODE_DETERMINISTIC,
            Mode::Fast => abi::RT_MODE_FAST,
        }
    }
}

/// One SplitMix64 step applied to `x` (see the module doc for the formula).
fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive the sampling seed for one sequence at one decode step.
///
/// `splitmix64(splitmix64(splitmix64(request_seed) ^ seq_id) ^ step)`.
/// Pure and platform-independent (wrapping u64 arithmetic only).
pub fn derive_seed(request_seed: u64, seq_id: u64, step: u64) -> u64 {
    splitmix64(splitmix64(splitmix64(request_seed) ^ seq_id) ^ step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn mode_raw_matches_abi() {
        assert_eq!(Mode::Deterministic.raw(), abi::RT_MODE_DETERMINISTIC);
        assert_eq!(Mode::Fast.raw(), abi::RT_MODE_FAST);
    }

    #[test]
    fn splitmix64_reference_vector() {
        // First output of the reference SplitMix64 generator seeded with 0.
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
    }

    #[test]
    fn derive_seed_golden_values() {
        // Computed once from the documented formula and pinned.
        assert_eq!(derive_seed(0, 0, 0), GOLDEN[0]);
        assert_eq!(derive_seed(42, 7, 3), GOLDEN[1]);
        assert_eq!(derive_seed(u64::MAX, u64::MAX, u64::MAX), GOLDEN[2]);
    }

    const GOLDEN: [u64; 3] = [
        0x2382_75BC_38FC_BE91,
        0xF55E_4254_D465_5539,
        0x595B_17F4_87C0_E71B,
    ];

    #[test]
    fn derive_seed_is_stable() {
        for i in 0..64u64 {
            assert_eq!(derive_seed(i, i * 3, i * 7), derive_seed(i, i * 3, i * 7));
        }
    }

    #[test]
    fn derive_seed_distinct_across_inputs() {
        let mut seen = HashSet::new();
        for r in 0..8u64 {
            for s in 0..8u64 {
                for t in 0..8u64 {
                    assert!(seen.insert(derive_seed(r, s, t)), "collision at {r},{s},{t}");
                }
            }
        }
        // Swapping argument roles must not collide.
        assert_ne!(derive_seed(1, 2, 3), derive_seed(2, 1, 3));
        assert_ne!(derive_seed(1, 2, 3), derive_seed(1, 3, 2));
        assert_ne!(derive_seed(1, 2, 3), derive_seed(3, 2, 1));
    }
}
