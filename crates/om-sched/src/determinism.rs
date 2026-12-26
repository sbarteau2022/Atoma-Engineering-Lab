//! Determinism mode and per-step sampling seed derivation.
//!
//! Provenance: `sandbox/scheduler/src/rt/determinism.rs` at commit e2ef7dc524,
//! lines 1-57 carried unchanged in behaviour (the formula is the replay
//! contract: changing it changes every seeded output). What changed: the
//! module no longer imports the source's `abi`, and its tests no longer pin
//! golden values "computed once from the documented formula" (the audit,
//! finding F23, calls those circular). The golden values below were produced by
//! an independent implementation, written separately in Python by the author
//! of this port, and the reference outputs of SplitMix64 seeded with 0 are
//! the ones published with the algorithm.
//!
//! The scheduler decides every sampling seed before a plan is submitted, so a
//! step is replayable from its plan alone. Seeds use SplitMix64 (Steele, Lea
//! and Flood 2014; the finaliser of Java's `SplittableRandom`), chained over
//! three inputs:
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

use crate::abi;

/// Determinism mode of a step plan. Maps one to one onto `RT_MODE_*`.
///
/// `Fast` is a typed variant that this crate accepts and passes through. No
/// test of this crate runs it as a gate: the engine decides what Fast means
/// ("may pick faster, batch-shape-dependent kernels"), and a Fast run needs
/// its own gate on a real engine (audit section i, determinism).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Mode {
    /// Batch-invariant kernels; identical outputs across batch shapes.
    Deterministic,
    /// The engine may pick faster, batch-shape-dependent kernels.
    Fast,
}

impl Mode {
    /// Source `Mode::raw`, `determinism.rs:35`. The `RT_MODE_*` value placed in `rt_step_plan::mode`.
    pub fn raw(self) -> u32 {
        match self {
            Mode::Deterministic => abi::RT_MODE_DETERMINISTIC,
            Mode::Fast => abi::RT_MODE_FAST,
        }
    }

    /// Added here (the source had no inverse): the mode a raw value names, or
    /// `None`. Used by the log decoder.
    pub fn from_raw(raw: u32) -> Option<Mode> {
        match raw {
            abi::RT_MODE_DETERMINISTIC => Some(Mode::Deterministic),
            abi::RT_MODE_FAST => Some(Mode::Fast),
            _ => None,
        }
    }
}

/// Source `splitmix64`, `determinism.rs:44` (private there, public here so
/// tests can build their generator from it). One SplitMix64 step applied to `x`
/// (see the module documentation).
pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Source `derive_seed`, `determinism.rs:55`. Derives the sampling seed of one sequence at one decode step:
/// `splitmix64(splitmix64(splitmix64(request_seed) ^ seq_id) ^ step)`. Pure and
/// platform independent (wrapping `u64` arithmetic only). The core passes as
/// `step` the index of the token being generated, counted across preemptions.
pub fn derive_seed(request_seed: u64, seq_id: u64, step: u64) -> u64 {
    splitmix64(splitmix64(splitmix64(request_seed) ^ seq_id) ^ step)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// Source test `determinism::tests::mode_raw_matches_abi`.
    #[test]
    fn mode_raw_matches_abi() {
        assert_eq!(Mode::Deterministic.raw(), abi::RT_MODE_DETERMINISTIC);
        assert_eq!(Mode::Fast.raw(), abi::RT_MODE_FAST);
        assert_eq!(Mode::from_raw(1), Some(Mode::Deterministic));
        assert_eq!(Mode::from_raw(2), Some(Mode::Fast));
        assert_eq!(Mode::from_raw(0), None);
        assert_eq!(Mode::from_raw(3), None);
    }

    /// Source test `splitmix64_reference_vector`, widened. A generator seeded
    /// with `s` outputs `splitmix64(s)`, then, having advanced its state by
    /// the golden gamma, `splitmix64(s + gamma)`, and so on. The four values
    /// are the published reference outputs for seed 0.
    #[test]
    fn splitmix64_reference_vector() {
        const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
        assert_eq!(splitmix64(0), 0xE220_A839_7B1D_CDAF);
        assert_eq!(splitmix64(GAMMA), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(splitmix64(GAMMA.wrapping_mul(2)), 0x06C4_5D18_8009_454F);
        assert_eq!(splitmix64(GAMMA.wrapping_mul(3)), 0xF88B_B8A8_724C_81EC);
    }

    /// Source test `derive_seed_golden_values`, with golden values from an
    /// independent implementation instead of the source's own output. Source
    /// finding F23 (circular goldens) is addressed here.
    #[test]
    fn derive_seed_golden_values() {
        const GOLDEN: [(u64, u64, u64, u64); 7] = [
            (0, 0, 0, 0x2382_75BC_38FC_BE91),
            (42, 7, 3, 0xF55E_4254_D465_5539),
            (u64::MAX, u64::MAX, u64::MAX, 0x595B_17F4_87C0_E71B),
            (1, 2, 3, 0xD073_4750_FDE3_62B3),
            (99, 2, 0, 0x891F_EDD5_C9FB_0B29),
            (99, 2, 9, 0xF800_A318_7232_9FED),
            (7, 0, 0xFFFF_FFFF, 0x2D9B_2AF5_FE9F_D18F),
        ];
        for (request_seed, seq_id, step, want) in GOLDEN {
            assert_eq!(
                derive_seed(request_seed, seq_id, step),
                want,
                "derive_seed({request_seed}, {seq_id}, {step})"
            );
        }
    }

    /// Source test `derive_seed_is_stable`.
    #[test]
    fn derive_seed_is_stable() {
        for i in 0..64u64 {
            assert_eq!(derive_seed(i, i * 3, i * 7), derive_seed(i, i * 3, i * 7));
        }
    }

    /// Source test `derive_seed_distinct_across_inputs`.
    #[test]
    fn derive_seed_distinct_across_inputs() {
        let mut seen = BTreeSet::new();
        for r in 0..8u64 {
            for s in 0..8u64 {
                for t in 0..8u64 {
                    assert!(
                        seen.insert(derive_seed(r, s, t)),
                        "collision at {r},{s},{t}"
                    );
                }
            }
        }
        assert_ne!(derive_seed(1, 2, 3), derive_seed(2, 1, 3));
        assert_ne!(derive_seed(1, 2, 3), derive_seed(1, 3, 2));
        assert_ne!(derive_seed(1, 2, 3), derive_seed(3, 2, 1));
    }
}
