//! The D-2 kernel (ONE_MIND.md §3.7.1 Part K, packet P6-02).
//!
//! Degree `n`, floor `ε` and leak `ρ` are arguments. None has a default.
//! The check script `scripts/verify/toroidal_math_check.py` is the reference
//! for the tests. This crate trains nothing and measures no quality.
//!
//! Provenance of the formula: §3.7.1 K1 to K4. The source file that applied
//! the radial weight to the harmonics only is sandboxed at
//! `sandbox/torus-attn/` (record IR-D-TORUS-01). That defect is not carried.
//!
//! `om-server d2 verify` is the consumer (packet P6-06). The tests in this
//! crate are the other callers.

#![forbid(unsafe_code)]

pub mod block;
pub mod clock;
pub mod feed;
pub mod ff_read;
pub mod flux;
pub mod hold;
pub mod kernel;
pub mod ledger;
pub mod memory;
pub mod mind_read;
pub mod mind_read_scaled;
pub mod recall;
pub mod recall_store;
pub mod scope;
