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
//! No server calls this yet. P6-06 is the consumer. Until that packet, the
//! only callers are the tests in this crate.

#![forbid(unsafe_code)]

pub mod clock;
pub mod hold;
pub mod kernel;
pub mod ledger;
