//! The D-2 state (ONE_MIND.md §3.7): the toroidal kernel of §3.7.1 Part K
//! (packet P6-02) and what was built beside it.
//!
//! [`kernel`] and [`block`] are the kernels; [`clock`] and [`flux`] the 2:1
//! clock; [`ledger`] and [`feed`] the stored amplitude; [`hold`] and
//! [`memory`] the residual records; [`recall`], [`recall_store`] and
//! [`scope`] the recall reads; [`mind_read`], [`mind_read_scaled`] and
//! [`ff_read`] the reads of a feed-forward block as keys and values.
//!
//! A kernel's degree `n`, floor `ε` and leak `ρ` are arguments. None has a
//! default.
//! The check script `scripts/verify/toroidal_math_check.py` is the reference
//! for the tests. This crate trains nothing and measures no quality.
//!
//! Provenance of the formula: §3.7.1 K1 to K4. The source file that applied
//! the radial weight to the harmonics only is sandboxed at
//! `sandbox/torus-attn/` (record IR-D-TORUS-01). That defect is not carried.
//!
//! Callers outside tests: `om-server d2 verify` (packet P6-06) runs
//! `kernel`, `clock`, `ledger`, `hold` and `memory`; `om-drive` uses `feed`
//! and `ledger` to replay a regulator log, and `recall_store` in draft lane
//! R, which `om-server` also builds stores for and reports on.

#![forbid(unsafe_code)]

pub mod block;
mod checked;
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
