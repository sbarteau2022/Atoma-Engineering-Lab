//! Intake IR-A-ADAPT-01, stage I2 harness (ours, not a source file).
//! Mounts the unchanged sandbox copies as `crate::abi` and `crate::discover`,
//! which is the module relationship the source has under `src/rt`.
// `rustfmt::skip`: a formatter run in this crate must never rewrite the
// unchanged source copies.
#[rustfmt::skip]
#[path = "../src/rt/abi.rs"]
pub mod abi;
#[rustfmt::skip]
#[path = "../src/rt/discover.rs"]
pub mod discover;
