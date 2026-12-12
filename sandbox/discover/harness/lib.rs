//! Intake IR-A-ADAPT-01, stage I2 harness (ours, not a source file).
//! Mounts the unchanged sandbox copies as `crate::abi` and `crate::discover`,
//! which is the module relationship the source has under `src/rt`.
#[path = "../src/rt/abi.rs"]
pub mod abi;
#[path = "../src/rt/discover.rs"]
pub mod discover;
