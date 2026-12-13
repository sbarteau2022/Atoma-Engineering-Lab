//! Intake IR-A-ADAPT-01, stage I8: parity of the rebuilt model discovery
//! with its source (ours, not a source file).
//!
//! The unchanged sandbox copies are mounted as `crate::abi` and
//! `crate::discover`, the module relationship the source has under `src/rt`.
//! `cases` lists the inputs, `trace` runs both sides on one input and writes
//! what each answered as the same rows of text, so that equal answers are
//! equal lines. `tests/parity.rs` compares them and holds the list of
//! declared differences.
// `rustfmt::skip`: a formatter run in this crate must never rewrite the
// unchanged source copies.
#[rustfmt::skip]
#[path = "../src/rt/abi.rs"]
pub mod abi;
#[rustfmt::skip]
#[path = "../src/rt/discover.rs"]
pub mod discover;

pub mod cases;
pub mod trace;
