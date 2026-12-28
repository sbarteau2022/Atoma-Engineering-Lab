//! Typed IR shared by the engine crates (ONE_MIND.md §3.3).
//!
//! Provenance: written in this repository (2026-12-12, with `om-server`;
//! ONE_MIND.md §0.4 and the hole registry of §8.6). No source file is
//! carried.
//!
//! - [`error`]: the error type and the hole registry (§0.4, §8.6).
//! - [`digest`]: the 32-byte digest every record is named by.
//! - [`lane`]: a request's priority class and its agent and workflow ids
//!   (packet SC-3).
//! - [`q32`]: the raw Q32.31 word; its arithmetic is in `om-fixed`.
//! - [`surprise`]: the surprise an observation retired.
//! - [`text`]: the typed tokenizer, chat template, chat request and spans
//!   (§3.4.6).
//!
//! The hardware record, the model facts and the kernel records are in
//! `om-engine-ir`, the regulator's records in `om_regulator::ir`, and the
//! harness's records in `om_harness::ir`. Nearly every crate depends on this
//! one, and CI's scope rule tests a changed crate and its direct dependents,
//! so a change here tests nearly all of them. Keep this crate to what the
//! engine crates share; a type only one side reads belongs with that side.
//! No JSON and no `String` identifiers live here (gate G-BND-1).

pub mod digest;
pub mod error;
pub mod lane;
pub mod q32;
pub mod reader;
pub mod surprise;
pub mod text;

pub use error::{HoleId, OmError};
