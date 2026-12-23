//! Typed IR shared by the engine crates (ONE_MIND.md §3.3).
//!
//! Provenance: written in this repository (2026-12-12, with `om-server`;
//! ONE_MIND.md §0.4 and the hole registry of §8.6). No source file is
//! carried.
//!
//! This slice holds the error type and the hole registry (§0.4, §8.6), the
//! hardware record (§3.4.3) and the model facts that selection reads (§3.4.4),
//! among the other typed records listed below; [`lane`] is a request's priority
//! class and agent and workflow ids (packet SC-3).
//! [`digest`] is the 32-byte digest every record is named by.
//!
//! The harness's records (plans, receipts, the agent loop, tool arguments,
//! trace, code graph) moved to `om_harness::ir` on 2026-12-23: 23 of the 27
//! crates depend on this one, so CI's scope rule (a changed crate and its
//! direct dependents) tested nearly every crate for any change here. Keep this
//! crate to what the engine crates share; a type only one side reads belongs
//! with that side.
//! No JSON and no `String` identifiers live here (gate G-BND-1).

pub mod digest;
pub mod error;
pub mod lane;
pub mod q32;
pub mod surprise;
pub mod text;

pub use error::{HoleId, OmError};
