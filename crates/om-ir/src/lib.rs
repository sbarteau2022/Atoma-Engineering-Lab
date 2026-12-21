//! Typed IR shared by every One Mind crate (ONE_MIND.md §3.3).
//!
//! Provenance: written in this repository (2026-12-12, with `om-server`;
//! ONE_MIND.md §0.4 and the hole registry of §8.6). No source file is
//! carried.
//!
//! This slice holds the error type and the hole registry (§0.4, §8.6), the
//! hardware record (§3.4.3) and the model facts that selection reads (§3.4.4),
//! among the other typed records listed below; [`lane`] is a request's priority
//! class and agent and workflow ids (packet SC-3).
//! No JSON and no `String` identifiers live here (gate G-BND-1).

pub mod code_graph;
pub mod code_link;
pub mod core;
pub mod error;
pub mod harness;
pub mod harness_loop;
pub mod kernel;
pub mod lane;
pub mod memory;
pub mod model;
pub mod proposal;
pub mod regulator;
pub mod substrate;
pub mod text;
pub mod tool_args;
pub mod trace;

pub use error::{HoleId, OmError};
