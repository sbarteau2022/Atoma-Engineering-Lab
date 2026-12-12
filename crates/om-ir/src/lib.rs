//! Typed IR shared by every One Mind crate (ONE_MIND.md §3.3).
//!
//! This slice holds only the error type and the hole registry (§0.4, §8.6).
//! No JSON and no `String` identifiers live here (gate G-BND-1).

pub mod error;

pub use error::{HoleId, OmError};
