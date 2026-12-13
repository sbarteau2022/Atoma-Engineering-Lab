//! Typed IR shared by every One Mind crate (ONE_MIND.md §3.3).
//!
//! This slice holds the error type and the hole registry (§0.4, §8.6), the
//! hardware record (§3.4.3) and the model facts that selection reads (§3.4.4).
//! No JSON and no `String` identifiers live here (gate G-BND-1).

pub mod error;
pub mod model;
pub mod substrate;
pub mod text;

pub use error::{HoleId, OmError};
pub use text::{
    AddedToken, AddedTokenFlags, Merge, ModelType, NormalizerStep, PreTokenizerStep, Vocabulary,
    VocabularyDigest,
};
