//! Sourced statements: what a model takes from a paper, held to the paper's
//! words (packet CITE-1, ONE_MIND.md §8.4.87).
//!
//! - [`papers`]: the pinned paper library of a run and the two calls over it.
//!   `paper` shows lines of a text; `cite` records a statement only when its
//!   quote stands byte for byte in one line of the text and every number of
//!   the statement stands in the quote.
//! - [`judge`]: the second reader of a run's sourced statements: the items
//!   file, the judge's task and its one call `verdict`.
//!
//! Both are tool transports of `om-harness` and know nothing of the loop
//! that offers them. `om-harness-model` offers them to a run (`om-loop
//! --papers`, `--cite-judge`) and turns a judged statement into an atom
//! (`om-harness-model::enrol`). They stand in their own crate so that a
//! change here tests this crate and the harness command, and not every
//! crate that depends on the command (ONE_MIND.md §3.3).
//!
//! Provenance: written in this repository (2026-12-29). No source file is
//! carried.

pub mod judge;
pub mod papers;
