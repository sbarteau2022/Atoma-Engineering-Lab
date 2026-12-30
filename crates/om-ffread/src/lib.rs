//! Stage (a) of PR-DECOUPLE-1 (ONE_MIND.md §6, packet T-6): the held-out
//! feed-forward rows of a real checkpoint, and the reads of its blocks scored
//! against them.
//!
//! Provenance: written in this repository (2026-12-29, packet T-6); no
//! source counterpart. Callers: `src/main.rs` (`om-ffread capture | score`).
//!
//! [`set`] is the sampled set on disk, [`capture`] fills it from the engine's
//! feed-forward tap, and [`score`] reads it back and applies the block's
//! decision rule. Nothing here is fitted, and nothing here is a rate.

pub mod capture;
pub mod score;
pub mod set;
