//! The facts the engine crates share (ONE_MIND.md §3.3): what a model is
//! ([`model`]), what a machine is ([`substrate`]), and what a kernel is
//! ([`kernel`]).
//!
//! Split out of `om-ir` on 2026-12-23: seven crates read these types, and the
//! harness and memory crates that depend on `om-ir` never did, so a new kernel
//! no longer tests them. Types and their encodings only: a decision over these
//! facts belongs to the crate that takes it.
//! No JSON and no `String` identifiers live here (gate G-BND-1).
//!
//! Provenance: written in this repository; the modules are `om-ir`'s, moved
//! unchanged.

pub mod fact;
pub mod ids;
pub mod kernel;
pub mod model;
pub mod substrate;
