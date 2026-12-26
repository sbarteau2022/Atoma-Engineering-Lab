//! The regulator's records: decisions, receipts and their canonical bytes
//! ([`regulator`]), the typed proposal ([`proposal`]), and one place a draft
//! could go ([`chance`]).
//!
//! Provenance: ours; moved from `om_ir::{regulator, proposal}` (2026-12-23).
//! The encoded bytes are unchanged.

pub mod chance;
pub mod proposal;
pub mod regulator;
