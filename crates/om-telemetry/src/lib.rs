//! The harness's embedded telemetry and decision log.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18, by the
//! brigade on `evidence/review/harness-r22.txt` sections 3.2, 4.1, 4.2, 5 and
//! 7). No source file is carried; the hash-chained SQLite sink of the
//! research-grade harness is not imported (its faults are findings H4, H12
//! and H15 of `evidence/intake/harness/AUDIT.txt`).
//!
//! # The rule: the receipt chain is the only authority
//!
//! A run folder written by `om-loop` holds a chained loop log. This crate
//! reads that chain, after the harness's own code has verified it, and
//! writes what it says into a SQLite file, as rows. The file is a
//! *projection*. It has no hash chain, no digest of its own and no value that
//! is not in a chained entry: every row carries the digest of the entry it was
//! projected from. Delete the file and index the folders again and the same
//! rows come back ([`verify`] proves it for any file and any set of folders).
//! It cannot change a folder: nothing here opens a file of a run folder for
//! writing.
//!
//! - [`index()`] and [`index_all`]: verify, then project into one transaction
//!   per run; idempotent;
//! - [`verify`]: build the rows again from the folders and prove the file
//!   holds exactly those (hypothesis H-OBS-1: nothing lost, nothing
//!   invented);
//! - [`Database`]: every row of a file, read-only, for the export;
//! - [`command::index`]: the `om-loop index` subcommand, which also asks a
//!   file questions across runs ([`command::ask`]);
//! - the schema and its version rule: [`schema`] (a file of another version
//!   is refused, naming both, never migrated).
//!
//! # Not built here
//!
//! - A live sink that writes during a run (the card's `OBS-1` names it; this
//!   packet does not build it). A run is indexed after it ends.
//! - A latency the chain does not hold: `latency_millis` is the difference of
//!   two readings of the chain, and is empty for a plan without the hooks
//!   that take them; `elapsed_millis` of an `input` row is a reading the loop
//!   acted on.
//! - Why a call failed, in words: `run.txt` holds those, outside the chain
//!   (card F-4 c). Only the kind is projected.
//! - The trace file of `om_harness::trace` and the frontier and regulator
//!   logs: `om-loop` writes no trace file into its folder.
//! - The export (packet OBS-3): it is `om-hosted::export` (`om-loop export`),
//!   which reads this crate's file through `Database::contents` and writes
//!   nothing here. HyperDX itself has not been tested as its target.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod command;
mod index;
mod project;
mod query;
mod rows;
pub mod schema;
mod words;

pub use index::{index, index_all, verify, Indexed, Verified};
pub use project::project_folder;
pub use query::Database;
pub use rows::{
    DecisionInputRow, DecisionKind, DecisionRow, InputRow, ModelCallRow, Projection, RunRow,
    ToolCallRow, TurnRow,
};
pub use schema::{APPLICATION_ID, SCHEMA_VERSION};
pub use words::{is_outcome, DISPOSITIONS, FAILURES, OUTCOMES, STOPS};
