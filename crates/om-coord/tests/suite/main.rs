//! The om-coord test suite: the coordinator against chains minted by the
//! real loop, on real processes and real files.
//!
//! The loop's test kit is `om-harness`'s own, taken by path and not copied:
//! `common` (a temporary directory, the real process executor, a directory
//! store) and `agent_kit` (the hand-built protocol cases and the rig that
//! runs the loop). An edit to either file is an edit to `om-harness`, which
//! tests this crate as its direct dependent.
//!
//! Provenance: written in this repository 2026-12-24, when the coordinator
//! left `om-harness` for this crate (ONE_MIND.md §3.3.1). `coord.rs` is
//! `om-harness/tests/suite/coord.rs` of 2026-12-22, moved.

#[allow(dead_code)]
#[path = "../../../om-harness/tests/suite/common/mod.rs"]
mod common;

#[allow(dead_code)]
#[path = "../../../om-harness/tests/suite/agent_kit.rs"]
mod agent_kit;

/// The in-process bus the tests drive brigades on: compiled for tests only,
/// here and in the crate's own unit tests.
#[allow(dead_code)]
#[path = "../../src/membus.rs"]
mod membus;

use om_coord::coordinator;

mod answer_unit;
mod coord;
mod log_pipe;
mod plan_first;
