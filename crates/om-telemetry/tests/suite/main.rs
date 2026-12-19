//! The om-telemetry test suite: one test binary. Run folders are produced by
//! the real loop (`om_harness::run_loop`) over a real store and the real
//! process executor, driven by hand-built protocol cases (as the loop's own
//! tests are, see `crates/om-harness/tests/suite/agent_kit.rs`; nothing here
//! calls one a model's answer), and by the three runs recorded on a real
//! model in `evidence/m1/harness/`. `om-harness-model`'s own suite runs the
//! `om-loop index` command on folders its recorder writes.
//!
//! Provenance: written in this repository (packet OBS-1, 2026-12-18).

mod faults;
mod folder_untouched;
mod kit;
mod queries;
mod round_trip;
mod throughput;
