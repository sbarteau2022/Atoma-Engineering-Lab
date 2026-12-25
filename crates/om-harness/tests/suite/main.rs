//! The om-harness test suite: one test binary, real programs, real files.
//!
//! No mock executor and no canned outputs: every executed packet is a real
//! process (`/bin/sh`, `/bin/echo`, `/bin/cat`), present on Linux and macOS.
//! Expected digests are computed in the tests from the known output bytes,
//! by `sha2` directly or as hex literals taken from `sha256sum`, never from
//! the code under test.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

mod common;

mod agent_archive;
mod agent_code;
mod agent_coord;
mod agent_finish;
mod agent_gate;
mod agent_governed;
mod agent_graph;
mod agent_held;
mod agent_kit;
mod agent_later_tools;
mod agent_library;
mod agent_live;
mod agent_loop;
mod agent_no_finish;
mod agent_notice;
mod agent_policy;
mod agent_recorded;
mod agent_replay;
mod agent_reset;
mod agent_slice;
mod agent_symbol_pins;
mod agent_text_yield;
mod agent_turns;
mod agent_typed;
mod agent_wall_end;
mod campaign_judges;
mod code_kit;
mod digests;
mod encoding;
mod executor;
mod fail_closed;
mod judges;
mod log_file;
mod real_run;
mod replay;
mod resume;
mod sitrep;
mod slice_code;
mod store;
