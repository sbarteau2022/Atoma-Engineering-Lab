//! The om-code test suite: one test binary over real files of this
//! repository and small sources written in the tests. Each test that
//! carries a hypothesis of the R22 card (section 22.6) names it.
//!
//! Expected counts are derived in the tests by passes written here (a
//! token scan, a separate `syn` walk, the lexer's own byte ranges), never
//! copied from the code under test's output.
//!
//! Provenance: written in this repository, packet CODE-1, 2026-12-19; no
//! source carried.

mod common;
mod contract;

mod abi;
#[cfg(feature = "c-family")]
mod c_family;
#[cfg(feature = "c-family")]
mod c_golden;
mod cli;
mod cli_golden;
mod digests;
mod facts_rules;
mod graph_rules;
mod h_parse;
mod hostile;
mod limits;
mod link;
mod link_golden;
mod link_seams;
mod macros;
mod manifest;
mod oracle;
mod port;
mod refs;
mod rust_golden;
mod seam;
mod spans;
