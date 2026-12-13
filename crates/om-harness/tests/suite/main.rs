//! The om-harness test suite: one test binary, real programs, real files.
//!
//! No mock executor and no canned outputs: every executed packet is a real
//! process (`/bin/sh`, `/bin/echo`, `/bin/cat`), present on Linux and macOS.
//! Expected digests are computed in the tests from the known output bytes,
//! by `sha2` directly or as hex literals taken from `sha256sum`, never from
//! the code under test.

mod common;

mod agent_kit;
mod agent_loop;
mod agent_replay;
mod digests;
mod encoding;
mod executor;
mod fail_closed;
mod judges;
mod log_file;
mod real_run;
mod replay;
mod resume;
mod store;
