//! Tests of the MCP edge on real processes: the test server in
//! `examples/test_server.rs`, built by these tests and spawned and hashed by the same code a
//! deployment uses, behind the real engine and the agent loop. No fakes: every misbehaviour is
//! a mode of a real server program.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

mod common;

mod calls;
mod determinism;
mod gate;
mod handshake;
mod http;
mod identity;
mod protocol;
mod replay_tools;
mod shape;
mod tree;
mod turns;
