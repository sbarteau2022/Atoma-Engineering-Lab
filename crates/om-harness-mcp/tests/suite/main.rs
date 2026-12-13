//! Tests of the MCP edge on real processes: the test server in
//! `examples/test_server.rs`, built by these tests and spawned and hashed by the same code a
//! deployment uses, behind the real engine. No fakes: every misbehaviour is
//! a mode of a real server program.

mod common;

mod audit;
mod calls;
mod determinism;
mod gate;
mod handshake;
mod identity;
mod protocol;
mod replay_tools;
mod shape;
