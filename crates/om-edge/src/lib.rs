//! What every HTTP listener of this workspace does before a route is asked
//! (packet EDGE-2, ONE_MIND.md §3.4.2.1).
//!
//! `om-server` and the app edge `om-ares` stand in different parts of the
//! workspace, neither may use the other, and both face a network. What bounds
//! a connection ([`limits`]), the loop that takes one and the framing of its
//! answers ([`listen`]), what the gate and the host rule are shown of a
//! request ([`request`]) and what a refused caller is told ([`admit`]) are one
//! text here, so that what is mended for one listener is mended for both. It
//! has no routes and no body of its own.
//!
//! Provenance: written in this repository (packets XPORT-1, HARDEN-1 and
//! GATE); moved here from `om-server` on 2026-12-25 (packet EDGE-2). No
//! source file is carried from elsewhere.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod admit;
pub mod limits;
pub mod listen;
pub mod request;
