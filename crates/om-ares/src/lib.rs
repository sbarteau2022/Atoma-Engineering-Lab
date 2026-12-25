//! The app edge (packet EDGE, ONE_MIND.md §3.4.2.1).
//!
//! What is built (EDGE-6): the view types a front end reads, each with one
//! strict JSON form written and read here through `om-json`, the TypeScript
//! generated from them into `bindings/ares/view.ts` (G-BND-2), and the route
//! table the listener will serve; and a run's events log (EDGE-3), the file
//! the stream is read from, with what fills it from a closed run's record
//! and checks it against that record ([`record`], the command `om-ares
//! events`). What is not: the listener itself (EDGE-2,
//! 3, 5). It waits for the gate crate `om-gate`, which the security thread
//! cuts out of `om-server` after PR 220 merges (§3.4.2.1, agreed 2026-12-24),
//! so that the edge uses SEC-1's gate rather than a copy of it.
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24). No
//! source file is carried.

pub mod events;
pub mod record;
pub mod routes;
pub mod view;

pub use routes::{RouteClass, ROUTES};
pub use view::{View, ViewError};
