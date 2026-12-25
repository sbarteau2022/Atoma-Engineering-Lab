//! The app edge (packet EDGE, ONE_MIND.md §3.4.2.1).
//!
//! What is built (EDGE-6): the view types a front end reads, each with one
//! strict JSON form written and read here through `om-json`, the TypeScript
//! generated from them into `bindings/ares/view.ts` (G-BND-2), and the route
//! table the listener will serve; and a run's events log (EDGE-3), the file
//! the stream is read from, with what fills it from a closed run's record
//! and checks it against that record ([`record`], the command `om-ares
//! events`). What is not: the listener itself (EDGE-2,
//! 3, 5). It will stand behind the gate the server stands behind, the crate
//! `om-gate` (§8.4.55), with route classes of its own and no form without a
//! gate.
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24). No
//! source file is carried.

pub mod events;
pub mod record;
pub mod routes;
pub mod view;

pub use routes::{RouteClass, ROUTES};
pub use view::{View, ViewError};
