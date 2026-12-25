//! The app edge (packet EDGE, ONE_MIND.md §3.4.2.1).
//!
//! What is built: the view types a front end reads, each with one strict
//! JSON form written and read here through `om-json`, the TypeScript
//! generated from them into `bindings/ares/view.ts` (G-BND-2) and the route
//! table (EDGE-6); a run's events log (EDGE-3), with what fills it from a
//! closed run's record and checks it against that record ([`record`]);
//! the listener ([`serve`], EDGE-2), which shows the closed runs of one root
//! ([`root`], [`acts`]) behind the gate the server stands behind, the crate
//! `om-gate` (§8.4.55), with route classes of its own and no form without a
//! gate; the replay of one of those runs ([`replay`]), the start of one from the
//! plan library ([`start`], [`plans`]) and a person's acts on the seat of one
//! under way ([`seat`]), and the events of one while it goes on ([`live`],
//! all EDGE-5); and the page a person's browser is served ([`app`], EDGE-7).
//!
//! Provenance: written in this repository (packet EDGE-6, 2026-12-24). No
//! source file is carried.

pub mod acts;
pub mod app;
pub mod events;
pub mod live;
pub mod plans;
pub mod record;
pub mod replay;
pub mod root;
pub mod routes;
pub mod seat;
pub mod serve;
pub mod start;
pub mod view;

pub use routes::{RouteClass, ROUTES};
pub use view::{View, ViewError};

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    use sha2::Digest as _;
    let mut h = sha2::Sha256::new();
    parts.iter().for_each(|p| h.update(p));
    h.finalize().into()
}
