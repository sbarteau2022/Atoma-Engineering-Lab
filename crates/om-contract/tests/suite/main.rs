//! The records and the two judges, on records written by hand.
//!
//! Provenance: written in this repository for the crate audit, 2026-12-29;
//! no source carried.

mod bound;
mod fixtures;
mod handback;
mod text;

/// The two evidence files the bounds of these tests name.
fn evidence(p: &str) -> Option<Vec<u8>> {
    match p {
        "run.txt" => Some(fixtures::RUN.into()),
        "worlds.txt" => Some(fixtures::WORLDS.into()),
        _ => None,
    }
}
