//! The GlobalMind's persistent embedded store (ONE_MIND.md §3.5.1, §3.5.4;
//! packet MIND-1; PH-4).
//!
//! Provenance: written in this repository (2026-12-22) on the owner's word:
//! "Build the embedded mind that's persistent and then I'll bring you what I
//! have for the distillation protocol". The engine is the published crate
//! `surrealdb` 4.1.2 with its pure-Rust SurrealKV store, the embedded copy the
//! owner chose on 2026-11-19. The source schemas (MetaHackathon
//! `hypermind-nested-kv/schema/0001..0003`) were read as reference; no source
//! file is carried, and no atom was found to import (the owner's store was on
//! a disk that is gone; every source gitignored it), so the mind starts empty.
//!
//! What it is:
//! - typed records with one canonical encoding each ([`record`]): atoms (W, H,
//!   X), typed links with a Beta belief, trajectories, withdrawals;
//! - an address per atom (a well coordinate of the root tile of §3.7.25's
//!   space, in the form the TIT experiments store it, crate `om-tile`; a
//!   Lorentz point of H³ in Q32.31; a T² phase), kept out of the atom's
//!   identity (rule 4: coordinates name, hashes authorize), and the rule
//!   that gives a minted atom its address from the quote or the turn it was
//!   read from ([`place`]);
//! - payload bytes in content-addressed files ([`blob`]), never in the
//!   database, and so never at a home: a home holds rows only;
//! - a local SurrealKV copy cloned from a canonical home and written behind to
//!   it, compared and checked bucket by bucket ([`bucket`], `sync`), refusing
//!   a bad bucket by name while the rest proceeds (rule 2), and starting from
//!   the local copy alone when the home is unreachable (rule 3);
//! - withdrawal by provenance (`withdraw`), which erases the payload files no
//!   other served atom names;
//! - an in-memory view ([`view`]) that every read goes to, with no store
//!   handle, so no read reaches the store (rule 1), and that finds placed
//!   atoms by their well, octave and cell.
//!
//! What it is not. It does not rank: ranking (rule 5, the DAG-4 address
//! lookup, R-050) is not in this crate, and no code reads the view to rank
//! yet. It does not mint by itself: a caller does, through `Mind::mint`. The
//! callers in this tree are `om-loop mind mint`, `om-loop mind enrol` and
//! a plain `om-loop` run with `--enrol-mind DIR` (at a verified close).
//!
//! The `surreal` feature. The engine sits behind it, off by default, as
//! `om-memory` keeps Qdrant Edge behind `edge` (R-2): the default build holds
//! the records, the view and the payload files, and `Mind::open` refuses and
//! names the feature.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod blob;
pub mod bucket;
mod canon;
pub mod command;
pub mod place;
pub mod record;
pub mod view;

#[cfg(feature = "surreal")]
mod mind;
#[cfg(feature = "surreal")]
pub mod store;
#[cfg(feature = "surreal")]
pub mod sync;
#[cfg(feature = "surreal")]
pub mod withdraw;

#[cfg(not(feature = "surreal"))]
mod absent;

pub use canon::sha256;
pub use om_tile as tile;
pub use record::{
    Address, Atom, AtomClass, BetaCounts, HyperPoint, Link, LinkKind, Record, Table, Trajectory,
    Withdrawal,
};
pub use view::{Loose, MindView};

#[cfg(feature = "surreal")]
pub use mind::{HomeState, Mind, MindConfig, MintAtom, OpenReport};

#[cfg(not(feature = "surreal"))]
pub use absent::{Mind, MindConfig, OpenReport};
