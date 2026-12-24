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
//! - an address per atom (Lorentz H³ in Q32.31 × a T² phase), kept out of the
//!   atom's identity (rule 4: coordinates name, hashes authorize);
//! - payload bytes in content-addressed files ([`blob`]), never in the
//!   database;
//! - a local SurrealKV copy cloned from a canonical home and written behind to
//!   it, compared and checked bucket by bucket ([`bucket`], `sync`), refusing
//!   a bad bucket by name while the rest proceeds (rule 2), and starting from
//!   the local copy alone when the home is unreachable (rule 3);
//! - withdrawal by provenance (`withdraw`);
//! - an in-memory view ([`view`]) that every read goes to, with no store
//!   handle, so no read reaches the store (rule 1).
//!
//! What it is not. It does not rank (rule 5 is the DAG-4 address lookup,
//! R-050, which reads the view). It does not mint by itself: T-7 and the
//! distillation protocol call [`Mind::mint`].
//!
//! The `surreal` feature. The engine sits behind it, off by default, as
//! `om-memory` keeps Qdrant Edge behind `edge` (R-2): the default build holds
//! the records, the view and the payload files, and `Mind::open` refuses and
//! names the feature.

pub mod blob;
pub mod bucket;
mod canon;
pub mod command;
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

/// Makes a directory only this account can enter (0700): the mind and its
/// export hold what past runs said. A directory that is already there keeps
/// the mode it has.
#[cfg(feature = "surreal")]
fn own_dir(recursive: bool) -> std::fs::DirBuilder {
    use std::os::unix::fs::DirBuilderExt;
    let mut b = std::fs::DirBuilder::new();
    b.recursive(recursive).mode(0o700);
    b
}

pub use canon::sha256;
pub use record::{
    Address, Atom, AtomClass, BetaCounts, HyperPoint, Link, LinkKind, Record, Table, Trajectory,
    Withdrawal,
};
pub use view::{Loose, MindView};

#[cfg(feature = "surreal")]
pub use mind::{HomeState, Mind, MindConfig, MintAtom, OpenReport};

#[cfg(not(feature = "surreal"))]
pub use absent::{Mind, MindConfig, MintAtom, OpenReport};
