//! The harness's embedded short-term memory: a Qdrant Edge shard in process,
//! keyword search (BM25) only, every entry admitted by a receipt.
//!
//! Provenance: written in this repository (packet MEM-1, 2026-12-18) for the
//! R22 card `evidence/review/harness-r22.txt` (section 11: answer A-1, rulings
//! R-1 and R-2). The engine is the published crate `qdrant-edge` 0.9.0
//! (Apache-2.0, source `qdrant/qdrant`, `lib/edge`), used through its public
//! API only; no source of it is copied. No code is carried from another
//! repository.
//!
//! What this crate is. After a research step the run commits a summary here
//! ([`Memory::commit`]); later steps recall from it ([`Memory::recall`]). An
//! entry is a summary text plus its provenance: the digest of the receipt that
//! admitted it and the digests of the sources it summarizes. Nothing enters
//! without a receipt digest, and [`Memory::withdraw`] removes exactly the
//! entries one receipt admitted.
//!
//! Every commit and withdrawal is flushed and recorded in a ledger before it
//! returns, and [`open`] refuses a directory whose shard does not hold what the
//! ledger records (below). A directory of an earlier version has no ledger:
//! the open makes one from what it finds and [`Memory::migrated`] says so.
//!
//! What it is not. It is not the GlobalMind and gets no hyperbolic ranking
//! (rule 5 of ONE_MIND.md §3.5.1): ranking is BM25 and nothing else. It is
//! not the research library either; that is hosted (A-1). It holds no dense
//! vectors: there is no embedding model beside the served model (R-1).
//!
//! The `edge` feature. The engine sits behind the Cargo feature `edge`, off by
//! default, so the default workspace build does not compile it (R-2). With the
//! feature off the crate still compiles and [`open`] returns an error that
//! names the feature. There is no silent no-op: [`Memory`] has no value
//! without the feature, so nothing else can be called.
//!
//! JSON. The engine stores a point's payload as JSON. That is confined to the
//! storage edge of this crate (`store.rs`, feature `edge`); the public API is
//! typed structs and [`om_ir::digest::Digest32`], and no JSON type appears in
//! any public signature.
//!
//! Determinism, stated plainly (details at [`Memory::recall`]):
//! - The order of a recall is score (descending), then entry id (ascending).
//!   Two scores are tied only when the two `f32` are equal; the tie is broken
//!   by the id's bytes, and the search asks for more than `k` points when a tie
//!   runs across the `k`-th place so the cut is never the engine's choice.
//! - The answer digest covers the ordered (id, text digest) list and no score,
//!   because a score is an `f32` the engine computed. [`Hit::score`] is
//!   informational. The measured bit-stability of scores is in the tests.
//! - A search is not a replayable input. The harness keeps the answer digest
//!   in its receipt and replay never asks the shard (H-LIB-2).
//!
//! One process owns a shard directory: [`open`] locks the directory before it
//! reads anything in it, and a second open, in this process or in another, is
//! refused at once.
//!
//! Damage. The engine can panic on a damaged shard file. That becomes a refusal
//! that names the folder and the engine's words, and a [`Memory`] that has seen
//! one refuses every later call and is dropped without the engine, so the
//! process keeps the shard's lock until it ends. The engine can also drop or
//! change entries without a word when a file of it is damaged. The crate keeps
//! its own account for that: a ledger beside the identity record holds the
//! number of entries and the sum, modulo 2^256, of a digest of each entry's
//! content and stored search terms, and [`open`] and [`Memory::verify`] refuse a
//! shard that does not add up to it. So every entry is read at each open. The order of a write, which lets a stop at any point be
//! told from damage, is at the head of `store.rs`.
//!
//! Not covered: a damaged file on which the engine aborts the process (a failed
//! allocation), and the index files the engine writes only after
//! [`Memory::optimize`].

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

mod entry;
mod identity;
mod ledger;

#[cfg(feature = "edge")]
mod stop;
#[cfg(feature = "edge")]
mod store;

#[cfg(not(feature = "edge"))]
mod absent;

pub use entry::{Answer, Committed, Entry, EntryId, Hit, MAX_SOURCES, MAX_SUMMARY_BYTES};
pub use identity::{
    config_description, Identity, ENGINE_VERSION, IDENTITY_FILE, SCHEMA_VERSION, SHARD_DIR,
    TEXT_VECTOR,
};

pub use ledger::{LEDGER_FILE, NEXT_FILE};

#[cfg(feature = "edge")]
pub use store::{open, Memory};

#[cfg(not(feature = "edge"))]
pub use absent::{open, Memory};
