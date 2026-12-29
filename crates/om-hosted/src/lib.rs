//! The hosted edge of the harness: the hosted research library and the
//! telemetry export. (The model client and the MCP HTTP transport, which also
//! send off the machine, are in `om-harness-model` and `om-harness-mcp`.)
//!
//! Provenance: written in this repository (2026-12-20) for packets LIB-H and
//! OBS-3 of the R22 card `evidence/review/harness-r22.txt` (sections 4.2, 7,
//! 11 and 14a). No source file is carried.
//!
//! The owner's split (section 11, A-1): a hosted Qdrant holds the research
//! library and is queried first; the embedded Qdrant Edge shard (`om-memory`)
//! is the short-term memory a summary is committed to. Telemetry's store of
//! record is the SQLite projection (`om-telemetry`); the hosted copy is fed
//! from it, never the reverse. No hosted endpoint exists today (the owner's
//! earlier ones were on a machine he no longer has), so nothing here names
//! a host: every call goes where a command's flags say. `om-loop` sends
//! nothing to either unless `om-loop library` or `om-loop export` is run, or
//! a run is given `--library` (with `--library-collection`), which lets the
//! model query the library.
//!
//! - [`endpoint`]: the TLS rule (https, or plain http to loopback only) and
//!   the key, read from a variable whose name a flag gives, never shown.
//! - [`http`]: a blocking HTTP/1.1 client, TLS by rustls behind the feature
//!   `tls` (off by default, as `om-server`'s `upstream-tls`).
//! - [`http1`]: the one HTTP/1.1 response reader of the harness's edges
//!   (this crate's client, `om-harness-model`'s model client and `om-ple`'s
//!   egress).
//! - [`entry`]: what may be written to the library (public-source research
//!   with source, date read and pull receipt) and how a point read back is
//!   checked.
//! - [`library`]: the Qdrant REST client (BM25 on the server).
//! - [`port`]: the library behind the loop's library port (packet LIB-PORT):
//!   the model's `library_query` tool, read-only.
//! - [`pull`]: the read path's record by digest, and the entries the
//!   short-term memory's commit takes.
//! - [`queue`]: the write path's chained queue in the run folder.
//! - [`otlp`]: the export's allow-list ([`otlp::EXPORTED`]) and its OTLP/HTTP
//!   JSON encoding with GenAI names.
//! - [`export`]: the export from the store to an endpoint, by cursor.
//! - [`command`]: `om-loop library` and `om-loop export`.
//!
//! # The model boundary
//!
//! This crate is at the edge (ONE_MIND.md §3.2): JSON is written and read
//! here only, with the strict reader and writer of `om-json`, and it is
//! the HTTP wire to Qdrant and to an OTLP endpoint. Nothing JSON crosses into
//! `om-ir`: an answer becomes typed [`entry::LibraryHit`]s, a canonical
//! binary pull record and `om_memory::Entry` values.

#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

pub mod command;
pub mod endpoint;
pub mod entry;
pub mod export;
pub mod http;
pub mod http1;
pub mod library;
pub mod otlp;
mod own;
pub mod port;
pub mod pull;
pub mod queue;
