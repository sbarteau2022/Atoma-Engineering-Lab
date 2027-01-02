//! Process edge of the One Mind engine (ONE_MIND.md §3.4.2).
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.
//!
//! One listener speaks HTTP/1.1 and HTTP/2: in clear text, chosen per
//! connection from the client's first bytes, or, given a certificate, over
//! TLS 1.3 alone, chosen by ALPN (see [`tls`]). Generated tokens are streamed
//! as server-sent events.
//!
//! This crate is outside the model boundary (ONE_MIND.md §3.2): JSON is
//! allowed here and nowhere deeper. The HTTP edge reaches the engine only
//! through [`EngineHandle`], a bounded channel of typed [`Submission`]s.
//!
//! What is not built is a hole, never a stub: with no engine linked every
//! generation request fails with `H-ENGINE-01`; the text routes tokenize and
//! render first and then fail the same way, or with `H-TOKENIZER-01` when the
//! process has no tokenizer loaded (see [`text`]). With an engine that runs a
//! model linked they answer text in the OpenAI shape, whole or streamed (the
//! private module `reply` holds the rules).
//!
//! Two engines can be linked, both through the scheduler driver
//! ([`backend`]). `--engine mlx` runs real weights, only for a checkpoint with
//! a passing PR-MLX-3 row, in a build with the `mlx` feature (see [`mlx`]).
//! `--engine reference` is the CPU reference executor, which loads no weights,
//! and every reply it produces says what it is (see [`mod@reference`]).
//!
//! `om-server relay` links no engine: the chat route is forwarded to an API
//! model and every exchange is recorded and chained (see [`relay`]).
//!
//! With a gate configured, every route is behind one typed, recorded decision
//! about who is asking (see [`auth`] and, for the gate it shares with other
//! edges, [`om_gate`]). On every server a request sent to a name that is not
//! this machine's, or made by a web page, is refused before that (see
//! [`om_gate::origin`]).

pub mod atom_store;
pub mod auth;
pub mod backend;
pub mod d2;
pub mod draft_walk;
pub mod edge_log;
pub mod engine;
pub mod http;
pub mod ids;
mod intake;
pub mod intel;
pub mod mlx;
pub mod private;
mod record_file;
pub use record_file::{read_regular, MAX_RECORD_BYTES};
mod history;
pub mod reference;
pub mod relay;
pub mod relay_load;
pub mod relay_report;
mod reply;
mod sse;
pub mod tap;
pub mod text;
pub mod tls;
mod tools;
pub mod width_store;

pub use engine::{
    AttachFact, BackendInfo, EngineHandle, EngineKind, Event, Faults, FinishReason,
    GenerateRequest, Submission, REFERENCE_HEADER, REFERENCE_LABEL,
};
pub use http::{serve, ServerConfig};
pub use text::{Prepared, TextEdge, TextRoute};
