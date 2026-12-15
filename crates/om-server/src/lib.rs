//! Process edge of the One Mind engine (ONE_MIND.md §3.4.2).
//!
//! Provenance: written in this repository (2026-12-12, ONE_MIND.md §3.4.2).
//! The source engine had no HTTP front (its binary only idles), so this is
//! new code, not an intake. No source file is carried.
//!
//! One listener speaks HTTP/1.1 and cleartext HTTP/2 (prior knowledge), chosen
//! per connection from the client's first bytes. Generated tokens are streamed
//! as server-sent events.
//!
//! This crate is outside the model boundary (ONE_MIND.md §3.2): JSON is
//! allowed here and nowhere deeper. The engine is reached only through
//! [`EngineHandle`], a bounded channel of typed [`Submission`]s.
//!
//! What is not built is a hole, never a stub: with no engine linked every
//! generation request fails with `H-ENGINE-01`; the text routes tokenize and
//! render first and then fail the same way, or with `H-TOKENIZER-01` when the
//! process has no tokenizer loaded (see [`text`]). With an engine that runs a
//! model linked they answer text in the OpenAI shape, whole or streamed (the
//! private module `reply` holds the rules). No such engine can be linked from
//! the binary yet: that path is reached only through [`EngineHandle::channel`],
//! where the tests sit in the engine's place.
//!
//! The one engine that exists is the CPU reference executor, which loads no
//! weights. It is reachable only when the process is started with
//! `--engine reference`, through the scheduler driver, and every reply it
//! produces says what it is (see [`reference`]).

pub mod d2;
pub mod engine;
pub mod http;
pub mod ids;
pub mod intel;
pub mod reference;
mod reply;
mod sse;
pub mod text;

pub use engine::{
    EngineHandle, Event, Faults, FinishReason, GenerateRequest, ReferenceInfo, Submission,
    REFERENCE_HEADER, REFERENCE_LABEL,
};
pub use http::{serve, ServerConfig};
pub use text::{Prepared, TextEdge, TextRoute};
