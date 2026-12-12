//! Process edge of the One Mind engine (ONE_MIND.md §3.4.2).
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
//! generation request fails with `H-ENGINE-01`, and the text routes fail with
//! `H-TOKENIZER-01`.

pub mod engine;
pub mod http;
pub mod intel;
mod sse;

pub use engine::{EngineHandle, Event, FinishReason, GenerateRequest, Submission};
pub use http::{serve, ServerConfig};
