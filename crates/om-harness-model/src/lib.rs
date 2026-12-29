//! The model edge of the harness: the one real [`om_harness::ModelPort`].
//!
//! Provenance: written in this repository (the model edge, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the contract
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03). No source
//! file is carried.
//!
//! `om-ir` and `om-harness` have no JSON and no network in them. This crate
//! is where an OpenAI-compatible `/v1/chat/completions` endpoint's bytes
//! become a typed [`om_harness::ir::harness_loop::ModelReply`] (or a typed failure),
//! and where a typed request becomes bytes. Strict hand-written JSON (the
//! reader and writer of `om-harness-mcp`), no retries here (the loop retries,
//! by policy, contract C54), a wall budget on every call.
//!
//! - [`http`]: a small blocking HTTP/1.1 client over `std::net::TcpStream`.
//!   No HTTP client crate is in the workspace's lock file and none was added,
//!   so it is written here; plain `http` only, no TLS (stated limits there).
//! - [`wire`]: the request writer, the reply reader and the status-code
//!   mapping, with their rules stated in the module docs.
//! - [`port`]: [`HttpModelPort`], which ties them together and keeps every
//!   exchange byte for byte for the recorder.
//! - [`campaign`]: the campaign receipt of one closed run, projected from
//!   its record, and the judges `om-loop --judge` asks of it.
//! - [`clock`]: [`WallClock`], the clock and file-based cancel flag of a real
//!   run.
//! - [`aggregate`]: the report of every closed run and dispatch, compiled
//!   by `om-report` at close with no one asking (packet AGG-1).
//! - [`enrol`]: `om-loop mind enrol`, text atoms from one finished, replayed
//!   and verified run (packet DIST-4).
//! - [`papers`]: `om-loop --papers`, the pinned paper library of a run and its
//!   calls `paper` and `cite` (packet CITE-1).
//! - [`memory`]: [`ShardMemory`], the memory port over `om-memory`'s
//!   embedded shard, behind this crate's feature `edge` (packet LOOP-2).
//! - [`steps`]: the files of a run as they stood before each model call
//!   (packet STEP); [`step_command`] opens a finished run at a turn.
//! - [`turns_file`]: the file of user turns `om-loop --turns` reads (packet
//!   HAR-TURN), in a stated text format.
//!
//! The crate's program is the harness command `om-loop`: it runs a task
//! against a served chat route and writes the transcript and the loop log.
//! `om-protocol-peer` is an example the tests build, never shipped: it speaks
//! the protocol with chosen faults, so the client is tested against a real
//! peer without a model. The peer is a protocol conformance fixture and its
//! output is never a model's answer.
//!
//! # Stated limits
//!
//! - **Run against one real endpoint:** `om-server` with Qwen3.5-0.8B (4 bit)
//!   on an M1 (2026-12-17, `evidence/m1/harness/`, replayed by
//!   `tests/suite/recorded_runs.rs`). Not against llama.cpp, vLLM, Ollama or a
//!   hosted API. The `#[ignore]`d tests in `tests/suite/real_endpoint.rs` and
//!   the recorder are how that is done.
//! - No TLS, no redirects, no proxies, no keep-alive (see [`http`]).
//! - A reply is asked for whole, or as a stream under `--tap` ([`stream`]).
//!   A server that streams although it was asked for a whole reply answers
//!   with a content type the port refuses.
//! - The reply reader accepts the documented OpenAI shape and is lenient in
//!   one place (an absent `content` is null); everything else it does not
//!   know is ignored, and everything it needs and cannot read is a typed
//!   `Malformed`.

pub mod acp;
pub mod aggregate;
pub mod arms;
pub mod call_command;
pub mod campaign;
pub mod clock;
pub mod code_command;
pub mod context_command;
pub mod coord_run;
pub mod coord_sources;
pub mod dispatch;
pub mod enrol;
pub mod gate;
pub mod govern;
pub mod handback;
pub mod http;
pub mod journal;
pub mod kit;
pub mod kit_pack;
pub mod kit_trial;
pub mod mcp_http;
pub mod memory;
pub mod meter;
pub mod papers;
pub mod past_runs;
pub mod port;
pub mod record_lines;
pub mod regulate;
pub mod shell;
pub mod slice_command;
pub mod slice_plan;
pub mod step_command;
pub mod steps;
pub mod stream;
pub mod task_set;
pub mod tree;
pub mod turns_file;
pub mod wire;
pub mod work_core;
pub mod work_recall;
pub mod work_run;
pub mod work_tool;
pub mod workspace;

pub use clock::WallClock;
pub use memory::{shard_memory_identity, ShardMemory, SHARD_MEMORY_SCHEME};
pub use port::{
    run_lane, window_from_models, Exchange, ExchangeOutcome, HttpConfig, HttpModelPort, NoWindow,
    WindowSource, HTTP_MODEL_SCHEME, MAX_REPLY_BODY, REQUEST_ID_HEADER,
};
pub use workspace::DirWorkspace;
