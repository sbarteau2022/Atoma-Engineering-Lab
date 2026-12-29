//! The process edge of the harness: MCP clients over stdio and
//! Streamable HTTP ([`http`]) for [`om_harness::ToolExecutor`].
//!
//! Provenance: written in this repository (the harness second batch,
//! 2026-12-13, ONE_MIND.md §3.6 and the §11 log). It answers the audit
//! `evidence/intake/harness/AUDIT-mcp-client.txt` of record IR-C-HAR-01
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`); no code of the source is carried.
//!
//! `om-harness` has no JSON and no protocol in it. This crate is the one
//! place a tool server's bytes become a typed answer, and it keeps the
//! harness's rule that nothing the other side says about a result is taken
//! for one.
//!
//! # Protocol revision
//!
//! Implemented: the **2025-11-25** revision of the Model Context Protocol
//! (base protocol: JSON-RPC 2.0 messages; stdio transport: newline-delimited,
//! no embedded newlines; lifecycle: `initialize` with version negotiation,
//! `notifications/initialized`; server feature: `tools/list` with pagination
//! and `tools/call`). The server may answer `initialize` with 2025-11-25 or
//! with 2025-06-18; any other version is a refusal, as the specification says
//! a client should disconnect from a version it does not support.
//!
//! There is a newer revision, **2026-07-28**, which drops `initialize` for a
//! stateless design. It is not implemented, because the harness brief asks
//! for the `initialize` handshake.
//!
//! How this was checked: the specification pages for these revisions were
//! fetched from the web during the build and read as summaries (not compared
//! byte for byte with the published text), and the behaviour is exercised
//! against the real test server in `examples/test_server.rs` (an example, never built as part of a
//! release and never shipped), which is written
//! from the same reading. A reading error would be in both. Run the client
//! against a third party's server before relying on it.
//!
//! # How the sealed executor stays meaningful
//!
//! `om_harness::Executor` is sealed so a receipt that says a call ran can
//! only come from code of that crate. This crate does not implement it. It
//! implements [`om_harness::ToolTransport`], whose methods can only return an
//! identity digest, a list of tool ids and one of four replies
//! ([`om_harness::TransportReply`]): the result bytes, the error bytes, a
//! timeout, or an output-bound overrun. It has no way to name an exit code, a
//! finish or a receipt. [`om_harness::ToolExecutor`] wraps it,
//! checks the byte bound, and the agent loop hashes the bytes itself. Nothing the server says about a digest is read.
//!
//! The example below is what an edge crate cannot do: implement the executor
//! trait itself (every method written out, so the only error left is that the
//! trait is sealed).
//!
//! ```compile_fail,E0277
//! use om_harness::{Execution, Executor, ExecutorKind};
//! use om_harness::ir::harness::{Budget, Command, Digest32};
//! use om_ir::OmError;
//!
//! struct Mine;
//!
//! impl Executor for Mine {
//!     fn identity(&self) -> Digest32 {
//!         Digest32([1; 32])
//!     }
//!     fn kind(&self) -> ExecutorKind {
//!         ExecutorKind::Tools
//!     }
//!     fn execute(&self, _: &Command, _: &Budget) -> Result<Execution, OmError> {
//!         unreachable!()
//!     }
//! }
//! ```
//!
//! # What the client enforces
//!
//! - **Pinned identity.** The program path is absolute and not a symlink, the
//!   file is hashed (SHA-256) before it is spawned and a mismatch is a
//!   refusal, the child gets a cleared environment plus exactly the pairs
//!   configured, three pipes for stdin, stdout and stderr, and the
//!   executor identity digest covers all of that (of a variable given by
//!   name, [`EnvFrom`], the names and not the value) plus the
//!   server's reported
//!   name and version, the protocol revision it chose and the digest of its
//!   `tools/list` results (scheme `om-harness-mcp-stdio-v1`).
//! - **Typed parsing.** Every line is a JSON-RPC 2.0 object. Responses must
//!   carry the integer id of the one outstanding request, exactly one of
//!   `result` and `error`, and no member the specification does not define.
//!   A missing, null, string or unknown id, both result and error, bytes after
//!   the JSON value, a line past `max_line_bytes`, a server-initiated request,
//!   a `notifications/tools/list_changed`, a second response, and end of
//!   output are refusals that name what was seen and the byte offset in the
//!   server's output.
//! - **Callable only if listed.** A tool is callable only if its name and the
//!   digest of the canonical form of its `inputSchema` appeared in
//!   `tools/list`, which is the grant's tool id.
//! - **Statuses are an allow-list.** A `result` object with a `content` array
//!   and `isError` absent or `false` is a returned call; `isError: true` or a
//!   JSON-RPC `error` is a failed call; anything else is a refusal.
//! - **Deadline and bound.** Each call has a deadline and an output bound
//!   from the capability; at the deadline the server is ended and the call is
//!   a timeout; the bound is enforced while reading.
//! - **Offered as declared.** [`tool_offer`] turns a listed tool into
//!   the offer the agent loop shows a model, from the subset of JSON Schema
//!   the loop's typed parameters state exactly; anything else is refused by
//!   name.
//! - **Request construction.** Requests are written by [`om_json::write_string`]
//!   and typed builders; tool arguments must already be one
//!   canonical compact JSON object, so the bytes
//!   sent are the bytes the plan holds and the receipt hashes.
//!
//! # JSON: hand-written, serde_json only to test it
//!
//! The reader and writer in the crate [`om_json`] are hand-written
//! because the harness needs the byte offsets and spans of values (to hash
//! exactly the bytes received) and a stricter reader than a general
//! deserializer (duplicate member names, trailing bytes). `serde_json` is a
//! dev-dependency only, used to check the hand-written reader differentially.
//!
//! # Stated limits
//!
//! - **No restart.** After any fault, timeout, output overrun or end of
//!   output the session is over and every later call is a refusal. The
//!   loop records each in a receipt. A caller that wants another try
//!   starts a new [`McpClient`], which has its own identity check.
//! - **Hash then spawn is not atomic.** The program file is hashed and then
//!   executed by path; a writer to that path in between wins. Only the final
//!   path component is checked for being a symlink.
//! - **The server ends with everything it started** ([`om_jail::tree`]): at a
//!   timeout, a fault and the client's end. Off Linux only its process group
//!   is ended. A harness that is itself killed takes the server with it and
//!   not what the server started; on Linux a signal to the harness's process
//!   group (Ctrl-C) no longer reaches them, the server being in a session of
//!   its own. An end that fails is in the refusal's text, except when the
//!   client is being dropped.
//! - **The starting thread must stay.** On Linux the server is killed when
//!   the thread that called [`McpClient::start`] exits.
//! - **Server-initiated requests are refused, not answered.** That includes
//!   `ping`; a server that pings gets its session ended.
//! - **A second response is seen when it is read.** Lines that arrive with
//!   the answer are checked at once; a line that arrives later is a refusal
//!   at the next call (unknown id) or at the next read.
//! - **Output bound.** The bound is on the `result` (or `error`) bytes, and
//!   reading is cut off at the bound plus 256 bytes of framing for all the
//!   bytes read in one call, whichever line they are in.
//! - **What a result means is not checked.** A server may return bytes
//!   without doing the work behind them. The identity says which program, which environment and which tool list answered.
//! - **stderr** is captured (first 4 KiB) for refusal text and is never
//!   part of a result.
//! - Unix only, like `om-harness`.
//!
//! # A turn source on the same server
//!
//! [`split`] shares one server between the tool executor and a turn
//! port ([`McpTurnPort`], an `om_harness::agent::TurnPort`) served by
//! one listed tool that is never offered to the model. `turns.rs` states the
//! contract of that tool's answers and the port's identity.

// The crate's math certificate (ONE_MIND.md 3.3.2): no float is computed with.
#![cfg_attr(not(test), deny(clippy::float_arithmetic))]

#[cfg(not(unix))]
compile_error!("om-harness-mcp spawns child processes by raw path and builds only on unix");

pub mod engineering;
pub mod http;
#[cfg(test)]
mod mutation;
mod offer;
mod rpc;
mod stdio;
mod turns;

pub use engineering::{verify_manifest_json, EngineeringVerifier};
pub use http::{check_url, HttpAnswer, HttpPost, McpHttpConfig, PostFault};
pub use offer::{arg_value, tool_offer};
pub use stdio::{
    cover, file_sha256, mcp_tool_id, EnvFrom, ListedTool, McpClient, McpConfig, PROTOCOL_ACCEPTED,
    PROTOCOL_REQUESTED, TOOLS_LIST_SCHEME,
};
pub use turns::{split, McpShared, McpTurnPort, TURNS_END};
