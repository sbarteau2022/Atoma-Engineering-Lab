//! The agentic harness core: the agent loop, its chained receipts and its
//! replay (ONE_MIND.md §3.6 and §8.4).
//!
//! - [`agent`] is the agent loop: a state machine over a model port, a tool
//!   port and a run control. [`run_loop`] runs a
//!   [`ir::harness_loop::LoopPlan`] and mints a [`LoopReceipt`] for every
//!   entry of its [`LoopLog`]; [`replay_loop`] re-derives a log from the plan
//!   and the store (gate G-HAR-2);
//! - [`Engine`] holds the executors a program attached and serves the loop
//!   as its [`ToolPort`] through [`EnginePort`];
//! - [`ProcessExecutor`] spawns a command's program, enforces the wall budget
//!   by killing it, and reads stdout; [`ToolExecutor`] makes tool calls over
//!   a [`ToolTransport`] an edge crate supplies, behind the loop's
//!   capability gate;
//! - [`DirStore`] keeps output bytes under their SHA-256;
//! - [`trace`] writes and checks the trace file of a run;
//! - [`engineering`] is the engineering-manifest checker;
//! - `crate::ir` is the plain data of all of this and its canonical bytes.
//!
//! Provenance: ours. The research-grade harness
//! (`sandbox/harness/research-grade-harness`, audit
//! `evidence/intake/harness/AUDIT.txt`) did not meet G-HAR-1 or G-HAR-2; no
//! code was carried over.
//!
//! # Stated limits
//!
//! - **No secret key.** The receipt chain is a hash chain, not a signature.
//!   Whoever can rewrite both the log and the head digest the caller compares
//!   it with can forge a consistent log. The chain detects an edit, a
//!   truncation or a reordering relative to the head the caller holds, and
//!   replay finds a consistent forgery whose entries the plan and the store
//!   do not derive. Nothing in this crate claims more.
//! - **A finish is a claim unless a verifier passed it.** Without a verifier
//!   a finish carries `pass: None`. With one, `pass` names the bytes the
//!   verifier gave, and a pass is worth what that verifier checks.
//! - **stderr is discarded** by [`ProcessExecutor`].
//! - **Capabilities bound tool calls, not process commands.** A process
//!   tool's program, limits and call count are in the plan's bytes and it
//!   needs no grant; a tool call needs a grant in the plan's capability set,
//!   whose bounds (calls, wall time, output bytes) are enforced and counted
//!   in the chain.
//! - **An intent proves an attempt, not its result,** and it is in memory
//!   only unless a caller writes it: under a coordination policy the bus is
//!   handed every entry as it is minted, the intent before its call is made.
//!   A bus that fails to take one stops the run at its next read, not before
//!   that call.
//! - **Tool results are bytes the transport received.** The loop hashes them;
//!   that the work behind them was done is not checked; see [`tool`].
//! - **A killed command's grandchildren** are killed only by a supervised
//!   executor ([`ProcessExecutor::supervised`]); see [`executor`].
//! - **Receipts live in memory until written.** A failure of the store ends
//!   the run with an error. [`LoopLog::write_new`] syncs the file but not its
//!   directory, and nothing here claims crash durability.
//! - **No command is run again.** Replay reads recorded results from the
//!   store; it does not ask whether a command would give them again.
//! - **Unix only.** Programs and arguments are raw bytes handed to
//!   `std::process::Command`.
//! - **Elsewhere:** the model port and the command line are the edge crate
//!   `om-harness-model`; the MCP transports (stdio and Streamable HTTP) and
//!   the `engineering_verify` tool are the edge crate `om-harness-mcp`.
//!
//! # Stated decision: no FlatBuffers yet
//!
//! ONE_MIND.md §3.2 says persisted data is FlatBuffers. The workspace has no
//! FlatBuffers toolchain yet, so the canonical byte encodings specified in
//! `crate::ir` and in [`agent`] are the persisted form until it does. They are
//! hand-written, versioned and refuse anything malformed with its offset, so
//! a later schema can be checked against them.
//!
//! # G-HAR-1, in one place
//!
//! "With no live executor no PASS receipt can be minted." With no executor
//! attached the loop's gate refuses every call that needs one
//! (`Disposition::Gated`) and no `Ran` entry exists. Calls the loop answers
//! itself (notes and recalls, for example) need no executor. A finish is a claim (`pass: None`) unless a verifier
//! the plan names passed it. A [`LoopReceipt`] has no public constructor and
//! private fields, and a [`LoopLog`] cannot be edited: the `compile_fail`
//! examples on both show it. The one door left is
//! [`LoopLog::decode_verified`], which hands back entries that were minted
//! elsewhere, and only if their chain ends in the head the caller holds. The
//! tests are in `tests/suite/agent_gate.rs`.

#[cfg(not(unix))]
compile_error!("om-harness hands raw byte paths to the operating system and builds only on unix");

pub mod agent;
pub mod digest;
pub mod engine;
pub mod engineering;
pub mod executor;
mod files;
pub mod ir;
pub mod store;
pub mod tool;
pub mod trace;

pub(crate) mod sealed {
    /// Keeps [`crate::Executor`] and [`crate::DeliverableStore`] to the
    /// implementations in this crate.
    pub trait Sealed {}
}

pub use agent::{
    approach_digest, may_start_from, replay_loop, run_facts, run_loop, run_loop_from,
    run_loop_ports, run_loop_verified, start_of_turn, Dispatched, EnginePort, FaultSite,
    JournalPort, LoopAbort, LoopFault, LoopLog, LoopPorts, LoopReceipt, LoopRun, MemoryPort,
    ModelError, ModelPort, Origin, Reading, RunControl, ToolPort, TurnStart, VerifierPort,
    VerifyAnswer, FILE_FROM, LOOP_LOG_MAGIC, LOOP_LOG_VERSION,
};
pub use agent::{file_key, ListFault, Listing, WorkspaceFault, WorkspacePort};
pub use digest::{argv_digest, sha256};
pub use engine::Engine;
pub use executor::{
    check_label, CallLimits, Execution, Executor, ExecutorKind, ProcessConfig, ProcessExecutor,
    MAX_OUTPUT_LIMIT, PROCESS_EXECUTOR_JAIL_SCHEME, PROCESS_EXECUTOR_LABEL_SCHEME,
    PROCESS_EXECUTOR_SCHEME, PROCESS_EXECUTOR_TREE_SCHEME,
};
pub use om_jail::{self as jail, Jail};
pub use om_private::open_to_read;
#[cfg(feature = "test-seam")]
pub use store::GatedStore;
pub use store::{DeliverableStore, DirStore, ReplayStore};
pub use tool::{
    args_digest, tool_id, ToolExecutor, ToolTransport, TransportReply, TOOL_EXECUTOR_SCHEME,
    TOOL_NAME_SCHEME, TOOL_SCHEMA_SCHEME,
};
