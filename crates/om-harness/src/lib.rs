//! The agentic harness core: a fail-closed engine over typed plans, chained
//! receipts, and replay (ONE_MIND.md §3.6; packets P5-04 and P5-05).
//!
//! The data (plans, packets, judges, receipt bodies) and its canonical
//! encoding are in `crate::ir::harness`. This crate hashes them, runs them and
//! checks them:
//!
//! - [`Engine`] runs a plan with an [`Executor`] and mints [`Receipt`]s, or
//!   runs it with none and mints Escalate receipts only (gate G-HAR-1);
//! - [`ReceiptLog`] chains receipts and verifies a log against a head digest
//!   the caller holds;
//! - [`ProcessExecutor`] runs a process packet: it spawns the packet's
//!   program, enforces the wall budget by killing it, and reads stdout;
//!   [`ToolExecutor`] makes tool calls over a [`ToolTransport`] an edge crate
//!   supplies, behind the capability gate in [`Engine`];
//! - [`DirStore`] keeps output bytes under their SHA-256;
//! - [`replay`] and [`re_execute`] check a log against the plan and the store
//!   (gate G-HAR-2);
//! - [`agent`] is the agent loop: a state machine over a model port, a tool
//!   port and a run control, with its own chained receipts and replay.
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
//!   nothing more. Nothing in this crate claims more.
//! - **A Pass says what was checked, not that a command produced it.** A Pass
//!   receipt from the engine means an executor of this crate ran the command
//!   and the judges accepted the output. A carried packet (resume) means a log
//!   that matches the caller's head holds a Pass whose stored output the
//!   plan's judges accept now.
//! - **Judges decide only what they are given:** exit code and stdout bytes.
//!   stderr is discarded by [`ProcessExecutor`].
//! - **One action per packet.** A packet's tool-call budget is part of the
//!   plan digest and is checked to be at least 1; a packet is one process
//!   command or one tool call, and its receipt records `tool_calls_used`
//!   (exactly one for a packet that reached an executor, zero otherwise).
//! - **Capabilities bound tool calls, not process commands.** A process
//!   packet's command is pinned by the plan's bytes and needs no grant; a tool
//!   packet needs a grant in the plan's capability set, whose bounds (calls,
//!   wall time, output bytes) are enforced and counted from the chain's
//!   attempt records. The gate refuses with a receipt (kind recorded as a tag,
//!   the text is in the run report, not in the chain).
//! - **A write-ahead record proves an attempt, not its result.** With an
//!   [`AuditFile`] the attempt record is on disk (synced) before the call is
//!   made; without one it is in memory only. An attempt with no receipt after
//!   it is evidence of a crash or kill (`ReplayReport::interrupted`), not of
//!   what the other side did.
//! - **Tool results are bytes the transport received.** The engine hashes and
//!   judges them. A transport that returns canned bytes satisfies a judge that
//!   looks for those bytes; see [`tool`].
//! - **A killed command's grandchildren are not killed** (no process-group
//!   control; see [`executor`]).
//! - **Receipts live in memory until written**, unless the run is audited
//!   ([`Engine::run_audited`]), which appends every attempt and receipt to an
//!   [`AuditFile`] as it goes. A failure of the store or of the audit file
//!   aborts the run with an error and does not return the entries minted so
//!   far (an audit file keeps them). The log writer syncs the file but
//!   not its directory, and nothing here claims crash durability.
//! - **Unix only.** Programs and arguments are raw bytes handed to
//!   `std::process::Command`.
//! - **Not built:** lanes, missions, a capability registry beyond the plan's
//!   own set, self-improvement, and a command line. The context archive is
//!   packet PH-1 and the finish verifier is packet PH-2, both on [`agent`]
//!   (stated limits there). The one model port is the edge crate
//!   `om-harness-model`; the MCP stdio transport, and the `engineering_verify`
//!   tool, are the edge crate `om-harness-mcp`.
//!
//! # Stated decision: no FlatBuffers yet
//!
//! ONE_MIND.md §3.2 says persisted data is FlatBuffers. The workspace has no
//! FlatBuffers toolchain yet, so the canonical byte encoding specified in
//! `crate::ir::harness` and in [`receipt`] is the persisted form until it does.
//! It is hand-written, versioned and refuses anything malformed with its
//! offset, so a later schema can be checked against it.
//!
//! # G-HAR-1, in one place
//!
//! "With no live executor no PASS receipt can be minted." A [`Receipt`] has no
//! public constructor and private fields; the only function that makes one
//! from a body is private to the crate and its only caller is the engine; the
//! engine without an executor builds every body with `Termination::NotRun`,
//! for which [`outcome_of`] answers Escalate for any verdicts. The
//! `compile_fail` examples on [`Receipt`] and [`ReceiptLog`] show that
//! outside code cannot build or edit one. The one door left is
//! [`ReceiptLog::decode_verified`], which hands back receipts that were
//! minted elsewhere, and only if their chain ends in the head the caller
//! holds.

#[cfg(not(unix))]
compile_error!("om-harness hands raw byte paths to the operating system and builds only on unix");

pub mod agent;
pub mod digest;
pub mod engine;
pub mod engineering;
pub mod executor;
pub mod ir;
pub mod judge;
pub mod receipt;
pub mod replay;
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
    run_loop_ports, run_loop_verified, start_of_turn, Dispatched, EnginePort, FaultSite, LoopAbort,
    LoopFault, LoopLog, LoopPorts, LoopReceipt, LoopRun, MemoryPort, ModelError, ModelPort, Origin,
    Reading, RunControl, ToolPort, TurnStart, VerifierPort, VerifyAnswer, FILE_FROM,
    LOOP_LOG_MAGIC, LOOP_LOG_VERSION,
};
pub use agent::{file_key, ListFault, Listing, WorkspaceFault, WorkspacePort};
pub use digest::{
    argv_digest, empty_output_digest, judge_digest, plan_digest, sha256, JUDGE_DIGEST_SCHEME,
};
pub use engine::{Engine, Escalation, NotCarried, PacketReport, RunReport};
pub use executor::{
    check_label, CallLimits, Execution, Executor, ExecutorKind, ProcessConfig, ProcessExecutor,
    MAX_OUTPUT_LIMIT, PROCESS_EXECUTOR_JAIL_SCHEME, PROCESS_EXECUTOR_JAIL_V2_SCHEME,
    PROCESS_EXECUTOR_LABEL_SCHEME, PROCESS_EXECUTOR_SCHEME, PROCESS_EXECUTOR_TREE_SCHEME,
};
pub use judge::{evaluate, outcome_of};
pub use om_jail::{self as jail, Jail};
pub use receipt::{
    Attempt, AuditFile, Entry, Receipt, ReceiptLog, LOG_MAGIC, LOG_VERSION, MAX_BODY_BYTES,
};
pub use replay::{
    re_execute, replay, ChainDifference, ChainMismatch, Difference, Mismatch, ReExecution,
    ReExecutionReport, ReplayReport,
};
#[cfg(feature = "test-seam")]
pub use store::GatedStore;
pub use store::{DeliverableStore, DirStore, ReplayStore};
pub use tool::{
    args_digest, tool_id, ToolExecutor, ToolTransport, TransportReply, TOOL_EXECUTOR_SCHEME,
    TOOL_NAME_SCHEME, TOOL_SCHEMA_SCHEME,
};
