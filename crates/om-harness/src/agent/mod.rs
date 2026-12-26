//! The agent loop of the harness (ONE_MIND.md section 3.6, "The agent loop";
//! contract `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`; hole
//! H-HARNESS-01, the half that says no executor was attached to the engine).
//!
//! Provenance: written in this repository (the agent loop, 2026-12-13,
//! ONE_MIND.md §3.6 and the §11 log), against the 110 rules of
//! `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` (packet P5-03, a read of
//! the loop of `sbarteau2022/PLE-Harness` at `8dc2ff0b39`). The rules are
//! carried as a contract; no code of that loop is carried.
//!
//! - [`run_loop`] is the state machine ([`run`]); [`replay_loop`] is the same
//!   machine over recorded ports ([`replay`]).
//! - [`ModelPort`], [`ToolPort`] and [`RunControl`] are what the loop is handed
//!   ([`ports`]), with the optional ports of [`LoopPorts`] and a store; the
//!   loop reads no clock. The model ports that reach a model are outside this
//!   crate (`om-harness-model`, `om-ple`).
//! - [`LoopReceipt`] and [`LoopLog`] are the chain the loop writes ([`log`]).
//!   The typed records and their canonical encodings are in
//!   `crate::ir::harness_loop`.
//!
//! The wording the model is shown for each refusal is in the private module `shown`; the
//! rules of the loop and what it deliberately does not do are on [`run`] and
//! [`replay`].
//!
//! # Not built here
//!
//! The context archive and recall (C60 to C70) are built as packet PH-1
//! (2026-12-15) for a plan that carries an [`crate::ir::harness_loop::ArchivePolicy`]:
//! the history is archived, unchanged, into the content-addressed store and
//! recalled by pointer, and a plan without a policy still stops at a share
//! of the window (outcome `ContextWindow`). Items a model asks to pin are
//! not built. The verifier after `finish` (C19, C41, packet PH-2) is built
//! for a plan that names one: `finish` is then a request, the verifier port
//! must pass before the run ends, a failure is shown to the model and the
//! loop continues within budget, and that failure is receipted as not
//! [`crate::ir::harness_loop::Disposition::Finished`]. A plan that names no
//! verifier keeps today's stop and today's receipt bytes. The nine campaign
//! judges are [`judges`]. The outer loop, stages and brigade (C85 to C99)
//! and skills (C105) are not in this module: `om-frontier` holds stage and
//! brigade cycles and skills, and `om-coord` the brigade coordinator. Nothing
//! in this module edits code (owner decision Q16).

pub mod code;
pub mod graph;
pub mod judges;
mod lean;
pub mod log;
pub mod ports;
pub mod replay;
pub mod resume;
pub mod run;
pub(crate) mod shown;
pub mod sitrep;
pub mod slice;
pub mod workspace;

pub use crate::digest::argv_digest;
pub use log::{
    header_bytes, ChainOrder, LoopLog, LoopReceipt, LOOP_LOG_MAGIC, LOOP_LOG_VERSION,
    MAX_ENTRY_BYTES,
};
pub use ports::{
    trigger_options, trigger_steps, BusPort, Dispatched, EnginePort, JournalPort, LibraryError,
    LibraryPort, LoopOption, LoopPorts, LoopVerdict, MemoryPort, ModelError, ModelPort, Reading,
    RegulatorPort, RunControl, ToolPort, TurnAnswer, TurnPort, VerifierPort, VerifyAnswer,
};
pub use replay::replay_loop;
pub use resume::{
    may_start_from, run_facts, run_loop_from, start_of_turn, Origin, TurnStart, FILE_FROM,
};
pub use run::{
    approach_digest, run_loop, run_loop_ports, run_loop_verified, FaultSite, LoopAbort, LoopFault,
    LoopRun,
};
pub use sitrep::{
    facts as sitrep_facts, facts_from_folder as sitrep_facts_from_folder,
    readback as sitrep_readback, render as sitrep_render, verify as sitrep_verify,
    verify_folder as sitrep_verify_folder, Rendered, Restated, RestatedAttempt, RestatedGate,
    RestatedGoal, SitrepFacts,
};
pub use workspace::{file_key, ListFault, Listing, WorkspaceFault, WorkspacePort};
