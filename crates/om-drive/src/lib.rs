//! `om-drive`: the scheduler driver.
//!
//! Provenance: written in this repository (2026-12-13, crate `om-drive` of
//! ONE_MIND.md §3.3). The source's driver (record IR-A-SCHED-01, §4.6) is
//! rebuilt, not carried; it answers the audit findings of
//! `evidence/intake/scheduler/AUDIT.txt`. No source file is carried.
//!
//! One loop runs the planning core ([`om_sched`]) against the CPU reference
//! engine ([`om_engine_sys`]) with the regulator ([`om_regulator`]) attached
//! at the scheduler's four decision points, and writes one set of receipts:
//! the scheduler's input log and decision log, the persistent core's step and
//! request log ([`om_core`]), and the regulator's log, bound by one
//! [`run::RunManifest`] that [`run::verify_run`] checks.
//!
//! # What this proves, and what it does not
//!
//! The executor behind the engine is the CPU **reference executor**: a
//! stand-in that proves the machinery (the ABI mapping, the logs, the replay,
//! the isolation of failures), not a model's numbers. Its tokens are the
//! reference executor's tokens for a small synthetic model. Nothing here says
//! how a trained model, a GPU executor or a real workload would behave, how
//! fast it would run, or what any regulator option would save. The timings
//! the driver records are of the reference executor on whatever CPU ran the
//! test.
//!
//! The regulator observes nothing about speculation here: the reference
//! engine plans and reports no drafts, so every observation is a `Skip` with
//! the typed reason `NoDrafts`, carrying no acceptance rate. Its decisions
//! are real, over the options the scheduler would accept (see [`policy`]).
//!
//! # Map
//!
//! - [`activation`]: [`activation::Activation`], what a served run ran under.
//! - [`config`]: [`config::DriveConfig`], [`config::EngineSpec`].
//! - [`driver`]: [`driver::Driver`], the synchronous loop.
//! - [`front`]: [`front::Service`], the thread front: std threads and bounded
//!   std channels, no runtime.
//! - [`map`]: the ABI mapping, field by field.
//! - [`memory`]: the working memory a run has needed, beside its reserve.
//! - [`policy`]: the regulated policy, and every decision point's options.
//! - [`record`]: how steps become `om_core` receipts. They are digested and
//!   appended on a thread of their own (`writer`), off the step's path.
//! - [`run`]: the run directory, the manifest, [`run::verify_run`].
//!
//! # Stated limits
//!
//! - **At most two steps in flight, often one.** Depth 2 (packet ASYNC-1,
//!   ONE_MIND.md §3.4.1.1) plans step N+1 while N runs only where N's result
//!   cannot change the plan, and is served only where some step may be
//!   planned ahead ([`served_depth`]): never for a model with recurrent
//!   layers, the typed prefix index or the draft lane, which run at depth 1.
//!   Ingress, planning, the engine wait and delivery share the one driver
//!   thread; only the record writer ([`record`]) runs on a thread of its own.
//! - **No async, no store.** Pages are never restored from a store; a prefix
//!   hit is read as context. A configuration with `persist` is refused at
//!   open: the persistence work the scheduler would ask for has nowhere to
//!   go. A step refused by the engine writes no core step receipt (the core
//!   log has no shape for it); the engine's text for it is kept in
//!   [`driver::Driver::failures`], at most [`MAX_FAILURES_KEPT`] of them.
//! - **Without a journal, logs are kept in memory and written at the end**
//!   ([`driver::Driver::finish`]); a crash before it loses the run. With one
//!   ([`driver::Driver::attach_journal`], [`front::SpawnOptions::journal`],
//!   packet WAL-1) each log's new frames and a chained checkpoint are
//!   appended to one journal file with one sync every N steps ([`journal`],
//!   revision 2); a run that dies keeps its record up to the last
//!   checkpoint, which [`verify_unclosed`] checks. Measured on the cloud
//!   CPU host (WAL-2): about 0.13 ms of the writer thread per checkpoint.
//! - **A chain without a key.** The heads detect edits relative to a manifest
//!   digest the caller holds; they do not authenticate a writer.
//! - **Measured values are not reproduced.** Engine timings are inputs to a
//!   replay (the scheduler's logged step result, the regulator's logged
//!   costs); a replay checks that everything else follows from them.

#![forbid(unsafe_code)]

pub mod activation;
pub mod config;
pub mod driver;
pub mod front;
pub mod journal;
pub mod lane;
pub mod ledger;
pub mod map;
pub mod memory;
mod pipeline;
pub mod policy;
pub mod recall_source;
pub mod record;
pub mod restore;
pub mod run;
pub mod width;
mod writer;

pub use activation::{Activation, ActivationEntry};
pub use config::{
    lane_regulator_policy, regulator_policy, unit_weights, DriveConfig, EngineSpec, Executor,
    LengthHistory, MlxSource, SchedPolicy, StepCost,
};
pub use driver::{
    DriveError, DriveStats, Driver, Ended, Outcome, ShutdownMode, StepKind, StepReport,
};
pub use front::{
    Service, ServiceHandle, ShutdownEnd, SpawnOptions, SubmitError, SubmitSpec, TokenStream,
};
pub use lane::{DraftLane, DraftLength, DraftSource, LaneTables, RecallLane};
pub use memory::{MemoryReport, MemorySeen, MemoryWatch, PlannedMemory};
pub use pipeline::{served_depth, ServedDepth, StepFailure, MAX_FAILURES_KEPT};
pub use run::{
    verify_run, verify_unclosed, RunHeads, RunManifest, RunRecord, Verified, VerifiedUnclosed,
};
