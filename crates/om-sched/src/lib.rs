//! `om-sched`: the request scheduler's planning core.
//!
//! Provenance: the planning core is carried from the source named below
//! (`sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc524`, record
//! IR-A-SCHED-01, ONE_MIND.md §4.6), function by function, as each function
//! states. The records, logs, refusals, replay and the policy interface are
//! written in this repository.
//!
//! A deterministic, synchronous state machine. Requests are submitted and
//! cancelled, time is a tick the caller passes in, the engine's results are
//! typed inputs, and the core answers each input with typed decisions and, on
//! request, one typed step plan. Every input and every decision is a record,
//! canonically encoded and chained into sealed receipts (the pattern of
//! `om-harness`, reusing `om_ir::digest::Digest32`), so a run is its input
//! log: [`replay::replay`] reproduces the decision log byte for byte.
//!
//! Source: the request scheduler of `sandbox/scheduler/src/rt/` at commit
//! e2ef7dc524. Each function says in its documentation which source function
//! and lines it carries, rebuilds or adds. The audit it answers is
//! `evidence/intake/scheduler/AUDIT.txt`.
//!
//! # Map
//!
//! - [`abi`]: the step plan and step result, field for field the ABI v3 of
//!   `native/rt/rt_abi.h`, and the plan builder and validator.
//! - [`machine`]: [`machine::SchedulerCore`] and [`machine::Session`].
//! - [`policy`]: the decision points as a trait, the source's rules as the
//!   default implementation, [`policy::FcfsLazyLru`], the reuse policy of
//!   packet SC-1, [`policy::FcfsReuse`], and the lane policy of packet
//!   SC-2, [`policy::FcfsLane`], and the challenger of PR-SCHED-4 (packet
//!   PB-1), [`policy::FcfsPrefixDepth`].
//! - [`record`], [`log`], [`mod@replay`]: the records, the chained logs, replay.
//! - [`refusal`]: every way the core says no, as data.
//! - [`determinism`], [`pages`]: the source's seed derivation and block hash.
//! - [`types`]: configuration, requests, finish reasons, counters.
//!
//! # Stated limits
//!
//! - **Four policies.** The decision points are a trait; the default is the
//!   source's rules (`fcfs-lazy-lru`, version 1, digest unchanged), and
//!   packet SC-1 adds `fcfs-reuse` (version 3: the lowest predicted reuse
//!   evicted, the lowest expected loss preempted with anti-thrash
//!   protection, a shrink before a preemption). Measured on the reference
//!   engine, P1 of the R22 report: 59 steps and 8 preemptions against the
//!   default's 74 and 24; H-SC-1 (at most 56 and 4) is not met
//!   (`om-drive/tests/sc1_reuse.rs`). Packet SC-2 adds `fcfs-lane`
//!   (bounded skip-ahead admission with class order and an overtake bound,
//!   a re-admission guard, class-first victims): P1 in 56 steps and 7
//!   preemptions, none preempted more than twice, so H-SC-1 is met on steps
//!   and on the worst victim and not on preemptions
//!   (`om-drive/tests/sc2_admission.rs`). Packet SC-2b (`fcfs-lane`
//!   version 2: class take order, admission preemption of background for
//!   interactive, the own-class victim cost check, whole-recompute
//!   re-admission): P1 in 49 steps and 5 preemptions, worst victim 2, still
//!   not met on preemptions; the mixed-lane interactive request's first
//!   token in 1 step, its stated bound of 3 met. Packet PB-1 adds
//!   `fcfs-prefix-depth`, PR-SCHED-4's challenger: `fcfs-reuse` with each
//!   eviction candidate's value multiplied by its prefix depth plus one.
//!   It is not a default and is unmeasured until PR-SCHED-4 is frozen and
//!   sat. The B4 and M6 flags
//!   of the source (calibrated budget, superpage, SRPT, prefix-hit order,
//!   weighted budget, session hazard, spill) are off by default there, have
//!   no caller, and rest on simulated evidence; they are not here. Stage OFF's
//!   spill to disk
//!   ([`types::SchedulerConfig::spill_snapshots`]) is this repository's own,
//!   not the source's.
//! - **Not the source's trie (audit F8).** The source's typed context trie
//!   grows without bound and depends on a fixed-point module (`cordic`) that
//!   is not in this repository. The default prefix index is the page chain;
//!   [`types::PrefixIndex::Dag`] adds an index of typed spans over `om-dag`,
//!   bounded by the page pool. Without spill the core's live state is bounded
//!   by the pool and the queue bound. With spill it also remembers every
//!   block on disk, which grows with the blocks spilled. The logs are the
//!   caller's to keep (the core keeps two 32-byte heads).
//! - **At most two steps in flight** ([`machine::MAX_IN_FLIGHT`], packet
//!   ASYNC-1). The second is planned ahead only where the first one's result
//!   cannot change it (see [`machine`]). No timing of the gain exists here.
//! - **No engine, no driver.** A scripted result is input data for a state
//!   machine; it is not evidence about any engine. The driver is `om-drive`
//!   and the engine binding is `om-engine-sys`.
//! - **Host placement is recorded, not honoured.** The policy may name a Host
//!   placement for an evicted block; the core has no host tier and records
//!   that the placement was dropped.
//! - **A chain without a key.** The receipts detect edits relative to a head
//!   the caller holds; they do not authenticate their writer.
//! - **Logs are in memory only through [`machine::Session`].** Persisting
//!   the log bytes is the caller's.

pub mod abi;
mod codec;
pub mod determinism;
pub mod log;
pub mod machine;
pub mod pages;
pub mod policy;
pub mod record;
pub mod refusal;
pub mod replay;
pub mod types;

pub use abi::{StepPlan, StepResult};
pub use log::{DecisionLog, DecisionReceipt, InputLog, InputReceipt};
pub use machine::{never_ahead, Applied, NoAhead, Output, SchedulerCore, Session};
pub use policy::{FcfsLane, FcfsLazyLru, FcfsPrefixDepth, FcfsReuse, Policy};
pub use record::{Decision, InputEvent};
pub use refusal::{Refusal, RefusalKind};
pub use replay::{replay, verify, Replayed};
pub use types::{Completion, FinishReason, PrefixIndex, Request, RequestSampling, SchedulerConfig};
