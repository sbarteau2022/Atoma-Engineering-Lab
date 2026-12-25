//! Skills pinned by digest and the frontier loop (packet PH-3, ONE_MIND.md
//! §8.4.8; contract rules C85 to C99 and C105).
//!
//! Provenance: written in this repository. The PLE-Harness frontier
//! (`frontier/pipeline.py`, `core.py`, `loop.py`, `skills.py` @ `8dc2ff0b39`,
//! sandbox copy `sandbox/ple-harness/frontier/`) was read through the 110-rule
//! contract `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`; no code is
//! carried.
//!
//! - [`skills`]: a skill is text pinned by the SHA-256 of its body when a goal
//!   opens; a changed body is refused afterwards.
//! - [`frontier::run`]: research, audit, design, preregistration, each waiting
//!   for the owner; the preregistration pinned by digest; a gate baseline with
//!   noise; brigade cycles of up to four orders, each in an isolated copy
//!   under a pinned contract, judged by its gates and a fail-closed reviewer,
//!   merged, and rolled back on regression; strikes and redesign; token and
//!   time budgets; a typed BLOCKED close with the decision needed.
//! - [`log`]: the only state, a chained log in `<target>/frontier-loop/`;
//!   [`views`] writes GOAL.md and LOG.md from it.
//! - [`gates`]: gates run through `om-harness`'s process executor.
//! - [`entry`]: which closed agent runs may open a goal.
//!
//! # Stated limits
//!
//! - **No seat is attached.** Stage workers, the orchestrator, order workers,
//!   the reviewer and the redesigner are ports ([`frontier::FrontierPorts`]).
//!   No model-backed port exists; ONE_MIND.md records that under hole
//!   `H-HARNESS-01`. The tests drive the loop with a protocol peer of their
//!   own and give approvals by test.
//! - **No command runs the loop.** `om-loop` calls [`entry_reason`] alone.
//! - **The chain is a hash chain**, as in `om-harness`: it detects an edit, a
//!   truncation or a reordering relative to the head the caller holds.
//! - **Not built:** the mind (minting atoms of kept orders, PH-4), a research
//!   library, parallel orders (orders run one at a time; C92's `parallel` is
//!   1), and the A-6 self-improvement arm that will reuse this gate form.
//!   Q16 holds: nothing here edits the harness's own code; an order edits only
//!   its target's preregistered paths.

#![forbid(unsafe_code)]

mod codec;
pub mod entry;
pub mod frontier;
pub mod gates;
pub mod log;
pub mod skills;
pub mod tree;
pub mod types;
pub mod views;

pub use entry::entry_reason;
pub use frontier::{
    loop_dir, run, FrontierPorts, GoalSpec, OrderRequest, PlanAnswer, PlanRequest, Progress,
    ReviewRequest, ReviewVerdict, RunEnd, StageAnswer, StageRequest, WorkAnswer, CONTRACT_FILE,
};
pub use gates::{GateRunner, ProcessGates};
pub use log::{decode_frames, Blobs, Entry, FrontierLog};
pub use skills::SkillSet;
pub use types::*;
