//! The coordinator side of an active brigade coordinator (packet COORD-2,
//! card `evidence/review/coord-r22.txt` sections 3.1, 3.4, 3.5 and 5).
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt. No source file is carried. Prior art read
//! for the card (its section 2): the OpenHands agent SDK's stuck detector and
//! Magentic-One's progress ledger; no code of either is carried.
//!
//! - [`monitor`]: the soft signals (repeated call, failing calls, spend
//!   without movement) read deterministically from a subagent's chain
//!   prefix, and the grace that turns an ignored nudge into an order. The
//!   [`monitor::InboxView`] trait is the hook for packet COORD-1's `Inbox`
//!   entries.
//! - [`log`]: the coordinator's own sealed chain (`om-coord-log` v1) of
//!   `om_ir::harness_loop::bus::CoordEntryBody` entries.
//! - [`answer`]: the rule answerer (default) and the model answerer (opt-in).
//! - [`coordinator`]: [`Coordinator`] (open, step, take, pump, close), the
//!   [`CoordinatorBus`] it talks through, and [`replay_coordinator`].
//! - [`membus`]: [`MemBus`], the in-process bus: a [`MemEndpoint`] per
//!   agent implements the loop's `BusPort`; the bus itself is the
//!   coordinator's side.
//!
//! The policy and the messages are `om_ir::harness_loop::bus`
//! (`CoordinatorPolicy`, `BusMessage`).
//!
//! # Stated limits
//!
//! - **Taken-in facts need COORD-1.** Until a view over COORD-1's `Inbox`
//!   entries is given, [`monitor::NoInbox`] is the only view this build
//!   ships: nudges are sent, never known to be read, and never become
//!   orders.
//! - **Not built here:** the spool bus and the tap of `om-loop` processes
//!   (packet COORD-3), drift (card section 6), thresholds learned from
//!   history, answers that grant tools, a slice or budget.

pub mod answer;
pub mod coordinator;
pub mod log;
pub mod membus;
pub mod monitor;

pub use answer::ModelAnswerer;
pub use coordinator::{
    replay_coordinator, tap_frame, Closed, Coordinator, CoordinatorBus, Pumped, Replayed,
};
pub use log::{CoordLog, CoordReceipt, COORD_LOG_MAGIC, COORD_LOG_VERSION};
pub use membus::{MemBus, MemEndpoint};
pub use monitor::{InboxView, NoInbox};
