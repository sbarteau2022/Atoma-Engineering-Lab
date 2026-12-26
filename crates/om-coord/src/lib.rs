//! The coordinator side of an active brigade coordinator (packet COORD-2,
//! card `evidence/review/coord-r22.txt` sections 3.1, 3.4, 3.5 and 5).
//!
//! Provenance: written in this repository 2026-12-22, packet COORD-2, from
//! evidence/review/coord-r22.txt. No source file is carried. Prior art read
//! for the card (its section 2): the OpenHands agent SDK's stuck detector and
//! Magentic-One's progress ledger; no code of either is carried.
//! A crate of its own since 2026-12-24: until then the module `coord` of
//! `om-harness` (ONE_MIND.md §3.3.1). The shipped code is unchanged but for
//! the replay store, which is `om_harness::store::ReplayStore` now because
//! the store trait is sealed there. The unit tests build their chains and
//! their crash store through what `om-harness` gives a crate outside it.
//! The mutants of the COORD-2 audit (`evidence/review/coord-audit.txt`) are
//! run against `cargo test -p om-coord --lib` now.
//!
//! - [`monitor`]: the soft signals (repeated call, failing calls, spend
//!   without movement) read deterministically from a subagent's chain
//!   prefix, and the grace that turns an ignored nudge into an order. A
//!   message is known taken in from the chain's own `Inbox` entries
//!   (packet COORD-3).
//! - [`log`]: the coordinator's own sealed chain (`om-coord-log` v1) of
//!   `om_harness::ir::harness_loop::bus::CoordEntryBody` entries, and its journal:
//!   the same file appended and synced entry by entry (findings H-01, H-03).
//! - [`answer`]: the rule answerer (default) and the model answerer (opt-in).
//!   Under the third answerer, the seat (packet EDGE-4), a person answers.
//! - [`coordinator`]: [`Coordinator`] (open, step, take, pump, close; and
//!   open journaled, recover, reconcile, delivery, the seat's acts and the
//!   regulator of [`Coordinator::govern`]), the [`CoordinatorBus`] it talks
//!   through (delivery by place), and [`replay_coordinator`].
//! - [`line`](mod@line): where a finished team stands when one agent is put
//!   back to a turn.
//! - [`membus`]: [`MemBus`], the in-process bus: a [`MemEndpoint`] per
//!   agent implements the loop's `BusPort`; the bus itself is the
//!   coordinator's side.
//! - [`spool`]: the spool bus between `om-loop` processes (packet COORD-3):
//!   a directory per agent with `up/`, `down/` and `tap.log`, a
//!   [`SpoolEndpoint`] per agent (the loop's `BusPort`, which also writes
//!   each sealed chain entry to the tap) and [`SpoolCoordinator`] (the
//!   coordinator's side).
//! - [`seat`]: a person's act on a run ([`SeatAct`], packet EDGE-4), its
//!   encoding and the bus message it causes. On a spool the edge writes it
//!   through a [`SeatWriter`].
//!
//! The policy and the messages are `om_harness::ir::harness_loop::bus`
//! (`CoordinatorPolicy`, `BusMessage`).
//!
//! # Stated limits
//!
//! - **Not built here:** drift (card section 6), thresholds learned from
//!   history, answers that grant tools, a slice or budget.

pub mod answer;
pub mod coordinator;
pub mod line;
pub mod log;
pub mod membus;
pub mod monitor;
pub mod seat;
pub mod spool;

pub use answer::ModelAnswerer;
pub use coordinator::{
    patiently, replay_coordinator, tap_frame, BusPosition, Closed, Coordinator, CoordinatorBus,
    Delivery, DeliveryState, Fault, MessageState, Pumped, Reconciled, Recovery, Replayed,
    FELL_SHORT,
};
pub use line::{line, reads_past, Line, Place};
pub use log::{
    read_journal, CoordLog, CoordReceipt, Journal, JournalRead, COORD_LOG_MAGIC, COORD_LOG_VERSION,
};
pub use membus::{MemBus, MemEndpoint};
pub use seat::{SeatAct, SeatKind, SEAT_ACT_MAGIC, SEAT_ACT_VERSION};
pub use spool::{
    read_recorded_tap, read_tap, read_tap_chain, SeatWriter, SpoolCoordinator, SpoolEndpoint,
    TapRead, SEAT_DIR,
};
