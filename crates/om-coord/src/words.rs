//! The word of each kind of chain entry, for whoever shows a record.
//!
//! Provenance: moved out of `crates/om-ares` (packet EDGE-3, 2026-12-25) on
//! 2026-12-28. No source file is carried.

use om_harness::ir::harness_loop::bus::CoordKind;
use om_harness::ir::harness_loop::EntryKind;

/// The word of a loop entry's kind. No wildcard: a new kind has no word
/// until it is given one here.
pub fn loop_word(kind: &EntryKind) -> &'static str {
    match kind {
        EntryKind::Open { .. } => "open",
        EntryKind::Input { .. } => "input",
        EntryKind::Intent { .. } => "intent",
        EntryKind::Turn(_) => "turn",
        EntryKind::Archive { .. } => "archive",
        EntryKind::Attempt(_) => "attempt",
        EntryKind::Served { .. } => "served",
        EntryKind::Sealed { .. } => "sealed",
        EntryKind::Governed { .. } => "governed",
        EntryKind::Reset(_) => "reset",
        EntryKind::Handed(_) => "handed",
        EntryKind::UserTurn(_) => "user_turn",
        EntryKind::TextYield(_) => "text_yield",
        EntryKind::Redesign { .. } => "redesign",
        EntryKind::Outbox { .. } => "outbox",
        EntryKind::Inbox { .. } => "inbox",
        EntryKind::Close { .. } => "close",
    }
}

/// The word of a coordinator entry's kind; no wildcard, as above.
pub fn coord_word(kind: &CoordKind) -> &'static str {
    match kind {
        CoordKind::Open { .. } => "open",
        CoordKind::Read { .. } => "read",
        CoordKind::Sent { .. } => "sent",
        CoordKind::Took { .. } => "took",
        CoordKind::Close { .. } => "close",
        CoordKind::Asked { .. } => "asked",
        CoordKind::Accept { .. } => "accept",
        CoordKind::Governed { .. } => "governed",
        CoordKind::Seat { .. } => "seat",
        CoordKind::SeatRefused { .. } => "seat_refused",
        CoordKind::Lost { .. } => "lost",
    }
}
