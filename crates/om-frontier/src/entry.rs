//! When an `om-harness` agent run may open a frontier goal (the hard-problem
//! path of PH-3).
//!
//! Provenance: written in this repository for packet PH-3 (ONE_MIND.md
//! §8.4.8). Read from a closed loop log only:
//! - the run closed without a finish after the PH-2 checker refused a
//!   `finish` at least once: [`EntryReason::CheckerPastBudget`];
//! - the run closed without a finish after a repeat warning was shown:
//!   [`EntryReason::RepeatLimit`];
//! - otherwise none. A finished run, a cancelled run and a model failure open
//!   no goal, and neither does a session that ended because no user turn
//!   was left or its turn source failed (packet HAR-TURN). The agent loop has no typed BLOCKED finish yet (C87 a is ruled,
//!   not built in the loop), so this module never returns
//!   [`EntryReason::Blocked`]; only a caller's `GoalSpec` can name it.

use crate::types::EntryReason;
use om_harness::ir::harness_loop::{Disposition, EntryKind, LoopOutcome, NoticeRole};
use om_harness::LoopLog;

/// `None` for a log that is not closed, and for the closures the module text
/// names as opening no goal.
pub fn entry_reason(log: &LoopLog) -> Option<EntryReason> {
    let outcome = log.closed()?;
    match outcome {
        LoopOutcome::Finished | LoopOutcome::Cancelled | LoopOutcome::ModelFailed(_) => {
            return None
        }
        LoopOutcome::IdleLimit
        | LoopOutcome::TurnLimit
        | LoopOutcome::TokenCeiling
        | LoopOutcome::TimeBudget
        | LoopOutcome::ToolCallLimit
        | LoopOutcome::ContextWindow => {}
        // Packet LOOP-2: a stalled run closed at the gate after the checker
        // refused its finish at least once, so it reads as
        // `CheckerPastBudget` below.
        LoopOutcome::Stalled => {}
        // Packet CTX-1b: a run whose report could not be rendered under its
        // budget, or whose readback failed its limit, closed without a
        // finish, so it is an open problem like a budget closure.
        LoopOutcome::ReportUnrenderable | LoopOutcome::ReadbackFailed => {}
        // Packet HAR-TURN: the session ended because no user turn was left
        // (the user's choice, not an open problem), or because the turn
        // source failed (a fault of the source, like a model failure). Neither
        // opens a goal.
        LoopOutcome::TurnsDone | LoopOutcome::TurnSourceFailed => return None,
        // Packet COORD-1: the coordinator answered a redesign with stop, a
        // decision about the run like a cancel, so it opens no goal.
        LoopOutcome::Halted => return None,
    }
    let mut refused = false;
    let mut repeat = false;
    for r in log.entries() {
        if let EntryKind::Turn(t) = &r.body().kind {
            if t.calls
                .iter()
                .any(|c| matches!(c.disposition, Disposition::FinishRefused { .. }))
            {
                refused = true;
            }
            if t.lead_notice == Some(NoticeRole::RepeatWarning)
                || t.tail_notice == Some(NoticeRole::RepeatWarning)
            {
                repeat = true;
            }
        }
    }
    if refused {
        Some(EntryReason::CheckerPastBudget)
    } else if repeat {
        Some(EntryReason::RepeatLimit)
    } else {
        None
    }
}
