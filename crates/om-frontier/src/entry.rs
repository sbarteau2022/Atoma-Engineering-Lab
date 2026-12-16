//! When an `om-harness` agent run may open a frontier goal (the hard-problem
//! path of PH-3).
//!
//! Provenance: written in this repository for packet PH-3 (ONE_MIND.md
//! §8.4.8, "Entry"). Read from a closed loop log only:
//! - the run closed without a finish after the PH-2 checker refused a
//!   `finish` at least once: [`EntryReason::CheckerPastBudget`];
//! - the run closed without a finish after a repeat warning was shown:
//!   [`EntryReason::RepeatLimit`];
//! - otherwise none. A finished run, a cancelled run and a model failure open
//!   no goal. The agent loop has no typed BLOCKED finish yet (C87 a is ruled,
//!   not built in the loop), so [`EntryReason::Blocked`] comes only from a
//!   frontier step itself or from the owner.

use crate::types::EntryReason;
use om_harness::LoopLog;
use om_ir::harness_loop::{Disposition, EntryKind, LoopOutcome, NoticeRole};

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
