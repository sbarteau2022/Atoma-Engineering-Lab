//! The closed vocabularies of the text columns the export reads: what a run
//! ended with, why a model attempt failed, why a reply stopped, and what
//! became of a tool call.
//!
//! Provenance: written in this repository (2026-12-25; the match arms are the
//! ones `project.rs` held since packet OBS-1).
//!
//! Each vocabulary is one table, and the table is both the function that
//! writes a word and the list of the words it can write. The export
//! (`om-hosted`) refuses a word outside the list, and it used to keep lists
//! of its own: two words were added here (`halted` and `proposed`, packet
//! COORD-1) and not there, so a store that held a halted run or a proposal
//! could not be exported at all. A variant the harness adds does not compile
//! until it has a word here, and then the list has it too.
//!
//! Every word is a constant of this file. Nothing a run wrote can become one.

use om_harness::ir::harness_loop::{Disposition, LoopOutcome, ModelFailureKind, StopReason};

/// The outcome of a run whose model failed, before `_<kind>`.
const MODEL_FAILED: &str = "model_failed";

macro_rules! vocabulary {
    ($(#[$doc:meta])* $list:ident, $name:ident($of:ty): $($variant:pat => $word:expr,)+) => {
        $(#[$doc])*
        pub const $list: &[&str] = &[$($word),+];

        pub(crate) fn $name(of: &$of) -> &'static str {
            match of {
                $($variant => $word,)+
            }
        }
    };
}

vocabulary! {
    /// `model_call.failure`, and the tails of `run.outcome`'s
    /// `model_failed_<kind>`.
    FAILURES, failure_name(ModelFailureKind):
    ModelFailureKind::RateLimited => "rate_limited",
    ModelFailureKind::ServerError => "server_error",
    ModelFailureKind::Connection => "connection",
    ModelFailureKind::TimedOut => "timed_out",
    ModelFailureKind::Unsupported => "unsupported",
    ModelFailureKind::BadRequest => "bad_request",
    ModelFailureKind::Auth => "auth",
    ModelFailureKind::ContextLength => "context_length",
    ModelFailureKind::Malformed => "malformed",
    ModelFailureKind::Unrenderable => "unrenderable",
}

vocabulary! {
    /// `run.outcome`, but for the last: a failed model's outcome is stored as
    /// `model_failed_<kind>`, never bare. [`is_outcome`] is the whole test.
    OUTCOMES, outcome_word(LoopOutcome):
    LoopOutcome::Finished => "finished",
    LoopOutcome::IdleLimit => "idle_limit",
    LoopOutcome::TurnLimit => "turn_limit",
    LoopOutcome::TokenCeiling => "token_ceiling",
    LoopOutcome::TimeBudget => "time_budget",
    LoopOutcome::ToolCallLimit => "tool_call_limit",
    LoopOutcome::ContextWindow => "context_window",
    LoopOutcome::Cancelled => "cancelled",
    LoopOutcome::Stalled => "stalled",
    LoopOutcome::ReportUnrenderable => "report_unrenderable",
    LoopOutcome::ReadbackFailed => "readback_failed",
    LoopOutcome::TurnsDone => "turns_done",
    LoopOutcome::TurnSourceFailed => "turn_source_failed",
    LoopOutcome::Halted => "halted",
    LoopOutcome::ModelFailed(_) => MODEL_FAILED,
}

vocabulary! {
    /// `model_call.stop`.
    STOPS, stop_name(StopReason):
    StopReason::Stop => "stop",
    StopReason::ToolCalls => "tool_calls",
    StopReason::Length => "length",
    StopReason::Filtered => "filtered",
    StopReason::Other => "other",
}

vocabulary! {
    /// `tool_call.disposition`.
    DISPOSITIONS, disposition_name(Disposition):
    Disposition::Refused(_) => "refused",
    Disposition::Gated { .. } => "gated",
    Disposition::Ran { .. } => "ran",
    Disposition::ExecutorFailed { .. } => "executor_failed",
    Disposition::Finished { .. } => "finished",
    Disposition::FinishRefused { .. } => "finish_refused",
    Disposition::Recalled { .. } => "recalled",
    Disposition::Noted { .. } => "noted",
    Disposition::Memory { .. } => "memory",
    Disposition::MemoryFailed { .. } => "memory_failed",
    Disposition::LibraryQueried { .. } => "library_queried",
    Disposition::LibraryFailed { .. } => "library_failed",
    Disposition::Proposed { .. } => "proposed",
    Disposition::Restated { .. } => "restated",
    Disposition::ReportRecalled { .. } => "report_recalled",
    Disposition::FileRead { .. } => "file_read",
    Disposition::GraphWalked { .. } => "graph_walked",
    Disposition::SymbolRead { .. } => "symbol_read",
    Disposition::SeamWalked { .. } => "seam_walked",
    Disposition::Yielded { .. } => "yielded",
}

/// The `run.outcome` of an outcome.
pub(crate) fn outcome_name(outcome: LoopOutcome) -> String {
    let word = outcome_word(&outcome);
    match outcome {
        LoopOutcome::ModelFailed(kind) => format!("{word}_{}", failure_name(&kind)),
        _ => word.to_string(),
    }
}

/// Whether `word` is one the projection can write in `run.outcome`.
pub fn is_outcome(word: &str) -> bool {
    match word.strip_prefix(MODEL_FAILED) {
        Some(kind) => kind
            .strip_prefix('_')
            .is_some_and(|kind| FAILURES.contains(&kind)),
        None => OUTCOMES.contains(&word),
    }
}
