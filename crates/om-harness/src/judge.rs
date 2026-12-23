//! Running a judge, and the rule that turns verdicts into an outcome.
//!
//! Provenance: written in this repository (packet P5-05, ONE_MIND.md §3.6).
//! The research-grade harness
//! (`sbarteau2022/MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`
//! at `3a2ceca9f1`, record IR-C-HAR-01, audit
//! `evidence/intake/harness/AUDIT.txt`) met neither G-HAR-1 nor G-HAR-2, and
//! no code of it is carried.
//!
//! A judge is data (`crate::ir::harness::JudgeKind`); this is the one place that
//! gives it meaning. Both the engine and replay call these two functions, so a
//! replay re-derives a decision with the same code that made it.

use crate::digest::sha256;
use crate::ir::harness::{Ended, JudgeKind, Outcome, Termination, Verdict};

fn verdict(passed: bool) -> Verdict {
    if passed {
        Verdict::Pass
    } else {
        Verdict::Fail
    }
}

/// What one judge decides about a command that ended as `termination` and
/// wrote `output`.
///
/// A judge passes only if the command ran and exited, or the tool call
/// returned a result it did not flag as an error. A command that never ran,
/// was refused, was killed for time or output, or died by a signal, and a tool
/// call that failed or timed out, has nothing for a judge to accept, so every
/// judge fails: partial output of a killed command is never judged. A tool
/// call has no exit code, so an exit-code judge never passes on one. A needle that is empty fails (a plan cannot
/// hold one; this keeps the function total without a vacuous pass).
pub fn evaluate(judge: &JudgeKind, termination: Termination, output: &[u8]) -> Verdict {
    let code = match termination {
        Termination::Ran(Ended::Exited(code)) => Some(code),
        Termination::Ran(Ended::ToolReturned) => None,
        _ => return Verdict::Fail,
    };
    match judge {
        JudgeKind::ExitCodeEquals(wanted) => verdict(code == Some(*wanted)),
        JudgeKind::OutputDigestEquals(wanted) => verdict(sha256(output) == *wanted),
        JudgeKind::OutputContains(needle) => verdict(
            !needle.is_empty() && output.windows(needle.len()).any(|w| w == needle.as_slice()),
        ),
        JudgeKind::OutputLengthWithin { lo, hi } => {
            let len = output.len() as u64;
            verdict(*lo <= len && len <= *hi)
        }
    }
}

/// The outcome a termination and its verdicts amount to.
///
/// - Never ran, or refused: `Escalate`. Nobody decided anything.
/// - Ran and exited, or a tool call that returned: `Pass` if there is at least
///   one verdict and all of them pass, else `Fail`.
/// - Ran and was killed or died, or a tool call that failed: `Fail`.
pub fn outcome_of(termination: Termination, verdicts: &[Verdict]) -> Outcome {
    match termination {
        Termination::NotRun | Termination::Refused => Outcome::Escalate,
        Termination::Ran(Ended::Exited(_) | Ended::ToolReturned) => {
            if !verdicts.is_empty() && verdicts.iter().all(|v| *v == Verdict::Pass) {
                Outcome::Pass
            } else {
                Outcome::Fail
            }
        }
        Termination::Ran(_) => Outcome::Fail,
    }
}
