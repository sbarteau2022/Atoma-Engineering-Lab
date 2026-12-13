//! Running a judge, and the rule that turns verdicts into an outcome.
//!
//! A judge is data (`om_ir::harness::JudgeKind`); this is the one place that
//! gives it meaning. Both the engine and replay call these two functions, so a
//! replay re-derives a decision with the same code that made it.

use crate::digest::sha256;
use om_ir::harness::{Ended, JudgeKind, Outcome, Termination, Verdict};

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
/// A judge passes only if the command ran and exited. A command that never
/// ran, was refused, was killed for time or output, or died by a signal has
/// nothing for a judge to accept, so every judge fails: partial output of a
/// killed command is never judged. A needle that is empty fails (a plan cannot
/// hold one; this keeps the function total without a vacuous pass).
pub fn evaluate(judge: &JudgeKind, termination: Termination, output: &[u8]) -> Verdict {
    let Termination::Ran(Ended::Exited(code)) = termination else {
        return Verdict::Fail;
    };
    match judge {
        JudgeKind::ExitCodeEquals(wanted) => verdict(code == *wanted),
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
/// - Ran and exited: `Pass` if there is at least one verdict and all of them
///   pass, else `Fail`.
/// - Ran and was killed or died: `Fail`.
pub fn outcome_of(termination: Termination, verdicts: &[Verdict]) -> Outcome {
    match termination {
        Termination::NotRun | Termination::Refused => Outcome::Escalate,
        Termination::Ran(Ended::Exited(_)) => {
            if !verdicts.is_empty() && verdicts.iter().all(|v| *v == Verdict::Pass) {
                Outcome::Pass
            } else {
                Outcome::Fail
            }
        }
        Termination::Ran(_) => Outcome::Fail,
    }
}
