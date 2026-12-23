//! The four judges and the outcome rule, on real byte strings.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::ir::harness::{Ended, JudgeKind, Outcome, Termination, Verdict};
use om_harness::{evaluate, outcome_of};

const EXITED: fn(i32) -> Termination = |c| Termination::Ran(Ended::Exited(c));

#[test]
fn the_exit_code_judge_compares_the_code_exactly() {
    for (code, wanted, expected) in [
        (3, 3, Verdict::Pass),
        (3, 4, Verdict::Fail),
        (0, 0, Verdict::Pass),
        (-1, -1, Verdict::Pass),
        (255, -1, Verdict::Fail),
    ] {
        assert_eq!(
            evaluate(&exit_is(wanted), EXITED(code), b"ignored"),
            expected,
            "code {code}, wanted {wanted}"
        );
    }
}

#[test]
fn the_output_digest_judge_compares_the_sha256_of_the_whole_output() {
    let j = |text: &str| JudgeKind::OutputDigestEquals(hex(text));
    assert_eq!(evaluate(&j(HELLO_SHA), EXITED(0), HELLO), Verdict::Pass);
    assert_eq!(evaluate(&j(THREE_SHA), EXITED(0), HELLO), Verdict::Fail);
    assert_eq!(evaluate(&j(HELLO_SHA), EXITED(0), b"hello"), Verdict::Fail);
    assert_eq!(evaluate(&j(EMPTY_SHA), EXITED(0), b""), Verdict::Pass);
}

#[test]
fn the_contains_judge_finds_a_needle_at_the_start_the_middle_and_the_end_and_nowhere_else() {
    let out = HELLO; // "hello\n"
    for (needle, expected) in [
        ("hello", Verdict::Pass),
        ("ell", Verdict::Pass),
        ("llo\n", Verdict::Pass),
        ("hello\n", Verdict::Pass),
        ("hello\nx", Verdict::Fail),
        ("xhello", Verdict::Fail),
        ("world", Verdict::Fail),
        ("HELLO", Verdict::Fail),
    ] {
        assert_eq!(
            evaluate(&contains(needle), EXITED(0), out),
            expected,
            "{needle:?}"
        );
    }
    assert_eq!(evaluate(&contains("a"), EXITED(0), b""), Verdict::Fail);
}

#[test]
fn the_length_judge_is_inclusive_at_both_ends() {
    let j = |lo, hi| JudgeKind::OutputLengthWithin { lo, hi };
    // The output is 6 bytes.
    for (lo, hi, expected) in [
        (6, 6, Verdict::Pass),
        (0, 6, Verdict::Pass),
        (6, 100, Verdict::Pass),
        (7, 9, Verdict::Fail),
        (0, 5, Verdict::Fail),
    ] {
        assert_eq!(
            evaluate(&j(lo, hi), EXITED(0), HELLO),
            expected,
            "[{lo}, {hi}]"
        );
    }
    assert_eq!(evaluate(&j(0, 0), EXITED(0), b""), Verdict::Pass);
}

#[test]
fn an_empty_needle_fails_instead_of_passing_vacuously() {
    // A plan cannot hold one; the function is still total.
    let empty = JudgeKind::OutputContains(Vec::new());
    assert_eq!(evaluate(&empty, EXITED(0), HELLO), Verdict::Fail);
    assert_eq!(evaluate(&empty, EXITED(0), b""), Verdict::Fail);
}

#[test]
fn no_judge_passes_unless_the_command_ran_and_exited() {
    // Each judge here would pass on the output "hello\n" with exit code 0.
    let judges = [
        exit_is(0),
        JudgeKind::OutputDigestEquals(hex(HELLO_SHA)),
        contains("hello"),
        JudgeKind::OutputLengthWithin { lo: 0, hi: 100 },
    ];
    for judge in &judges {
        assert_eq!(
            evaluate(judge, EXITED(0), HELLO),
            Verdict::Pass,
            "{judge:?}"
        );
        for never in [
            Termination::NotRun,
            Termination::Refused,
            Termination::Ran(Ended::Signaled),
            Termination::Ran(Ended::TimedOut),
            Termination::Ran(Ended::OutputLimit),
        ] {
            assert_eq!(
                evaluate(judge, never, HELLO),
                Verdict::Fail,
                "{judge:?} / {never:?}"
            );
        }
    }
}

#[test]
fn the_outcome_rule_is_the_documented_table() {
    use Verdict::{Fail, Pass};
    let table: [(Termination, &[Verdict], Outcome); 12] = [
        (Termination::NotRun, &[Pass, Pass], Outcome::Escalate),
        (Termination::NotRun, &[], Outcome::Escalate),
        (Termination::Refused, &[Pass], Outcome::Escalate),
        (EXITED(0), &[Pass, Pass, Pass], Outcome::Pass),
        (EXITED(7), &[Pass], Outcome::Pass),
        (EXITED(0), &[Pass, Fail, Pass], Outcome::Fail),
        (EXITED(0), &[Fail], Outcome::Fail),
        (EXITED(0), &[], Outcome::Fail),
        (Termination::Ran(Ended::Signaled), &[Pass], Outcome::Fail),
        (
            Termination::Ran(Ended::TimedOut),
            &[Pass, Pass],
            Outcome::Fail,
        ),
        (Termination::Ran(Ended::OutputLimit), &[Pass], Outcome::Fail),
        (Termination::Ran(Ended::TimedOut), &[], Outcome::Fail),
    ];
    for (termination, verdicts, expected) in table {
        assert_eq!(
            outcome_of(termination, verdicts),
            expected,
            "{termination:?} {verdicts:?}"
        );
    }
}
