//! Gate G-HAR-2: replay from receipts reaches the same typed decisions and
//! the same deliverable digests, and says exactly what differs when it does
//! not.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::{
    re_execute, replay, DeliverableStore, Difference, DirStore, Engine, Mismatch, ReceiptLog,
};
use om_ir::harness::{Action, Digest32, Ended, Outcome, Plan, ReceiptBody, Termination, Verdict};
use om_ir::OmError;
use std::fs;

struct Fixture {
    dir: TempDir,
    plan: Plan,
    store: DirStore,
    log: ReceiptLog,
}

/// The three-packet plan, run for real.
fn fixture(tag: &str) -> Fixture {
    let dir = TempDir::new(tag);
    let mut store = store(dir.path(), "a");
    let plan = three_packet_plan();
    let log = run_real(&plan, dir.path(), &mut store).log().clone();
    Fixture {
        dir,
        plan,
        store,
        log,
    }
}

fn refusal(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn replay_of_a_real_run_is_identical() {
    let f = fixture("replay-identical");
    let report = replay(&f.plan, &f.log, &f.store);
    assert_eq!(report.checked(), 3);
    assert!(report.mismatches().is_empty());
    assert!(report.identical());
}

#[test]
fn flipping_one_byte_in_a_stored_deliverable_is_refused_on_read_and_reported_by_replay() {
    let f = fixture("replay-flip");
    let digest = f.log.receipts()[1].body().output;
    assert_eq!(digest, hex(ONETWO_SHA));
    let file = f.dir.path().join("store-a").join(digest.to_string());
    let mut bytes = fs::read(&file).unwrap();
    bytes[0] ^= 0x20;
    fs::write(&file, &bytes).unwrap();

    // The store refuses to hand the bytes back, and names the digest.
    let text = refusal(f.store.get(&digest).unwrap_err());
    assert!(
        text.starts_with(&format!(
            "harness.store: the stored bytes do not hash to the digest they are named by \
             (digest={ONETWO_SHA},"
        )),
        "{text}"
    );

    // Replay reports it against that receipt, and only that one.
    let report = replay(&f.plan, &f.log, &f.store);
    assert!(!report.identical());
    assert_eq!(report.mismatches().len(), 1);
    let Mismatch {
        receipt,
        difference:
            Difference::OutputUnreadable {
                digest: named,
                error,
            },
    } = &report.mismatches()[0]
    else {
        panic!("{:?}", report.mismatches());
    };
    assert_eq!((*receipt, *named), (1, digest));
    assert_eq!(refusal(error.clone()), text);
}

#[test]
fn a_deleted_deliverable_is_reported_missing_for_the_receipt_that_names_it() {
    let f = fixture("replay-delete");
    let digest = f.log.receipts()[2].body().output;
    fs::remove_file(f.dir.path().join("store-a").join(digest.to_string())).unwrap();
    let report = replay(&f.plan, &f.log, &f.store);
    assert_eq!(
        report.mismatches(),
        &[Mismatch {
            receipt: 2,
            difference: Difference::OutputMissing { digest }
        }]
    );
}

#[test]
fn replacing_a_verdict_byte_in_the_log_is_refused_naming_the_receipt() {
    let f = fixture("replay-verdict");
    let bytes = f.log.encode();
    let old = f.log.receipts()[1].body().clone();
    let mut new = old.clone();
    new.judges[0].verdict = Verdict::Fail;
    // Receipt 1 is the fourth entry of the chain (attempt, receipt, attempt,
    // receipt, ...).
    let tampered = patch_body(&bytes, 3, &old, &new);
    assert_ne!(tampered, bytes);
    let text = refusal(ReceiptLog::decode_verified(&tampered, f.log.head()).unwrap_err());
    assert!(
        text.starts_with("harness.log: an entry's digest is not the digest of its bytes (entry=3,"),
        "{text}"
    );
}

#[test]
fn truncating_a_log_at_a_frame_boundary_is_refused_against_the_head_the_caller_holds() {
    let f = fixture("replay-truncate");
    let bytes = f.log.encode();
    let fr = frames(&bytes);
    // Keep the first two receipts and the attempts before them.
    let cut = &bytes[..fr[3].end];
    let text = refusal(ReceiptLog::decode_verified(cut, f.log.head()).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: the log's head is not the head the caller holds \
             (entries=4, found_head={}, expected_head={})",
            f.log.receipts()[1].digest(),
            f.log.head()
        )
    );
    // Cut down to nothing but the header: also refused, at the head.
    let text = refusal(ReceiptLog::decode_verified(&bytes[..16], f.log.head()).unwrap_err());
    assert!(text.contains("entries=0"), "{text}");
}

#[test]
fn swapping_two_receipts_is_refused_at_the_first_receipt_out_of_place() {
    let f = fixture("replay-swap");
    let bytes = f.log.encode();
    let fr = frames(&bytes);
    // Swap receipt 0 (frame 1) and receipt 1 (frame 3).
    let mut swapped = bytes[..fr[1].start].to_vec();
    swapped.extend_from_slice(&bytes[fr[3].start..fr[3].end]);
    swapped.extend_from_slice(&bytes[fr[2].start..fr[2].end]);
    swapped.extend_from_slice(&bytes[fr[1].start..fr[1].end]);
    swapped.extend_from_slice(&bytes[fr[4].start..]);
    assert_eq!(swapped.len(), bytes.len());
    let text = refusal(ReceiptLog::decode_verified(&swapped, f.log.head()).unwrap_err());
    assert_eq!(
        text,
        "harness.log: an entry's sequence number is not its position (entry=1, seq=3)"
    );
}

#[test]
fn dropping_a_receipt_from_the_middle_is_refused() {
    let f = fixture("replay-drop");
    let bytes = f.log.encode();
    let fr = frames(&bytes);
    // Drop receipt 1 (frame 3), the fourth entry.
    let mut dropped = bytes[..fr[3].start].to_vec();
    dropped.extend_from_slice(&bytes[fr[4].start..]);
    let text = refusal(ReceiptLog::decode_verified(&dropped, f.log.head()).unwrap_err());
    assert_eq!(
        text,
        "harness.log: an entry's sequence number is not its position (entry=3, seq=4)"
    );
}

// ---- a forger who rebuilds the chain: the log verifies, replay still checks

/// Applies `edit` to every body, rebuilds a log whose digests and links are
/// right, accepts it against its own head, and replays it.
fn replay_forged(
    f: &Fixture,
    plan: &Plan,
    edit: impl Fn(usize, &mut ReceiptBody),
) -> Vec<Mismatch> {
    let mut bodies: Vec<ReceiptBody> = f.log.receipts().iter().map(|r| r.body().clone()).collect();
    for (index, body) in bodies.iter_mut().enumerate() {
        edit(index, body);
    }
    let (bytes, head) = forge_log(bodies);
    let log = ReceiptLog::decode_verified(&bytes, head).unwrap();
    replay(plan, &log, &f.store).mismatches().to_vec()
}

#[test]
fn a_rebuilt_log_that_changes_an_outcome_is_caught_by_replay_and_the_cascade_is_shown() {
    let f = fixture("forged-outcome");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 1 {
            b.outcome = Outcome::Fail;
        }
    });
    assert_eq!(
        found,
        vec![
            Mismatch {
                receipt: 1,
                difference: Difference::OutcomeDiffers {
                    recorded: Outcome::Fail,
                    derived: Outcome::Pass
                }
            },
            Mismatch {
                receipt: 2,
                difference: Difference::DependencyNotPassed { dependency: 1 }
            },
        ]
    );
}

#[test]
fn a_rebuilt_log_that_flips_a_verdict_is_caught_with_the_judge_that_differs() {
    let f = fixture("forged-verdict");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.judges[0].verdict = Verdict::Fail;
        }
    });
    assert_eq!(
        found,
        vec![
            Mismatch {
                receipt: 0,
                difference: Difference::OutcomeDiffers {
                    recorded: Outcome::Pass,
                    derived: Outcome::Fail
                }
            },
            Mismatch {
                receipt: 0,
                difference: Difference::VerdictDiffers {
                    judge: 0,
                    recorded: Verdict::Fail,
                    rejudged: Verdict::Pass
                }
            },
        ]
    );
}

#[test]
fn replaying_against_another_plan_says_every_receipt_is_for_a_different_plan() {
    let f = fixture("forged-plan");
    let mut packets = f.plan.packets().to_vec();
    packets[0].action = Action::Process(program("/bin/echo", &["goodbye"]));
    let other = plan(packets);
    let report = replay(&other, &f.log, &f.store);
    let recorded = sha(&f.plan.encode());
    let planned = sha(&other.encode());
    let expected: Vec<Mismatch> = (0..3)
        .map(|receipt| Mismatch {
            receipt,
            difference: Difference::PlanDigestDiffers {
                recorded,
                plan: planned,
            },
        })
        .collect();
    assert_eq!(report.mismatches(), expected.as_slice());
}

#[test]
fn a_rebuilt_log_naming_a_packet_the_plan_lacks_is_caught() {
    let f = fixture("forged-packet");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 2 {
            b.packet = 99;
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 2,
            difference: Difference::PacketNotInPlan { packet: 99 }
        }]
    );
}

#[test]
fn a_rebuilt_ran_receipt_with_the_no_executor_identity_is_caught() {
    let f = fixture("forged-identity");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.executor = Digest32::ZERO;
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 0,
            difference: Difference::ExecutorIdentityInconsistent {
                executor: Digest32::ZERO,
                termination: Termination::Ran(Ended::Exited(0))
            }
        }]
    );
}

#[test]
fn a_rebuilt_receipt_with_the_wrong_number_of_tool_calls_is_caught() {
    let f = fixture("forged-calls");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.tool_calls_used = 2;
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 0,
            difference: Difference::ToolCallsDiffer {
                recorded: 2,
                expected: 1
            }
        }]
    );
}

#[test]
fn a_rebuilt_receipt_with_other_judge_definitions_is_caught_and_not_rejudged() {
    let f = fixture("forged-judges");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.judges[0].definition = Digest32([1; 32]);
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 0,
            difference: Difference::JudgeDefinitionsDiffer
        }]
    );
}

#[test]
fn a_rebuilt_receipt_with_the_wrong_output_length_is_caught() {
    let f = fixture("forged-length");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.output_len = 7;
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 0,
            difference: Difference::OutputLengthDiffers {
                recorded: 7,
                stored: 6
            }
        }]
    );
}

#[test]
fn a_rebuilt_receipt_that_dropped_a_dependency_receipt_is_caught() {
    let f = fixture("forged-dependency");
    let mut bodies: Vec<ReceiptBody> = f.log.receipts().iter().map(|r| r.body().clone()).collect();
    bodies.remove(1);
    let (bytes, head) = forge_log(bodies);
    let log = ReceiptLog::decode_verified(&bytes, head).unwrap();
    // Receipt 1 of the rebuilt log is packet 2, which needs packet 1.
    assert_eq!(
        replay(&f.plan, &log, &f.store).mismatches(),
        &[Mismatch {
            receipt: 1,
            difference: Difference::DependencyNotPassed { dependency: 1 }
        }]
    );
}

#[test]
fn a_rebuilt_receipt_with_the_wrong_attempt_number_is_caught() {
    let f = fixture("forged-attempt");
    let found = replay_forged(&f, &f.plan, |i, b| {
        if i == 0 {
            b.attempt = 2;
        }
    });
    assert_eq!(
        found,
        vec![Mismatch {
            receipt: 0,
            difference: Difference::AttemptDiffers {
                recorded: 2,
                expected: 1
            }
        }]
    );
}

#[test]
fn a_no_executor_receipt_that_names_an_output_is_caught() {
    let dir = TempDir::new("forged-not-empty");
    let mut s = store(dir.path(), "a");
    let plan = three_packet_plan();
    let run = Engine::without_executor().run(&plan, &mut s).unwrap();
    s.put(b"x").unwrap();
    let mut body = run.log().receipts()[0].body().clone();
    body.output = sha(b"x");
    body.output_len = 1;
    let (bytes, head) = forge_log(vec![body]);
    let log = ReceiptLog::decode_verified(&bytes, head).unwrap();
    assert_eq!(
        replay(&plan, &log, &s).mismatches(),
        &[Mismatch {
            receipt: 0,
            difference: Difference::OutputNotEmpty { digest: sha(b"x") }
        }]
    );
    // The untouched no-executor log replays clean.
    assert!(replay(&plan, run.log(), &s).identical());
}

// ---- running the commands again

#[test]
fn re_executing_deterministic_commands_gives_the_same_terminations_and_outputs() {
    let f = fixture("reexec-same");
    let report = re_execute(&f.plan, &f.log, &executor(f.dir.path())).unwrap();
    assert_eq!(report.executions().len(), 3);
    assert!(report.not_run().is_empty());
    assert!(report.identical());
    assert!(report.differing().is_empty());
    for (i, e) in report.executions().iter().enumerate() {
        assert_eq!(e.receipt, i);
        assert_eq!(e.recorded, Termination::Ran(Ended::Exited(0)));
        assert_eq!(e.rerun, e.recorded);
        assert_eq!(e.rerun_output, e.recorded_output);
        assert!(e.same_executor);
        assert!(e.refusal.is_none());
    }
}

#[test]
fn re_executing_a_non_deterministic_command_reports_which_output_differs() {
    let dir = TempDir::new("reexec-differs");
    let mut s = store(dir.path(), "a");
    // `$$` is the shell's process id: a new one every run.
    let plan = plan(vec![
        packet("pid", &[], vec![exit_is(0)], sh("echo $$")),
        packet("fixed", &[], vec![exit_is(0)], sh("echo fixed")),
    ]);
    let run = run_real(&plan, dir.path(), &mut s);
    assert!(
        replay(&plan, run.log(), &s).identical(),
        "replay does not run anything"
    );

    let report = re_execute(&plan, run.log(), &executor(dir.path())).unwrap();
    assert!(!report.identical());
    let differing = report.differing();
    assert_eq!(differing.len(), 1);
    assert_eq!(differing[0].receipt, 0);
    assert_eq!(differing[0].recorded, differing[0].rerun);
    assert_ne!(differing[0].recorded_output, differing[0].rerun_output);
    assert!(!report.executions()[1].differs());
}

#[test]
fn re_executing_with_another_executor_says_so_even_when_the_outputs_match() {
    let f = fixture("reexec-executor");
    let other = TempDir::new("reexec-other-dir");
    let report = re_execute(&f.plan, &f.log, &executor(other.path())).unwrap();
    assert!(report.executions().iter().all(|e| !e.same_executor));
    assert!(report
        .executions()
        .iter()
        .all(|e| e.recorded_output == e.rerun_output));
    assert_eq!(report.differing().len(), 3);
}

#[test]
fn a_receipt_that_recorded_no_run_has_nothing_to_re_execute() {
    let dir = TempDir::new("reexec-not-run");
    let mut s = store(dir.path(), "a");
    let plan = three_packet_plan();
    let run = Engine::without_executor().run(&plan, &mut s).unwrap();
    let report = re_execute(&plan, run.log(), &executor(dir.path())).unwrap();
    assert_eq!(report.not_run(), &[0]);
    assert!(report.executions().is_empty());
}

#[test]
fn re_executing_a_refused_command_reports_the_refusal_again() {
    let dir = TempDir::new("reexec-refused");
    let mut s = store(dir.path(), "a");
    let plan = plan(vec![packet(
        "missing",
        &[],
        vec![exit_is(0)],
        program("/nonexistent/om-harness-no-such-program", &[]),
    )]);
    let run = run_real(&plan, dir.path(), &mut s);
    let report = re_execute(&plan, run.log(), &executor(dir.path())).unwrap();
    let e = &report.executions()[0];
    assert_eq!(
        (e.recorded, e.rerun),
        (Termination::Refused, Termination::Refused)
    );
    assert!(refusal(e.refusal.clone().unwrap()).contains("the program cannot be started"));
    assert!(!e.differs());
}

#[test]
fn re_executing_against_another_plan_is_refused_naming_the_receipt() {
    let f = fixture("reexec-other-plan");
    let other = plan(vec![packet("x", &[], vec![exit_is(0)], sh("echo x"))]);
    let text = refusal(re_execute(&other, &f.log, &executor(f.dir.path())).unwrap_err());
    assert_eq!(
        text,
        "harness.replay: the receipt is for another plan (receipt=0, packet=0)"
    );
}

#[test]
fn re_executing_a_receipt_for_a_packet_the_plan_lacks_is_refused() {
    let f = fixture("reexec-packet");
    let mut body = f.log.receipts()[0].body().clone();
    body.packet = 7;
    let (bytes, head) = forge_log(vec![body]);
    let log = ReceiptLog::decode_verified(&bytes, head).unwrap();
    let text = refusal(re_execute(&f.plan, &log, &executor(f.dir.path())).unwrap_err());
    assert_eq!(
        text,
        "harness.replay: the receipt names a packet the plan does not have (receipt=0, packet=7)"
    );
}
