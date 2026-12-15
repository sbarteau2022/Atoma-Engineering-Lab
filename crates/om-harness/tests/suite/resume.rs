//! Resume: nothing is taken on a token. A packet counts as passed only if a
//! verified log holds its Pass and the stored output re-judges the same.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::{
    replay, DeliverableStore, DirStore, Engine, Escalation, NotCarried, PacketReport, ReceiptLog,
};
use om_ir::harness::{Action, Digest32, Outcome, Plan, Verdict};
use om_ir::{HoleId, OmError};
use std::fs;
use std::path::Path;

/// Three packets that each append their name to `runs.txt` in the working
/// directory before printing: the file shows exactly which commands ran.
fn recording_plan() -> Plan {
    let p = |label: &str, deps: &[u32], n: u32| {
        packet(
            label,
            deps,
            vec![exit_is(0), contains(&format!("out{n}"))],
            sh(&format!("echo p{n} >> runs.txt; echo out{n}")),
        )
    };
    plan(vec![
        p("zero", &[], 0),
        p("one", &[0], 1),
        p("two", &[1], 2),
    ])
}

fn runs(dir: &Path) -> String {
    fs::read_to_string(dir.join("runs.txt")).unwrap_or_default()
}

fn refusal(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// A first run, its log written to a file and read back against its head.
fn first_run(dir: &TempDir, store: &mut DirStore, plan: &Plan) -> ReceiptLog {
    let report = run_real(plan, dir.path(), store);
    assert!(report.passed_all());
    let path = dir.path().join("first.log");
    let head = report.log().write_new(&path).unwrap();
    ReceiptLog::read_verified(&path, head).unwrap()
}

#[test]
fn a_verified_prior_log_lets_passed_packets_be_skipped_and_nothing_runs_again() {
    let dir = TempDir::new("resume-skip");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    let prior = first_run(&dir, &mut s, &plan);
    assert_eq!(runs(dir.path()), "p0\np1\np2\n");

    let engine = Engine::with_executor(executor(dir.path()));
    let report = engine.resume(&plan, &prior, &mut s).unwrap();
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Carried { receipt: 0 },
            PacketReport::Carried { receipt: 1 },
            PacketReport::Carried { receipt: 2 },
        ]
    );
    assert!(report.not_carried().is_empty());
    assert!(report.passed_all());
    assert_eq!(report.log(), &prior, "no receipt was added");
    assert_eq!(runs(dir.path()), "p0\np1\np2\n", "no command ran again");
}

#[test]
fn resuming_with_no_executor_carries_what_verifies_and_mints_no_pass() {
    let dir = TempDir::new("resume-no-executor");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    let prior = first_run(&dir, &mut s, &plan);

    let report = Engine::without_executor()
        .resume(&plan, &prior, &mut s)
        .unwrap();
    assert!(report
        .packets()
        .iter()
        .all(|p| matches!(p, PacketReport::Carried { .. })));
    assert_eq!(report.log().receipts().len(), 3);
    assert_eq!(report.log().head(), prior.head());
    assert_eq!(runs(dir.path()), "p0\np1\np2\n");
}

#[test]
fn resuming_with_no_executor_escalates_what_was_not_carried_and_passes_nothing_new() {
    let dir = TempDir::new("resume-no-executor-rest");
    let mut s = store(dir.path(), "a");
    let plan = plan(vec![
        packet("ok", &[], vec![exit_is(0)], sh("echo ok")),
        packet("fails", &[], vec![exit_is(0)], sh("echo bad; exit 2")),
        packet("after", &[1], vec![exit_is(0)], sh("echo after")),
    ]);
    let first = run_real(&plan, dir.path(), &mut s);
    assert!(!first.passed_all());
    let report = Engine::without_executor()
        .resume(&plan, first.log(), &mut s)
        .unwrap();
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Carried { receipt: 0 },
            PacketReport::Escalated {
                receipt: 2,
                cause: Escalation::NoExecutor {
                    hole: HoleId::Harness01
                }
            },
            PacketReport::NotRun { blocked_by: 1 },
        ]
    );
    let new = &report.log().receipts()[2].body();
    assert_eq!(
        (new.packet, new.attempt, new.outcome),
        (1, 2, Outcome::Escalate)
    );
    assert!(!report.passed_all());
}

#[test]
fn a_deleted_deliverable_makes_its_packet_and_the_packets_under_it_run_again() {
    let dir = TempDir::new("resume-delete");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    let prior = first_run(&dir, &mut s, &plan);
    let gone = prior.receipts()[1].body().output;
    assert_eq!(gone, sha(b"out1\n"));
    fs::remove_file(dir.path().join("store-a").join(gone.to_string())).unwrap();

    let engine = Engine::with_executor(executor(dir.path()));
    let report = engine.resume(&plan, &prior, &mut s).unwrap();
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Carried { receipt: 0 },
            PacketReport::Passed { receipt: 3 },
            PacketReport::Passed { receipt: 4 },
        ]
    );
    assert_eq!(
        report.not_carried(),
        &[
            (
                1,
                NotCarried::ReceiptDoesNotCheck {
                    differences: vec![om_harness::Difference::OutputMissing { digest: gone }]
                }
            ),
            (2, NotCarried::DependencyNotCarried { dependency: 1 }),
        ]
    );
    assert_eq!(runs(dir.path()), "p0\np1\np2\np1\np2\n");

    // The new receipts continue the prior chain, with attempt 2.
    let log = report.log();
    assert_eq!(log.receipts().len(), 5);
    assert_eq!(&log.receipts()[..3], prior.receipts());
    let attempts: Vec<(u32, u32)> = log.receipts()[3..]
        .iter()
        .map(|r| (r.body().packet, r.body().attempt))
        .collect();
    assert_eq!(attempts, vec![(1, 2), (2, 2)]);
    // The first new entry is the attempt record, linked to the prior head.
    assert_eq!(log.attempts()[3].body().prev, prior.head());
    assert_eq!(log.receipts()[3].body().prev, log.attempts()[3].digest());
    let again = ReceiptLog::decode_verified(&log.encode(), log.head()).unwrap();
    assert_eq!(&again, log);
    assert!(replay(&plan, log, &s).identical());
}

#[test]
fn a_prior_log_for_a_different_plan_digest_is_refused() {
    let dir = TempDir::new("resume-other-plan");
    let mut s = store(dir.path(), "a");
    let plan_a = recording_plan();
    let prior = first_run(&dir, &mut s, &plan_a);

    let mut packets = plan_a.packets().to_vec();
    packets[2].action = Action::Process(sh("echo p2 >> runs.txt; echo out2; echo extra"));
    let plan_b = plan(packets);
    let engine = Engine::with_executor(executor(dir.path()));
    let text = refusal(engine.resume(&plan_b, &prior, &mut s).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.engine: the prior log holds a receipt for another plan \
             (receipt=0, receipt_plan={}, plan={})",
            sha(&plan_a.encode()),
            sha(&plan_b.encode())
        )
    );
    assert_eq!(runs(dir.path()), "p0\np1\np2\n", "nothing was run");
}

#[test]
fn a_prior_receipt_for_a_packet_the_plan_lacks_is_refused() {
    let dir = TempDir::new("resume-extra-packet");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    let mut body = forged_pass(&plan, 0, b"out0\n");
    body.packet = 5;
    let (bytes, head) = forge_log(vec![body]);
    let prior = ReceiptLog::decode_verified(&bytes, head).unwrap();
    let engine = Engine::with_executor(executor(dir.path()));
    let text = refusal(engine.resume(&plan, &prior, &mut s).unwrap_err());
    assert_eq!(
        text,
        "harness.engine: the prior log holds a receipt for a packet the plan does not have \
         (receipt=0, packet=5, packets=3)"
    );
}

#[test]
fn a_hand_forged_pass_with_no_stored_output_is_not_taken_on_trust_the_packet_runs() {
    let dir = TempDir::new("resume-forged-missing");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    // Every field right, chain right, head right for the forger. Nothing
    // ran, and the store is empty.
    let (bytes, head) = forge_log(vec![forged_pass(&plan, 0, b"out0\n")]);
    let prior = ReceiptLog::decode_verified(&bytes, head).unwrap();
    assert_eq!(prior.receipts()[0].body().outcome, Outcome::Pass);

    let engine = Engine::with_executor(executor(dir.path()));
    let report = engine.resume(&plan, &prior, &mut s).unwrap();
    assert_eq!(
        report.not_carried()[0],
        (
            0,
            NotCarried::ReceiptDoesNotCheck {
                // The forger wrote no attempt record before the receipt, which
                // the engine now also requires.
                differences: vec![
                    om_harness::Difference::OutputMissing {
                        digest: sha(b"out0\n")
                    },
                    om_harness::Difference::AttemptMissing
                ]
            }
        )
    );
    assert_eq!(report.packets()[0], PacketReport::Passed { receipt: 1 });
    assert_eq!(runs(dir.path()).lines().next(), Some("p0"), "it really ran");
    // The receipt that stands for packet 0 now is the executed one.
    let executed = report.log().receipts()[1].body();
    assert_eq!((executed.packet, executed.attempt), (0, 2));
    assert_ne!(executed.executor, Digest32([9; 32]));
}

#[test]
fn a_hand_forged_pass_whose_stored_output_fails_the_judges_is_run_again() {
    let dir = TempDir::new("resume-forged-wrong");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    s.put(b"wrong").unwrap();
    let (bytes, head) = forge_log(vec![forged_pass(&plan, 0, b"wrong")]);
    let prior = ReceiptLog::decode_verified(&bytes, head).unwrap();

    let engine = Engine::with_executor(executor(dir.path()));
    let report = engine.resume(&plan, &prior, &mut s).unwrap();
    assert_eq!(
        report.not_carried()[0],
        (
            0,
            NotCarried::ReceiptDoesNotCheck {
                differences: vec![
                    om_harness::Difference::VerdictDiffers {
                        judge: 1,
                        recorded: Verdict::Pass,
                        rejudged: Verdict::Fail
                    },
                    om_harness::Difference::AttemptMissing
                ]
            }
        )
    );
    assert_eq!(report.packets()[0], PacketReport::Passed { receipt: 1 });
    assert!(runs(dir.path()).starts_with("p0\n"));
}

#[test]
fn a_prior_pass_for_a_packet_is_not_carried_ahead_of_its_dependency() {
    let dir = TempDir::new("resume-ahead");
    let mut s = store(dir.path(), "a");
    let plan = recording_plan();
    // A genuine, checkable Pass for packet 1 only: its output is stored.
    s.put(b"out1\n").unwrap();
    let (bytes, head) = forge_log(vec![forged_pass(&plan, 1, b"out1\n")]);
    let prior = ReceiptLog::decode_verified(&bytes, head).unwrap();

    let engine = Engine::with_executor(executor(dir.path()));
    let report = engine.resume(&plan, &prior, &mut s).unwrap();
    // Packet 1 has no Pass of its dependency behind it: it runs, once, after
    // packet 0, and appears once in the report.
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Passed { receipt: 1 },
            PacketReport::Passed { receipt: 2 },
            PacketReport::Passed { receipt: 3 },
        ]
    );
    assert_eq!(
        report.not_carried(),
        &[(1, NotCarried::DependencyNotCarried { dependency: 0 })]
    );
    assert_eq!(runs(dir.path()), "p0\np1\np2\n");
}

#[test]
fn a_prior_failure_is_simply_run_again_and_not_reported_as_not_carried() {
    let dir = TempDir::new("resume-failure");
    let mut s = store(dir.path(), "a");
    // Fails the first time, passes the second: the script reads a marker.
    let plan = plan(vec![packet(
        "flaky",
        &[],
        vec![exit_is(0)],
        sh("if [ -e marker ]; then exit 0; else touch marker; exit 1; fi"),
    )]);
    let first = run_real(&plan, dir.path(), &mut s);
    assert_eq!(first.packets(), &[PacketReport::Failed { receipt: 0 }]);
    let engine = Engine::with_executor(executor(dir.path()));
    let second = engine.resume(&plan, first.log(), &mut s).unwrap();
    assert_eq!(second.packets(), &[PacketReport::Passed { receipt: 1 }]);
    assert!(second.not_carried().is_empty());
    assert_eq!(second.log().receipts()[1].body().attempt, 2);
    assert_eq!(second.log().receipts()[0].body().outcome, Outcome::Fail);
}
