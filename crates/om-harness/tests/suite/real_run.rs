//! Real runs: real processes, judged, receipted, chained.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::ir::harness::{
    Budget, Digest32, Dispatch, Ended, JudgeKind, Outcome, Packet, Plan, Termination, Verdict,
};
use om_harness::{
    plan_digest, DeliverableStore, Escalation, Executor, PacketReport, ProcessExecutor,
};
use om_ir::OmError;
use std::time::{Duration, Instant};

#[test]
fn a_three_packet_plan_with_dependencies_passes_and_its_receipts_bind_the_real_outputs() {
    let dir = TempDir::new("three");
    let mut store = store(dir.path(), "a");
    let plan = three_packet_plan();
    let report = run_real(&plan, dir.path(), &mut store);

    assert_eq!(
        report.packets(),
        &[
            PacketReport::Passed { receipt: 0 },
            PacketReport::Passed { receipt: 1 },
            PacketReport::Passed { receipt: 2 },
        ]
    );
    assert!(report.passed_all());
    let receipts = report.log().receipts();
    assert_eq!(receipts.len(), 3);

    let expected: [(&[u8], &str); 3] =
        [(HELLO, HELLO_SHA), (ONETWO, ONETWO_SHA), (THREE, THREE_SHA)];
    let plan_sha = sha(&plan.encode());
    let identity = executor(dir.path()).identity();
    // The chain is attempt 0, receipt 0, attempt 1, receipt 1, attempt 2,
    // receipt 2: each call is announced before it is made.
    let attempts = report.log().attempts();
    assert_eq!(attempts.len(), 3);
    assert_eq!(report.log().len(), 6);
    let mut previous = Digest32::ZERO;
    for (index, (bytes, literal)) in expected.iter().enumerate() {
        let receipt = &receipts[index];
        let body = receipt.body();
        // The digest of the output is SHA-256 of the bytes the process wrote.
        assert_eq!(body.output, hex(literal), "packet {index}");
        assert_eq!(body.output, sha(bytes), "packet {index}");
        assert_eq!(body.output_len, bytes.len() as u64);
        assert_eq!(store.get(&body.output).unwrap().as_deref(), Some(*bytes));
        // What the receipt binds.
        assert_eq!(body.plan, plan_sha);
        assert_eq!(body.packet, index as u32);
        assert_eq!(body.attempt, 1);
        assert_eq!(body.outcome, Outcome::Pass);
        assert_eq!(body.executor, identity);
        assert_ne!(body.executor, Digest32::ZERO);
        assert_eq!(body.termination, Termination::Ran(Ended::Exited(0)));
        assert_eq!(body.tool_calls_used, 1);
        let judges = &plan.packets()[index].judges;
        assert_eq!(body.judges.len(), judges.len());
        for (said, judge) in body.judges.iter().zip(judges) {
            assert_eq!(said.definition, judge_definition(judge));
            assert_eq!(said.verdict, Verdict::Pass);
        }
        assert_eq!(body.dispatch, Dispatch::Process);
        assert_eq!(body.refusal, None);
        // The attempt record before it names the same packet and executor.
        let attempt = &attempts[index];
        assert_eq!(attempt.body().plan, plan_sha);
        assert_eq!(attempt.body().packet, index as u32);
        assert_eq!(attempt.body().attempt, 1);
        assert_eq!(attempt.body().executor, identity);
        assert_eq!(attempt.body().dispatch, Dispatch::Process);
        assert_eq!(attempt.body().seq, 2 * index as u64);
        assert_eq!(attempt.body().prev, previous);
        assert_eq!(attempt.digest(), sha(&attempt.body().encode()));
        // The chain.
        assert_eq!(body.seq, 2 * index as u64 + 1);
        assert_eq!(body.prev, attempt.digest());
        assert_eq!(receipt.digest(), sha(&body.encode()));
        previous = receipt.digest();
    }
    assert_eq!(report.log().head(), previous);
    assert_eq!(report.plan_digest(), plan_sha);
    assert_eq!(plan_digest(&plan), plan_sha);
}

#[test]
fn the_exit_code_judge_sees_the_real_exit_code() {
    let dir = TempDir::new("exit-code");
    let mut store = store(dir.path(), "a");
    let plan = plan(vec![
        packet("is three", &[], vec![exit_is(3)], sh("exit 3")),
        packet("not zero", &[], vec![exit_is(0)], sh("exit 3")),
        packet("zero", &[], vec![exit_is(0)], sh("exit 0")),
    ]);
    let report = run_real(&plan, dir.path(), &mut store);
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Passed { receipt: 0 },
            PacketReport::Failed { receipt: 1 },
            PacketReport::Passed { receipt: 2 },
        ]
    );
    let r = report.log().receipts();
    assert_eq!(r[0].body().termination, Termination::Ran(Ended::Exited(3)));
    assert_eq!(r[1].body().termination, Termination::Ran(Ended::Exited(3)));
    assert_eq!(r[2].body().termination, Termination::Ran(Ended::Exited(0)));
    assert_eq!(r[1].body().judges[0].verdict, Verdict::Fail);
}

#[test]
fn a_failing_judge_gives_fail_and_blocks_dependents_which_are_reported_not_run_with_the_blocker() {
    let dir = TempDir::new("blocks");
    let mut store = store(dir.path(), "a");
    let plan = plan(vec![
        packet("fails", &[], vec![exit_is(0)], sh("exit 3")),
        packet("under", &[0], vec![exit_is(0)], sh("echo under")),
        packet("below", &[1], vec![exit_is(0)], sh("echo below")),
        packet("alone", &[], vec![exit_is(0)], sh("echo alone")),
    ]);
    let report = run_real(&plan, dir.path(), &mut store);
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Failed { receipt: 0 },
            PacketReport::NotRun { blocked_by: 0 },
            PacketReport::NotRun { blocked_by: 1 },
            PacketReport::Passed { receipt: 1 },
        ]
    );
    assert!(!report.passed_all());
    // The two packets that did not run left no receipt; the independent
    // packet ran after the failure.
    let packets: Vec<u32> = report
        .log()
        .receipts()
        .iter()
        .map(|r| r.body().packet)
        .collect();
    assert_eq!(packets, vec![0, 3]);
}

#[test]
fn a_failed_packet_has_a_receipt_that_says_what_happened() {
    let dir = TempDir::new("failed-receipt");
    let mut store = store(dir.path(), "a");
    let plan = plan(vec![packet(
        "fails",
        &[],
        vec![exit_is(0), contains("zzz")],
        sh("echo yyy; exit 3"),
    )]);
    let report = run_real(&plan, dir.path(), &mut store);
    let body = report.log().receipts()[0].body();
    assert_eq!(body.outcome, Outcome::Fail);
    assert_eq!(body.termination, Termination::Ran(Ended::Exited(3)));
    assert_eq!(body.output, sha(b"yyy\n"));
    let verdicts: Vec<Verdict> = body.judges.iter().map(|j| j.verdict).collect();
    assert_eq!(verdicts, vec![Verdict::Fail, Verdict::Fail]);
}

#[test]
fn a_diamond_with_two_failed_parents_reports_the_child_once_and_still_runs_the_independent_packet()
{
    let dir = TempDir::new("diamond");
    let mut store = store(dir.path(), "a");
    let plan = plan(vec![
        packet("a", &[], vec![exit_is(0)], sh("exit 1")),
        packet("b", &[], vec![exit_is(0)], sh("exit 2")),
        packet("c", &[0, 1], vec![exit_is(0)], sh("echo c")),
        packet("d", &[], vec![exit_is(0)], sh("echo d")),
    ]);
    let report = run_real(&plan, dir.path(), &mut store);
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Failed { receipt: 0 },
            PacketReport::Failed { receipt: 1 },
            PacketReport::NotRun { blocked_by: 0 },
            PacketReport::Passed { receipt: 2 },
        ]
    );
    // The independent root has one attempt and a receipt: it was run, not
    // skipped.
    let d = report.log().receipts()[2].body();
    assert_eq!((d.packet, d.attempt, d.outcome), (3, 1, Outcome::Pass));
    assert_eq!(report.packets().len(), plan.packets().len());
}

#[test]
fn passed_all_is_false_while_any_packet_did_not_pass() {
    let dir = TempDir::new("passed-all");
    let mut store = store(dir.path(), "a");
    let ok = plan(vec![
        packet("a", &[], vec![exit_is(0)], sh("echo a")),
        packet("b", &[0], vec![exit_is(0)], sh("echo b")),
    ]);
    assert!(run_real(&ok, dir.path(), &mut store).passed_all());
    let one_fails = plan(vec![
        packet("a", &[], vec![exit_is(0)], sh("echo a")),
        packet("b", &[0], vec![exit_is(0)], sh("exit 1")),
        packet("c", &[1], vec![exit_is(0)], sh("echo c")),
    ]);
    let report = run_real(&one_fails, dir.path(), &mut store);
    assert!(!report.passed_all());
    assert_eq!(report.packets().len(), 3);
}

#[test]
fn a_plan_with_a_judgeless_packet_cannot_be_built_so_it_cannot_run() {
    let judgeless: Vec<Packet> = vec![
        packet("fine", &[], vec![exit_is(0)], sh("echo a")),
        packet("no judge", &[0], vec![], sh("echo b")),
    ];
    let e = Plan::new(judgeless.clone()).unwrap_err();
    assert_eq!(
        e,
        OmError::Refused("harness.plan: a packet has no judge (packet=1, count=0)".to_string())
    );
    // Decoding the same packets from bytes is refused too, at the judge count
    // of packet 1.
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"om-harness-plan");
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&2u32.to_le_bytes());
    for p in &judgeless {
        bytes.extend_from_slice(&p.encode());
    }
    // header 17 + packet count 4, packet 0, then packet 1's label (4 + 8),
    // dependency count (4) and its one dependency (4).
    let at = 21 + judgeless[0].encode().len() + 12 + 4 + 4;
    let OmError::Refused(text) = Plan::decode(&bytes).unwrap_err() else {
        panic!("not a refusal");
    };
    assert!(
        text.starts_with(&format!(
            "harness.decode: a packet has no judge (offset={at}, packet=1"
        )),
        "{text}"
    );
}

#[test]
fn an_executor_that_cannot_start_the_program_escalates_with_a_receipt_that_says_so() {
    let dir = TempDir::new("no-program");
    let mut store = store(dir.path(), "a");
    let missing = "/nonexistent/om-harness-no-such-program";
    let plan = plan(vec![
        packet("missing", &[], vec![exit_is(0)], program(missing, &[])),
        packet("after", &[0], vec![exit_is(0)], sh("echo after")),
    ]);
    let identity = executor(dir.path()).identity();
    let report = run_real(&plan, dir.path(), &mut store);

    let PacketReport::Escalated {
        receipt: 0,
        cause: Escalation::ExecutorRefused { error },
    } = &report.packets()[0]
    else {
        panic!("{:?}", report.packets()[0]);
    };
    let OmError::Refused(text) = error else {
        panic!("{error:?}");
    };
    assert!(
        text.starts_with("harness.exec: the program cannot be started (program="),
        "{text}"
    );
    assert!(text.contains(missing), "{text}");
    assert_eq!(report.packets()[1], PacketReport::NotRun { blocked_by: 0 });

    let body = report.log().receipts()[0].body();
    assert_eq!(body.outcome, Outcome::Escalate);
    assert_eq!(body.termination, Termination::Refused);
    assert_eq!(body.executor, identity);
    assert_eq!(body.tool_calls_used, 1);
    assert_eq!(body.output, hex(EMPTY_SHA));
    assert_eq!(body.judges[0].verdict, Verdict::Fail);
}

/// A plan of one command with a short wall budget.
fn budgeted(script: &str, wall_millis: u64, judges: Vec<JudgeKind>) -> Plan {
    let mut p = packet("budgeted", &[], judges, sh(script));
    p.budget = Budget {
        tool_calls: 1,
        wall_millis,
    };
    plan(vec![p])
}

#[test]
fn a_command_over_its_wall_budget_is_killed_and_the_receipt_says_it_failed_by_time() {
    let dir = TempDir::new("timeout");
    let mut store = store(dir.path(), "a");
    let plan = budgeted("sleep 10", 300, vec![exit_is(0)]);
    let started = Instant::now();
    let report = run_real(&plan, dir.path(), &mut store);
    let took = started.elapsed();
    assert!(
        took >= Duration::from_millis(300),
        "returned before its budget: {took:?}"
    );
    assert!(
        took < Duration::from_secs(8),
        "the 10 s sleep was not killed: {took:?}"
    );
    assert_eq!(report.packets(), &[PacketReport::Failed { receipt: 0 }]);
    let body = report.log().receipts()[0].body();
    assert_eq!(body.outcome, Outcome::Fail);
    assert_eq!(body.termination, Termination::Ran(Ended::TimedOut));
    assert_eq!(body.judges[0].verdict, Verdict::Fail);
}

#[test]
fn a_timed_out_command_keeps_the_output_it_wrote_but_no_judge_accepts_it() {
    let dir = TempDir::new("partial");
    let mut store = store(dir.path(), "a");
    let plan = budgeted("printf partial; sleep 10", 1500, vec![contains("partial")]);
    let report = run_real(&plan, dir.path(), &mut store);
    let body = report.log().receipts()[0].body();
    assert_eq!(body.termination, Termination::Ran(Ended::TimedOut));
    assert_eq!(body.output, sha(b"partial"));
    assert_eq!(body.output_len, 7);
    assert_eq!(
        store.get(&body.output).unwrap().as_deref(),
        Some(&b"partial"[..])
    );
    assert_eq!(body.judges[0].verdict, Verdict::Fail);
    assert_eq!(body.outcome, Outcome::Fail);
}

#[test]
fn a_command_that_leaves_a_child_holding_stdout_still_returns_at_its_deadline() {
    let dir = TempDir::new("grandchild");
    let mut store = store(dir.path(), "a");
    // The shell waits for a background sleep that keeps the pipe open after
    // the shell itself is killed.
    let plan = budgeted("sleep 6 & wait", 300, vec![exit_is(0)]);
    let started = Instant::now();
    let report = run_real(&plan, dir.path(), &mut store);
    let took = started.elapsed();
    assert!(took < Duration::from_secs(5), "{took:?}");
    let body = report.log().receipts()[0].body();
    assert_eq!(body.termination, Termination::Ran(Ended::TimedOut));
    assert_eq!(body.outcome, Outcome::Fail);
}

#[test]
fn running_the_same_plan_twice_gives_byte_identical_logs_and_equal_heads() {
    let dir = TempDir::new("determinism");
    let plan = plan(vec![
        packet(
            "hello",
            &[],
            vec![exit_is(0), contains("ell")],
            program("/bin/echo", &["hello"]),
        ),
        packet("fails", &[0], vec![exit_is(0)], sh("echo before; exit 4")),
        packet("blocked", &[1], vec![exit_is(0)], sh("echo never")),
        packet(
            "text",
            &[],
            vec![exit_is(0), JudgeKind::OutputLengthWithin { lo: 1, hi: 40 }],
            sh("printf 'a b\\nc'"),
        ),
    ]);
    let first = run_real(&plan, dir.path(), &mut store(dir.path(), "first"));
    let second = run_real(&plan, dir.path(), &mut store(dir.path(), "second"));
    assert_eq!(first.packets(), second.packets());
    assert_eq!(first.log().encode(), second.log().encode());
    assert_eq!(first.log().head(), second.log().head());
    assert_ne!(first.log().head(), Digest32::ZERO);
    // And the run is not trivially empty: two receipts passed, one failed.
    let outcomes: Vec<Outcome> = first
        .log()
        .receipts()
        .iter()
        .map(|r| r.body().outcome)
        .collect();
    assert_eq!(outcomes, vec![Outcome::Pass, Outcome::Fail, Outcome::Pass]);
}

#[test]
fn the_executor_identity_in_receipts_changes_with_the_configuration() {
    let dir = TempDir::new("identity-change");
    let other = TempDir::new("identity-other");
    let plan = plan(vec![packet("a", &[], vec![exit_is(0)], sh("echo a"))]);
    let one = run_real(&plan, dir.path(), &mut store(dir.path(), "a"));
    let two = run_real(&plan, other.path(), &mut store(other.path(), "a"));
    let (a, b) = (
        one.log().receipts()[0].body().executor,
        two.log().receipts()[0].body().executor,
    );
    assert_ne!(a, b);
    assert_eq!(
        a,
        ProcessExecutor::new(config(dir.path())).unwrap().identity()
    );
}
