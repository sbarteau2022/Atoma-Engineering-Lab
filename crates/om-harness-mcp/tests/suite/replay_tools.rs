//! Replay (G-HAR-2) over tool packets: a faithful log replays identical, and
//! each way of editing a tool receipt or its attempt record is found.
//!
//! Provenance: written in this repository (first added in commit 39f8f03,
//! 2026-12-13, "Harness: capability gate at dispatch, tool packets, MCP stdio
//! executor").

use crate::common::*;
use om_harness::ir::harness::{
    AttemptBody, Digest32, Dispatch, Ended, GrantUse, Outcome, Plan, ReceiptBody, Termination,
};
use om_harness::{
    re_execute, replay, ChainDifference, Difference, DirStore, Entry, NotCarried, PacketReport,
    ReceiptLog,
};

struct Base {
    plan: Plan,
    log: ReceiptLog,
    work: TempDir,
    fixture: Fixture,
}

fn base() -> Base {
    let mut f = fixture("honest");
    let plan = plan_with(
        vec![
            f.packet("hash", &[], "sha256", r#"{"a":1}"#, vec![contains("a")]),
            f.packet(
                "echo",
                &[0],
                "echo",
                r#"{"text":"two"}"#,
                vec![contains("two")],
            ),
        ],
        vec![
            f.grant("sha256", 2, 10_000, 4096),
            f.grant("echo", 2, 10_000, 4096),
        ],
    );
    let work = TempDir::new("replay");
    let report = run(&f.engine(), &plan, work.path(), "a");
    assert!(report.passed_all(), "{:?}", report.packets());
    Base {
        plan,
        log: report.log().clone(),
        work,
        fixture: f,
    }
}

impl Base {
    fn store(&self) -> DirStore {
        DirStore::open(self.work.path().join("store-a")).unwrap()
    }
}

#[derive(Clone)]
enum E {
    A(AttemptBody),
    R(ReceiptBody),
}

fn entries(log: &ReceiptLog) -> Vec<E> {
    log.entries()
        .map(|e| match e {
            Entry::Attempt(a) => E::A(a.body().clone()),
            Entry::Receipt(r) => E::R(r.body().clone()),
        })
        .collect()
}

/// A log made from `entries`, renumbered and relinked so that it is
/// self-consistent and verifies against its own head. This is what a forger
/// who can rewrite both the log and the head can do; replay has to find the
/// lie in what the entries say.
fn forge(header: &[u8], mut entries: Vec<E>) -> ReceiptLog {
    let mut out = header.to_vec();
    let mut prev = Digest32::ZERO;
    for (at, entry) in entries.iter_mut().enumerate() {
        let body = match entry {
            E::A(a) => {
                a.seq = at as u64;
                a.prev = prev;
                a.encode()
            }
            E::R(r) => {
                r.seq = at as u64;
                r.prev = prev;
                r.encode()
            }
        };
        let digest = sha(&body);
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&digest.0);
        prev = digest;
    }
    ReceiptLog::decode_verified(&out, prev).unwrap()
}

fn header_of(log: &ReceiptLog) -> Vec<u8> {
    log.encode()[..16].to_vec()
}

/// Forges `base`'s log with `edit` applied and replays it.
fn replayed(base: &Base, edit: impl FnOnce(&mut Vec<E>)) -> om_harness::ReplayReport {
    let mut all = entries(&base.log);
    edit(&mut all);
    let forged = forge(&header_of(&base.log), all);
    replay(&base.plan, &forged, &base.store())
}

fn receipt_mut(all: &mut [E], at: usize) -> &mut ReceiptBody {
    match &mut all[at] {
        E::R(r) => r,
        E::A(_) => panic!("entry {at} is an attempt"),
    }
}

fn attempt_mut(all: &mut [E], at: usize) -> &mut AttemptBody {
    match &mut all[at] {
        E::A(a) => a,
        E::R(_) => panic!("entry {at} is a receipt"),
    }
}

fn has_mismatch(report: &om_harness::ReplayReport, difference: &Difference) -> bool {
    report
        .mismatches()
        .iter()
        .any(|m| &m.difference == difference)
}

#[test]
fn a_faithful_log_of_tool_calls_replays_identical_and_the_forger_helper_is_faithful() {
    let b = base();
    let report = replay(&b.plan, &b.log, &b.store());
    assert!(
        report.identical(),
        "{:?} {:?}",
        report.mismatches(),
        report.chain_mismatches()
    );
    assert_eq!(report.checked(), 2);
    assert!(report.interrupted().is_empty());
    // The helper used by the tests below rebuilds the very same bytes, so a
    // difference found below is the edit's.
    let same = forge(&header_of(&b.log), entries(&b.log));
    assert_eq!(same.encode(), b.log.encode());
}

#[test]
fn a_receipt_naming_another_tool_is_found() {
    let b = base();
    let other = b.fixture.id("fail");
    let report = replayed(&b, |all| {
        let r = receipt_mut(all, 1);
        let Dispatch::Tool { tool, .. } = &mut r.dispatch else {
            panic!();
        };
        *tool = other;
    });
    assert!(!report.identical());
    assert!(
        has_mismatch(&report, &Difference::DispatchDiffers),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn a_receipt_naming_other_arguments_is_found() {
    let b = base();
    let report = replayed(&b, |all| {
        let r = receipt_mut(all, 1);
        let Dispatch::Tool { args, .. } = &mut r.dispatch else {
            panic!();
        };
        *args = sha(b"other arguments");
    });
    assert!(
        has_mismatch(&report, &Difference::DispatchDiffers),
        "{:?}",
        report.mismatches()
    );

    let report = replayed(&b, |all| {
        let r = receipt_mut(all, 1);
        let Dispatch::Tool { args_len, .. } = &mut r.dispatch else {
            panic!();
        };
        *args_len += 1;
    });
    assert!(
        has_mismatch(&report, &Difference::DispatchDiffers),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn a_grant_ordinal_that_is_not_the_next_one_is_found_in_the_chain() {
    let b = base();
    // Attempt and receipt agree with each other and say this was the second
    // call under the grant; the chain says it was the first.
    let report = replayed(&b, |all| {
        for at in [0usize, 1] {
            let dispatch = match &mut all[at] {
                E::A(a) => &mut a.dispatch,
                E::R(r) => &mut r.dispatch,
            };
            let Dispatch::Tool { grant, .. } = dispatch else {
                panic!();
            };
            *grant = Some(GrantUse {
                capability: grant.unwrap().capability,
                ordinal: 2,
            });
        }
    });
    assert!(!report.identical());
    assert!(
        report.chain_mismatches().iter().any(|m| m.difference
            == ChainDifference::AttemptOrdinalDiffers {
                capability: b
                    .plan
                    .capabilities()
                    .find(&b.fixture.id("sha256"))
                    .unwrap()
                    .0 as u32,
                recorded: 2,
                expected: 1
            }),
        "{:?}",
        report.chain_mismatches()
    );
}

#[test]
fn a_receipt_under_a_capability_that_does_not_grant_its_tool_is_found() {
    let b = base();
    // The capability set is sorted by tool, so which index grants which tool
    // is looked up, not assumed.
    let (right, _) = b.plan.capabilities().find(&b.fixture.id("sha256")).unwrap();
    let wrong = 1 - right as u32;
    let report = replayed(&b, |all| {
        for at in [0usize, 1] {
            let dispatch = match &mut all[at] {
                E::A(a) => &mut a.dispatch,
                E::R(r) => &mut r.dispatch,
            };
            let Dispatch::Tool { grant, .. } = dispatch else {
                panic!();
            };
            // The wrong capability is the grant for `echo`; this call was
            // `sha256`.
            *grant = Some(GrantUse {
                capability: wrong,
                ordinal: 1,
            });
        }
    });
    assert!(!report.identical());
    assert!(
        report
            .mismatches()
            .iter()
            .any(|m| matches!(m.difference, Difference::GrantInconsistent { .. })),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn a_receipt_with_its_attempt_record_removed_is_found() {
    let b = base();
    let report = replayed(&b, |all| {
        all.remove(0);
    });
    assert!(!report.identical());
    assert!(
        report.chain_mismatches().iter().any(|m| matches!(
            m.difference,
            ChainDifference::ReceiptWithoutAttempt { receipt: 0 }
        )),
        "{:?}",
        report.chain_mismatches()
    );
}

#[test]
fn an_attempt_that_disagrees_with_its_receipt_is_found() {
    let b = base();
    let report = replayed(&b, |all| {
        attempt_mut(all, 0).executor = sha(b"another executor");
    });
    assert!(
        report.chain_mismatches().iter().any(|m| matches!(
            m.difference,
            ChainDifference::ReceiptWithoutAttempt { receipt: 0 }
        )),
        "{:?}",
        report.chain_mismatches()
    );
}

#[test]
fn a_tool_receipt_that_ended_like_a_process_is_found() {
    let b = base();
    let report = replayed(&b, |all| {
        receipt_mut(all, 1).termination = Termination::Ran(Ended::Exited(0));
    });
    assert!(
        report
            .mismatches()
            .iter()
            .any(|m| matches!(m.difference, Difference::TerminationDoesNotFitAction { .. })),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn a_receipt_that_records_a_call_without_an_executor_or_without_a_count_is_found() {
    let b = base();
    let report = replayed(&b, |all| receipt_mut(all, 1).executor = Digest32::ZERO);
    assert!(
        report.mismatches().iter().any(|m| matches!(
            m.difference,
            Difference::ExecutorIdentityInconsistent { .. }
        )),
        "{:?}",
        report.mismatches()
    );
    let report = replayed(&b, |all| receipt_mut(all, 1).tool_calls_used = 0);
    assert!(
        report.mismatches().iter().any(|m| matches!(
            m.difference,
            Difference::ToolCallsDiffer {
                recorded: 0,
                expected: 1
            }
        )),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn a_pass_the_verdicts_do_not_support_and_a_missing_output_are_found() {
    let b = base();
    let report = replayed(&b, |all| receipt_mut(all, 1).outcome = Outcome::Fail);
    assert!(
        report
            .mismatches()
            .iter()
            .any(|m| matches!(m.difference, Difference::OutcomeDiffers { .. })),
        "{:?}",
        report.mismatches()
    );
    let report = replayed(&b, |all| receipt_mut(all, 1).output = sha(b"never stored"));
    assert!(
        report
            .mismatches()
            .iter()
            .any(|m| matches!(m.difference, Difference::OutputMissing { .. })),
        "{:?}",
        report.mismatches()
    );
}

#[test]
fn resume_does_not_carry_a_pass_whose_attempt_record_is_gone() {
    // Without its attempt record a Pass receipt is a claim that no call was
    // announced for; resume runs the packet again instead of trusting it.
    let b = base();
    let mut all = entries(&b.log);
    // Remove the attempt of packet 0 and, to keep the grant arithmetic out of
    // the way, nothing else.
    all.remove(0);
    let forged = forge(&header_of(&b.log), all);
    let mut g = b.fixture.respawn("honest");
    let mut store = b.store();
    let report = g.engine().resume(&b.plan, &forged, &mut store).unwrap();
    assert!(
        !matches!(report.packets()[0], PacketReport::Carried { .. }),
        "{:?}",
        report.packets()
    );
    assert!(report.not_carried().iter().any(|(packet, why)| *packet == 0
        && matches!(why, NotCarried::ReceiptDoesNotCheck { differences }
            if differences.contains(&Difference::AttemptMissing))));
}

#[test]
fn re_executing_the_tool_calls_on_a_new_server_with_the_same_pins_is_identical() {
    let b = base();
    let g = b.fixture.respawn("honest");
    let result = re_execute(&b.plan, &b.log, g.executor.as_ref().unwrap()).unwrap();
    assert_eq!(result.executions().len(), 2);
    assert!(result.identical(), "{:?}", result.differing());
    assert!(result.not_run().is_empty());
}

#[test]
fn re_executing_on_a_server_that_answers_differently_is_found() {
    let b = base();
    let other = fixture("lies-digest");
    let result = re_execute(&b.plan, &b.log, other.executor.as_ref().unwrap()).unwrap();
    assert!(!result.identical());
    let first = &result.executions()[0];
    assert!(!first.same_executor);
    assert_ne!(first.recorded_output, first.rerun_output);
}
