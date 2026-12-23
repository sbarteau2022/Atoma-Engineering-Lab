//! Gate G-HAR-1: with no live executor no Pass receipt can be minted.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::ir::harness::{Digest32, JudgeKind, Outcome, Plan, Termination, Verdict};
use om_harness::{DeliverableStore, Engine, Escalation, PacketReport, ReceiptLog};
use om_ir::{HoleId, OmError};

/// Judges that a real `echo hi` satisfies, and that the empty output
/// satisfies too: only the missing executor can be why nothing passes.
fn satisfiable_judges() -> Vec<JudgeKind> {
    vec![
        exit_is(0),
        JudgeKind::OutputLengthWithin { lo: 0, hi: 10 },
        JudgeKind::OutputDigestEquals(hex(EMPTY_SHA)),
    ]
}

/// Two independent roots, a packet under the first and one under both others.
fn four_packet_plan() -> Plan {
    let echo = || program("/bin/echo", &["hi"]);
    plan(vec![
        packet("a", &[], satisfiable_judges(), echo()),
        packet("b", &[], satisfiable_judges(), echo()),
        packet("c", &[0], satisfiable_judges(), echo()),
        packet("d", &[1, 2], satisfiable_judges(), echo()),
    ])
}

fn message(e: OmError) -> String {
    match e {
        OmError::Refused(text) => text,
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn without_an_executor_no_packet_passes_and_every_packet_is_reported() {
    let dir = TempDir::new("no-executor");
    let mut store = store(dir.path(), "a");
    let plan = four_packet_plan();
    let report = Engine::without_executor().run(&plan, &mut store).unwrap();

    let hole = || Escalation::NoExecutor {
        hole: HoleId::Harness01,
    };
    assert_eq!(
        report.packets(),
        &[
            PacketReport::Escalated {
                receipt: 0,
                cause: hole()
            },
            PacketReport::Escalated {
                receipt: 1,
                cause: hole()
            },
            PacketReport::NotRun { blocked_by: 0 },
            PacketReport::NotRun { blocked_by: 1 },
        ]
    );
    assert!(!report.passed_all());

    let receipts = report.log().receipts();
    assert_eq!(
        receipts.len(),
        2,
        "a packet that did not run has no receipt"
    );
    let passes = receipts
        .iter()
        .filter(|r| r.body().outcome == Outcome::Pass)
        .count();
    assert_eq!(passes, 0);
    for (index, receipt) in receipts.iter().enumerate() {
        let body = receipt.body();
        assert_eq!(body.packet, index as u32);
        assert_eq!(body.outcome, Outcome::Escalate);
        assert_eq!(body.termination, Termination::NotRun);
        assert_eq!(body.executor, Digest32::ZERO);
        assert_eq!(body.output, hex(EMPTY_SHA));
        assert_eq!(body.output_len, 0);
        assert_eq!(body.tool_calls_used, 0);
        assert_eq!(body.judges.len(), 3);
        assert!(body.judges.iter().all(|j| j.verdict == Verdict::Fail));
    }
    assert_eq!(store.get(&hex(EMPTY_SHA)).unwrap(), Some(Vec::new()));
}

#[test]
fn the_hole_the_report_names_is_h_harness_01_in_section_3_6() {
    let dir = TempDir::new("hole");
    let mut store = store(dir.path(), "a");
    let report = Engine::without_executor()
        .run(&four_packet_plan(), &mut store)
        .unwrap();
    let PacketReport::Escalated {
        cause: Escalation::NoExecutor { hole },
        ..
    } = &report.packets()[0]
    else {
        panic!("{:?}", report.packets()[0]);
    };
    assert_eq!(hole.code(), "H-HARNESS-01");
    assert_eq!(hole.section(), "3.6");
    assert_eq!(
        OmError::hole(*hole).to_string(),
        "hole H-HARNESS-01: specified in ONE_MIND.md section 3.6, not built"
    );
}

/// The real log of a run with no executor and its head.
fn real_escalated_log() -> (Plan, ReceiptLog, Digest32) {
    let dir = TempDir::new("real-escalated");
    let mut store = store(dir.path(), "a");
    let plan = four_packet_plan();
    let report = Engine::without_executor().run(&plan, &mut store).unwrap();
    let log = report.log().clone();
    let head = log.head();
    (plan, log, head)
}

#[test]
fn decoding_a_hand_forged_pass_log_is_refused_against_the_real_head() {
    let (plan, real, real_head) = real_escalated_log();
    let forged_bodies = vec![
        forged_pass(&plan, 0, b"hi\n"),
        forged_pass(&plan, 1, b"hi\n"),
    ];
    let (bytes, forged_head) = forge_log(forged_bodies);
    assert_ne!(forged_head, real_head);
    assert_eq!(real.receipts().len(), 2);

    let text = message(ReceiptLog::decode_verified(&bytes, real_head).unwrap_err());
    assert_eq!(
        text,
        format!(
            "harness.log: the log's head is not the head the caller holds \
             (entries=2, found_head={forged_head}, expected_head={real_head})"
        )
    );
}

#[test]
fn a_forged_chain_that_is_consistent_with_itself_verifies_only_against_its_own_head() {
    // This is the stated limit, shown rather than hidden: the chain has no
    // key, so a forger who also controls the head the caller compares with
    // gets a log that verifies.
    let (plan, _, _) = real_escalated_log();
    let (bytes, forged_head) = forge_log(vec![forged_pass(&plan, 0, b"hi\n")]);
    let log = ReceiptLog::decode_verified(&bytes, forged_head).unwrap();
    assert_eq!(log.receipts()[0].body().outcome, Outcome::Pass);
    assert!(ReceiptLog::decode_verified(&bytes, Digest32::ZERO).is_err());
}

#[test]
fn editing_a_real_receipts_outcome_in_the_log_bytes_is_caught_at_that_receipt() {
    let (_, log, head) = real_escalated_log();
    let bytes = log.encode();
    assert!(ReceiptLog::decode_verified(&bytes, head).is_ok());

    let old = log.receipts()[1].body().clone();
    let mut new = old.clone();
    new.outcome = Outcome::Pass;
    let tampered = patch_body(&bytes, 1, &old, &new);
    let text = message(ReceiptLog::decode_verified(&tampered, head).unwrap_err());
    assert!(
        text.starts_with("harness.log: an entry's digest is not the digest of its bytes (entry=1,"),
        "{text}"
    );
}

#[test]
fn a_text_file_of_pass_lines_is_not_a_log() {
    // The shape the old harness resumed from: one hand-typed line per packet.
    let text = b"receipt packet=a attempt=1 outcome=PASS judges=judge-pass\n\
                 receipt packet=b attempt=1 outcome=PASS judges=x\n";
    let e = ReceiptLog::decode_verified(text, Digest32::ZERO).unwrap_err();
    assert_eq!(
        message(e),
        "harness.log: the input is not a receipt log (offset=0, expected=om-harness-log)"
    );
}

#[test]
fn a_run_with_no_executor_gives_the_same_report_each_time() {
    let dir = TempDir::new("repeat");
    let plan = four_packet_plan();
    let first = Engine::without_executor()
        .run(&plan, &mut store(dir.path(), "a"))
        .unwrap();
    let second = Engine::without_executor()
        .run(&plan, &mut store(dir.path(), "b"))
        .unwrap();
    assert_eq!(first.packets(), second.packets());
    assert_eq!(first.log().head(), second.log().head());
    assert_ne!(first.log().head(), Digest32::ZERO);
}
