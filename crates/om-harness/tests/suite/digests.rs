//! The digest functions, checked against `sha256sum` output.
//!
//! Provenance: written in this repository (first added in commit dfa1b77,
//! 2026-12-13, "om-harness: tests on real processes and real stores").

use crate::common::*;
use om_harness::ir::harness::{
    JudgeKind, ATTEMPT_MAGIC, ATTEMPT_VERSION, PLAN_MAGIC, PLAN_VERSION, RECEIPT_MAGIC,
    RECEIPT_VERSION,
};
use om_harness::{
    empty_output_digest, judge_digest, plan_digest, sha256, JUDGE_DIGEST_SCHEME, LOG_MAGIC,
    LOG_VERSION,
};

#[test]
fn sha256_agrees_with_sha256sum_on_known_bytes() {
    assert_eq!(sha256(HELLO), hex(HELLO_SHA));
    assert_eq!(sha256(ONETWO), hex(ONETWO_SHA));
    assert_eq!(sha256(THREE), hex(THREE_SHA));
    assert_eq!(sha256(b""), hex(EMPTY_SHA));
    assert_eq!(empty_output_digest(), hex(EMPTY_SHA));
}

#[test]
fn a_judge_digest_covers_its_kind_and_every_parameter() {
    assert_eq!(JUDGE_DIGEST_SCHEME, "om-harness-judge-v1");
    let judges = [
        JudgeKind::ExitCodeEquals(0),
        JudgeKind::ExitCodeEquals(1),
        JudgeKind::OutputDigestEquals(hex(HELLO_SHA)),
        JudgeKind::OutputDigestEquals(hex(THREE_SHA)),
        JudgeKind::OutputContains(b"a".to_vec()),
        JudgeKind::OutputContains(b"b".to_vec()),
        JudgeKind::OutputLengthWithin { lo: 1, hi: 2 },
        JudgeKind::OutputLengthWithin { lo: 1, hi: 3 },
        JudgeKind::OutputLengthWithin { lo: 2, hi: 2 },
    ];
    for (i, a) in judges.iter().enumerate() {
        assert_eq!(judge_digest(a), judge_definition(a), "{a:?}");
        for b in &judges[i + 1..] {
            assert_ne!(judge_digest(a), judge_digest(b), "{a:?} / {b:?}");
        }
    }
}

#[test]
fn the_plan_digest_is_the_sha256_of_the_plan_encoding() {
    let plan = three_packet_plan();
    assert_eq!(plan_digest(&plan), sha256(&plan.encode()));
    assert_eq!(plan_digest(&plan), sha(&plan.encode()));
}

#[test]
fn the_kind_tags_and_versions_are_the_ones_the_specification_names() {
    assert_eq!(PLAN_MAGIC, b"om-harness-plan");
    assert_eq!(PLAN_VERSION, 2);
    assert_eq!(RECEIPT_MAGIC, b"om-harness-receipt");
    assert_eq!(RECEIPT_VERSION, 2);
    assert_eq!(ATTEMPT_MAGIC, b"om-harness-attempt");
    assert_eq!(ATTEMPT_VERSION, 1);
    assert_eq!(LOG_MAGIC, b"om-harness-log");
    assert_eq!(LOG_VERSION, 2);
    // A plan and a receipt cannot share a digest: their bytes start with
    // different kind tags.
    let plan = three_packet_plan();
    assert!(plan.encode().starts_with(PLAN_MAGIC));
}
