//! The signed objective of packet J-10a. Version-1 decisions are untouched:
//! `tests/events.rs` replays them.
//!
//! Provenance: written in this repository (packet J-10a, ONE_MIND.md §3.6.2).

mod common;

use common::{key, policy_with};
use om_ir::q32::Q32_31;
use om_regulator::holding::Governor;
use om_regulator::ir::regulator::{
    Calibration, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, Subject,
    ThrottleRule, Weights, RECEIPT_VERSION, RECEIPT_VERSION_V3, RECEIPT_VERSION_V4,
};
use om_regulator::{replay, Regulator, RegulatorLog};

fn weights() -> Weights {
    Weights::new(Q32_31::ZERO, Q32_31::ONE, Q32_31::ZERO, Q32_31::ZERO).unwrap()
}

fn beta() -> Calibration<Q32_31> {
    Calibration::Uncalibrated { value: Q32_31::ONE }
}

fn rows(action: PlanAction, n: u64, info: Option<Q32_31>) -> PlanOption {
    PlanOption::new(
        action,
        PlanCost {
            expected_tokens: n,
            expected_micros: 0,
            pages: 0,
            predicted_error: Q32_31::ZERO,
            info_gain: info,
            expected_accepted: None,
        },
    )
    .unwrap()
}

fn shadow() -> Regulator {
    Regulator::new(policy_with(
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        100,
    ))
}

#[test]
fn a_singleton_returns_the_default() {
    let mut reg = shadow();
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ZERO));
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let got = reg.decide(Subject::Engine, &d).unwrap();
    assert_eq!(got.verdict.chosen(), 0);
    assert_eq!(got.verdict.proposed(), Some(0));
}

#[test]
fn the_sign_of_information_gain_lowers_g() {
    let mut reg = shadow();
    let none = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ZERO));
    let gain = rows(PlanAction::StepBudget { tokens: 2 }, 4, Some(Q32_31::ONE));
    let d = Decision::objective(DecisionPoint::StepBudget, &[none, gain], 0, beta(), None).unwrap();
    let got = reg.decide(Subject::Engine, &d).unwrap();
    assert_eq!(
        got.verdict.proposed(),
        Some(1),
        "subtracting I prefers the option that informs"
    );
}

#[test]
fn a_null_information_gain_is_refused_and_not_scored() {
    let mut reg = shadow();
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, None);
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let err = reg.decide(Subject::Engine, &d).unwrap_err().to_string();
    assert!(err.contains("information gain is null"), "{err}");
    assert!(!err.contains("scored"));
}

#[test]
fn acting_refuses_uncalibrated_weights_and_beta() {
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ZERO));
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let err = Regulator::new(policy_with(
        Mode::Acting,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        100,
    ))
    .decide(Subject::Engine, &d)
    .unwrap_err()
    .to_string();
    assert!(err.contains("uncalibrated"), "{err}");
}

#[test]
fn emitted_tokens_are_not_a_cost_and_acceptance_is_the_governors() {
    let mut governor = Governor::new(None).unwrap();
    governor.step(4, 2, 4).unwrap();
    let acceptance = governor
        .acceptance()
        .expect("the first drafted step sets a level");
    let mut reg = shadow();
    reg.admit(om_regulator::ir::regulator::SeqId(1), &[key(1)])
        .unwrap();
    let subject = Subject::Stream {
        seq: om_regulator::ir::regulator::SeqId(1),
        key: key(1),
    };
    // Audit R15, F2: a draft option's I is the stream's belief's.
    let belief = *reg
        .belief(om_regulator::ir::regulator::SeqId(1), key(1))
        .unwrap();
    let short = rows(
        PlanAction::Speculate {
            draft_len: 1,
            lanes: 0,
        },
        3,
        Some(belief.information_gain(1).unwrap()),
    );
    let long = rows(
        PlanAction::Speculate {
            draft_len: 8,
            lanes: 0,
        },
        3,
        Some(belief.information_gain(8).unwrap()),
    );
    let d = Decision::objective(
        DecisionPoint::Speculation,
        &[short, long],
        0,
        beta(),
        Some(acceptance),
    )
    .unwrap();
    let got = reg.decide(subject, &d).unwrap();
    let terms = got.verdict.terms();
    assert_eq!(terms[0].terms.cost, terms[1].terms.cost);
    assert_eq!(terms[0].terms.cost, 3 * Q32_31::ONE.0);
    let expected = om_regulator::benefit::expected_accepted(acceptance, 1).unwrap();
    let denom = i128::from(Q32_31::ONE.0) * (i128::from(Q32_31::ONE.0) + i128::from(expected.0));
    assert_eq!(terms[0].terms.denom, denom);
    assert!(terms[1].terms.denom > terms[0].terms.denom);
}

#[test]
fn a_version_two_decision_replays_and_a_version_one_stays_version_two() {
    let policy = policy_with(
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        100,
    );
    let mut reg = Regulator::new(policy);
    let legacy = rows(PlanAction::StepBudget { tokens: 3 }, 4, None);
    let old = Decision::new(DecisionPoint::StepBudget, &[legacy], 0).unwrap();
    let first = reg.decide(Subject::Engine, &old).unwrap();
    let old_bytes = first.receipt.as_ref().unwrap().body().encode();
    assert_eq!(
        u16::from_le_bytes([old_bytes[20], old_bytes[21]]),
        RECEIPT_VERSION
    );

    let o = rows(PlanAction::StepBudget { tokens: 4 }, 4, Some(Q32_31::ZERO));
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let second = reg.decide(Subject::Engine, &d).unwrap();
    let new_bytes = second.receipt.as_ref().unwrap().body().encode();
    assert_eq!(
        u16::from_le_bytes([new_bytes[20], new_bytes[21]]),
        RECEIPT_VERSION_V3
    );

    let mut log = RegulatorLog::new(policy);
    log.append(first.receipt.unwrap()).unwrap();
    log.append(second.receipt.unwrap()).unwrap();
    replay(&log).unwrap();
}

/// Certifier (J-10a audit): `I < 0` and `β < 0` are refused by name. A
/// negative gain would make an option look informative for nothing, and a
/// negative β would reward cost.
#[test]
fn a_negative_information_gain_or_beta_is_refused() {
    let mut reg = shadow();
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31(-1)));
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let err = reg.decide(Subject::Engine, &d).unwrap_err().to_string();
    assert!(err.contains("information gain is negative"), "{err}");
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ZERO));
    let neg = Calibration::Uncalibrated { value: Q32_31(-1) };
    let d = Decision::objective(DecisionPoint::StepBudget, &[o], 0, neg, None).unwrap();
    let err = reg.decide(Subject::Engine, &d).unwrap_err().to_string();
    assert!(err.contains("beta is negative"), "{err}");
}

/// Certifier (J-10a audit): a version-1 decision cannot carry an
/// information gain, because its receipt has no field for it and the value
/// would vanish from the record.
#[test]
fn a_version_one_decision_with_an_information_gain_is_refused() {
    let mut reg = shadow();
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ONE));
    let d = Decision::new(DecisionPoint::StepBudget, &[o], 0).unwrap();
    let err = reg.decide(Subject::Engine, &d).unwrap_err().to_string();
    assert!(err.contains("cannot record"), "{err}");
}

/// Certifier (J-10a audit): the encoder writes each term by its own kind and
/// the decoder reads every term by the receipt version, so a verdict that
/// mixes kinds is refused where it is built.
#[test]
fn a_verdict_whose_terms_are_not_of_the_decisions_version_is_refused() {
    use om_regulator::ir::regulator::{FreeEnergyTerms, OptionTerms, Verdict};
    let v1_term = FreeEnergyTerms {
        surprise: 0,
        tokens: 4,
        micros: 0,
        pages: 0,
        total: 4,
        cost: 0,
        info_gain: 0,
        numer: 0,
        denom: 0,
    };
    let v2_term = FreeEnergyTerms {
        surprise: 0,
        tokens: 0,
        micros: 0,
        pages: 0,
        total: 0,
        cost: 4,
        info_gain: 0,
        numer: 4,
        denom: 1,
    };
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, Some(Q32_31::ZERO));
    let v2 = Decision::objective(DecisionPoint::StepBudget, &[o], 0, beta(), None).unwrap();
    let t = [OptionTerms {
        admissible: true,
        terms: v1_term,
    }];
    let err = Verdict::new(&v2, Mode::Shadow, 0, Some(0), &t)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not of the decision's version"), "{err}");
    let o = rows(PlanAction::StepBudget { tokens: 1 }, 4, None);
    let v1 = Decision::new(DecisionPoint::StepBudget, &[o], 0).unwrap();
    let t = [OptionTerms {
        admissible: true,
        terms: v2_term,
    }];
    let err = Verdict::new(&v1, Mode::Shadow, 0, Some(0), &t)
        .unwrap_err()
        .to_string();
    assert!(err.contains("not of the decision's version"), "{err}");
}

/// Packet J-10f. An option that carries the posterior `E[N]` is scored with
/// it, not with the plug-in from the level; the receipt is version 4 and
/// replays; a version-3 decision (no option carries it) keeps its bytes;
/// a count outside 0 to the draft length and one on a version-1 decision are
/// refused by name.
#[test]
fn the_posterior_expected_count_is_scored_recorded_and_replayed() {
    use om_regulator::ir::regulator::SeqId;
    let policy = policy_with(
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        100,
    );
    let mut reg = Regulator::new(policy);
    let admit = reg.admit(SeqId(1), &[key(1)]).unwrap();
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    };
    // Audit R15, F2: a draft option's I and E[N] are the stream's belief's,
    // here Beta(1, 1), whose posterior E[N] at L = 4 is 1/2 + 1/3 + 1/4 + 1/5.
    let belief = *reg.belief(SeqId(1), key(1)).unwrap();
    let spec = |draft_len: u8, expected: Option<Q32_31>| {
        PlanOption::new(
            PlanAction::Speculate {
                draft_len,
                lanes: 0,
            },
            PlanCost {
                expected_tokens: 1 + u64::from(draft_len),
                expected_micros: 0,
                pages: 0,
                predicted_error: Q32_31::ZERO,
                info_gain: Some(belief.information_gain(draft_len).unwrap()),
                expected_accepted: expected,
            },
        )
    };
    let five_halves = belief.expected_accepted(4).unwrap();
    assert!((five_halves.to_f64() - (0.5 + 1.0 / 3.0 + 0.25 + 0.2)).abs() < 1e-8);
    let level = Q32_31::HALF;
    let d = Decision::objective(
        DecisionPoint::Speculation,
        &[
            spec(4, Some(five_halves)).unwrap(),
            spec(0, Some(belief.expected_accepted(0).unwrap())).unwrap(),
        ],
        0,
        beta(),
        Some(level),
    )
    .unwrap();
    let got = reg.decide(subject, &d).unwrap();
    let t = got.verdict.terms();
    let one = i128::from(Q32_31::ONE.0);
    assert_eq!(t[0].terms.denom, one * (one + i128::from(five_halves.0)));
    let plug = om_regulator::benefit::expected_accepted(level, 4).unwrap();
    assert_ne!(five_halves, plug, "the test would not tell the two apart");
    assert_eq!(t[1].terms.denom, one * one);
    let bytes = got.receipt.as_ref().unwrap().body().encode();
    assert_eq!(
        u16::from_le_bytes([bytes[20], bytes[21]]),
        RECEIPT_VERSION_V4
    );
    let mut log = RegulatorLog::new(policy);
    log.append(admit).unwrap();
    log.append(got.receipt.unwrap()).unwrap();
    replay(&log).unwrap();
    let decoded = RegulatorLog::decode_verified(&log.encode(), log.head()).unwrap();
    assert_eq!(decoded.receipts().len(), 2);

    // Without the count the same decision is version 3 and uses the plug-in.
    let d3 = Decision::objective(
        DecisionPoint::Speculation,
        &[spec(4, None).unwrap(), spec(0, None).unwrap()],
        0,
        beta(),
        Some(level),
    )
    .unwrap();
    let got3 = reg.decide(subject, &d3).unwrap();
    let bytes3 = got3.receipt.as_ref().unwrap().body().encode();
    assert_eq!(
        u16::from_le_bytes([bytes3[20], bytes3[21]]),
        RECEIPT_VERSION_V3
    );
    assert_eq!(
        got3.verdict.terms()[0].terms.denom,
        one * (one + i128::from(plug.0))
    );

    let err = spec(4, Some(Q32_31(4 * Q32_31::ONE.0 + 1)))
        .unwrap_err()
        .to_string();
    assert!(err.contains("outside 0 to the draft length"), "{err}");
    let err = spec(4, Some(Q32_31(-1))).unwrap_err().to_string();
    assert!(err.contains("outside 0 to the draft length"), "{err}");
    let v1 = Decision::new(
        DecisionPoint::Speculation,
        &[PlanOption::new(
            PlanAction::Speculate {
                draft_len: 4,
                lanes: 0,
            },
            PlanCost {
                expected_tokens: 5,
                expected_micros: 0,
                pages: 0,
                predicted_error: Q32_31::ZERO,
                info_gain: None,
                expected_accepted: Some(Q32_31::ONE),
            },
        )
        .unwrap()],
        0,
    )
    .unwrap();
    let err = reg.decide(subject, &v1).unwrap_err().to_string();
    assert!(
        err.contains("expected accepted count it cannot record"),
        "{err}"
    );

    // (Night review 2026-12-22.) A version-4 body whose options all read
    // "absent" is not canonical (those bytes are version 3) and is refused by
    // name. One option carries a distinctive count; its tag and value are
    // replaced by the absent tag and the result is decoded.
    let marked = five_halves;
    let d4 = Decision::objective(
        DecisionPoint::Speculation,
        &[spec(4, Some(marked)).unwrap(), spec(0, None).unwrap()],
        0,
        beta(),
        Some(level),
    )
    .unwrap();
    let got4 = reg.decide(subject, &d4).unwrap();
    let body = got4.receipt.as_ref().unwrap().body().encode();
    assert_eq!(u16::from_le_bytes([body[20], body[21]]), RECEIPT_VERSION_V4);
    om_regulator::ir::regulator::ReceiptBody::decode(&body, 0).unwrap();
    let mut tagged = vec![0x02u8];
    tagged.extend_from_slice(&marked.0.to_le_bytes());
    let at: Vec<usize> = (0..=body.len() - tagged.len())
        .filter(|&i| body[i..i + tagged.len()] == tagged[..])
        .collect();
    assert_eq!(at.len(), 1, "the marked count is not unique in the body");
    let mut none = body[..at[0]].to_vec();
    none.push(0x01);
    none.extend_from_slice(&body[at[0] + tagged.len()..]);
    let err = om_regulator::ir::regulator::ReceiptBody::decode(&none, 0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("a version-4 decision carries no expected accepted count"),
        "{err}"
    );
}
