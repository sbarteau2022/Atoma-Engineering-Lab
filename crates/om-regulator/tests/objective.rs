//! The signed objective of packet J-10a. Version-1 decisions are untouched:
//! `tests/events.rs` replays them.
//!
//! Provenance: written in this repository (packet J-10a, ONE_MIND.md §3.6.2).

mod common;

use common::{key, policy_with};
use om_ir::regulator::{
    Calibration, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, Subject,
    ThrottleRule, Weights, Q32_31, RECEIPT_VERSION, RECEIPT_VERSION_V3,
};
use om_regulator::holding::Governor;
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
    reg.admit(om_ir::regulator::SeqId(1), &[key(1)]).unwrap();
    let subject = Subject::Stream {
        seq: om_ir::regulator::SeqId(1),
        key: key(1),
    };
    let short = rows(
        PlanAction::Speculate {
            draft_len: 1,
            lanes: 0,
        },
        3,
        Some(Q32_31::ZERO),
    );
    let long = rows(
        PlanAction::Speculate {
            draft_len: 8,
            lanes: 0,
        },
        3,
        Some(Q32_31::ZERO),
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
    use om_ir::regulator::{FreeEnergyTerms, OptionTerms, Verdict};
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
