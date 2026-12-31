//! Provenance: ours. Packet J-5 (ONE_MIND.md §3.6, "The benefit of a draft,
//! derived"): the derivation's limiting cases, its monotonicity, the typed
//! refusals, a case where the default loses, four options of equal F from
//! four sources that all survive, Off and the recorded receipts unchanged,
//! and replay. Every value is a hand-written raw Q32.31 integer or a
//! generated stream; nothing here is measured.

mod common;

use common::{dig, key, policy, policy_with, weights};
use om_ir::q32::Q32_31;
use om_regulator::benefit::DraftScores;
use om_regulator::benefit::{benefit, expected_accepted, per_token, score, BenefitRefusal, Scored};
use om_regulator::ir::regulator::{
    Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, SeqId, Subject, ThrottleRule,
    Weights,
};
use om_regulator::{replay, Regulator, RegulatorLog};

const ONE: i64 = Q32_31::ONE.0;

fn spec(draft_len: u8) -> PlanAction {
    PlanAction::Speculate {
        draft_len,
        lanes: 0,
    }
}

fn cost(tokens: u64, micros: u64) -> PlanCost {
    PlanCost {
        expected_tokens: tokens,
        expected_micros: micros,
        pages: 0,
        predicted_error: Q32_31(0),
        info_gain: None,
        expected_accepted: None,
    }
}

fn item(l: u8, c: PlanCost, a: i64) -> Scored {
    Scored {
        action: spec(l),
        cost: c,
        acceptance: Q32_31(a),
        admissible: true,
    }
}

// ------------------------------------------------------- limiting cases

/// Whether the proposal is an option other than the default.
fn default_loses(s: &DraftScores) -> bool {
    s.proposed().is_some_and(|p| p != s.default_index())
}

#[test]
fn acceptance_zero_gives_no_benefit() {
    for l in 0..=16u8 {
        assert_eq!(expected_accepted(Q32_31(0), l).unwrap(), Q32_31(0));
        assert_eq!(benefit(1_000_000, Q32_31(0)).unwrap(), 0);
    }
}

#[test]
fn no_draft_gives_no_benefit() {
    for a in [0, 1, ONE / 3, ONE / 2, ONE - 1, ONE] {
        assert_eq!(expected_accepted(Q32_31(a), 0).unwrap(), Q32_31(0));
    }
}

#[test]
fn certain_acceptance_accepts_every_draft_and_divides_f_by_one_plus_l() {
    for l in 0..=16u8 {
        let e = expected_accepted(Q32_31::ONE, l).unwrap();
        assert_eq!(e.0, i64::from(l) * ONE);
        let f = 17 * 1_000_003;
        assert_eq!(per_token(f, e).unwrap(), f / (1 + i64::from(l)));
    }
}

#[test]
fn expected_count_is_monotone_in_acceptance_and_length() {
    let step = ONE / 257;
    for l in 0..=16u8 {
        let mut prev = -1;
        let mut a = 0;
        while a <= ONE {
            let e = expected_accepted(Q32_31(a), l).unwrap().0;
            assert!(e >= prev, "a={a} l={l}");
            assert!(e <= i64::from(l) * ONE);
            if l > 0 {
                let shorter = expected_accepted(Q32_31(a), l - 1).unwrap().0;
                assert!(e >= shorter);
            }
            prev = e;
            a += step;
        }
    }
}

#[test]
fn benefit_is_monotone_in_expected_accepted_length_and_below_f() {
    for f in [0i64, 1, 977, 321_536, 1 << 40, i64::MAX / 2] {
        let mut prev = 0;
        let mut e = 0i64;
        while e <= 16 * ONE {
            let b = benefit(f, Q32_31(e)).unwrap();
            assert!(b >= prev, "f={f} e={e}");
            assert!(b <= f);
            prev = b;
            e += ONE / 64 + 1;
        }
    }
}

// ------------------------------------------------------------ refusals

#[test]
fn refusals_name_the_cause() {
    assert_eq!(
        expected_accepted(Q32_31(-1), 4),
        Err(BenefitRefusal::AcceptanceOutOfRange { raw: -1 })
    );
    assert_eq!(
        expected_accepted(Q32_31(ONE + 1), 4),
        Err(BenefitRefusal::AcceptanceOutOfRange { raw: ONE + 1 })
    );
    assert_eq!(
        expected_accepted(Q32_31(ONE / 2), 17),
        Err(BenefitRefusal::DraftTooLong { draft_len: 17 })
    );
    // A negative numerator is scored. E[N] = 0 leaves it unchanged.
    assert_eq!(per_token(-5, Q32_31(0)).unwrap(), -5);
    // Certifier (J-10a audit): the documented floor holds for a negative F.
    // -5 / (1 + 1) is -2.5; the floor is -3 (truncation would give -2).
    assert_eq!(per_token(-5, Q32_31(ONE)).unwrap(), -3);
    assert_eq!(per_token(5, Q32_31(ONE)).unwrap(), 2);
    assert_eq!(
        per_token(5, Q32_31(16 * ONE + 1)),
        Err(BenefitRefusal::ExpectedOutOfRange { raw: 16 * ONE + 1 })
    );
    assert_eq!(
        per_token(5, Q32_31(-1)),
        Err(BenefitRefusal::ExpectedOutOfRange { raw: -1 })
    );
    let w = weights();
    let lane = Scored {
        action: PlanAction::Speculate {
            draft_len: 2,
            lanes: 1,
        },
        ..item(2, cost(1, 1), ONE / 2)
    };
    assert_eq!(
        score(&w, &[item(0, cost(1, 1), 0), lane], 0),
        Err(BenefitRefusal::LanesUndefined {
            option: 1,
            lanes: 1
        })
    );
    let admit = Scored {
        action: PlanAction::Admit { requests: 1 },
        ..item(0, cost(1, 1), 0)
    };
    assert_eq!(
        score(&w, &[admit], 0),
        Err(BenefitRefusal::NotSpeculation { option: 0 })
    );
    assert_eq!(
        score(&w, &[], 0),
        Err(BenefitRefusal::BadCount {
            options: 0,
            default: 0
        })
    );
    assert_eq!(
        score(&w, &[item(0, cost(1, 1), 0)], 1),
        Err(BenefitRefusal::BadCount {
            options: 1,
            default: 1
        })
    );
}

#[test]
fn an_overflow_of_f_is_refused_not_wrapped() {
    let big = Weights::new(Q32_31::ONE, Q32_31(i64::MAX), Q32_31(0), Q32_31(0)).unwrap();
    let r = score(&big, &[item(1, cost(3, 0), ONE / 2)], 0).unwrap_err();
    match r {
        BenefitRefusal::Refused(e) => assert!(e.to_string().contains("tokens term overflows")),
        other => panic!("expected the F overflow refusal, got {other:?}"),
    }
    // The sum of all four terms leaving i64 is refused by name too.
    let sum = Weights::new(
        Q32_31(0),
        Q32_31(i64::MAX / 2),
        Q32_31(i64::MAX / 2),
        Q32_31(0),
    )
    .unwrap();
    let r = score(&sum, &[item(1, cost(1, 2), ONE / 2)], 0).unwrap_err();
    assert!(r.to_string().contains("total term overflows"), "{r}");
}

// ------------------------------------------------ the default can lose

// Default: one target pass, 1 token, 1000 us. Draft of 4: 5 rows, 1300 us
// (a verify band that costs less than its rows, as R-021 says some widths
// do on the M1; the figure here is invented for the test).
fn sublinear() -> [Scored; 2] {
    [item(0, cost(1, 1000), 0), item(4, cost(5, 1300), 0)]
}

#[test]
fn high_acceptance_and_a_sublinear_verify_make_the_default_lose() {
    let w = weights();
    let mut xs = sublinear();
    for x in &mut xs {
        x.acceptance = Q32_31(ONE / 10 * 9);
    }
    let s = score(&w, &xs, 0).unwrap();
    assert_eq!(s.f()[0], (1 << 16) + 1000 * 256);
    assert_eq!(s.f()[1], 5 * (1 << 16) + 1300 * 256);
    assert!(s.f()[1] > s.f()[0], "on F alone the default wins");
    assert_eq!(s.benefit()[0], 0);
    assert!(s.benefit()[1] > 0);
    assert_eq!(s.proposed(), Some(1));
    assert!(default_loses(&s));
    assert_eq!(s.survivors(), 0b10);
}

#[test]
fn acceptance_zero_keeps_the_default() {
    let s = score(&weights(), &sublinear(), 0).unwrap();
    assert_eq!(s.benefit(), &[0, 0]);
    assert_eq!(s.proposed(), Some(0));
    assert!(!default_loses(&s));
}

#[test]
fn a_verify_cost_linear_in_rows_never_beats_the_default() {
    // F of L drafts is (1 + L) times the default's and E[N] <= L, so even at
    // acceptance one the draft only ties, and the tie goes to the default.
    let w = weights();
    for l in 1..=16u8 {
        let n = 1 + u64::from(l);
        let xs = [item(0, cost(1, 1000), ONE), item(l, cost(n, 1000 * n), ONE)];
        let s = score(&w, &xs, 0).unwrap();
        assert_eq!(s.per_token()[0], s.per_token()[1], "l={l}");
        assert_eq!(s.proposed(), Some(0));
        assert!(!default_loses(&s));
    }
}

#[test]
fn a_throttled_option_never_wins() {
    let mut xs = sublinear();
    for x in &mut xs {
        x.acceptance = Q32_31(ONE / 10 * 9);
    }
    xs[1].admissible = false;
    let s = score(&weights(), &xs, 0).unwrap();
    assert_eq!(s.proposed(), Some(0));
    assert_eq!(s.survivors(), 0b01);
}

// ------------------------------------------------- source-blind pruning

#[test]
fn four_options_of_equal_f_from_four_sources_all_survive() {
    // An MTP lane, a drafter, a store proposal and an n-gram source each
    // offer a draft of 4 with the same measured cost and the same
    // acceptance. The term has no source field, so all four score the same
    // and all four survive pruning on F; the default does not.
    let a = ONE / 10 * 9;
    let four = item(4, cost(5, 1300), a);
    let xs = [item(0, cost(1, 1000), a), four, four, four, four];
    let s = score(&weights(), &xs, 0).unwrap();
    let f = s.f()[1];
    assert!(s.f()[1..].iter().all(|&x| x == f));
    assert_eq!(s.survivors(), 0b11110);
    assert_eq!(s.proposed(), Some(1), "the tie goes to the lowest index");
    // The order they are offered in does not change who survives.
    let ys = [four, four, item(0, cost(1, 1000), a), four, four];
    let t = score(&weights(), &ys, 2).unwrap();
    assert_eq!(t.survivors(), 0b11011);
}

#[test]
fn four_sources_observed_alike_score_alike_through_the_regulator() {
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    let keys = [key(1), key(2), key(3), key(4)];
    reg.admit(SeqId(9), &keys).unwrap();
    for (n, k) in keys.iter().enumerate() {
        for step in 0..6 {
            reg.observe_engine(SeqId(9), *k, 4, 4, dig((n * 10 + step) as u64))
                .unwrap();
        }
    }
    let d = sublinear_decision();
    let reports: Vec<_> = keys
        .iter()
        .map(|&k| {
            reg.score_drafts(
                Subject::Stream {
                    seq: SeqId(9),
                    key: k,
                },
                &d,
            )
        })
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(reports.iter().all(|r| *r == reports[0]));
    assert!(default_loses(&reports[0]));
}

// ------------------------------------------- the regulator, Off, replay

fn sublinear_decision() -> Decision {
    Decision::new(
        DecisionPoint::Speculation,
        &[
            PlanOption::new(spec(0), cost(1, 1000)).unwrap(),
            PlanOption::new(spec(4), cost(5, 1300)).unwrap(),
        ],
        0,
    )
    .unwrap()
}

#[test]
fn shadow_reports_the_default_losing_while_the_receipt_keeps_f_alone() {
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    let mut log = RegulatorLog::new(*reg.policy());
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    };
    let d = sublinear_decision();
    log.append(reg.admit(SeqId(1), &[key(1)]).unwrap()).unwrap();
    assert_eq!(
        reg.score_drafts(subject, &d),
        Err(BenefitRefusal::NoAcceptanceEstimate)
    );
    for i in 0..8 {
        log.append(reg.observe_engine(SeqId(1), key(1), 4, 4, dig(i)).unwrap())
            .unwrap();
    }
    let decided = reg.decide(subject, &d).unwrap();
    assert_eq!(decided.verdict.chosen(), 0, "Shadow returns the default");
    assert_eq!(decided.verdict.proposed(), Some(0), "F alone, as recorded");
    log.append(decided.receipt.unwrap()).unwrap();

    let report = reg.score_drafts(subject, &d).unwrap();
    assert!(default_loses(&report));
    assert_eq!(report.proposed(), Some(1));

    let back = replay(&log).unwrap();
    assert_eq!(back, reg);
    assert_eq!(back.score_drafts(subject, &d).unwrap(), report);
}

#[test]
fn off_computes_nothing_and_writes_nothing() {
    let mut reg = Regulator::new(policy(Mode::Off, ThrottleRule::StrainedBand));
    reg.admit(SeqId(1), &[key(1)]).unwrap();
    reg.observe_engine(SeqId(1), key(1), 4, 4, dig(0)).unwrap();
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    };
    let head = reg.head();
    assert_eq!(
        reg.score_drafts(subject, &sublinear_decision()),
        Err(BenefitRefusal::ModeOff)
    );
    let decided = reg.decide(subject, &sublinear_decision()).unwrap();
    assert!(decided.receipt.is_none());
    assert_eq!(decided.verdict.chosen(), 0);
    assert_eq!(reg.head(), head);
}

#[test]
fn scoring_mints_no_receipt() {
    let mut reg = Regulator::new(policy_with(
        Mode::Acting,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        10,
    ));
    reg.admit(SeqId(1), &[key(1)]).unwrap();
    reg.observe_engine(SeqId(1), key(1), 4, 4, dig(0)).unwrap();
    reg.observe_engine(SeqId(1), key(1), 4, 4, dig(1)).unwrap();
    let before = reg.clone();
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    };
    let _ = reg.score_drafts(subject, &sublinear_decision()).unwrap();
    assert_eq!(reg, before);
    // Acting still chooses on F alone: the benefit never reaches it.
    assert_eq!(
        reg.decide(subject, &sublinear_decision())
            .unwrap()
            .verdict
            .chosen(),
        0
    );
}
