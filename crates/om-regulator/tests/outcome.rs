//! Packet SC-1b: the regulator scores eviction outcomes. Each settled
//! eviction is one Outcome receipt carrying the predicted probability of
//! being asked again, what happened and `-ln p` of it in Q32.31; the
//! receipt survives the log's bytes, a replay mints the same chain, and an
//! eviction option names its victim rule in the decision receipt.
//!
//! Provenance: written in this repository (2026-12-19, packet SC-1b). No
//! source file is carried.

mod common;

use common::*;
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Decision, DecisionPoint, EventBody, Happened, Mode, OutcomeSurprise, PlanAction, PlanCost,
    PlanOption, Predictor, ReceiptBody, Subject, ThrottleRule, VictimRule,
};
use om_regulator::regulator::outcome_surprise;
use om_regulator::{replay, Regulator, RegulatorLog};

fn reg(mode: Mode) -> Regulator {
    Regulator::new(policy(mode, ThrottleRule::StrainedBand))
}

fn q(num: i64, den: i64) -> Q32_31 {
    Q32_31(((i128::from(num) << 31) / i128::from(den)) as i64)
}

#[test]
fn the_surprise_is_minus_ln_p_of_what_happened_and_never_negative() {
    for (num, den) in [(1, 2), (1, 3), (2, 3), (1, 100), (99, 100), (1, 1), (0, 1)] {
        let p = q(num, den);
        for h in [Happened::AskedAgain, Happened::NotAskedAgain] {
            let of = if h == Happened::AskedAgain {
                num as f64 / den as f64
            } else {
                1.0 - num as f64 / den as f64
            };
            match outcome_surprise(p, h).unwrap() {
                OutcomeSurprise::Nats(n) => {
                    assert!(n.0 >= 0, "p={num}/{den} {h:?}: {}", n.0);
                    let want = -of.ln();
                    assert!(
                        (n.to_f64() - want).abs() < 1e-6,
                        "p={num}/{den} {h:?}: got {} want {want}",
                        n.to_f64()
                    );
                }
                OutcomeSurprise::OutOfRange => assert_eq!(of, 0.0, "p={num}/{den} {h:?}"),
            }
        }
    }
    // Every raw probability just below one, where the CORDIC's rounding is
    // closest to the sign, gives a surprise that is not negative.
    for raw in (Q32_31::ONE.0 - 4096)..=Q32_31::ONE.0 {
        if let OutcomeSurprise::Nats(n) =
            outcome_surprise(Q32_31(raw), Happened::AskedAgain).unwrap()
        {
            assert!(n.0 >= 0, "raw={raw}: {}", n.0);
        }
    }
}

#[test]
fn a_probability_outside_zero_to_one_is_refused_by_name() {
    for raw in [-1, Q32_31::ONE.0 + 1] {
        let e = outcome_surprise(Q32_31(raw), Happened::AskedAgain)
            .unwrap_err()
            .to_string();
        assert!(e.contains("outside 0..=1"), "{e}");
        let e = reg(Mode::Shadow)
            .outcome(dig(1), (1, 1), Q32_31(raw), Happened::AskedAgain)
            .unwrap_err()
            .to_string();
        assert!(e.contains("outside 0..=1"), "{e}");
    }
}

#[test]
fn outcomes_are_receipted_in_every_mode_survive_bytes_and_replay() {
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let mut r = reg(mode);
        let mut log = RegulatorLog::new(*r.policy());
        for i in 0..20u64 {
            let h = if i % 3 == 0 {
                Happened::AskedAgain
            } else {
                Happened::NotAskedAgain
            };
            let receipt = r
                .outcome(dig(i), ((i % 5) as u8, (i % 7) as u8), q(1, 3), h)
                .unwrap();
            let EventBody::Outcome(b) = receipt.body().event else {
                panic!("not an outcome receipt");
            };
            assert_eq!(b.happened(), h);
            log.append(receipt).unwrap();
        }
        let bytes = log.encode();
        let back = RegulatorLog::decode_verified(&bytes, log.head()).unwrap();
        assert_eq!(back.receipts(), log.receipts());
        let again = replay(&back).unwrap();
        assert_eq!(again, r);
    }
}

#[test]
fn a_bucket_above_64_or_a_point_other_than_pages_is_refused_on_decode() {
    let mut r = reg(Mode::Shadow);
    let receipt = r
        .outcome(dig(1), (64, 64), q(1, 2), Happened::AskedAgain)
        .unwrap();
    let bytes = receipt.body().encode();
    assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), *receipt.body());
    // Layout after the 20-byte magic, 2-byte version, 5 tags, two digests
    // and the sequence: point, block, hits bucket.
    let at = 20 + 2 + 5 + 32 + 32 + 8;
    let mut bad = bytes.clone();
    bad[at] = DecisionPoint::Admission.tag();
    let e = ReceiptBody::decode(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("only an eviction outcome"), "{e}");
    let mut bad = bytes.clone();
    bad[at + 1 + 32] = 65;
    let e = ReceiptBody::decode(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("a bucket is above 64"), "{e}");
    let e = r
        .outcome(dig(1), (65, 0), q(1, 2), Happened::AskedAgain)
        .unwrap_err()
        .to_string();
    assert!(e.contains("a bucket is above 64"), "{e}");
}

#[test]
fn a_version_one_body_refuses_the_outcome_kind_and_the_evict_action() {
    let mut r = reg(Mode::Shadow);
    let receipt = r
        .outcome(dig(1), (1, 1), q(1, 2), Happened::AskedAgain)
        .unwrap();
    let mut bytes = receipt.body().encode();
    bytes[20..22].copy_from_slice(&1u16.to_le_bytes());
    let e = ReceiptBody::decode(&bytes, 0).unwrap_err().to_string();
    assert!(e.contains("event kind"), "{e}");

    let options = [
        PlanOption::new(
            PlanAction::Evict {
                rule: VictimRule::ReuseOrder,
                count: 2,
            },
            cost(4),
        )
        .unwrap(),
        PlanOption::new(
            PlanAction::Evict {
                rule: VictimRule::DefaultOrder,
                count: 2,
            },
            cost(9),
        )
        .unwrap(),
    ];
    let d = Decision::new(DecisionPoint::PageResidency, &options, 0).unwrap();
    let decided = r.decide(Subject::Engine, &d).unwrap();
    let receipt = decided.receipt.unwrap();
    let bytes = receipt.body().encode();
    let back = ReceiptBody::decode(&bytes, 0).unwrap();
    assert_eq!(back, *receipt.body());
    let mut v1 = bytes.clone();
    v1[20..22].copy_from_slice(&1u16.to_le_bytes());
    let e = ReceiptBody::decode(&v1, 0).unwrap_err().to_string();
    assert!(e.contains("action"), "{e}");
}

#[test]
fn two_evict_options_differing_only_in_rule_are_two_actions_and_an_unknown_rule_is_refused() {
    let mut r = reg(Mode::Acting);
    let options = [
        PlanOption::new(
            PlanAction::Evict {
                rule: VictimRule::ReuseOrder,
                count: 2,
            },
            cost(9),
        )
        .unwrap(),
        PlanOption::new(
            PlanAction::Evict {
                rule: VictimRule::DefaultOrder,
                count: 2,
            },
            cost(4),
        )
        .unwrap(),
    ];
    let d = Decision::new(DecisionPoint::PageResidency, &options, 0).unwrap();
    let decided = r.decide(Subject::Engine, &d).unwrap();
    // The cheaper option is the second; acting takes it.
    assert_eq!(decided.verdict.chosen(), 1);
    let bytes = decided.receipt.unwrap().body().encode();
    // Find the first evict action tag and the rule byte after it.
    let at = bytes
        .windows(2)
        .position(|w| w == [0x05, VictimRule::ReuseOrder.tag()])
        .unwrap();
    // Packet SC-1c: 3 is Laplace's order; 4 is the first unknown rule.
    let mut laplace = bytes.clone();
    laplace[at + 1] = VictimRule::LaplaceOrder.tag();
    assert!(ReceiptBody::decode(&laplace, 0).is_ok());
    let mut bad = bytes.clone();
    bad[at + 1] = 4;
    let e = ReceiptBody::decode(&bad, 0).unwrap_err().to_string();
    assert!(e.contains("victim rule"), "{e}");
    assert!(
        PlanAction::Evict {
            rule: VictimRule::ReuseOrder,
            count: 1
        }
        .point()
            == DecisionPoint::PageResidency
    );
}

fn cost(tokens: u64) -> PlanCost {
    PlanCost {
        expected_tokens: tokens,
        expected_micros: 0,
        pages: 2,
        predicted_error: Q32_31::ZERO,
        info_gain: None,
        expected_accepted: None,
    }
}

/// Packet SC-1c. Model selection by surprise: each settled eviction is
/// scored under both predictors, the selection starts at and ties to
/// Laplace, moves to the cells only when their accumulated surprise is
/// strictly lower, and a replay of the receipts selects the same.
#[test]
fn the_selection_follows_accumulated_surprise_ties_to_laplace_and_replays() {
    for mode in [Mode::Off, Mode::Shadow, Mode::Acting] {
        let mut r = reg(mode);
        let mut log = RegulatorLog::new(*r.policy());
        assert_eq!(r.selected_predictor(), Predictor::Laplace);
        // Equal predictions: equal sums, the tie goes to Laplace.
        let same = [(Predictor::Laplace, q(1, 2)), (Predictor::Cells, q(1, 2))];
        log.append(
            r.score(dig(0), (0, 1), Happened::AskedAgain, &same)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            r.accumulated(Predictor::Laplace),
            r.accumulated(Predictor::Cells)
        );
        assert_eq!(r.selected_predictor(), Predictor::Laplace);
        // The cells said 1/10 and the block was asked again: ln 10 against
        // Laplace's ln 2. Laplace stays.
        let apart = [(Predictor::Laplace, q(1, 2)), (Predictor::Cells, q(1, 10))];
        let receipt = r
            .score(dig(1), (0, 2), Happened::AskedAgain, &apart)
            .unwrap();
        let EventBody::Scored(b) = receipt.body().event else {
            panic!("not a scored receipt");
        };
        let lines = b.scores();
        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[1].surprise,
            outcome_surprise(q(1, 10), Happened::AskedAgain).unwrap()
        );
        log.append(receipt).unwrap();
        assert_eq!(r.selected_predictor(), Predictor::Laplace);
        // Each block not asked again costs Laplace ln 2 and the cells
        // -ln 0.9: after three the cells' sum is the lesser.
        let mut picks = Vec::new();
        for i in 2..6u64 {
            log.append(
                r.score(dig(i), (0, 3), Happened::NotAskedAgain, &apart)
                    .unwrap(),
            )
            .unwrap();
            picks.push(r.selected_predictor());
        }
        assert_eq!(
            picks,
            [
                Predictor::Laplace,
                Predictor::Laplace,
                Predictor::Cells,
                Predictor::Cells
            ]
        );
        let l = r.accumulated(Predictor::Laplace);
        let c = r.accumulated(Predictor::Cells);
        assert_eq!(
            (l.scored, c.scored, l.out_of_range, c.out_of_range),
            (6, 6, 0, 0)
        );
        assert!(c.nats_raw < l.nats_raw);

        let bytes = log.encode();
        let back = RegulatorLog::decode_verified(&bytes, log.head()).unwrap();
        assert_eq!(back.receipts(), log.receipts());
        let again = replay(&back).unwrap();
        assert_eq!(again, r);
        assert_eq!(again.selected_predictor(), Predictor::Cells);
    }
}

/// Packet SC-1c. A predictor that gave zero probability to what happened
/// is out of range, and one such outcome outranks any finite sum.
#[test]
fn a_zero_probability_outranks_any_finite_surprise() {
    let mut r = reg(Mode::Acting);
    let zero = [
        (Predictor::Laplace, q(1, 1000)),
        (Predictor::Cells, q(0, 1)),
    ];
    r.score(dig(0), (0, 0), Happened::AskedAgain, &zero)
        .unwrap();
    assert_eq!(r.accumulated(Predictor::Cells).out_of_range, 1);
    // Many outcomes that favour the cells do not undo it.
    let favour = [
        (Predictor::Laplace, q(1, 2)),
        (Predictor::Cells, q(1, 1000)),
    ];
    for i in 1..40u64 {
        r.score(dig(i), (0, 0), Happened::NotAskedAgain, &favour)
            .unwrap();
    }
    assert!(r.accumulated(Predictor::Cells).nats_raw < r.accumulated(Predictor::Laplace).nats_raw);
    assert_eq!(r.selected_predictor(), Predictor::Laplace);
}

/// Packet SC-1c. No predictor, a repeated predictor, predictors out of
/// order and a probability above one are refused by name; a version 1
/// body refuses the scored kind.
#[test]
fn a_scored_outcome_breaking_a_rule_is_refused_by_name() {
    let mut r = reg(Mode::Shadow);
    let cases: [(&[(Predictor, Q32_31)], &str); 4] = [
        (&[], "1 to 2 predictors"),
        (
            &[(Predictor::Laplace, q(1, 2)), (Predictor::Laplace, q(1, 2))],
            "not strictly ascending",
        ),
        (
            &[(Predictor::Cells, q(1, 2)), (Predictor::Laplace, q(1, 2))],
            "not strictly ascending",
        ),
        (&[(Predictor::Laplace, Q32_31(Q32_31::ONE.0 + 1))], ""),
    ];
    for (preds, why) in cases {
        let e = r
            .score(dig(1), (1, 1), Happened::AskedAgain, preds)
            .unwrap_err()
            .to_string();
        assert!(e.contains(why), "{e}");
    }
    // Nothing refused was accumulated.
    assert_eq!(r.accumulated(Predictor::Laplace).scored, 0);
    let receipt = r
        .score(
            dig(1),
            (1, 1),
            Happened::AskedAgain,
            &[(Predictor::Laplace, q(1, 2)), (Predictor::Cells, q(1, 3))],
        )
        .unwrap();
    let bytes = receipt.body().encode();
    assert_eq!(ReceiptBody::decode(&bytes, 0).unwrap(), *receipt.body());
    let mut v1 = bytes.clone();
    v1[20..22].copy_from_slice(&1u16.to_le_bytes());
    let e = ReceiptBody::decode(&v1, 0).unwrap_err().to_string();
    assert!(e.contains("event kind"), "{e}");
}
