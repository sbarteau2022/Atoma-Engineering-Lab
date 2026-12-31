//! Limits and accessors: the last value let in, the first one refused, and
//! one digest of what the log decoders answer to patched and cut bytes.
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

mod common;

use std::fmt::Write;

use common::{cost, dig, key, policy, policy_with, weights, Rng};
use om_engine_ir::substrate::Backend;
use om_ir::q32::Q32_31;
use om_regulator::belief::AcceptanceBelief;
use om_regulator::benefit::{objective, score, Scored};
use om_regulator::counted::{Counted, Lengths};
use om_regulator::free_energy::{argmin_bounded, argmin_g};
use om_regulator::holding::{estimate_rho, Governor, Throttle, MAX_WINDOW};
use om_regulator::ir::chance::{check_prices, Held, Price};
use om_regulator::ir::proposal::{Proposal, ProposalBinding, ProposalFields, ProposalKind};
use om_regulator::ir::regulator::*;
use om_regulator::law::{status_of, Status, CHARGED_Z, STRAINED_Z};
use om_regulator::learning::Learning;
use om_regulator::observe::{observe_return_detail, observe_spec};
use om_regulator::operator::PredictionOperator;
use om_regulator::proposal::proposal_digest;
use om_regulator::regulator::expected_outcome_surprise;
use om_regulator::retired::{distribution, Level};
use om_regulator::select::{Candidate, CandidateId, Request, ResourceUnit};
use om_regulator::{policy_digest, Regulator, RegulatorLog};
use sha2::{Digest, Sha256};

fn price(length: u8, hundredths: u32) -> Price {
    Price { length, hundredths }
}

#[test]
fn a_chance_is_bucketed_by_its_longest_match_and_its_votes() {
    use Matched::*;
    let longest = [0, 3, 4, 5, 6, 8, 9, 16, 17].map(|n| Held::of(n, 2, 1).matched);
    assert_eq!(
        longest,
        [
            Three,
            Three,
            FourToFive,
            FourToFive,
            SixToEight,
            SixToEight,
            NineToSixteen,
            NineToSixteen,
            More
        ]
    );
    let votes = [(1, 1), (1, 0), (3, 3), (3, 2)].map(|(v, a)| Held::of(3, v, a).votes);
    assert_eq!(votes, [Votes::One, Votes::One, Votes::Same, Votes::Split]);
}

#[test]
fn a_price_table_is_held_to_its_limits() {
    let ok = |p: &[Price]| check_prices(p).is_ok();
    assert!(ok(&[
        price(16, 100),
        price(3, 399),
        price(2, 100),
        price(1, 199)
    ]));
    for bad in [
        vec![],
        vec![price(17, 100)],
        vec![price(0, 100)],
        vec![price(3, 99)],
        vec![price(3, 400)],
        vec![price(2, 100), price(2, 100)],
        vec![price(1, 100), price(2, 100)],
        (1..6).rev().map(|n| price(n, 100)).collect(),
    ] {
        assert!(!ok(&bad), "{bad:?}");
    }
}

#[test]
fn small_answers() {
    assert_eq!(
        format!("{:?}", key(0)),
        format!("ProposerKey({})", om_ir::digest::Digest32([0; 32]))
    );
    let names = [
        ScheduleField::Admission,
        ScheduleField::StepBudget,
        ScheduleField::PageResidency,
    ]
    .map(ScheduleField::name);
    assert_eq!(names, ["admission", "step_budget", "page_residency"]);
    let p = ForwardPolicy::speculation_on(Backend::Reference, 3, 0).unwrap();
    assert_eq!(
        (p.draft(), p.width(), p.length(), p.verify_rows()),
        (true, 0, 3, 4)
    );
    let t = EngineTelemetry::new(5, 3, dig(1)).unwrap();
    assert_eq!((t.drafted(), t.accepted()), (5, 3));
    let w = common::weights();
    assert_eq!((w.surprise(), w.per_page()), (Q32_31::ONE, Q32_31(1 << 22)));
    let lanes = |lanes| {
        PlanOption::new(
            PlanAction::Speculate {
                draft_len: 1,
                lanes,
            },
            common::cost(&mut common::Rng(1)),
        )
    };
    assert!(lanes(16).is_ok() && lanes(17).is_err());
    let conv = ConvState::FRESH;
    let state = |mu| SpecState::new(conv, mu).unwrap();
    assert_ne!(state(Some(0.5)), state(Some(0.25)));
    assert_ne!(state(None), state(Some(0.0)));
}

/// A log holding the widest of each counted list, then every byte of every
/// body replaced by each small value and every cut of the whole log: the
/// decoders' answers, refusals by their words, in one digest. The pin is this
/// code's own output when the test was written.
#[test]
fn the_decoders_answer_the_same_to_patched_and_cut_bytes() {
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::Proportional));
    let mut log = RegulatorLog::new(*reg.policy());
    assert!(log.is_empty());
    let keys: Vec<ProposerKey> = (0..8).map(key).collect();
    log.append(reg.admit(SeqId(1), &keys).unwrap()).unwrap();
    let prices = [price(4, 200), price(3, 200), price(2, 150), price(1, 120)];
    let chance = reg.chance(SeqId(1), key(0), Held::of(5, 3, 3), &prices, 2);
    log.append(chance.unwrap().1).unwrap();
    let half = Q32_31(Q32_31::ONE.0 / 2);
    let two = [(Predictor::Laplace, half), (Predictor::Cells, half)];
    let scored = reg.score(dig(0), (0, 1), Happened::AskedAgain, &two);
    log.append(scored.unwrap()).unwrap();
    let cost = common::cost(&mut common::Rng(2));
    let options: Vec<PlanOption> = (0..16)
        .map(|draft_len| {
            let action = PlanAction::Speculate {
                draft_len,
                lanes: 0,
            };
            PlanOption::new(action, cost).unwrap()
        })
        .collect();
    let decision = Decision::new(DecisionPoint::Speculation, &options, 0).unwrap();
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(0),
    };
    let decided = reg.decide(subject, &decision).unwrap();
    log.append(decided.receipt.unwrap()).unwrap();
    let fields = ProposalFields {
        kind: ProposalKind::Lookup,
        model: dig(1),
        prefix: dig(2),
        prefix_len: 12,
        policy: policy_digest(reg.policy()),
        made_at_step: 4,
        expires_after_steps: 0,
    };
    let proposal = Proposal::new(fields, (0..16).collect()).unwrap();
    assert_eq!(proposal.tokens(), (0..16).collect::<Vec<u32>>());
    assert!(Proposal::new(fields, (0..17).collect()).is_err());
    let header = proposal.header(proposal_digest(&proposal));
    assert!(!header.is_empty());
    let binding = ProposalBinding {
        model: dig(1),
        prefix: dig(2),
        prefix_len: 12,
        step: 4,
    };
    let proposed = reg.propose(SeqId(1), key(0), header, binding).unwrap();
    log.append(proposed.receipt).unwrap();
    assert!(!log.is_empty());

    let mut out = String::new();
    for receipt in log.receipts() {
        let body = receipt.body().encode();
        assert_eq!(&ReceiptBody::decode(&body, 0).unwrap(), receipt.body());
        for at in 0..body.len() {
            for value in [0u8, 1, 2, 3, 4, 5, 8, 9, 16, 17, 255] {
                let mut patched = body.clone();
                patched[at] = value;
                match ReceiptBody::decode(&patched, 0) {
                    Ok(b) => out += &format!("{:?}", om_regulator::body_digest(&b)),
                    Err(e) => write!(out, "{e}").unwrap(),
                }
            }
        }
    }
    let bytes = log.encode();
    for cut in 0..bytes.len() {
        if let Err(e) = RegulatorLog::decode_verified(&bytes[..cut], reg.head()) {
            write!(out, "{e}").unwrap();
        }
    }
    // The first frame's length at the limit and one above it.
    let first = bytes.len() - log.receipts().iter().map(frame).sum::<usize>();
    for len in [2048u32, 2049] {
        let mut long = bytes.clone();
        long[first..first + 4].copy_from_slice(&len.to_le_bytes());
        let e = RegulatorLog::decode_verified(&long, reg.head()).unwrap_err();
        write!(out, "{e}").unwrap();
    }
    let got: String = Sha256::digest(out.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, "ada504accb2f4424", "{} bytes of answers", out.len());
}

/// What one receipt takes in a log: its length, body and digest.
fn frame(r: &om_regulator::Receipt) -> usize {
    4 + r.body().encode().len() + 32
}

#[test]
fn the_benefit_scores_are_held_to_their_limits() {
    let item = |lanes, info: i64| Scored {
        action: PlanAction::Speculate {
            draft_len: 2,
            lanes,
        },
        cost: PlanCost {
            info_gain: Some(Q32_31(info)),
            ..common::cost(&mut common::Rng(3))
        },
        acceptance: Q32_31(1 << 30),
        admissible: true,
    };
    let w = common::weights();
    let score = |n: usize, default| score(&w, &vec![item(0, 0); n], default);
    assert!(score(0, 0).is_err() && score(17, 0).is_err() && score(2, 2).is_err());
    let s = score(16, 3).unwrap();
    assert_eq!((s.len(), s.default_index(), s.is_empty()), (16, 3, false));
    assert_eq!(s.survivors(), 0xFFFF);
    let objective = |i: Scored| objective(&w, Q32_31::ONE, i.action, &i.cost, Some(i.acceptance));
    assert!(objective(item(0, 0)).is_ok());
    assert!(objective(item(1, 0)).is_err());
    assert!(objective(item(0, -1)).is_err());
    let free = item(0, 0);
    assert!(om_regulator::benefit::objective(
        &w,
        Q32_31::ZERO,
        free.action,
        &free.cost,
        Some(free.acceptance)
    )
    .is_ok());
}

/// Beliefs so sure that the information gain is a few units, or nothing
/// after rounding: it is served, and is not negative.
#[test]
fn a_belief_that_is_nearly_sure_still_gives_a_gain() {
    let (one, big) = (Q32_31::ONE.0, Q32_31(i64::MAX / 4));
    for (a, b) in [(big, big), (big, Q32_31(one)), (Q32_31(one), big)] {
        let s = AcceptanceBelief::starting_at(a, b).unwrap();
        for l in [1, 2, 16] {
            let gain = s.information_gain(l);
            assert!(
                matches!(gain, Ok(g) if g.0 >= 0),
                "{a:?} {b:?} {l} {gain:?}"
            );
        }
    }
}

#[test]
fn the_law_at_its_thresholds() {
    assert_eq!(status_of(STRAINED_Z), Status::Holding);
    assert_eq!(status_of(CHARGED_Z), Status::Holding);
    // A rate equal to the level: no surprise, and no direction to strain in.
    let level = SpecState::new(ConvState::FRESH, Some(0.5)).unwrap();
    let seen = observe_spec(&level, 4, 2).unwrap();
    let flat = observe_return_detail(&ConvState::FRESH, 0.0, false).unwrap();
    assert_eq!(*seen.state.conv(), flat.0);
    for p in [0, 1, Q32_31::ONE.0 / 3, Q32_31::ONE.0 / 2, Q32_31::ONE.0] {
        // The entropy of one outcome, against f64.
        let x = p as f64 / Q32_31::ONE.0 as f64;
        let h = [x, 1.0 - x].map(|y| if y > 0.0 { -y * y.ln() } else { 0.0 });
        let got = expected_outcome_surprise(Q32_31(p)).unwrap().0 as f64 / Q32_31::ONE.0 as f64;
        assert!((got - h[0] - h[1]).abs() < 1e-7, "p={x} got={got}");
    }
}

#[test]
fn a_fresh_admission_drops_what_an_id_held() {
    let bases = Bases::new(4, 2).unwrap();
    let mut op = PredictionOperator::new(bases, PolicyVersion(1));
    assert!(op.is_empty());
    op.observe(SeqId(1), key(0), 4, 2).unwrap().unwrap();
    assert!(!op.is_empty());
    op.admit(SeqId(1));
    assert!(op.is_empty());
}

#[test]
fn a_distribution_that_cannot_be_named_says_why() {
    let said = |mu, scale| {
        distribution(Level { mu, scale }, 1)
            .unwrap_err()
            .to_string()
    };
    for (mu, scale) in [(f64::NAN, 0.5), (0.0, -0.5), (0.0, f64::INFINITY)] {
        assert!(said(mu, scale).contains("not a usable number"));
    }
    // `exp_neg` reaches nothing once the exponent rounds to 60 halvings.
    let ln2 = std::f64::consts::LN_2;
    assert!(said(0.0, 1.0 / (59.25 * ln2)).contains("a probability is zero"));
    assert!(said(0.0, 1.0 / (59.75 * ln2)).contains("outside exp_neg's range"));
}

#[test]
fn half_of_the_history_goes_only_once_it_is_too_long() {
    // Three texts of tokens of their own, and whether each is still read.
    let held = |lengths: [u32; 3], most| {
        let prices = [price(1, 120)];
        let mut c = Counted::new(&prices, 0, Lengths::Priced, most).unwrap();
        for (n, len) in (1..).zip(lengths) {
            c.open(
                n,
                &(n as u32 * 100..n as u32 * 100 + len).collect::<Vec<_>>(),
                false,
            );
            c.close(n);
        }
        [1, 2, 3].map(|n: u32| {
            let id = u64::from(10 + n);
            c.open(id, &[n * 100, n * 100 + 1], false);
            c.draft(id, 1, &[]);
            c.line(id).unwrap().first() == Some(&(n * 100 + 2))
        })
    };
    assert_eq!(held([10, 5, 5], 20), [true, true, true]);
    assert_eq!(held([11, 5, 5], 20), [false, true, true]);
    assert_eq!(held([11, 6, 5], 20), [false, false, true]);
}

/// A cap is broken by either of its two numbers, the entry limit counts every
/// live key, and a report has one prediction or two.
#[test]
fn a_cap_is_broken_by_either_number() {
    let p = policy_with(Mode::Shadow, ThrottleRule::StrainedBand, weights(), 4, 4, 2);
    let mut reg = Regulator::new(p);
    reg.admit(SeqId(1), &[key(1), key(2)]).unwrap();
    assert!(reg.admit(SeqId(2), &[key(1)]).is_err());
    let half = Q32_31(Q32_31::ONE.0 / 2);
    let one = [(Predictor::Laplace, half)];
    reg.score(dig(0), (0, 1), Happened::AskedAgain, &one)
        .unwrap();
    for i in 0..6 {
        reg.observe_engine(SeqId(1), key(1), 4, 4, dig(i)).unwrap();
    }
    let subject = Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    };
    let decision = |sizes: &[(u8, u8)]| {
        let mut rng = Rng(5);
        let options: Vec<PlanOption> = sizes
            .iter()
            .map(|&(draft_len, lanes)| {
                let action = PlanAction::Speculate { draft_len, lanes };
                PlanOption::new(action, cost(&mut rng)).unwrap()
            })
            .collect();
        Decision::new(DecisionPoint::Speculation, &options, 0).unwrap()
    };
    let report = reg.score_drafts(subject, &decision(&[(0, 0), (8, 0), (2, 0)]));
    let decided = reg
        .decide(subject, &decision(&[(0, 0), (8, 1), (2, 8), (2, 1)]))
        .unwrap();
    let body = decided.receipt.unwrap().body().encode();
    let got = format!("{report:?} {body:?}");
    let got: String = Sha256::digest(got.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, "2237b44de80ede77");
    let select = Regulator::with_learning(p, Learning::Select, &Default::default()).unwrap();
    assert_eq!(select.learning(), Learning::Select);
}

fn objective_term(admissible: bool, numer: i128, denom: i128) -> OptionTerms {
    OptionTerms {
        admissible,
        terms: FreeEnergyTerms {
            surprise: 0,
            tokens: 0,
            micros: 0,
            pages: 0,
            total: 0,
            cost: 0,
            info_gain: 0,
            numer,
            denom,
        },
    }
}

/// The least `g` over numbers whose cross products do not fit in 128 bits,
/// with equal ratios and ratios one unit apart.
#[test]
fn the_least_g_is_found_exactly_among_wide_numbers() {
    let mut rng = Rng(7);
    let mut out = String::new();
    for round in 0..600 {
        let base: i128 = (i128::from(rng.below(1 << 62)) << 40) | i128::from(rng.below(1 << 40));
        let denom: i128 = (i128::from(rng.below(1 << 62)) << 3) + 5;
        let numer = base >> (round % 70);
        let terms: Vec<OptionTerms> = (0..6)
            .map(|_| {
                let by = 1 + i128::from(rng.below(3));
                let off = i128::from(rng.below(3)) - 1;
                let sign = if round % 3 == 0 { -1 } else { 1 };
                let sign = if round % 7 == 0 && rng.below(2) == 0 {
                    0
                } else {
                    sign
                };
                objective_term(rng.below(8) != 0, sign * (numer * by + off), denom * by)
            })
            .collect();
        write!(out, "{:?};", argmin_g(&terms)).unwrap();
    }
    let got: String = Sha256::digest(out.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, "02c7cdf1c66b7c94", "{} bytes of answers", out.len());
    let bad = [objective_term(true, 1, 1), objective_term(true, 1, -1)];
    assert!(argmin_g(&bad).is_err());
    let bad = [objective_term(true, 1, -1), objective_term(true, 1, 1)];
    assert!(argmin_g(&bad).is_err());

    let request = Request {
        unit: ResourceUnit::Tokens,
        remaining: Q32_31::ONE,
        quality_floor: Q32_31::ZERO,
        require_reversible: false,
    };
    let candidate = |id| Candidate {
        id: CandidateId(id),
        unit: ResourceUnit::Tokens,
        cost: Q32_31::ZERO,
        information_gain: Q32_31::ZERO,
        quality_lower_bound: Q32_31::ONE,
        reversible: true,
    };
    let none = [objective_term(false, 1, 1), objective_term(false, 1, 1)];
    let refused = argmin_bounded(&none, &request, &[candidate(1), candidate(2)]);
    assert!(
        format!("{refused:?}").contains("throttled: 2"),
        "{refused:?}"
    );
}

/// The valves trip above the threshold and not at it: the smallest threshold
/// that no longer stops, and the smallest that keeps, are these numbers.
#[test]
fn a_valve_trips_only_above_its_threshold() {
    let after = |t: i64, history: &[u8]| {
        let mut g = Governor::new(Some(Q32_31(t))).unwrap();
        for &accepted in history {
            g.step(4, accepted, 16).unwrap();
        }
        g.throttle().unwrap()
    };
    let least = |ok: &dyn Fn(i64) -> bool| {
        let (mut low, mut high) = (0, Q32_31::ONE.0);
        while low < high {
            let mid = (low + high) / 2;
            match ok(mid) {
                true => high = mid,
                false => low = mid + 1,
            }
        }
        low
    };
    // Changes long ago leave the slow valve strained and the fast one not.
    let history = [[0, 4].repeat(10), vec![4; 40]].concat();
    let fast = least(&|t| after(t, &history) != Throttle::Stop);
    let slow = least(&|t| after(t, &history) == Throttle::Keep);
    assert_eq!((fast, slow), (13_770_899, 158_100_645));
    assert!(fast < slow);
    let window = |n| estimate_rho(&vec![Q32_31::ZERO; n]).is_ok();
    assert!(window(MAX_WINDOW + 1) && !window(MAX_WINDOW + 2));
}

/// A decoded objective term with a `g` under zero over its line is refused,
/// and the small public names say what they are.
#[test]
fn a_denominator_that_is_not_positive_is_refused_on_decode() {
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::Proportional));
    let option = PlanOption::new(
        PlanAction::StepBudget { tokens: 1 },
        PlanCost {
            info_gain: Some(Q32_31::ZERO),
            ..cost(&mut Rng(4))
        },
    );
    let beta = Calibration::Uncalibrated { value: Q32_31::ONE };
    let point = DecisionPoint::StepBudget;
    let decision = Decision::objective(point, &[option.unwrap()], 0, beta, None).unwrap();
    let receipt = reg.decide(Subject::Engine, &decision).unwrap().receipt;
    let body = receipt.unwrap().body().encode();
    let refused = (0..body.len()).any(|at| {
        let mut patched = body.clone();
        patched[at] |= 0x80;
        let read = ReceiptBody::decode(&patched, 0);
        matches!(read, Err(e) if e.to_string().contains("denominator of g is not positive"))
    });
    assert!(refused);

    let drafted = ForwardPolicy::speculation(3, 0);
    let named = format!("{drafted:?}");
    assert!(named.contains("NotLossless { field: Draft"), "{named}");
    use om_regulator::selection::LosslessReceipt as L;
    let names = [L::FamilyDefinition, L::FamilyEqualRows, L::RowInvariant].map(L::name);
    assert_eq!(
        names,
        ["family-definition", "family-equal-rows", "row-invariant"]
    );
}
