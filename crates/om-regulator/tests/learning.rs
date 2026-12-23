//! Packet J-11 (ONE_MIND.md §3.6.3): the update rule inside the regulator.
//! History withheld is the regulator before the packet, state for state;
//! with history, what a stream teaches survives its Release, reaches the
//! next stream and the next run, and replays.
//!
//! Provenance: written in this repository, 2026-12-23.

mod common;

use common::{dig, key, policy, Rng};
use om_ir::q32::Q32_31;
use om_regulator::belief::AcceptanceBelief;
use om_regulator::ir::regulator::{
    Calibration, Decision, DecisionPoint, Mode, PlanAction, PlanCost, PlanOption, ProposerKey,
    SeqId, Subject, ThrottleRule,
};
use om_regulator::learning::{KeyLearning, Learning, TODAY};
use om_regulator::{replay, replay_with, Regulator, RegulatorLog};
use std::collections::BTreeMap;

const K: u8 = 7;

fn k() -> ProposerKey {
    key(K)
}

/// One stream of `steps` drafted steps of length 4 whose accepted count is
/// drawn below `ceil` (so `ceil = 1` rejects the first token every step).
fn stream(
    reg: &mut Regulator,
    log: &mut RegulatorLog,
    seq: u64,
    steps: u64,
    ceil: u64,
    rng: &mut Rng,
) {
    log.append(reg.admit(SeqId(seq), &[k()]).unwrap()).unwrap();
    for i in 0..steps {
        let accepted = rng.below(ceil) as u32;
        let r = reg
            .observe_engine(SeqId(seq), k(), 4, accepted, dig(seq * 1000 + i))
            .unwrap();
        log.append(r).unwrap();
    }
}

fn run(
    learning: Learning,
    seed: &BTreeMap<ProposerKey, KeyLearning>,
    streams: u64,
) -> (Regulator, RegulatorLog) {
    let p = policy(Mode::Shadow, ThrottleRule::Proportional);
    let mut reg = Regulator::with_learning(p, learning, seed).unwrap();
    let mut log = RegulatorLog::new(p);
    let mut rng = Rng(0x5EED_0B01);
    for s in 0..streams {
        stream(&mut reg, &mut log, s, 8, 2, &mut rng);
        log.append(reg.release(SeqId(s)).unwrap()).unwrap();
    }
    (reg, log)
}

#[test]
fn history_withheld_is_the_regulator_before_the_packet() {
    let p = policy(Mode::Shadow, ThrottleRule::Proportional);
    let mut reg = Regulator::new(p);
    assert_eq!(reg.learning(), Learning::Withheld);
    let mut log = RegulatorLog::new(p);
    let mut rng = Rng(0x5EED_0B02);
    for s in 0..30u64 {
        log.append(reg.admit(SeqId(s), &[k()]).unwrap()).unwrap();
        // Every stream starts at Beta(1, 1), whatever came before it.
        let mut plain = AcceptanceBelief::prior();
        assert_eq!(reg.belief(SeqId(s), k()), Some(&plain));
        for i in 0..12u64 {
            let accepted = rng.below(3) as u32;
            let r = reg
                .observe_engine(SeqId(s), k(), 4, accepted, dig(s * 100 + i))
                .unwrap();
            log.append(r).unwrap();
            plain.observe(4, accepted as u8).unwrap();
            assert_eq!(reg.belief(SeqId(s), k()), Some(&plain));
            assert_eq!(reg.acting(k()), TODAY);
        }
        log.append(reg.release(SeqId(s)).unwrap()).unwrap();
    }
    assert_eq!(replay(&log).unwrap(), reg);
}

#[test]
fn with_history_a_poor_lane_is_known_at_the_next_admit() {
    let (mut reg, _) = run(Learning::Select, &BTreeMap::new(), 40);
    let learned = reg.learned()[&k()];
    assert_eq!(learned.population().streams(), 40);
    assert!(reg.acting(k()).carry > 0, "acting={:?}", reg.acting(k()));
    reg.admit(SeqId(99), &[k()]).unwrap();
    let mean = reg.belief(SeqId(99), k()).unwrap().mean().to_f64();
    // The lane accepts 0 or 1 of 4 and then rejects: a is about one third.
    assert!((0.2..0.45).contains(&mean), "mean={mean}");
    // The same events with history withheld start the stream at one half.
    let (mut held, _) = run(Learning::Withheld, &BTreeMap::new(), 40);
    held.admit(SeqId(99), &[k()]).unwrap();
    assert_eq!(
        held.belief(SeqId(99), k()),
        Some(&AcceptanceBelief::prior())
    );
}

#[test]
fn the_receipts_do_not_say_which_learning_wrote_them_so_replay_must_be_told() {
    let (reg, log) = run(Learning::Select, &BTreeMap::new(), 12);
    assert_eq!(
        replay_with(&log, Learning::Select, &BTreeMap::new()).unwrap(),
        reg
    );
    // The same log replays under Withheld too, to a different regulator:
    // this is why a run's manifest has to bind the learning and the seed.
    let other = replay(&log).unwrap();
    assert_ne!(other, reg);
    assert_eq!(other.head(), reg.head());
}

#[test]
fn a_seed_carries_one_run_into_the_next_and_equals_one_long_run() {
    let p = policy(Mode::Shadow, ThrottleRule::Proportional);
    let mut rng = Rng(0x5EED_0B03);
    // One run of 20 streams.
    let mut whole = Regulator::with_learning(p, Learning::Select, &BTreeMap::new()).unwrap();
    let mut log = RegulatorLog::new(p);
    // Two runs of 10, the second seeded by the first.
    let mut first = Regulator::with_learning(p, Learning::Select, &BTreeMap::new()).unwrap();
    let mut first_log = RegulatorLog::new(p);
    let mut rng2 = Rng(0x5EED_0B03);
    for s in 0..10u64 {
        stream(&mut whole, &mut log, s, 6, 3, &mut rng);
        log.append(whole.release(SeqId(s)).unwrap()).unwrap();
        stream(&mut first, &mut first_log, s, 6, 3, &mut rng2);
        first_log.append(first.release(SeqId(s)).unwrap()).unwrap();
    }
    let seed = first.learned().clone();
    let mut second = Regulator::with_learning(p, Learning::Select, &seed).unwrap();
    let mut second_log = RegulatorLog::new(p);
    for s in 10..20u64 {
        stream(&mut whole, &mut log, s, 6, 3, &mut rng);
        log.append(whole.release(SeqId(s)).unwrap()).unwrap();
        stream(&mut second, &mut second_log, s, 6, 3, &mut rng2);
        second_log
            .append(second.release(SeqId(s)).unwrap())
            .unwrap();
    }
    assert_eq!(second.learned(), whole.learned());
    assert_eq!(
        replay_with(&second_log, Learning::Select, &seed).unwrap(),
        second
    );
    // Another seed replays the receipts and lands somewhere else.
    assert_ne!(
        replay_with(&second_log, Learning::Select, &BTreeMap::new())
            .unwrap()
            .learned(),
        second.learned()
    );
}

#[test]
fn keys_learn_apart_and_a_stream_that_never_drafted_adds_no_count() {
    let p = policy(Mode::Shadow, ThrottleRule::Proportional);
    let mut reg = Regulator::with_learning(p, Learning::Select, &BTreeMap::new()).unwrap();
    let (a, b) = (key(1), key(2));
    reg.admit(SeqId(0), &[a, b]).unwrap();
    for i in 0..10u64 {
        reg.observe_engine(SeqId(0), a, 4, 4, dig(i)).unwrap();
    }
    // A later sequence is live and has drafted when the first is released.
    reg.admit(SeqId(1), &[a]).unwrap();
    reg.observe_engine(SeqId(1), a, 4, 0, dig(50)).unwrap();
    let live = *reg.belief(SeqId(1), a).unwrap();
    reg.release(SeqId(0)).unwrap();
    assert_eq!(reg.learned()[&a].population().streams(), 1);
    // Key b never drafted: one stream older, no count, no score.
    let quiet = reg.learned()[&b];
    assert_eq!(quiet.population().streams(), 1);
    assert_eq!(
        quiet.population().alpha(),
        KeyLearning::default().population().alpha()
    );
    assert_eq!(quiet.accumulated(0), KeyLearning::default().accumulated(0));
    assert_eq!(
        reg.belief(SeqId(1), a),
        Some(&live),
        "the live stream is untouched"
    );
    // What the release wrote is the first sequence's stream and no other's.
    let mut alone = Regulator::with_learning(p, Learning::Select, &BTreeMap::new()).unwrap();
    alone.admit(SeqId(0), &[a, b]).unwrap();
    for i in 0..10u64 {
        alone.observe_engine(SeqId(0), a, 4, 4, dig(i)).unwrap();
    }
    alone.release(SeqId(0)).unwrap();
    assert_eq!(
        reg.learned()[&a].population(),
        alone.learned()[&a].population()
    );
    reg.release(SeqId(1)).unwrap();
    assert_eq!(reg.learned()[&a].population().streams(), 2);
}

// Audit R15 (evidence/review/om-regulator-audit-R15.txt). Each test failed on
// main 7e4c1b2 before its fix.

/// F1. A seed learned with history withheld has scored TODAY alone. Carried
/// into a run that selects, the other candidates' sums are zero and the
/// first of them acted on no evidence (main: SET[1], carry 0 and no leak).
#[test]
fn a_seed_whose_candidates_did_not_score_the_same_steps_is_refused() {
    let (held, _) = run(Learning::Withheld, &BTreeMap::new(), 12);
    let seed = held.learned().clone();
    assert!(seed[&k()].accumulated(0).scored > 0);
    let err = Regulator::with_learning(*held.policy(), Learning::Select, &seed)
        .unwrap_err()
        .to_string();
    assert!(err.contains("regulator.seed"), "{err}");
    assert!(err.contains("candidate=1, scored=0"), "{err}");
    // The same seed is fine where only TODAY is in force, and a seed from a
    // run that selected is fine for one that selects.
    Regulator::with_learning(*held.policy(), Learning::Withheld, &seed).unwrap();
    let (sel, log) = run(Learning::Select, &BTreeMap::new(), 12);
    Regulator::with_learning(*sel.policy(), Learning::Select, sel.learned()).unwrap();
    // Replay is told the same: a mismatched seed is refused before any event.
    let err = replay_with(&log, Learning::Select, &seed)
        .unwrap_err()
        .to_string();
    assert!(err.contains("regulator.seed"), "{err}");
}

fn spec(belief: &AcceptanceBelief, len: u8, info: Option<Q32_31>, e: Option<Q32_31>) -> PlanOption {
    PlanOption::new(
        PlanAction::Speculate {
            draft_len: len,
            lanes: 0,
        },
        PlanCost {
            expected_tokens: 1 + u64::from(len),
            expected_micros: 0,
            pages: 0,
            predicted_error: Q32_31::ZERO,
            info_gain: info.or(Some(belief.information_gain(len).unwrap())),
            expected_accepted: e.or(Some(belief.expected_accepted(len).unwrap())),
        },
    )
    .unwrap()
}

fn efe(options: &[PlanOption], belief: &AcceptanceBelief) -> Decision {
    Decision::objective(
        DecisionPoint::Speculation,
        options,
        0,
        Calibration::Uncalibrated { value: Q32_31::ONE },
        Some(belief.mean()),
    )
    .unwrap()
}

/// F2. A free-energy speculation decision about a stream must read the
/// regulator's own belief of it. On main a made-up I or E[N] was receipted.
#[test]
fn a_decision_whose_terms_are_not_the_streams_belief_is_refused() {
    let (mut reg, _) = run(Learning::Select, &BTreeMap::new(), 12);
    reg.admit(SeqId(99), &[k()]).unwrap();
    let b = *reg.belief(SeqId(99), k()).unwrap();
    let subject = Subject::Stream {
        seq: SeqId(99),
        key: k(),
    };
    let head = reg.head();
    let made_up = Q32_31(b.information_gain(4).unwrap().0 + 1);
    let d = efe(
        &[spec(&b, 4, Some(made_up), None), spec(&b, 0, None, None)],
        &b,
    );
    let err = reg.decide(subject, &d).unwrap_err().to_string();
    assert!(
        err.contains("information gain is not the stream's belief's"),
        "{err}"
    );
    assert!(err.contains("option=0, draft_len=4"), "{err}");
    let made_up = Q32_31(b.expected_accepted(4).unwrap().0 - 1);
    let d = efe(
        &[spec(&b, 0, None, None), spec(&b, 4, None, Some(made_up))],
        &b,
    );
    let err = reg.decide(subject, &d).unwrap_err().to_string();
    assert!(err.contains("expected accepted count is not"), "{err}");
    assert!(err.contains("option=1, draft_len=4"), "{err}");
    assert_eq!(reg.head(), head, "a refused decision mints nothing");
    // The belief's own terms are receipted.
    let d = efe(&[spec(&b, 4, None, None), spec(&b, 0, None, None)], &b);
    assert!(reg.decide(subject, &d).unwrap().receipt.is_some());
}

/// F2, the consequence. A log whose decision read a learned belief no
/// longer replays under another learning: on main it replayed under history
/// withheld, receipt for receipt, to other beliefs.
#[test]
fn a_log_with_a_decision_replays_only_under_the_learning_that_wrote_it() {
    let (mut reg, mut log) = run(Learning::Select, &BTreeMap::new(), 12);
    log.append(reg.admit(SeqId(99), &[k()]).unwrap()).unwrap();
    let b = *reg.belief(SeqId(99), k()).unwrap();
    assert_ne!(b, AcceptanceBelief::prior(), "the acting candidate carries");
    let d = efe(&[spec(&b, 4, None, None), spec(&b, 0, None, None)], &b);
    let r = reg
        .decide(
            Subject::Stream {
                seq: SeqId(99),
                key: k(),
            },
            &d,
        )
        .unwrap();
    log.append(r.receipt.unwrap()).unwrap();
    assert_eq!(
        replay_with(&log, Learning::Select, &BTreeMap::new()).unwrap(),
        reg
    );
    let err = replay(&log).unwrap_err().to_string();
    assert!(err.contains("not the stream's belief's"), "{err}");
}
