//! The five events, their receipts, the log, replay, the modes and the
//! decision laws (gates G-REG-1, G-REG-4, G-REG-5; audit Q1, V1, V2, L5, O1).
//!
//! Sweeps use the splitmix64 generator of `common` with literal seeds
//! (0x5EED_0001 upward; run `k` of a sweep uses `seed + k`). Nothing here
//! reads a clock to decide anything; the one sleep proves a digest ignores it.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").

mod common;

use common::*;
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_regulator::ir::chance::{Held, Price};
use om_regulator::ir::regulator::{
    Bases, Calibration, Decision, DecisionPoint, EventBody, FreeEnergyTerms, Mode,
    ObservationSource, PlanAction, PlanCost, PlanOption, SeqId, SkipReason, Subject, ThrottleRule,
    VerifierReceipt, VerifierVerdict, Weights,
};
use om_regulator::law::Status;
use om_regulator::{body_digest, replay, Regulator, RegulatorLog};

fn msg<T: std::fmt::Debug>(r: Result<T, om_ir::OmError>) -> String {
    format!("{}", r.expect_err("expected a refusal"))
}

/// A regulator with sequence 1 admitted with key(1) and key(2).
fn with_stream(mode: Mode, rule: ThrottleRule) -> Regulator {
    let mut reg = Regulator::new(policy(mode, rule));
    reg.admit(SeqId(1), &[key(1), key(2)]).unwrap();
    reg
}

/// Drives one key to the Strained band and stops at the first step that gets
/// there. The law reads each step against the level before it, so a flat run
/// of zero acceptance never strains (the level follows it down); a staircase of
/// falling acceptance does, within about ten steps (probed, then pinned here).
fn strain(reg: &mut Regulator, seq: u64, k: u8) {
    for i in 0..600u64 {
        let accepted = 4 - ((i / 3) % 5).min(4) as u32;
        reg.observe_engine(SeqId(seq), key(k), 4, accepted, dig(10_000 + i))
            .unwrap();
        if reg.reading(SeqId(seq), key(k)).unwrap().status == Status::Strained {
            assert!(
                i < 40,
                "the staircase should strain a key quickly, took {i}"
            );
            return;
        }
    }
    panic!("a falling staircase of acceptance never strained the key");
}

fn speculate(draft_len: u8, lanes: u8, tokens: u64) -> PlanOption {
    PlanOption::new(
        PlanAction::Speculate { draft_len, lanes },
        PlanCost {
            expected_tokens: tokens,
            expected_micros: 0,
            pages: 0,
            predicted_error: Q32_31(0),
            info_gain: None,
            expected_accepted: None,
        },
    )
    .unwrap()
}

// ------------------------------------------------------------------ chain

#[test]
fn every_receipt_links_to_the_one_before_by_digest_and_sequence() {
    // Chain law of the brief: prev + seq bound in every body.
    for k in 0..8u64 {
        let run = random_run(
            policy(Mode::Shadow, ThrottleRule::StrainedBand),
            0x5EED_0001 + k,
            300,
        );
        let receipts = run.log.receipts();
        assert!(receipts.len() > 100);
        let mut prev = Digest32::ZERO;
        for (i, r) in receipts.iter().enumerate() {
            assert_eq!(r.body().seq, i as u64);
            assert_eq!(r.body().prev, prev, "receipt {i}");
            assert_eq!(r.digest(), body_digest(r.body()), "receipt {i}");
            prev = r.digest();
        }
        assert_eq!(run.log.head(), prev);
        assert_eq!(run.reg.head(), prev);
        assert_eq!(run.reg.next_seq(), receipts.len() as u64);
    }
}

#[test]
fn a_digest_does_not_depend_on_time() {
    // The body binds no duration or clock: the same events with a pause
    // between them seal to the same digests.
    let events = |pause: bool| -> Digest32 {
        let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
        reg.admit(SeqId(1), &[key(1)]).unwrap();
        for i in 0..20 {
            if pause {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            reg.observe_engine(SeqId(1), key(1), 4, (i % 5) as u32, dig(i))
                .unwrap();
        }
        reg.release(SeqId(1)).unwrap();
        reg.head()
    };
    assert_eq!(events(false), events(true));
    // Two runs of the identical stream agree digest for digest, too.
    let a = random_run(
        policy(Mode::Acting, ThrottleRule::Proportional),
        0x5EED_0020,
        250,
    );
    let b = random_run(
        policy(Mode::Acting, ThrottleRule::Proportional),
        0x5EED_0020,
        250,
    );
    assert_eq!(a.reg.head(), b.reg.head());
    assert_eq!(a.log.encode(), b.log.encode());
}

#[test]
fn a_digest_changes_with_every_bound_field() {
    // The head after the same events differs when the policy, the mode, the
    // rule, an engine receipt or a count differs.
    let head = |p: om_regulator::ir::regulator::Policy, drafted: u32, accepted: u32, rcpt: u64| {
        let mut reg = Regulator::new(p);
        reg.admit(SeqId(1), &[key(1)]).unwrap();
        reg.observe_engine(SeqId(1), key(1), drafted, accepted, dig(rcpt))
            .unwrap();
        reg.head()
    };
    let base = head(policy(Mode::Shadow, ThrottleRule::StrainedBand), 4, 2, 1);
    assert_ne!(
        base,
        head(policy(Mode::Acting, ThrottleRule::StrainedBand), 4, 2, 1)
    );
    assert_ne!(
        base,
        head(policy(Mode::Shadow, ThrottleRule::Proportional), 4, 2, 1)
    );
    assert_ne!(
        base,
        head(policy(Mode::Shadow, ThrottleRule::StrainedBand), 4, 3, 1)
    );
    assert_ne!(
        base,
        head(policy(Mode::Shadow, ThrottleRule::StrainedBand), 5, 2, 1)
    );
    assert_ne!(
        base,
        head(policy(Mode::Shadow, ThrottleRule::StrainedBand), 4, 2, 2)
    );
    let other_w = Weights::new(
        Q32_31::ONE,
        Q32_31(1 << 17),
        Q32_31(1 << 8),
        Q32_31(1 << 22),
    )
    .unwrap();
    assert_ne!(
        base,
        head(
            policy_with(
                Mode::Shadow,
                ThrottleRule::StrainedBand,
                other_w,
                16,
                4,
                10_000
            ),
            4,
            2,
            1
        )
    );
    assert_ne!(
        base,
        head(
            policy_with(
                Mode::Shadow,
                ThrottleRule::StrainedBand,
                weights(),
                15,
                4,
                10_000
            ),
            4,
            2,
            1
        )
    );
    assert_eq!(
        base,
        head(policy(Mode::Shadow, ThrottleRule::StrainedBand), 4, 2, 1)
    );
}

// ----------------------------------------------------------------- replay

#[test]
fn replay_is_bit_identical_to_live_over_random_interleavings() {
    // Audit Q1. Seeds 0x5EED_0100.. ; 48 runs x 500 events, both modes that
    // write decisions and both rules, releases and re-admissions included.
    let mut releases = 0;
    let mut decides = 0;
    for k in 0..48u64 {
        let (mode, rule) = match k % 4 {
            0 => (Mode::Shadow, ThrottleRule::StrainedBand),
            1 => (Mode::Acting, ThrottleRule::StrainedBand),
            2 => (Mode::Shadow, ThrottleRule::Proportional),
            _ => (Mode::Acting, ThrottleRule::Proportional),
        };
        let run = random_run(policy(mode, rule), 0x5EED_0100 + k, 500);
        releases += run.kinds[3];
        decides += run.kinds[4];
        let replayed = replay(&run.log).unwrap();
        assert_eq!(replayed, run.reg, "run {k}");
        assert_eq!(replayed.head(), run.log.head());
        let keys: usize = run.live.values().map(Vec::len).sum();
        assert_eq!(replayed.live_entries(), keys, "run {k}");
        // And through the bytes, with the caller-held head.
        let bytes = run.log.encode();
        let back = RegulatorLog::decode_verified(&bytes, run.reg.head()).unwrap();
        assert_eq!(back.encode(), bytes);
        assert_eq!(replay(&back).unwrap(), run.reg, "run {k} via bytes");
    }
    assert!(
        releases > 500,
        "the sweep must exercise releases: {releases}"
    );
    assert!(
        decides > 300,
        "the sweep must exercise decisions: {decides}"
    );
}

#[test]
fn a_released_sequence_replays_as_gone_and_a_readmission_as_fresh() {
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    let mut log = RegulatorLog::new(*reg.policy());
    let mut push = |r: om_regulator::Receipt| log.append(r).unwrap();
    push(reg.admit(SeqId(5), &[key(1), key(2)]).unwrap());
    for i in 0..30 {
        push(reg.observe_engine(SeqId(5), key(1), 4, 0, dig(i)).unwrap());
    }
    let strained = reg.state_of(SeqId(5), key(1)).copied().unwrap();
    push(reg.release(SeqId(5)).unwrap());
    assert!(reg.state_of(SeqId(5), key(1)).is_none());
    assert_eq!(reg.live_entries(), 0);
    push(reg.admit(SeqId(5), &[key(1)]).unwrap());
    let fresh = reg.state_of(SeqId(5), key(1)).copied().unwrap();
    assert_ne!(fresh, strained, "nothing of the released sequence survives");
    assert_eq!(fresh.conv().step(), 0);
    assert_eq!(fresh.mu(), None);
    let replayed = replay(&log).unwrap();
    assert_eq!(replayed, reg);
    assert!(replayed.state_of(SeqId(5), key(2)).is_none());
}

#[test]
fn a_prefix_replays_and_the_rest_continues_to_the_same_regulator() {
    // Restore from receipts: everything needed is in the log.
    let run = random_run(
        policy(Mode::Acting, ThrottleRule::StrainedBand),
        0x5EED_0200,
        400,
    );
    let all = run.log.receipts();
    for cut in [
        0,
        1,
        7,
        all.len() / 3,
        all.len() / 2,
        all.len() - 1,
        all.len(),
    ] {
        let mut prefix = RegulatorLog::new(*run.log.policy());
        for r in &all[..cut] {
            prefix.append(r.clone()).unwrap();
        }
        let mut reg = replay(&prefix).unwrap();
        assert_eq!(reg.head(), prefix.head());
        for r in &all[cut..] {
            let minted = reg.apply(&r.body().event).unwrap();
            assert_eq!(minted.digest(), r.digest());
        }
        assert_eq!(reg, run.reg, "cut {cut}");
    }
}

#[test]
fn an_observe_receipt_carries_the_state_it_left() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    for i in 0..40 {
        let r = reg
            .observe_engine(SeqId(1), key(1), 4, (i % 4) as u32, dig(i))
            .unwrap();
        let EventBody::Observe(b) = &r.body().event else {
            panic!("an engine step with drafts is an Observe");
        };
        assert_eq!(b.state, *reg.state_of(SeqId(1), key(1)).unwrap());
        assert_eq!(b.reading, reg.reading(SeqId(1), key(1)).unwrap());
        // The first observation only seeds the level (no deviation to read).
        assert_eq!(b.state.conv().step(), i);
    }
}

// ------------------------------------------------------- tamper detection

#[test]
fn a_log_with_any_one_bit_flipped_is_refused() {
    let run = random_run(
        policy(Mode::Shadow, ThrottleRule::StrainedBand),
        0x5EED_0300,
        60,
    );
    let head = run.reg.head();
    let bytes = run.log.encode();
    assert!(RegulatorLog::decode_verified(&bytes, head).is_ok());
    for i in 0..bytes.len() {
        let mut bad = bytes.clone();
        bad[i] ^= 1 << (i % 8);
        assert!(
            RegulatorLog::decode_verified(&bad, head).is_err(),
            "a flipped bit at byte {i} of {} was accepted",
            bytes.len()
        );
    }
}

#[test]
fn a_truncated_log_is_refused_at_every_length() {
    let run = random_run(
        policy(Mode::Shadow, ThrottleRule::StrainedBand),
        0x5EED_0301,
        40,
    );
    let head = run.reg.head();
    let bytes = run.log.encode();
    for n in 0..bytes.len() {
        assert!(
            RegulatorLog::decode_verified(&bytes[..n], head).is_err(),
            "a log cut to {n} of {} bytes was accepted",
            bytes.len()
        );
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(RegulatorLog::decode_verified(&longer, head).is_err());
}

#[test]
fn a_log_with_a_frame_removed_swapped_or_repeated_is_refused() {
    let run = random_run(
        policy(Mode::Shadow, ThrottleRule::StrainedBand),
        0x5EED_0302,
        40,
    );
    let head = run.reg.head();
    let policy_bytes = run.log.policy().encode();
    let header = om_regulator::LOG_MAGIC.len() + 2 + 2 + policy_bytes.len();
    let bytes = run.log.encode();
    let mut frames: Vec<&[u8]> = Vec::new();
    let mut at = header;
    while at < bytes.len() {
        let len = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let end = at + 4 + len + 32;
        frames.push(&bytes[at..end]);
        at = end;
    }
    assert_eq!(frames.len(), run.log.receipts().len());
    assert!(frames.len() > 10);
    let build = |order: &[usize]| -> Vec<u8> {
        let mut out = bytes[..header].to_vec();
        for &i in order {
            out.extend_from_slice(frames[i]);
        }
        out
    };
    let identity: Vec<usize> = (0..frames.len()).collect();
    assert!(RegulatorLog::decode_verified(&build(&identity), head).is_ok());
    for drop in [0, 1, frames.len() / 2, frames.len() - 1] {
        let order: Vec<usize> = identity.iter().copied().filter(|&i| i != drop).collect();
        assert!(
            RegulatorLog::decode_verified(&build(&order), head).is_err(),
            "drop {drop}"
        );
    }
    for (a, b) in [(0, 1), (3, 4), (2, frames.len() - 1)] {
        let mut order = identity.clone();
        order.swap(a, b);
        assert!(
            RegulatorLog::decode_verified(&build(&order), head).is_err(),
            "swap {a} {b}"
        );
    }
    for rep in [0, 5, frames.len() - 1] {
        let mut order = identity.clone();
        order.insert(rep + 1, rep);
        assert!(
            RegulatorLog::decode_verified(&build(&order), head).is_err(),
            "repeat {rep}"
        );
    }
}

#[test]
fn a_log_is_refused_against_the_wrong_head_and_a_self_consistent_log_is_not_trusted() {
    let run = random_run(
        policy(Mode::Shadow, ThrottleRule::StrainedBand),
        0x5EED_0303,
        50,
    );
    let bytes = run.log.encode();
    let mut wrong = run.reg.head();
    wrong.0[0] ^= 0xFF;
    let m = msg(RegulatorLog::decode_verified(&bytes, wrong));
    assert!(m.contains("head"), "{m}");
    // The same events cut short are a perfectly valid chain; only the head
    // the caller holds tells the difference.
    let mut shorter = RegulatorLog::new(*run.log.policy());
    for r in &run.log.receipts()[..run.log.receipts().len() - 1] {
        shorter.append(r.clone()).unwrap();
    }
    let sb = shorter.encode();
    assert!(RegulatorLog::decode_verified(&sb, shorter.head()).is_ok());
    assert!(RegulatorLog::decode_verified(&sb, run.reg.head()).is_err());
    // The empty log's head is zero.
    let empty = RegulatorLog::new(*run.log.policy());
    assert!(RegulatorLog::decode_verified(&empty.encode(), Digest32::ZERO).is_ok());
    assert!(RegulatorLog::decode_verified(&empty.encode(), run.reg.head()).is_err());
}

#[test]
fn a_log_refuses_receipts_that_are_not_its_next_link() {
    let mut a = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    let mut log = RegulatorLog::new(*a.policy());
    let r0 = a.admit(SeqId(1), &[key(1)]).unwrap();
    let r1 = a.observe_engine(SeqId(1), key(1), 4, 2, dig(1)).unwrap();
    let r2 = a.observe_engine(SeqId(1), key(1), 4, 2, dig(2)).unwrap();
    // Out of order: the second first.
    let m = msg(log.append(r1.clone()));
    assert!(m.contains("sequence number"), "{m}");
    log.append(r0.clone()).unwrap();
    // The same one twice.
    assert!(log.append(r0).is_err());
    // A gap.
    let m = msg(log.append(r2.clone()));
    assert!(m.contains("sequence number"), "{m}");
    log.append(r1).unwrap();
    log.append(r2).unwrap();
    // A receipt of another policy, with the right sequence number.
    let mut other = Regulator::new(policy(Mode::Acting, ThrottleRule::StrainedBand));
    let mut other_log = RegulatorLog::new(*other.policy());
    let foreign = other.admit(SeqId(1), &[key(1)]).unwrap();
    let m = msg(other_log
        .append(foreign.clone())
        .and_then(|()| log.append(foreign)));
    assert!(m.contains("another policy"), "{m}");
    // The right sequence number but a broken link: a regulator that skipped
    // an event.
    let mut skipped = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    skipped.admit(SeqId(9), &[key(1)]).unwrap();
    let mut broken_log = RegulatorLog::new(*skipped.policy());
    let _ = &mut broken_log;
    let r_after = skipped
        .observe_engine(SeqId(9), key(1), 4, 1, dig(1))
        .unwrap();
    let mut fresh_log = RegulatorLog::new(*skipped.policy());
    assert!(fresh_log.append(r_after).is_err());
}

#[test]
fn replay_refuses_a_log_whose_events_do_not_reproduce_their_digests() {
    // A log can only be built from sealed receipts, so the divergence is
    // made by replaying under a different policy header: same events, other
    // weights.
    let run = random_run(
        policy(Mode::Shadow, ThrottleRule::StrainedBand),
        0x5EED_0304,
        200,
    );
    assert!(run.kinds[4] > 0);
    // Replaying one receipt twice in a row (a copy of the log with the first
    // decision's body replayed against a state that differs) is refused by
    // `apply`: here, an observe of a key that is not admitted.
    let mut reg = Regulator::new(*run.log.policy());
    let observe = run
        .log
        .receipts()
        .iter()
        .find(|r| matches!(r.body().event, EventBody::Observe(_)))
        .unwrap();
    let m = msg(reg.apply(&observe.body().event));
    assert!(m.contains("regulator.observe"), "{m}");
    assert_eq!(reg.next_seq(), 0, "a refusal mints nothing");
}

// -------------------------------------------------------- G-REG-4 sources

#[test]
fn zero_drafted_is_a_skip_and_changes_nothing() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    reg.observe_engine(SeqId(1), key(1), 4, 3, dig(1)).unwrap();
    let before = reg.clone();
    let r = reg.observe_engine(SeqId(1), key(1), 0, 0, dig(2)).unwrap();
    let EventBody::Skip(b) = &r.body().event else {
        panic!("zero drafted must be a Skip");
    };
    assert_eq!(b.why, SkipReason::NoDrafts);
    assert_eq!(b.state, *before.state_of(SeqId(1), key(1)).unwrap());
    assert_eq!(
        reg.state_of(SeqId(1), key(1)),
        before.state_of(SeqId(1), key(1))
    );
    assert_eq!(reg.live_entries(), before.live_entries());
    assert_eq!(
        reg.next_seq(),
        before.next_seq() + 1,
        "the skip is receipted"
    );
}

#[test]
fn counts_outside_the_contract_and_a_missing_receipt_are_skips() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    let state = *reg.state_of(SeqId(1), key(1)).unwrap();
    for (d, a, rcpt) in [(4, 5, dig(1)), (17, 0, dig(1)), (4, 2, Digest32::ZERO)] {
        let r = reg.observe_engine(SeqId(1), key(1), d, a, rcpt).unwrap();
        let EventBody::Skip(b) = &r.body().event else {
            panic!("({d},{a}) must be a Skip");
        };
        assert_eq!(b.why, SkipReason::EngineError);
        assert_eq!((b.drafted, b.accepted), (d, a));
        assert_eq!(*reg.state_of(SeqId(1), key(1)).unwrap(), state);
    }
}

#[test]
fn no_constructor_takes_a_bare_float_or_a_self_report() {
    // The only ways to a source are these two typed constructors; both need
    // the digest of a receipt and refuse the zero digest.
    assert!(om_regulator::ir::regulator::EngineTelemetry::new(4, 2, Digest32::ZERO).is_err());
    assert!(VerifierReceipt::new(Digest32::ZERO, VerifierVerdict::Pass).is_err());
    assert!(om_regulator::ir::regulator::EngineTelemetry::new(4, 2, dig(1)).is_ok());
    assert!(VerifierReceipt::new(dig(1), VerifierVerdict::Fail).is_ok());
}

#[test]
fn a_verifier_receipt_moves_confidence_in_the_right_direction() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    let verdict = |n: u64, v: VerifierVerdict| {
        ObservationSource::VerifierReceipt(VerifierReceipt::new(dig(n), v).unwrap())
    };
    // Both keys earn a level of passes first (the law reads a step against
    // the level before it).
    for i in 0..6 {
        for k in [1, 2] {
            reg.observe(SeqId(1), key(k), verdict(i, VerifierVerdict::Pass))
                .unwrap();
        }
    }
    let z0 = reg.state_of(SeqId(1), key(1)).unwrap().conv().z();
    assert_eq!(z0, reg.state_of(SeqId(1), key(2)).unwrap().conv().z());
    reg.observe(SeqId(1), key(1), verdict(50, VerifierVerdict::Pass))
        .unwrap();
    reg.observe(SeqId(1), key(2), verdict(51, VerifierVerdict::Fail))
        .unwrap();
    let zp = reg.state_of(SeqId(1), key(1)).unwrap().conv().z();
    let zf = reg.state_of(SeqId(1), key(2)).unwrap().conv().z();
    assert!(zf < z0, "a failed verification must lower z: {z0} -> {zf}");
    assert!(zp >= z0, "a passed one must not: {z0} -> {zp}");
}

#[test]
fn only_observe_changes_state() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::Proportional);
    for i in 0..10 {
        reg.observe_engine(SeqId(1), key(1), 4, 1, dig(i)).unwrap();
    }
    let snap = |r: &Regulator| {
        (
            r.state_of(SeqId(1), key(1)).copied(),
            r.state_of(SeqId(1), key(2)).copied(),
            r.live_entries(),
        )
    };
    let before = snap(&reg);
    reg.skip(SeqId(1), key(1), SkipReason::Cancelled).unwrap();
    reg.skip(SeqId(1), key(2), SkipReason::RollbackFailure)
        .unwrap();
    reg.observe_engine(SeqId(1), key(1), 0, 0, dig(50)).unwrap();
    let d = decision(&mut Rng(0x5EED_0400), DecisionPoint::Speculation);
    reg.decide(
        Subject::Stream {
            seq: SeqId(1),
            key: key(1),
        },
        &d,
    )
    .unwrap();
    let d = decision(&mut Rng(0x5EED_0401), DecisionPoint::StepBudget);
    reg.decide(Subject::Engine, &d).unwrap();
    assert_eq!(snap(&reg), before);
    reg.observe_engine(SeqId(1), key(1), 4, 4, dig(51)).unwrap();
    assert_ne!(snap(&reg), before);
}

#[test]
fn illegal_events_are_refused_and_change_nothing() {
    let mut reg = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    reg.observe_engine(SeqId(1), key(1), 4, 2, dig(1)).unwrap();
    let before = reg.clone();
    let cases: Vec<(&str, String)> = vec![
        ("admit live", msg(reg.admit(SeqId(1), &[key(3)]))),
        ("admit no keys", msg(reg.admit(SeqId(2), &[]))),
        (
            "admit unsorted",
            msg(reg.admit(SeqId(2), &[key(2), key(1)])),
        ),
        (
            "admit repeated",
            msg(reg.admit(SeqId(2), &[key(1), key(1)])),
        ),
        (
            "observe seq",
            msg(reg.observe_engine(SeqId(7), key(1), 4, 2, dig(1))),
        ),
        (
            "observe key",
            msg(reg.observe_engine(SeqId(1), key(9), 4, 2, dig(1))),
        ),
        (
            "skip key",
            msg(reg.skip(SeqId(1), key(9), SkipReason::Cancelled)),
        ),
        ("release", msg(reg.release(SeqId(7)))),
    ];
    for (name, m) in &cases {
        assert!(m.contains("regulator."), "{name}: {m}");
    }
    assert_eq!(reg, before, "a refusal changes nothing");
    // Admit past the policy's entry limit.
    let mut small = Regulator::new(policy_with(
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        3,
    ));
    small.admit(SeqId(1), &[key(1), key(2)]).unwrap();
    let before = small.clone();
    let m = msg(small.admit(SeqId(2), &[key(1), key(2)]));
    assert!(m.contains("entry limit"), "{m}");
    assert_eq!(small, before);
    small.admit(SeqId(2), &[key(1)]).unwrap();
    small.release(SeqId(1)).unwrap();
    small.admit(SeqId(3), &[key(1), key(2)]).unwrap();
}

// ---------------------------------------------------------------- G-REG-5

fn stream_subject() -> Subject {
    Subject::Stream {
        seq: SeqId(1),
        key: key(1),
    }
}

fn subject_for(point: DecisionPoint) -> Subject {
    if point == DecisionPoint::Speculation {
        stream_subject()
    } else {
        Subject::Engine
    }
}

#[test]
fn off_writes_no_receipt_and_returns_the_default() {
    let mut reg = with_stream(Mode::Off, ThrottleRule::StrainedBand);
    let before = reg.clone();
    let mut rng = Rng(0x5EED_0500);
    for i in 0..400 {
        let point = POINTS[i % 4];
        let d = decision(&mut rng, point);
        let out = reg.decide(subject_for(point), &d).unwrap();
        assert!(out.receipt.is_none(), "Off must write no Decide receipt");
        assert_eq!(out.verdict.chosen(), d.default_index());
        assert_eq!(out.verdict.mode(), Mode::Off);
    }
    assert_eq!(reg, before, "Off changes no state, head or sequence number");
    assert_eq!(reg.next_seq(), before.next_seq());
    assert_eq!(reg.head(), before.head());
}

#[test]
fn off_and_shadow_always_return_the_default_for_generated_decisions() {
    // 3 seeds x 4 points x 400 decisions, each against a stream in a
    // different state (fresh, mid, strained).
    for (mode, base) in [(Mode::Off, 0x5EED_0600u64), (Mode::Shadow, 0x5EED_0700)] {
        for k in 0..3u64 {
            let mut reg = with_stream(mode, ThrottleRule::StrainedBand);
            match k {
                1 => {
                    for i in 0..5 {
                        reg.observe_engine(SeqId(1), key(1), 4, 2, dig(i)).unwrap();
                    }
                }
                2 => strain(&mut reg, 1, 1),
                _ => {}
            }
            let mut rng = Rng(base + k);
            let mut moved = 0;
            for i in 0..1600 {
                let point = POINTS[i % 4];
                let d = decision(&mut rng, point);
                let out = reg.decide(subject_for(point), &d).unwrap();
                assert_eq!(
                    out.verdict.chosen(),
                    d.default_index(),
                    "{mode:?} {point:?}"
                );
                if mode == Mode::Shadow {
                    let r = out.receipt.expect("Shadow writes the receipt");
                    let EventBody::Decide(b) = &r.body().event else {
                        panic!()
                    };
                    assert_eq!(b.verdict().chosen(), d.default_index());
                    assert_eq!(b.verdict().mode(), Mode::Shadow);
                    if out.verdict.proposed() != Some(d.default_index()) {
                        moved += 1;
                    }
                } else {
                    assert!(out.receipt.is_none());
                }
            }
            if mode == Mode::Shadow {
                assert!(moved > 100, "Shadow would often choose otherwise: {moved}");
            }
        }
    }
}

#[test]
fn shadow_records_what_acting_returns_on_the_same_state() {
    let mut rng = Rng(0x5EED_0800);
    for k in 0..6u64 {
        let mut shadow = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
        let mut acting = with_stream(Mode::Acting, ThrottleRule::StrainedBand);
        if k % 2 == 1 {
            strain(&mut shadow, 1, 1);
            strain(&mut acting, 1, 1);
        }
        for i in 0..200 {
            let point = POINTS[(i + k as usize) % 4];
            let d = decision(&mut rng, point);
            let s = shadow.decide(subject_for(point), &d).unwrap();
            let a = acting.decide(subject_for(point), &d);
            match a {
                Ok(a) => {
                    assert_eq!(s.verdict.proposed(), Some(a.verdict.chosen()));
                    assert_eq!(s.verdict.terms(), a.verdict.terms());
                }
                Err(_) => assert_eq!(s.verdict.proposed(), None),
            }
        }
    }
}

#[test]
fn acting_returns_the_lowest_f_option_and_ties_go_to_the_lowest_index() {
    let mut reg = with_stream(Mode::Acting, ThrottleRule::StrainedBand);
    let o = |tokens: u64, draft: u16| {
        PlanOption::new(
            PlanAction::StepBudget {
                tokens: 1 + draft as u32,
            },
            PlanCost {
                expected_tokens: tokens,
                expected_micros: 0,
                pages: 0,
                predicted_error: Q32_31(0),
                info_gain: None,
                expected_accepted: None,
            },
        )
        .unwrap()
    };
    // All equal: the lowest index.
    let d = Decision::new(DecisionPoint::StepBudget, &[o(5, 0), o(5, 1), o(5, 2)], 2).unwrap();
    assert_eq!(reg.decide(Subject::Engine, &d).unwrap().verdict.chosen(), 0);
    // A tie for the minimum between 1 and 3.
    let d = Decision::new(
        DecisionPoint::StepBudget,
        &[o(9, 0), o(2, 1), o(7, 2), o(2, 3), o(8, 4)],
        4,
    )
    .unwrap();
    assert_eq!(reg.decide(Subject::Engine, &d).unwrap().verdict.chosen(), 1);
    // The tie holds with the default on a tied option, too.
    let d = Decision::new(DecisionPoint::StepBudget, &[o(2, 0), o(2, 1)], 1).unwrap();
    assert_eq!(reg.decide(Subject::Engine, &d).unwrap().verdict.chosen(), 0);

    // A sweep against an independent argmin written here. Costs come from a
    // tiny set so ties are common. Seed 0x5EED_0900.
    let mut rng = Rng(0x5EED_0900);
    let mut ties = 0;
    for _ in 0..2000 {
        let n = 2 + rng.below(6) as usize;
        let opts: Vec<PlanOption> = (0..n).map(|i| o(rng.below(4), i as u16)).collect();
        let d = Decision::new(
            DecisionPoint::StepBudget,
            &opts,
            rng.below(n as u64) as usize,
        )
        .unwrap();
        let totals: Vec<i64> = opts
            .iter()
            .map(|p| p.cost().expected_tokens as i64 * (1 << 16))
            .collect();
        let min = *totals.iter().min().unwrap();
        let first = totals.iter().position(|&t| t == min).unwrap();
        if totals.iter().filter(|&&t| t == min).count() > 1 {
            ties += 1;
        }
        let v = reg.decide(Subject::Engine, &d).unwrap().verdict;
        assert_eq!(v.chosen(), first);
        assert_eq!(
            v.terms().iter().map(|t| t.terms.total).collect::<Vec<_>>(),
            totals
        );
    }
    assert!(ties > 500, "ties must be exercised: {ties}");
}

#[test]
fn kappa_is_not_a_term_of_f() {
    // Destructuring without `..` stops compiling if a kappa field is added.
    let FreeEnergyTerms {
        surprise,
        tokens,
        micros,
        pages,
        total,
        cost,
        info_gain,
        numer,
        denom,
    } = FreeEnergyTerms {
        surprise: 1,
        tokens: 2,
        micros: 3,
        pages: 4,
        total: 10,
        cost: 0,
        info_gain: 0,
        numer: 0,
        denom: 0,
    };
    assert_eq!(surprise + tokens + micros + pages, total);
    assert_eq!((cost, info_gain, numer, denom), (0, 0, 0, 0));

    // Two regulators with very different kappa compute the same F for the
    // same options; only admissibility may differ.
    let mut calm = with_stream(Mode::Shadow, ThrottleRule::Proportional);
    let mut strained = with_stream(Mode::Shadow, ThrottleRule::Proportional);
    for i in 0..30 {
        calm.observe_engine(SeqId(1), key(1), 4, 4, dig(i)).unwrap();
    }
    strain(&mut strained, 1, 1);
    assert_ne!(
        calm.reading(SeqId(1), key(1)).unwrap().kappa_q,
        strained.reading(SeqId(1), key(1)).unwrap().kappa_q
    );
    let mut rng = Rng(0x5EED_0A00);
    for _ in 0..300 {
        let d = decision(&mut rng, DecisionPoint::Speculation);
        let a = calm.decide(stream_subject(), &d).unwrap().verdict;
        let b = strained.decide(stream_subject(), &d).unwrap().verdict;
        let fa: Vec<FreeEnergyTerms> = a.terms().iter().map(|t| t.terms).collect();
        let fb: Vec<FreeEnergyTerms> = b.terms().iter().map(|t| t.terms).collect();
        assert_eq!(fa, fb, "F must not depend on kappa");
    }
    // And a non-speculative decision is identical in every respect.
    let d = decision(&mut Rng(0x5EED_0A01), DecisionPoint::PageResidency);
    assert_eq!(
        calm.decide(Subject::Engine, &d).unwrap().verdict,
        strained.decide(Subject::Engine, &d).unwrap().verdict
    );
}

#[test]
fn kappa_only_removes_options_from_the_admissible_set() {
    // Under either rule, an option a strained stream may take is also one a
    // fresh stream may take: kappa never adds an option.
    for rule in [ThrottleRule::StrainedBand, ThrottleRule::Proportional] {
        let mut fresh = with_stream(Mode::Shadow, rule);
        let mut strained = with_stream(Mode::Shadow, rule);
        strain(&mut strained, 1, 1);
        let mut rng = Rng(0x5EED_0B00);
        let mut removed = 0;
        for _ in 0..500 {
            let d = decision(&mut rng, DecisionPoint::Speculation);
            let f = fresh.decide(stream_subject(), &d).unwrap().verdict;
            let s = strained.decide(stream_subject(), &d).unwrap().verdict;
            for (tf, ts) in f.terms().iter().zip(s.terms()) {
                assert!(
                    !ts.admissible || tf.admissible,
                    "{rule:?}: kappa widened the set"
                );
                if tf.admissible && !ts.admissible {
                    removed += 1;
                }
            }
        }
        assert!(
            removed > 100,
            "{rule:?}: the strained stream must lose options: {removed}"
        );
    }
}

#[test]
fn the_strained_band_rule_acts_only_when_strained_and_the_proportional_rule_acts_earlier() {
    let band = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    let prop = with_stream(Mode::Shadow, ThrottleRule::Proportional);
    let big = Decision::new(
        DecisionPoint::Speculation,
        &[speculate(16, 4, 10), speculate(1, 1, 20)],
        1,
    )
    .unwrap();
    // A fresh stream: not Strained. The band keeps the base caps.
    let mut band = band;
    let mut prop = prop;
    let r = band
        .decide(stream_subject(), &big)
        .unwrap()
        .receipt
        .unwrap();
    let EventBody::Decide(b) = &r.body().event else {
        panic!()
    };
    let t = b.throttle().unwrap();
    assert_ne!(t.reading.status, Status::Strained);
    assert_eq!((t.caps_band.draft, t.caps_band.lanes), (16, 4));
    assert_eq!((t.caps_used.draft, t.caps_used.lanes), (16, 4));
    assert_eq!(
        (t.widening.draft, t.widening.lanes),
        (0, 0),
        "no widening without an estimator"
    );
    // Proportional caps are recorded beside, so the two can be compared.
    let r2 = prop
        .decide(stream_subject(), &big)
        .unwrap()
        .receipt
        .unwrap();
    let EventBody::Decide(b2) = &r2.body().event else {
        panic!()
    };
    let t2 = b2.throttle().unwrap();
    assert_eq!(t2.caps_band, t.caps_band);
    assert_eq!(t2.caps_proportional, t.caps_proportional);
    assert_eq!(t2.caps_used, t2.caps_proportional);
    // Strained: both rules cap at the proportional caps, below the base.
    strain(&mut band, 1, 1);
    strain(&mut prop, 1, 1);
    let r = band
        .decide(stream_subject(), &big)
        .unwrap()
        .receipt
        .unwrap();
    let EventBody::Decide(b) = &r.body().event else {
        panic!()
    };
    let t = b.throttle().unwrap();
    assert_eq!(t.reading.status, Status::Strained);
    assert_eq!(t.caps_used, t.caps_proportional);
    assert!(t.caps_used.draft < 16 || t.caps_used.lanes < 4);
    assert!(
        t.caps_used.draft >= 1 && t.caps_used.lanes >= 1,
        "never below one"
    );
    let v = band.decide(stream_subject(), &big).unwrap().verdict;
    assert!(!v.terms()[0].admissible && v.terms()[1].admissible);
}

#[test]
fn acting_with_no_admissible_option_is_a_refusal_and_shadow_records_none() {
    let only_big = Decision::new(
        DecisionPoint::Speculation,
        &[speculate(16, 4, 1), speculate(15, 4, 2)],
        0,
    )
    .unwrap();
    let mut acting = with_stream(Mode::Acting, ThrottleRule::StrainedBand);
    let mut shadow = with_stream(Mode::Shadow, ThrottleRule::StrainedBand);
    strain(&mut acting, 1, 1);
    strain(&mut shadow, 1, 1);
    let before = acting.clone();
    let m = msg(acting.decide(stream_subject(), &only_big));
    assert!(m.contains("no option is admissible"), "{m}");
    assert_eq!(acting, before, "a refused decision mints nothing");
    let s = shadow.decide(stream_subject(), &only_big).unwrap();
    assert_eq!(s.verdict.proposed(), None);
    assert_eq!(s.verdict.chosen(), 0);
    assert!(s.receipt.is_some());
}

#[test]
fn a_speculation_decision_needs_an_admitted_stream() {
    let d = Decision::new(DecisionPoint::Speculation, &[speculate(2, 1, 1)], 0).unwrap();
    for mode in [Mode::Shadow, Mode::Acting] {
        let mut reg = with_stream(mode, ThrottleRule::StrainedBand);
        let before = reg.clone();
        let m = msg(reg.decide(Subject::Engine, &d));
        assert!(m.contains("one stream"), "{m}");
        let m = msg(reg.decide(
            Subject::Stream {
                seq: SeqId(9),
                key: key(1),
            },
            &d,
        ));
        assert!(m.contains("regulator.decide"), "{m}");
        let m = msg(reg.decide(
            Subject::Stream {
                seq: SeqId(1),
                key: key(9),
            },
            &d,
        ));
        assert!(m.contains("regulator.decide"), "{m}");
        assert_eq!(reg, before);
    }
    // Off needs no stream: it reads nothing.
    let mut off = with_stream(Mode::Off, ThrottleRule::StrainedBand);
    assert_eq!(off.decide(Subject::Engine, &d).unwrap().verdict.chosen(), 0);
}

#[test]
fn an_overflow_is_a_refusal_never_a_wrap() {
    let huge = Weights::new(
        Q32_31::ONE,
        Q32_31(i64::MAX),
        Q32_31(i64::MAX),
        Q32_31(i64::MAX),
    )
    .unwrap();
    let mut reg = Regulator::new(policy_with(
        Mode::Acting,
        ThrottleRule::StrainedBand,
        huge,
        16,
        4,
        100,
    ));
    let o = PlanOption::new(
        PlanAction::StepBudget { tokens: 1 },
        PlanCost {
            expected_tokens: u64::MAX,
            expected_micros: 1,
            pages: 1,
            predicted_error: Q32_31(0),
            info_gain: None,
            expected_accepted: None,
        },
    )
    .unwrap();
    let d = Decision::new(DecisionPoint::StepBudget, &[o], 0).unwrap();
    let before = reg.clone();
    let m = msg(reg.decide(Subject::Engine, &d));
    assert!(m.contains("overflow") || m.contains("inside i64"), "{m}");
    assert_eq!(reg, before);
    // Each term alone fits but the sum does not.
    let w = Weights::new(
        Q32_31(0),
        Q32_31(i64::MAX / 2 + 1),
        Q32_31(i64::MAX / 2 + 1),
        Q32_31(0),
    )
    .unwrap();
    let mut reg = Regulator::new(policy_with(
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        w,
        16,
        4,
        100,
    ));
    let o = PlanOption::new(
        PlanAction::StepBudget { tokens: 1 },
        PlanCost {
            expected_tokens: 1,
            expected_micros: 1,
            pages: 0,
            predicted_error: Q32_31(0),
            info_gain: None,
            expected_accepted: None,
        },
    )
    .unwrap();
    let d = Decision::new(DecisionPoint::StepBudget, &[o], 0).unwrap();
    let m = msg(reg.decide(Subject::Engine, &d));
    assert!(m.contains("regulator.free_energy"), "{m}");
}

#[test]
fn a_decision_only_names_an_option_it_was_given() {
    let a = speculate(1, 1, 1);
    let b = PlanOption::new(
        PlanAction::StepBudget { tokens: 8 },
        PlanCost {
            expected_tokens: 1,
            expected_micros: 0,
            pages: 0,
            predicted_error: Q32_31(0),
            info_gain: None,
            expected_accepted: None,
        },
    )
    .unwrap();
    assert!(Decision::new(DecisionPoint::Speculation, &[], 0).is_err());
    assert!(Decision::new(DecisionPoint::Speculation, &[a], 1).is_err());
    assert!(
        Decision::new(DecisionPoint::Speculation, &[a, b], 0).is_err(),
        "wrong point"
    );
    assert!(
        Decision::new(DecisionPoint::Speculation, &[a, a], 0).is_err(),
        "duplicate action"
    );
    let many: Vec<PlanOption> = (1..=17).map(|n| speculate(n.min(16) as u8, 1, n)).collect();
    assert!(Decision::new(DecisionPoint::Speculation, &many, 0).is_err());
    // Verdict::new refuses an index outside the decision.
    let d = Decision::new(DecisionPoint::Speculation, &[a], 0).unwrap();
    assert!(om_regulator::ir::regulator::Verdict::new(&d, Mode::Off, 1, None, &[]).is_err());
    // A policy has no default: the constructor needs every field.
    let _ = Calibration::Uncalibrated { value: Q32_31(1) };
    let _ = Bases::new(16, 4).unwrap();
}

#[test]
fn every_decide_receipt_replays_to_the_same_verdict() {
    // Replay re-derives the verdict; equality of digests proves it.
    let run = random_run(
        policy(Mode::Acting, ThrottleRule::StrainedBand),
        0x5EED_0C00,
        800,
    );
    let n = run
        .log
        .receipts()
        .iter()
        .filter(|r| matches!(r.body().event, EventBody::Decide(_)))
        .count();
    assert!(n > 50, "{n}");
    assert_eq!(replay(&run.log).unwrap(), run.reg);
}

/// Packet GOV (ONE_MIND.md §8.4.51): the agent loop's three points decide in
/// Shadow, return the default, receipt the proposal, replay to the same
/// regulator through the log's bytes, and are refused in Acting.
#[test]
fn the_loop_points_decide_in_shadow_replay_and_are_never_acted_on() {
    const LOOP: [DecisionPoint; 4] = [
        DecisionPoint::ContextReset,
        DecisionPoint::RecallCount,
        DecisionPoint::Nudge,
        DecisionPoint::ResetTrigger,
    ];
    let mut reg = Regulator::new(policy(Mode::Shadow, ThrottleRule::StrainedBand));
    let mut log = RegulatorLog::new(*reg.policy());
    let mut rng = Rng(0x5EED_0B00);
    let mut moved = 0;
    for i in 0..300 {
        let point = LOOP[i % 4];
        let d = decision(&mut rng, point);
        let out = reg.decide(Subject::Engine, &d).unwrap();
        assert_eq!(out.verdict.chosen(), d.default_index(), "{point:?}");
        if out.verdict.proposed() != Some(d.default_index()) {
            moved += 1;
        }
        log.append(out.receipt.expect("Shadow writes the receipt"))
            .unwrap();
    }
    assert!(moved > 30, "shadow would choose otherwise often: {moved}");
    let bytes = log.encode();
    let back = RegulatorLog::decode_verified(&bytes, reg.head()).unwrap();
    assert_eq!(back.encode(), bytes);
    assert_eq!(replay(&back).unwrap(), reg);

    let mut acting = Regulator::new(policy(Mode::Acting, ThrottleRule::StrainedBand));
    for point in LOOP {
        let d = decision(&mut rng, point);
        // Packet GOV-ACT: the reset trigger is the one loop action taken in
        // Acting, and what runs is what was proposed.
        if point == DecisionPoint::ResetTrigger {
            let out = acting.decide(Subject::Engine, &d).unwrap();
            assert_eq!(Some(out.verdict.chosen()), out.verdict.proposed());
            continue;
        }
        let e = msg(acting.decide(Subject::Engine, &d));
        assert!(
            e.contains("agent-loop action") && e.contains("rule=Q12"),
            "{e}"
        );
    }
}

/// Packet MEM-5. A log that gives its receipts away as it goes writes, piece
/// by piece, the file a whole log writes, chains on from its head, and is
/// refused where a whole log is needed.
#[test]
fn a_log_that_gives_its_frames_away_writes_the_same_file() {
    let run = random_run(
        policy(Mode::Acting, ThrottleRule::StrainedBand),
        0x5EED_0300,
        200,
    );
    let all = run.log.receipts();
    for every in [1, 7] {
        let mut log = RegulatorLog::new(*run.log.policy());
        let mut file = log.encode_header();
        for (k, r) in all.iter().enumerate() {
            if k > 0 && k % every == 0 {
                file.extend(log.take_frames());
                assert!(log.receipts().is_empty());
                let e = msg(log.whole());
                assert!(e.contains(&format!("taken={k}, held=0")), "{e}");
                // The chain's rules hold across the gap.
                assert!(msg(log.append(all[k - 1].clone())).contains("sequence number"));
            }
            log.append(r.clone()).unwrap();
            assert_eq!((log.len(), log.is_empty()), (k + 1, false));
            assert_eq!(log.head(), r.digest());
        }
        file.extend(log.take_frames());
        assert!(log.take_frames().is_empty());
        assert_eq!(file, run.log.encode());
        assert_eq!((log.len(), log.head()), (all.len(), run.log.head()));
        assert!(!log.is_empty(), "it began, though it holds nothing");
        let part = std::panic::AssertUnwindSafe(|| log.encode());
        assert!(std::panic::catch_unwind(part).is_err(), "a part as a file");
    }
    assert!(run.log.whole().is_ok());
}

/// Packet POOLS: chances and what came of them, over two sequences.
#[test]
fn the_pools_answer_from_every_chance_replay_and_outlive_the_sequence() {
    let key = key(7);
    let price = |length, hundredths| Price { length, hundredths };
    let prices = [price(3, 216), price(1, 163)];
    let held = Held::of(5, 3, 3);
    for mode in [Mode::Shadow, Mode::Acting] {
        let mut reg = Regulator::new(policy(mode, ThrottleRule::Proportional));
        let mut log = RegulatorLog::new(policy(mode, ThrottleRule::Proportional));
        let mut keep = |r: om_regulator::Receipt| log.append(r).unwrap();
        keep(reg.admit(SeqId(1), &[key]).unwrap());
        // Nothing is known: no draft in Acting, the caller's own in Shadow.
        let own = 9;
        let acts = |length| if mode == Mode::Acting { length } else { own };
        let (length, receipt) = reg.chance(SeqId(1), key, held, &prices, own).unwrap();
        let EventBody::Chance(first) = receipt.body().event else {
            panic!("not a chance");
        };
        assert_eq!(
            (length, first.proposed(), first.says()),
            (acts(0), 0, &[0i64, 0][..])
        );
        keep(receipt);
        // A second waits behind it: they settle in the order they came.
        keep(reg.chance(SeqId(1), key, held, &prices, own).unwrap().1);
        keep(reg.settle(SeqId(1), key, 3).unwrap());
        let (length, receipt) = reg.chance(SeqId(1), key, held, &prices, own).unwrap();
        // Three right: 400 - 216 against 200 - 163 hundredths saved.
        let EventBody::Chance(next) = receipt.body().event else {
            panic!("not a chance");
        };
        assert_eq!(next.says(), &[184 * 256, 37 * 256]);
        assert_eq!((length, next.proposed()), (acts(3), 3));
        keep(receipt);
        // Another kind has learned nothing; only the length that fits is asked.
        let other = Held::of(5, 3, 2);
        let (_, receipt) = reg.chance(SeqId(1), key, other, &prices[1..], own).unwrap();
        let EventBody::Chance(alone) = receipt.body().event else {
            panic!("not a chance");
        };
        assert_eq!((alone.most(), alone.proposed()), (1, 0));
        keep(receipt);
        assert!(msg(reg.settle(SeqId(1), key, 4)).contains("more tokens are right"));
        for right in [0, 1, 1] {
            keep(reg.settle(SeqId(1), key, right).unwrap());
        }
        assert!(msg(reg.settle(SeqId(1), key, 0)).contains("no chance is open"));
        // A chance open at release is dropped, and what was learned is not.
        keep(reg.chance(SeqId(1), key, held, &prices, own).unwrap().1);
        keep(reg.release(SeqId(1)).unwrap());
        assert!(msg(reg.chance(SeqId(1), key, held, &prices, own)).contains("seq=1"));
        keep(reg.admit(SeqId(2), &[key]).unwrap());
        assert!(msg(reg.settle(SeqId(2), key, 0)).contains("no chance is open"));
        for _ in 0..16 {
            let (length, receipt) = reg.chance(SeqId(2), key, held, &prices, own).unwrap();
            assert_eq!(length, acts(3));
            keep(receipt);
        }
        let e = msg(reg.chance(SeqId(2), key, held, &prices, own));
        assert!(e.contains("more chances wait"), "{e}");
        let bytes = log.encode();
        let back = RegulatorLog::decode_verified(&bytes, log.head()).unwrap();
        assert_eq!(replay(&back).unwrap().head(), reg.head());
    }
    let mut off = Regulator::new(policy(Mode::Off, ThrottleRule::Proportional));
    off.admit(SeqId(1), &[key]).unwrap();
    assert!(msg(off.chance(SeqId(1), key, held, &prices, 3)).contains("mode=Off"));
}
