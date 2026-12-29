//! P7-01: the receipt carries p and p', and the ledger steps by p'/p.
//!
//! Provenance: written in this repository (first added in commit cea9e56,
//! 2026-12-14, "P7-01: the regulator retires surprise under postulate P-S").

use om_ir::digest::Digest32;
use om_ir::surprise::{NoSurprise, Surprise};
use om_regulator::ir::regulator::{EventBody, ReceiptBody, SeqId};
use om_regulator::{body_digest, Regulator, RegulatorLog, LOG_MAGIC, LOG_VERSION};
use om_torus::ledger::LedgerQ;
use sha2::{Digest, Sha256};

mod common;
use common::{dig, key, policy};

fn shadow() -> om_regulator::ir::regulator::Policy {
    policy(
        om_regulator::ir::regulator::Mode::Shadow,
        om_regulator::ir::regulator::ThrottleRule::StrainedBand,
    )
}

fn run() -> (Regulator, RegulatorLog) {
    let p = shadow();
    let mut reg = Regulator::new(p);
    let mut log = RegulatorLog::new(p);
    let seq = SeqId(1);
    let k = key(1);
    log.append(reg.admit(seq, &[k]).unwrap()).unwrap();
    // First observation sets the level. Second finds a zero scale.
    // The rest are the same outcome, then one far from it.
    let steps = [(8u32, 4u32), (8, 8), (8, 8), (8, 8), (8, 8), (8, 0)];
    for (i, (d, a)) in steps.into_iter().enumerate() {
        log.append(reg.observe_engine(seq, k, d, a, dig(i as u64)).unwrap())
            .unwrap();
    }
    (reg, log)
}

fn observes(log: &RegulatorLog) -> Vec<Surprise> {
    log.receipts()
        .iter()
        .filter_map(|r| match r.body().event {
            EventBody::Observe(b) => Some(b.surprise),
            _ => None,
        })
        .collect()
}

#[test]
fn the_two_no_value_cases_emit_none_and_do_not_step() {
    let (_reg, log) = run();
    let s = observes(&log);
    assert_eq!(s[0], Surprise::None(NoSurprise::First));
    assert_eq!(s[1], Surprise::None(NoSurprise::ScaleZero));
    assert!(matches!(s[2], Surprise::Ratio { .. }));
    let mut ledger = LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap();
    let before = ledger.raw();
    assert!(!ledger.from_regulator(s[0]).unwrap());
    assert!(!ledger.from_regulator(s[1]).unwrap());
    assert_eq!(ledger.raw(), before);
    assert_eq!(ledger.crossings(), 0);
}

#[test]
fn a_recorded_log_replays_to_the_same_raw_amplitude_and_crossing_count_twice() {
    let (_reg, log) = run();
    let fields = observes(&log);
    let play = |fields: &[Surprise]| {
        let mut ledger = LedgerQ::new(0.05, 0.0, 8.0, 0.7, 1.0).unwrap();
        for field in fields {
            ledger.from_regulator(*field).unwrap();
        }
        (ledger.raw(), ledger.crossings())
    };
    let once = play(&fields);
    let twice = play(&fields);
    assert_eq!(once, twice);
    assert!(once.0 .0 > 0);
    // The gain that reaches the ledger is p'/p. A later far outcome
    // outgrows the repeat that preceded it.
    let step_one = |field: Surprise| {
        let mut ledger = LedgerQ::new(0.1, 0.0, 100.0, 1.0, 1.0).unwrap();
        assert!(ledger.from_regulator(field).unwrap());
        ledger.raw().0
    };
    let repeated = step_one(fields[fields.len() - 2]);
    let far = step_one(fields[fields.len() - 1]);
    assert!(far > repeated, "far {far}, repeated {repeated}");
}

/// Same outcome until the fixed-point distribution can no longer be written.
/// The first observation sets the level. The second uses a different count
/// so the scale leaves zero. Every later step offers 6 of 8.
fn repeat_until_the_range_ends() -> (Vec<f64>, f64) {
    let prime = |reg: &mut Regulator| {
        let seq = SeqId(3);
        let k = key(3);
        reg.admit(seq, &[k]).unwrap();
        reg.observe_engine(seq, k, 8, 6, dig(1)).unwrap();
        reg.observe_engine(seq, k, 8, 2, dig(2)).unwrap();
        (seq, k)
    };
    let mut reg = Regulator::new(shadow());
    let (seq, k) = prime(&mut reg);
    let mut ratios = Vec::new();
    let mut out_of_range = 0u32;
    for i in 0..200 {
        // Every observation is accepted: a tight scale ends the ratios, not
        // the regulator.
        let receipt = reg
            .observe_engine(seq, k, 8, 6, dig(100 + i as u64))
            .unwrap();
        let EventBody::Observe(b) = receipt.body().event else {
            panic!("observe");
        };
        match b.surprise {
            Surprise::Ratio { before, after } => {
                assert_eq!(out_of_range, 0, "a ratio after the range ended");
                ratios.push(after.to_f64() / before.to_f64());
            }
            Surprise::None(NoSurprise::OutOfRange) => out_of_range += 1,
            other => panic!("unexpected {other:?}"),
        }
    }
    assert!(out_of_range > 0, "the scale never left the range");
    assert!(ratios.len() > 10, "stopped after {}", ratios.len());
    let n = ratios.len();
    let mut reg = Regulator::new(shadow());
    let (seq, k) = prime(&mut reg);
    for i in 0..n - 1 {
        reg.observe_engine(seq, k, 8, 6, dig(100 + i as u64))
            .unwrap();
    }
    let receipt = reg.observe_engine(seq, k, 8, 0, dig(900)).unwrap();
    let EventBody::Observe(b) = receipt.body().event else {
        panic!("observe");
    };
    let Surprise::Ratio { before, after } = b.surprise else {
        panic!("ratio {:?}", b.surprise);
    };
    (ratios, after.to_f64() / before.to_f64())
}

#[test]
fn a_surprising_outcome_lifts_and_a_predicted_one_reads_flat() {
    let (ratios, surprising) = repeat_until_the_range_ends();
    let first = ratios[0];
    let predicted = *ratios.last().unwrap();
    assert!(predicted < first, "first {first}, predicted {predicted}");
    assert!(surprising > first, "surprising {surprising}, first {first}");
    // The fixed-point path refuses once a term of p no longer fits in
    // exp_neg, which is before the repeat has reached a gain of 1. ρ is
    // set from the ledger's own resolution so that last representable
    // repeat is flat and the first repeat is not. It is a test argument.
    let gap = predicted - 1.0;
    assert!(
        gap > 0.0 && first - 1.0 > gap * 1.5,
        "first {first}, predicted {predicted}"
    );
    let rho = 1.0 - om_torus::ledger::RESOLUTION / gap * 0.5;
    let c = 0.02;
    let open = |g: f64| {
        let mut ledger = om_torus::ledger::Ledger::new(rho, c, 5.0, 0.7, c / rho).unwrap();
        ledger.step(g).unwrap();
        ledger
    };
    let early = open(first);
    let late = open(predicted);
    let far = open(surprising);
    assert!(!early.flat(), "first ratio {first}");
    assert!(late.flat(), "predicted ratio {predicted}");
    assert!(
        !far.flat() && far.amplitude() > early.amplitude(),
        "surprising {surprising}"
    );
}

#[test]
fn the_receipt_digest_binds_the_field() {
    let (_reg, log) = run();
    let body = *log.receipts()[3].body();
    let EventBody::Observe(mut other) = body.event else {
        panic!("observe");
    };
    let Surprise::Ratio { after, .. } = &mut other.surprise else {
        panic!("ratio");
    };
    after.0 ^= 1;
    let mut changed = body;
    changed.event = EventBody::Observe(other);
    assert_ne!(body_digest(&body), body_digest(&changed));
}

/// Version 1, whose observe body had no surprise field, is not read. It was
/// accepted once, but writing such a log again gave one that was refused, and
/// replay refused it (crate audit REG-1).
#[test]
fn an_old_log_is_refused_by_its_version() {
    let (_reg, log) = run();
    let (bytes, head) = version_one(&log);
    let text = RegulatorLog::decode_verified(&bytes, head)
        .unwrap_err()
        .to_string();
    assert!(
        text.contains("version=1") && text.contains("supported=[2, 3, 4]"),
        "{text}"
    );
}

fn version_one(log: &RegulatorLog) -> (Vec<u8>, Digest32) {
    let policy = log.policy().encode();
    let mut out = Vec::new();
    out.extend_from_slice(LOG_MAGIC);
    out.extend_from_slice(&LOG_VERSION.to_le_bytes());
    out.extend_from_slice(&(policy.len() as u16).to_le_bytes());
    out.extend_from_slice(&policy);
    let mut prev = Digest32::ZERO;
    for (i, receipt) in log.receipts().iter().enumerate() {
        let mut body: ReceiptBody = *receipt.body();
        body.seq = i as u64;
        body.prev = prev;
        let mut encoded = body.encode();
        // Only an observe body loses the field, the last of its bytes. Other
        // events stay version 2, which is what a replay mints for them.
        if let EventBody::Observe(b) = &body.event {
            let field = match b.surprise {
                Surprise::None(_) => 2,
                Surprise::Ratio { .. } => 17,
            };
            encoded.truncate(encoded.len() - field);
            encoded[20..22].copy_from_slice(&1u16.to_le_bytes());
        }
        let digest = Digest32(Sha256::digest(&encoded).into());
        out.extend_from_slice(&(encoded.len() as u32).to_le_bytes());
        out.extend_from_slice(&encoded);
        out.extend_from_slice(&digest.0);
        prev = digest;
    }
    (out, prev)
}

/// K-2: 200 identical outcomes from the regulator itself. Every step is
/// counted with no refusal, and no step without a ratio moves the balance.
#[test]
fn two_hundred_identical_outcomes_advance_every_step_and_hold_the_balance() {
    use om_torus::feed::{step, Feed, Taken};
    let mut reg = Regulator::new(shadow());
    let seq = SeqId(7);
    let k = key(7);
    reg.admit(seq, &[k]).unwrap();
    let mut feed = Feed::new(LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap());
    let start = feed.ledger().raw();
    for i in 0..200u64 {
        let receipt = reg.observe_engine(seq, k, 8, 6, dig(i)).unwrap();
        let EventBody::Observe(b) = receipt.body().event else {
            panic!("observe");
        };
        let r = step(&mut feed, b.surprise).unwrap();
        assert_eq!(r.index, i + 1);
        let want = if i == 0 {
            NoSurprise::First
        } else {
            NoSurprise::ScaleZero
        };
        assert_eq!(r.taken, Taken::Held(want));
        assert_eq!(r.raw, start);
    }
    assert_eq!(feed.steps(), 200);
    assert_eq!(feed.ledger().crossings(), 0);

    // Once the scale leaves zero, the same outcome repeated runs into
    // OutOfRange. From the last ratio on the balance does not move.
    let mut reg = Regulator::new(shadow());
    let seq = SeqId(8);
    let k = key(8);
    reg.admit(seq, &[k]).unwrap();
    let mut feed = Feed::new(LedgerQ::new(0.1, 0.02, 5.0, 0.7, 1.0).unwrap());
    let mut last_ratio = None;
    let mut held = 0u32;
    let outcomes = [6u32, 2].into_iter().chain(std::iter::repeat_n(6, 198));
    for (i, a) in outcomes.enumerate() {
        let receipt = reg
            .observe_engine(seq, k, 8, a, dig(500 + i as u64))
            .unwrap();
        let EventBody::Observe(b) = receipt.body().event else {
            panic!("observe");
        };
        let r = step(&mut feed, b.surprise).unwrap();
        assert_eq!(r.index, i as u64 + 1);
        match r.taken {
            Taken::Ratio(_) => {
                assert_eq!(held, 0, "a ratio after the range ended");
                last_ratio = Some(r.raw);
            }
            Taken::Held(NoSurprise::OutOfRange) => {
                held += 1;
                assert_eq!(Some(r.raw), last_ratio);
            }
            Taken::Held(_) => assert!(i < 2, "step {i}: {:?}", r.taken),
        }
    }
    assert!(held > 0, "the range never ended");
    assert_eq!(feed.steps(), 200);
}

/// Audit 2026-12-21 finding 7: a level so far below zero that `|k/D - mu|`
/// does not fit in Q32.31 is refused by name. It used to be clamped to
/// `i64::MAX` and surface as an exponent-range refusal that named the wrong
/// cause.
#[test]
fn a_distance_outside_q32_31_is_refused_by_name_not_clamped() {
    let level = om_regulator::retired::Level {
        mu: -1.0e30,
        scale: 0.5,
    };
    let err = om_regulator::retired::distribution(level, 4).unwrap_err();
    let text = err.to_string();
    assert!(
        text.contains("does not fit in Q32.31"),
        "unexpected refusal: {text}"
    );
}
