//! Gate G-REG-3, the shape of the cost: release is O(k log n) and observe is
//! O(log n) in the number of live entries, not O(n). The test compares the
//! time of one operation at n = 1,000 and n = 100,000 live entries with a
//! generous bound: a scan of all entries would be 100 times slower, the
//! ordered-map walk is about 1.7 times (log2 ratio) plus cache effects.
//! It asserts a ratio, never a number of nanoseconds, and takes the best of
//! several trials so a loaded machine cannot fail it spuriously.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").

mod common;

use common::*;
use om_regulator::ir::regulator::{Mode, SeqId, ThrottleRule};
use om_regulator::Regulator;
use std::time::Instant;

const KEYS: u8 = 4;

fn filled(n_entries: u64) -> Regulator {
    let mut reg = Regulator::new(policy_with(
        Mode::Off,
        ThrottleRule::StrainedBand,
        weights(),
        16,
        4,
        1_000_000,
    ));
    let keys: Vec<_> = (0..KEYS).map(key).collect();
    for s in 0..n_entries / u64::from(KEYS) {
        reg.admit(SeqId(1_000 + s), &keys).unwrap();
    }
    assert_eq!(reg.live_entries() as u64, n_entries);
    reg
}

/// Best-of-trials nanoseconds per release of one sequence (4 keys) amid
/// `reg`'s other entries. The re-admission is outside the timed region.
fn release_ns(reg: &mut Regulator, probe: SeqId) -> f64 {
    let keys: Vec<_> = (0..KEYS).map(key).collect();
    let mut best = f64::MAX;
    for _ in 0..7 {
        let mut total = std::time::Duration::ZERO;
        let reps = 3_000;
        for _ in 0..reps {
            reg.admit(probe, &keys).unwrap();
            let t = Instant::now();
            let r = reg.release(probe).unwrap();
            total += t.elapsed();
            std::hint::black_box(r);
        }
        best = best.min(total.as_nanos() as f64 / f64::from(reps));
    }
    best
}

fn observe_ns(reg: &mut Regulator, probe: SeqId) -> f64 {
    let keys: Vec<_> = (0..KEYS).map(key).collect();
    reg.admit(probe, &keys).unwrap();
    let mut best = f64::MAX;
    for _ in 0..7 {
        let reps = 3_000u64;
        let t = Instant::now();
        for i in 0..reps {
            let r = reg
                .observe_engine(probe, keys[(i % 4) as usize], 4, (i % 5) as u32, dig(i))
                .unwrap();
            std::hint::black_box(r);
        }
        best = best.min(t.elapsed().as_nanos() as f64 / reps as f64);
    }
    reg.release(probe).unwrap();
    best
}

#[test]
fn release_does_not_scan_the_live_entries() {
    let mut small = filled(1_000);
    let mut large = filled(100_000);
    let a = release_ns(&mut small, SeqId(500));
    let b = release_ns(&mut large, SeqId(500));
    let ratio = b / a;
    println!("release: {a:.0} ns at n=1,000; {b:.0} ns at n=100,000; ratio {ratio:.2}");
    assert!(
        ratio < 12.0,
        "release at 100x the entries cost {ratio:.1}x: it looks linear, not logarithmic"
    );
}

#[test]
fn observe_does_not_scan_the_live_entries() {
    let mut small = filled(1_000);
    let mut large = filled(100_000);
    let a = observe_ns(&mut small, SeqId(500));
    let b = observe_ns(&mut large, SeqId(500));
    let ratio = b / a;
    println!("observe: {a:.0} ns at n=1,000; {b:.0} ns at n=100,000; ratio {ratio:.2}");
    assert!(
        ratio < 12.0,
        "observe at 100x the entries cost {ratio:.1}x: it looks linear, not logarithmic"
    );
}

/// The ordered-map operation alone, without the hashing of a receipt (which
/// is a fixed cost that would hide a scan at small sizes).
#[test]
fn the_operators_release_is_a_range_removal_not_a_scan() {
    use om_regulator::ir::regulator::{Bases, PolicyVersion, SpecState};
    use om_regulator::operator::PredictionOperator;

    let make = |n: u64| {
        let mut op = PredictionOperator::new(Bases::new(16, 4).unwrap(), PolicyVersion(1));
        for s in 0..n / u64::from(KEYS) {
            for k in 0..KEYS {
                op.set_state(SeqId(1_000 + s), key(k), SpecState::FRESH);
            }
        }
        assert_eq!(op.len() as u64, n);
        op
    };
    let time = |op: &mut PredictionOperator| {
        let probe = SeqId(500);
        let mut best = f64::MAX;
        for _ in 0..7 {
            let mut total = std::time::Duration::ZERO;
            let reps = 5_000;
            for _ in 0..reps {
                for k in 0..KEYS {
                    op.set_state(probe, key(k), SpecState::FRESH);
                }
                let t = Instant::now();
                let n = op.release(probe);
                total += t.elapsed();
                assert_eq!(n, usize::from(KEYS));
            }
            best = best.min(total.as_nanos() as f64 / f64::from(reps));
        }
        best
    };
    let mut small = make(1_000);
    let mut large = make(100_000);
    let a = time(&mut small);
    let b = time(&mut large);
    let ratio = b / a;
    println!("operator release: {a:.0} ns at n=1,000; {b:.0} ns at n=100,000; ratio {ratio:.2}");
    assert!(
        ratio < 12.0,
        "the operator's release at 100x the entries cost {ratio:.1}x: it looks linear"
    );
}
