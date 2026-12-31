//! Values that were once taken and worked on wrongly without a word, and are
//! now refused by name (crate audit TOR-2 to TOR-4).
//!
//! Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).

use om_torus::hold::Hold;
use om_torus::kernel::Kernel;
use om_torus::ledger::LedgerQ;
use om_torus::memory::{Fingerprint, PredictorVersion, Record};
use om_torus::recall_store::{Params, Store, CARD_PARAMS};
use om_torus::{clock, hold, kernel, ledger};

/// A leak rate under half a Q32.31 unit: `1 - rho` rounds to 1.
const UNDER: f64 = 1e-11;

fn record(amplitude: f64) -> Record {
    Record::new(Fingerprint([1; 32]), amplitude, PredictorVersion(1), 0).unwrap()
}

#[test]
fn a_leak_that_q32_31_can_not_hold_is_refused() {
    assert_eq!(
        Hold::new(UNDER, 1.0).unwrap_err(),
        hold::Refuse::LeakBelowUnit
    );
    assert_eq!(
        LedgerQ::new(UNDER, 0.0, 1.0, 1.0, 1.0).unwrap_err(),
        ledger::Refuse::LeakBelowUnit
    );
    let k = Kernel::new(2, 1e-3, UNDER).unwrap();
    assert_eq!(
        k.start_q().push(k, 1.0, 0.5, 1.0).unwrap_err(),
        kernel::Refuse::LeakBelowUnit
    );
    // No leak at all is still a leak rate, and so is one unit.
    assert!(Hold::new(0.0, 1.0).is_ok());
    assert!(Hold::new(1.0 / (1u64 << 31) as f64, 1.0).is_ok());
}

#[test]
fn a_clock_argument_outside_q32_31_is_refused() {
    let c = clock::Clock::new(0.5, 0.3, 0.1, 0.0).unwrap();
    for offset in [1e10, -1e10, 1e300] {
        assert_eq!(c.start_at_q(offset).unwrap_err(), clock::Refuse::Range);
    }
    let mut s = c.start_q();
    let before = s.clone();
    assert_eq!(s.advance(c, 1e11).unwrap_err(), clock::Refuse::Range);
    assert_eq!(s, before);
    for wide in [
        clock::Clock::new(0.5, 1e10, 0.1, 0.0).unwrap(),
        clock::Clock::new(0.5, 0.3, 1e10, 0.0).unwrap(),
    ] {
        assert_eq!(
            wide.start_q().advance(wide, 0.0).unwrap_err(),
            clock::Refuse::Range
        );
    }
}

#[test]
fn a_degree_above_the_greatest_is_refused() {
    for n in [33, 36, 40, 64, u32::MAX] {
        assert_eq!(kernel::coeffs(n).unwrap_err(), kernel::Refuse::Degree);
        assert_eq!(kernel::phi(n, 0.5).unwrap_err(), kernel::Refuse::Degree);
    }
    assert_eq!(kernel::coeffs(32).unwrap().len(), 33);
}

#[test]
fn a_read_that_would_take_too_many_steps_is_refused() {
    let slow = 2.0 / (1u64 << 31) as f64;
    let mut h = Hold::new(slow, 1e-9).unwrap();
    h.insert(record(2.0)).unwrap();
    let too_long = hold::Refuse::Gap { steps: 100_000_000 };
    let (f, v) = (Fingerprint([1; 32]), PredictorVersion(1));
    assert_eq!(h.query(f, v, 100_000_000).unwrap_err(), too_long);
    assert_eq!(h.recall(f, v, 100_000_000, 0.0).unwrap_err(), too_long);
    // A sweep at that step drops what no later read can answer.
    assert_eq!(h.sweep(100_000_000), 1);
    assert!(h.is_empty());
    // A long gap that ends early below the floor is read as before.
    let mut fast = Hold::new(0.5, 1.0).unwrap();
    fast.insert(record(2.0)).unwrap();
    assert_eq!(fast.query(f, v, u64::MAX).unwrap(), None);
}

#[test]
fn a_sweep_drops_what_fell_below_the_floor_and_nothing_else() {
    let mut h = Hold::new(0.5, 1.0).unwrap();
    let at = |name: u8, amplitude: f64, step: u64| {
        Record::new(
            Fingerprint([name; 32]),
            amplitude,
            PredictorVersion(1),
            step,
        )
        .unwrap()
    };
    h.insert(at(1, 2.0, 100)).unwrap();
    h.insert(at(2, 64.0, 100)).unwrap();
    // A step before a record was touched says nothing about it.
    assert_eq!(h.sweep(99), 0);
    assert_eq!(h.sweep(100), 0);
    // 2 halved twice is under 1; 64 halved twice is not.
    assert_eq!(h.sweep(102), 1);
    assert_eq!(h.len(), 1);
    // A record that is still held can not be put in again.
    assert_eq!(
        h.insert(at(2, 64.0, 103)).unwrap_err(),
        hold::Refuse::Duplicate
    );
    // One that has faded can.
    h.insert(at(2, 64.0, 200)).unwrap();
    assert_eq!(h.len(), 1);
}

#[test]
fn a_store_of_the_greatest_degree_is_built_and_read() {
    let params = Params {
        degree: kernel::MAX_DEGREE,
        ..CARD_PARAMS
    };
    let s = Store::build(params, &[vec![1, 2, 3, 4]]).unwrap();
    assert_eq!(Store::decode(&s.encode()).unwrap().digest(), s.digest());
}

#[test]
fn a_fingerprint_is_put_in_again_only_once_it_has_faded() {
    let at = |step: u64| Record::new(Fingerprint([1; 32]), 2.0, PredictorVersion(1), step).unwrap();
    let mut h = Hold::new(0.5, 1.0).unwrap();
    h.insert(at(10)).unwrap();
    assert_eq!(
        h.insert(at(9)).unwrap_err(),
        hold::Refuse::Step {
            now: 9,
            touched: 10
        }
    );
    // At the step it was touched, and at the floor itself, it is still held.
    assert_eq!(h.insert(at(10)).unwrap_err(), hold::Refuse::Duplicate);
    assert_eq!(h.insert(at(11)).unwrap_err(), hold::Refuse::Duplicate);
    h.insert(at(12)).unwrap();
    assert_eq!(h.len(), 1);
}
