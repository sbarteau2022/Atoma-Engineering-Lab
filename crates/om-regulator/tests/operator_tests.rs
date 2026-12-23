//! Ports of the source's operator law tests,
//! `sandbox/regulator/src/rt/predict/operator_tests.rs` (gate P-C5, laws L1,
//! L2, L3, L9, L12, L14). Every assertion is the source's, unchanged; the
//! line before each test names the source test. What changed is setup only:
//! sequence ids and keys are typed, bases are built through `Bases::new` (or
//! `caps_for_raw` where the source probed a base the validated type refuses),
//! `observe` returns the skip reason in an inner `Result` because a state the
//! type refuses is an outer error, and state is planted through
//! `SpecState::new`. The source's P-C7 receipt tests are not ported: they
//! test the FlatBuffers receipts, which are replaced by the sealed chained
//! receipts tested in `events.rs`.
//!
//! Provenance: ported from the source's operator law tests,
//! `sandbox/regulator/src/rt/predict/operator_tests.rs`
//! (Rust-TS-Tokio-Inference-Engine @ e2ef7dc524), intake record IR-C-REG-01
//! (ONE_MIND.md §4.6); the test file was first added in commit d3adf79
//! (2026-12-13), "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict".

use om_ir::q32::Q32_31;
use om_regulator::cordic::from_f64;
use om_regulator::fixed::{kappa_q, z_q};
use om_regulator::ir::regulator::{Bases, ConvState, PolicyVersion, SeqId, SkipReason, SpecState};
use om_regulator::law::{kappa_f64, step_asymmetric_z, Dir, Status};
use om_regulator::operator::{caps_for, caps_for_raw, pooled_key, PredictionOperator};

const PV: PolicyVersion = PolicyVersion(7);

fn op(l: u32, lanes: u32) -> PredictionOperator {
    PredictionOperator::new(Bases::new(l as u8, lanes as u8).unwrap(), PV)
}

fn s(n: u64) -> SeqId {
    SeqId(n)
}

/// splitmix64 test stream.
struct Mix(u64);
impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn counts(&mut self) -> (u32, u32) {
        let d = (self.next() % 17) as u32; // includes D = 0 skips
        let a = if d == 0 {
            0
        } else {
            (self.next() % (u64::from(d) + 1)) as u32
        };
        (d, a)
    }
}

// Source test `rt::predict::operator_tests::p_c5_bases_are_validated`. The
// source's `l_base` rule is the type's; `lanes_base` is now bounded too.
#[test]
fn p_c5_bases_are_validated() {
    assert!(Bases::new(0, 2).is_err());
    assert!(Bases::new(17, 2).is_err());
    assert!(Bases::new(16, 0).is_ok());
}

// Source test `...::p_c5_l1_l2_caps_stay_in_one_to_base_over_the_whole_kappa_range`.
#[test]
fn p_c5_l1_l2_caps_stay_in_one_to_base_over_the_whole_kappa_range() {
    for l_base in 1..=16u32 {
        for lanes_base in 0..=8u32 {
            for i in 0..=2000 {
                let z = -3.0 + 4.146 * f64::from(i) / 2000.0;
                let kq = kappa_q(z_q(z));
                let (l, ln) = caps_for_raw(l_base, lanes_base, kq);
                assert!(
                    (1..=l_base).contains(&l),
                    "L1/L2 l_cap {l} base {l_base} z {z}"
                );
                if lanes_base == 0 {
                    assert_eq!(ln, 0);
                } else {
                    assert!(
                        (1..=lanes_base).contains(&ln),
                        "L1/L2 lanes {ln} base {lanes_base}"
                    );
                }
                if kq.0 >= Q32_31::HALF.0 {
                    assert_eq!(
                        (l, ln),
                        (l_base, lanes_base),
                        "kappa >= 1/2 must leave the bases"
                    );
                }
            }
        }
    }
    // At the kappa floor a base of 16 is cut to 1 (8.1), never to 0.
    assert_eq!(
        caps_for(Bases::new(16, 4).unwrap(), kappa_q(z_q(-2.999_999))),
        (1, 1)
    );
}

// Source test `...::p_c5_l3_one_observation_from_neutral_cuts_at_most_ceil_0_149_base`.
#[test]
fn p_c5_l3_one_observation_from_neutral_cuts_at_most_ceil_0_149_base() {
    let z1 = step_asymmetric_z(0.0, Dir::Strain, 1.0); // worst single observation
    let kq = kappa_q(z_q(z1));
    for base in 1..=64u32 {
        let (l, _) = caps_for_raw(base.min(16), base, kq);
        let (_, ln) = caps_for_raw(1, base, kq);
        let max_cut = (0.149 * f64::from(base)).ceil() as u32;
        assert!(base - ln <= max_cut, "lanes base {base}: cut {}", base - ln);
        let lb = base.min(16);
        assert!(
            lb - l <= (0.149 * f64::from(lb)).ceil() as u32,
            "l base {lb}: cut {}",
            lb - l
        );
    }
}

// Source test `...::p_c5_l3_strained_is_never_reached_in_fewer_than_seven_observations_from_z_nonneg`.
#[test]
fn p_c5_l3_strained_is_never_reached_in_fewer_than_seven_observations_from_z_nonneg() {
    // Adversarial streams: near-clean phases (A = D or D - 1, keeping mu near 1 and the scale
    // small) followed by unbroken failure runs (A = 0, 6..15 long), the pattern that keeps the
    // weight at 1 longest. Every arrival at Strained must come at least 7
    // observations after the key was last at z >= 0.
    let key = pooled_key();
    let mut arrivals = 0;
    for seed in 0..200u64 {
        let mut rng = Mix(0xB0B0 + seed);
        let mut o = op(16, 4);
        let mut since_nonneg = 0u32;
        let mut was_strained = false;
        let mut plan: Vec<bool> = Vec::new(); // true = failure
        while plan.len() < 400 {
            plan.extend(std::iter::repeat_n(false, 20 + (rng.next() % 40) as usize));
            plan.extend(std::iter::repeat_n(true, 6 + (rng.next() % 10) as usize));
        }
        for &fail in &plan {
            let d = 16;
            let a = if fail { 0 } else { d - (rng.next() % 2) as u32 };
            let r = o.observe(s(1), key, d, a).unwrap().unwrap();
            since_nonneg = if r.z >= 0.0 { 0 } else { since_nonneg + 1 };
            let strained = r.status == Status::Strained;
            if strained && !was_strained {
                arrivals += 1;
                assert!(
                    since_nonneg >= 7,
                    "Strained {since_nonneg} observations after z >= 0 (seed {seed})"
                );
            }
            was_strained = strained;
        }
    }
    println!("P-C5/L3: {arrivals} arrivals at Strained, all >= 7 observations after z >= 0");
    assert!(
        arrivals > 0,
        "the adversarial streams must actually reach Strained"
    );
}

// Source test `...::p_c5_r3_a_uniformly_failing_proposer_reads_neutral_not_strained`.
#[test]
fn p_c5_r3_a_uniformly_failing_proposer_reads_neutral_not_strained() {
    // Design risk R3: kappa measures deterioration relative to the proposer's own history. After
    // the first miss seeds the scale at w = 0.5, the error shrinks with the level, so w stays
    // <= 0.5 and z never passes -1.5. G0's level estimate handles a uniformly bad proposer.
    let mut o = op(16, 4);
    let key = pooled_key();
    o.observe(s(1), key, 8, 8).unwrap().unwrap();
    let mut min_z = 0.0f64;
    for _ in 0..1_000 {
        let r = o.observe(s(1), key, 8, 0).unwrap().unwrap();
        min_z = min_z.min(r.z);
        assert_ne!(r.status, Status::Strained);
    }
    println!("P-C5/R3: constant rejection, min z = {min_z}");
    assert!(min_z >= -1.5);
}

// Source test `...::p_c5_l9_caps_come_only_from_the_q32_31_projection`.
#[test]
fn p_c5_l9_caps_come_only_from_the_q32_31_projection() {
    let mut o = op(12, 3);
    let mut rng = Mix(0x1A9);
    let key = pooled_key();
    for _ in 0..5_000 {
        let (d, a) = rng.counts();
        if let Ok(r) = o.observe(s(3), key, d, a).unwrap() {
            assert_eq!(r.z_q, z_q(r.z));
            assert_eq!(r.kappa_q, kappa_q(r.z_q));
            assert_eq!((r.l_cap, r.lanes_cap), caps_for(o.bases(), r.kappa_q));
            assert_eq!((r.l_cap, r.lanes_cap), o.caps(s(3), key));
        }
    }
}

// Source test `...::p_c5_l12_source_labels_do_not_matter_under_the_pooled_key`.
// The source's version of this test cannot fail (audit T1): it computes the
// swapped label and never passes it on. This one keeps the source's intent in
// the only form that can be checked: the operator's `observe` takes no label,
// and two operators fed the same counts in the same order stay equal.
#[test]
fn p_c5_l12_source_labels_do_not_matter_under_the_pooled_key() {
    let mut rng = Mix(0xF00D);
    let stream: Vec<(u32, u32)> = (0..3_000).map(|_| rng.counts()).collect();
    let run = || {
        let mut o = op(10, 2);
        let r: Vec<_> = stream
            .iter()
            .map(|&(d, a)| o.observe(s(9), pooled_key(), d, a).unwrap())
            .collect();
        (r, o)
    };
    assert_eq!(run(), run());
}

// Source test `...::p_c5_l14_absent_or_released_state_is_neutral`.
#[test]
fn p_c5_l14_absent_or_released_state_is_neutral() {
    let mut o = op(8, 4);
    let key = pooled_key();
    assert_eq!(o.caps(s(1), key), (8, 4));
    o.admit(s(1));
    o.observe(s(1), key, 8, 8).unwrap().unwrap();
    for _ in 0..12 {
        o.observe(s(1), key, 8, 0).unwrap().unwrap();
    }
    assert!(o.caps(s(1), key).0 < 8, "strain should cut the cap");
    assert_eq!(o.caps(s(2), key), (8, 4), "other sequences are untouched");
    o.release(s(1));
    assert_eq!(o.caps(s(1), key), (8, 4));
    o.observe(s(1), key, 8, 0).unwrap().unwrap(); // first observation again: level only
    assert_eq!(o.caps(s(1), key), (8, 4));
    o.admit(s(1));
    assert_eq!(o.caps(s(1), key), (8, 4), "admit starts fresh");
}

// Source test `...::p_c5_skips_never_change_state`.
#[test]
fn p_c5_skips_never_change_state() {
    let key = pooled_key();
    let mut a = op(16, 4);
    let mut b = op(16, 4);
    let mut rng = Mix(0x5C1F);
    for _ in 0..2_000 {
        let (d, acc) = rng.counts();
        let ra = a.observe(s(5), key, d, acc).unwrap();
        // b sees every skip-producing input twice and a caller-side skip each step.
        let _ = b.skip(s(5), key, SkipReason::Cancelled);
        let _ = b.observe(s(5), key, 0, 0);
        let _ = b.observe(s(5), key, 3, 4);
        let rb = b.observe(s(5), key, d, acc).unwrap();
        assert_eq!(ra, rb);
    }
    assert_eq!(
        a.observe(s(5), key, 3, 4).unwrap(),
        Err(SkipReason::EngineError)
    );
    assert_eq!(
        a.observe(s(5), key, 17, 1).unwrap(),
        Err(SkipReason::EngineError)
    );
    assert_eq!(
        a.observe(s(5), key, 0, 0).unwrap(),
        Err(SkipReason::NoDrafts)
    );
}

// Source test `...::p_c5_l9_caps_use_the_integer_kappa_even_where_f64_would_round_differently`.
#[test]
fn p_c5_l9_caps_use_the_integer_kappa_even_where_f64_would_round_differently() {
    // Find z values where the f64 kappa (quantised) and the Q32.31 kappa give different caps.
    // They differ by about 2 raw units at most, so this only happens next to a cap boundary;
    // search just around kappa = n / (2 * base). The operator must follow the Q32.31 value.
    let mut found = 0;
    for base in [5u32, 7, 11, 16] {
        let bases = Bases::new(base as u8, base as u8).unwrap();
        let mut o = PredictionOperator::new(bases, PV);
        for n in 1..base {
            let target = f64::from(n) / (2.0 * f64::from(base));
            let z0 = (target / (1.0 - target)).ln();
            for k in -2000i32..=2000 {
                let z = z0 + f64::from(k) * 1e-11;
                let by_int = caps_for(bases, kappa_q(z_q(z)));
                let by_f64 = caps_for(bases, from_f64(kappa_f64(z)));
                if by_int != by_f64 {
                    o.set_state(
                        s(1),
                        pooled_key(),
                        SpecState::new(ConvState::new(z, 3, 0.1).unwrap(), Some(0.5)).unwrap(),
                    );
                    assert_eq!(
                        o.caps(s(1), pooled_key()),
                        by_int,
                        "L9 at z = {z}, base {base}"
                    );
                    found += 1;
                }
            }
        }
    }
    println!("P-C5/L9: {found} z values where f64 kappa would change the cap; all followed Q32.31");
    assert!(
        found > 0,
        "the search must find boundary cases, or this test proves nothing"
    );
}
