//! Gates P-C5 (laws L1, L2, L3, L9, L12, L14) and P-C7 (determinism, receipts), design 13.1.

use super::fixed::{kappa_q, z_q};
use super::law::{step_asymmetric_z, Dir, Status};
use super::operator::*;
use super::receipts::*;
use crate::cordic::q32_31::Q32_31;

const PV: PolicyVersion = PolicyVersion(7);

fn op(l: u32, lanes: u32) -> PredictionOperator {
    PredictionOperator::new(Bases { l_base: l, lanes_base: lanes }, PV).unwrap()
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
        let a = if d == 0 { 0 } else { (self.next() % (u64::from(d) + 1)) as u32 };
        (d, a)
    }
}

// ---------- P-C5 ----------

#[test]
fn p_c5_bases_are_validated() {
    assert_eq!(PredictionOperator::new(Bases { l_base: 0, lanes_base: 2 }, PV).err(), Some(BasesError::LBaseOutOfRange(0)));
    assert_eq!(PredictionOperator::new(Bases { l_base: 17, lanes_base: 2 }, PV).err(), Some(BasesError::LBaseOutOfRange(17)));
    assert!(PredictionOperator::new(Bases { l_base: 16, lanes_base: 0 }, PV).is_ok());
}

#[test]
fn p_c5_l1_l2_caps_stay_in_one_to_base_over_the_whole_kappa_range() {
    for l_base in 1..=16u32 {
        for lanes_base in 0..=8u32 {
            let bases = Bases { l_base, lanes_base };
            for i in 0..=2000 {
                let z = -3.0 + 4.146 * f64::from(i) / 2000.0;
                let kq = kappa_q(z_q(z));
                let (l, ln) = caps_for(bases, kq);
                assert!((1..=l_base).contains(&l), "L1/L2 l_cap {l} base {l_base} z {z}");
                if lanes_base == 0 {
                    assert_eq!(ln, 0);
                } else {
                    assert!((1..=lanes_base).contains(&ln), "L1/L2 lanes {ln} base {lanes_base}");
                }
                if kq.0 >= Q32_31::HALF.0 {
                    assert_eq!((l, ln), (l_base, lanes_base), "kappa >= 1/2 must leave the bases");
                }
            }
        }
    }
    // At the kappa floor a base of 16 is cut to 1 (8.1), never to 0.
    assert_eq!(caps_for(Bases { l_base: 16, lanes_base: 4 }, kappa_q(z_q(-2.999_999))), (1, 1));
}

#[test]
fn p_c5_l3_one_observation_from_neutral_cuts_at_most_ceil_0_149_base() {
    let z1 = step_asymmetric_z(0.0, Dir::Strain, 1.0); // worst single observation
    let kq = kappa_q(z_q(z1));
    for base in 1..=64u32 {
        let (l, _) = caps_for(Bases { l_base: base.min(16), lanes_base: base }, kq);
        let (_, ln) = caps_for(Bases { l_base: 1, lanes_base: base }, kq);
        let max_cut = (0.149 * f64::from(base)).ceil() as u32;
        assert!(base - ln <= max_cut, "lanes base {base}: cut {}", base - ln);
        let lb = base.min(16);
        assert!(lb - l <= (0.149 * f64::from(lb)).ceil() as u32, "l base {lb}: cut {}", lb - l);
    }
}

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
            let r = o.observe(1, key, d, a).unwrap();
            since_nonneg = if r.z >= 0.0 { 0 } else { since_nonneg + 1 };
            let strained = r.status == Status::Strained;
            if strained && !was_strained {
                arrivals += 1;
                assert!(since_nonneg >= 7, "Strained {since_nonneg} observations after z >= 0 (seed {seed})");
            }
            was_strained = strained;
        }
    }
    println!("P-C5/L3: {arrivals} arrivals at Strained, all >= 7 observations after z >= 0");
    assert!(arrivals > 0, "the adversarial streams must actually reach Strained");
}

#[test]
fn p_c5_r3_a_uniformly_failing_proposer_reads_neutral_not_strained() {
    // Design risk R3: kappa measures deterioration relative to the proposer's own history. After
    // the first miss seeds the scale at w = 0.5, the error shrinks with the level, so w stays
    // <= 0.5 and z never passes -1.5. G0's level estimate handles a uniformly bad proposer.
    let mut o = op(16, 4);
    let key = pooled_key();
    o.observe(1, key, 8, 8).unwrap();
    let mut min_z = 0.0f64;
    for _ in 0..1_000 {
        let r = o.observe(1, key, 8, 0).unwrap();
        min_z = min_z.min(r.z);
        assert_ne!(r.status, Status::Strained);
    }
    println!("P-C5/R3: constant rejection, min z = {min_z}");
    assert!(min_z >= -1.5);
}

#[test]
fn p_c5_l9_caps_come_only_from_the_q32_31_projection() {
    let mut o = op(12, 3);
    let mut rng = Mix(0x1A9);
    let key = pooled_key();
    for _ in 0..5_000 {
        let (d, a) = rng.counts();
        if let Ok(r) = o.observe(3, key, d, a) {
            assert_eq!(r.z_q, z_q(r.z));
            assert_eq!(r.kappa_q, kappa_q(r.z_q));
            assert_eq!((r.l_cap, r.lanes_cap), caps_for(o.bases(), r.kappa_q));
            assert_eq!((r.l_cap, r.lanes_cap), o.caps(3, key));
        }
    }
}

#[test]
fn p_c5_l12_source_labels_do_not_matter_under_the_pooled_key() {
    // Two proposer families feed one pooled key. Swapping which family produced which counts
    // (labels only) must give identical readings: the operator never sees the label.
    let mut rng = Mix(0xF00D);
    let stream: Vec<(u8, u32, u32)> = (0..3_000).map(|_| {
        let (d, a) = rng.counts();
        ((rng.next() & 1) as u8, d, a)
    }).collect();
    let run = |swap: bool| {
        let mut o = op(10, 2);
        stream.iter().map(|&(label, d, a)| {
            let _family = if swap { 1 - label } else { label };
            o.observe(9, pooled_key(), d, a)
        }).collect::<Vec<_>>()
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn p_c5_l14_absent_or_released_state_is_neutral() {
    let mut o = op(8, 4);
    let key = pooled_key();
    assert_eq!(o.caps(1, key), (8, 4));
    o.admit(1);
    o.observe(1, key, 8, 8).unwrap();
    for _ in 0..12 {
        o.observe(1, key, 8, 0).unwrap();
    }
    assert!(o.caps(1, key).0 < 8, "strain should cut the cap");
    assert_eq!(o.caps(2, key), (8, 4), "other sequences are untouched");
    o.release(1);
    assert_eq!(o.caps(1, key), (8, 4));
    o.observe(1, key, 8, 0).unwrap(); // first observation again: level only
    assert_eq!(o.caps(1, key), (8, 4));
    o.admit(1);
    assert_eq!(o.caps(1, key), (8, 4), "admit starts fresh");
}

#[test]
fn p_c5_skips_never_change_state() {
    let key = pooled_key();
    let mut a = op(16, 4);
    let mut b = op(16, 4);
    let mut rng = Mix(0x5C1F);
    for _ in 0..2_000 {
        let (d, acc) = rng.counts();
        let ra = a.observe(5, key, d, acc);
        // b sees every skip-producing input twice and a caller-side skip each step.
        let _ = b.skip(5, key, NoObservation::Cancelled);
        let _ = b.observe(5, key, 0, 0);
        let _ = b.observe(5, key, 3, 4);
        let rb = b.observe(5, key, d, acc);
        assert_eq!(ra, rb);
    }
    assert_eq!(a.observe(5, key, 3, 4), Err(NoObservation::EngineError));
    assert_eq!(a.observe(5, key, 17, 1), Err(NoObservation::EngineError));
    assert_eq!(a.observe(5, key, 0, 0), Err(NoObservation::NoDrafts));
}

// ---------- P-C7 ----------

fn ctx(i: u64) -> ReceiptContext {
    let mut sr = [0u8; 32];
    sr[..8].copy_from_slice(&i.to_le_bytes());
    ReceiptContext { step_plan_id: 1000 + i, step_receipt: sr, operator_ns: 250 + (i % 7) }
}

fn receipt_stream(seed: u64) -> Vec<(Vec<u8>, [u8; 32])> {
    let mut o = op(16, 4);
    let mut rng = Mix(seed);
    let keys = [pooled_key(), [7u8; 32]];
    let mut out = Vec::new();
    for i in 0..4_000u64 {
        let (d, a) = rng.counts();
        let seq = 1 + (rng.next() % 3);
        let key = keys[(rng.next() & 1) as usize];
        let outcome = if rng.next().is_multiple_of(50) {
            Outcome::Skipped(o.skip(seq, key, NoObservation::RollbackFailure))
        } else {
            o.observe_outcome(seq, key, d, a)
        };
        let bytes = encode(&receipt_of(&outcome, &ctx(i)));
        let digest = receipt_digest(&bytes);
        out.push((bytes, digest));
        if rng.next().is_multiple_of(500) {
            o.release(seq);
        }
    }
    out
}

#[test]
fn p_c7_same_input_stream_gives_identical_receipts() {
    let a = receipt_stream(0xD37E);
    let b = receipt_stream(0xD37E);
    assert_eq!(a, b);
    assert_ne!(a, receipt_stream(0xD37F), "a different stream must differ");
}

#[test]
fn p_c7_receipts_round_trip_every_field() {
    let mut o = op(16, 4);
    let key = pooled_key();
    let first = o.observe_outcome(1, key, 8, 6);
    let step = o.observe_outcome(1, key, 8, 1);
    let skip = o.observe_outcome(1, key, 0, 0);
    for (i, outcome) in [first, step, skip].iter().enumerate() {
        let r = receipt_of(outcome, &ctx(i as u64));
        let bytes = encode(&r);
        assert!(flatbuffers::buffer_has_identifier(&bytes, RECEIPT_FILE_ID, false));
        assert_eq!(decode(&bytes).unwrap(), r, "record {i}");
    }
    let r = receipt_of(&o.observe_outcome(1, key, 8, 0), &ctx(9));
    assert!(r.observed && !r.first_observation && r.dir == 1 && r.w > 0.0);
    assert_eq!((r.conv_def.as_str(), r.obs_def.as_str(), r.op_def.as_str()), ("asym_logodds_v1", "spec_accept_dev_v2", "pred_op_v2"));
    let s = receipt_of(&o.observe_outcome(1, key, 0, 0), &ctx(10));
    assert!(!s.observed && s.skip_reason == skip_code(NoObservation::NoDrafts) && s.status == 0);
}

#[test]
fn p_c7_log_reads_back_and_fails_closed_on_corruption() {
    let stream = receipt_stream(0x106);
    let mut log = Vec::new();
    for (bytes, digest) in &stream {
        assert_eq!(&append_record(&mut log, bytes).unwrap(), digest);
    }
    let back = read_records(&log).unwrap();
    assert_eq!(back.len(), stream.len());
    for ((r, d), (bytes, digest)) in back.iter().zip(&stream) {
        assert_eq!(d, digest);
        assert_eq!(&encode(r), bytes, "decode then encode must reproduce the canonical bytes");
    }
    let mut flipped = log.clone();
    flipped[4 + 40] ^= 0x01;
    assert!(read_records(&flipped).is_err());
    assert!(read_records(&log[..log.len() - 1]).is_err());
    assert!(decode(b"not a flatbuffer at all").is_err());
}

#[test]
fn p_c5_l9_caps_use_the_integer_kappa_even_where_f64_would_round_differently() {
    // Find z values where the f64 kappa (quantised) and the Q32.31 kappa give different caps.
    // They differ by about 2 raw units at most, so this only happens next to a cap boundary;
    // search just around kappa = n / (2 * base). The operator must follow the Q32.31 value.
    use super::law::kappa_f64;
    use super::observe::{ConvState, SpecState};
    let mut found = 0;
    for base in [5u32, 7, 11, 16] {
        let bases = Bases { l_base: base, lanes_base: base };
        let mut o = PredictionOperator::new(bases, PV).unwrap();
        for n in 1..base {
            let target = f64::from(n) / (2.0 * f64::from(base));
            let z0 = (target / (1.0 - target)).ln();
            for k in -2000i32..=2000 {
                let z = z0 + f64::from(k) * 1e-11;
                let by_int = caps_for(bases, kappa_q(z_q(z)));
                let by_f64 = caps_for(bases, Q32_31::from_f64(kappa_f64(z)));
                if by_int != by_f64 {
                    o.set_state_for_test(1, pooled_key(), SpecState {
                        conv: ConvState { z, step: 3, dev_scale: 0.1 },
                        mu: Some(0.5),
                    });
                    assert_eq!(o.caps(1, pooled_key()), by_int, "L9 at z = {z}, base {base}");
                    found += 1;
                }
            }
        }
    }
    println!("P-C5/L9: {found} z values where f64 kappa would change the cap; all followed Q32.31");
    assert!(found > 0, "the search must find boundary cases, or this test proves nothing");
}

/// Encoding anchor: a fixed receipt's canonical bytes must never drift. A change here is a new
/// RECEIPT_VERSION and schema revision, never a silent edit of this constant.
const GOLDEN_RECEIPT_SHA256: &str = "0586f31e8e6c75fa967f36261692d29835d224f6550dfd5d5c4d3a476db14d68";

#[test]
fn p_c7_golden_receipt_encoding_is_stable() {
    let mut o = op(16, 4);
    let key = pooled_key();
    o.observe(42, key, 16, 16).unwrap();
    let outcome = o.observe_outcome(42, key, 16, 3);
    let bytes = encode(&receipt_of(&outcome, &ctx(77)));
    let hex: String = receipt_digest(&bytes).iter().map(|b| format!("{b:02x}")).collect();
    println!("P-C7 golden receipt: {} bytes, sha256 {hex}", bytes.len());
    assert_eq!(hex, GOLDEN_RECEIPT_SHA256);
}
