//! Ports of the source's law tests, `sandbox/regulator/src/rt/predict/tests.rs`
//! (gates P-C1 to P-C4 and P-C6 of the source's design section 13.1). Every
//! assertion is the source's, unchanged; the line before each test names the
//! source test. What changed is setup only: state is built through the
//! checked constructors (`ConvState::new`, `SpecState::new`), whose fields are
//! private, and read through accessors; `observe_return_detail` returns a `Result`.
//! Expected values are the design's own anchors (section 5.3).
//!
//! Provenance: ported from the source's law tests,
//! `sandbox/regulator/src/rt/predict/tests.rs`
//! (Rust-TS-Tokio-Inference-Engine @ e2ef7dc524), intake record IR-C-REG-01
//! (ONE_MIND.md §4.6); the test file was first added in commit dd30d38
//! (2026-12-13), "Regulator intake I1: unchanged copy of the prediction
//! operator (Rust-TS-Tokio-Inference-Engine e2ef7dc524) src/rt/predict (10
//! files), schema/predict_receipt.fbs and the Elle parity fixture that
//! elle_parity.rs reads at compile time, with MANIFEST.sha256 (12 entries,
//! each hash compared with the object at the pinned commit). Not a workspace
//! member; builds nothing. Record IR-C-REG-01.".

use om_ir::q32::Q32_31;
use om_regulator::fixed::{kappa_q, status_q, z_q, CHARGED_Z_Q, STRAINED_Z_Q};
use om_regulator::ir::regulator::{ConvState, SpecState};
use om_regulator::law::*;
use om_regulator::observe::{observe_spec, AdapterSkip, MAX_DRAFTS};
use sha2::{Digest, Sha256};

fn conv(z: f64, step: u64, dev_scale: f64) -> ConvState {
    ConvState::new(z, step, dev_scale).unwrap()
}
fn spec(conv: ConvState, mu: Option<f64>) -> SpecState {
    SpecState::new(conv, mu).unwrap()
}

const RAIL_LO: f64 = -3.0;
const RAIL_HI: f64 = 1.145_898_033_750_315_5;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn run(mut z: f64, dir: Dir, n: usize) -> f64 {
    for _ in 0..n {
        z = step_asymmetric_z(z, dir, 1.0);
    }
    z
}

fn steps_until(mut z: f64, dir: Dir, target: Status) -> usize {
    let mut n = 0;
    while status_of(z) != target {
        z = step_asymmetric_z(z, dir, 1.0);
        n += 1;
        assert!(n < 1000, "never reached {target:?}");
    }
    n
}

/// splitmix64: deterministic, dependency-free test stream.
struct Mix(u64);
impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------- P-C1 constants ----------

// Source test `rt::predict::tests::p_c1_phi_bits_are_the_exact_golden_ratio`.
#[test]
fn p_c1_phi_bits_are_the_exact_golden_ratio() {
    assert_eq!(PHI.to_bits(), ((1.0 + 5f64.sqrt()) / 2.0).to_bits());
    assert_eq!(PHI.to_bits(), 0x3FF9_E377_9B97_F4A8);
    assert_eq!(ASYM_RHO.to_bits(), 0x3FB9_9999_9999_999A);
    assert_eq!(ASYM_Z_MAX.to_bits(), 0x4008_0000_0000_0000);
    assert_eq!(KAPPA_NEUTRAL.to_bits(), 0x3FE0_0000_0000_0000);
    assert_eq!(TRIM_MIN_FRACTION.to_bits(), 0x3FA9_9999_9999_999A);
    assert_eq!(CONVICTION_ATR_N, 22.0);
    assert_eq!(CONV_DEF, "asym_logodds_v1");
}

// Source test `rt::predict::tests::p_c1_canonical_constants_digest_is_frozen`.
#[test]
fn p_c1_canonical_constants_digest_is_frozen() {
    let canon = canonical_constants();
    assert!(canon.ends_with('\n') && !canon.contains('\r'));
    assert_eq!(hex(&Sha256::digest(canon.as_bytes())), CONSTANTS_DIGEST_HEX);
}

// ---------- P-C2 law anchors (design 5.3) ----------

// Source test `rt::predict::tests::p_c2_impulses_and_ratio`.
#[test]
fn p_c2_impulses_and_ratio() {
    let strain = step_asymmetric_z(0.0, Dir::Strain, 1.0);
    let recover = step_asymmetric_z(0.0, Dir::Recover, 1.0);
    assert_eq!(strain.to_bits(), (-0.300_000_000_000_000_04f64).to_bits());
    assert_eq!(recover.to_bits(), 0.114_589_803_375_031_55f64.to_bits());
    assert!(((-strain / recover) - PHI * PHI).abs() < 1e-15);
}

// Source test `rt::predict::tests::p_c2_rails_kappa_range_and_fraction_floor`.
#[test]
fn p_c2_rails_kappa_range_and_fraction_floor() {
    let strain = -step_asymmetric_z(0.0, Dir::Strain, 1.0);
    let recover = step_asymmetric_z(0.0, Dir::Recover, 1.0);
    assert!((-strain / ASYM_RHO - RAIL_LO).abs() < 1e-15);
    assert!((recover / ASYM_RHO - RAIL_HI).abs() < 1e-15);
    let (k_lo, k_hi) = (kappa_f64(RAIL_LO), kappa_f64(RAIL_HI));
    assert!((k_lo - 0.047_425_873_177_566_78).abs() < 1e-15);
    assert!((k_hi - 0.758_760_878_693_436_6).abs() < 1e-15);
    let floor = (k_lo / KAPPA_NEUTRAL).min(1.0);
    assert!((floor - 0.094_851_746_355_133_6).abs() < 1e-15);
}

// Source test `rt::predict::tests::p_c2_one_maximal_strain_from_neutral`.
#[test]
fn p_c2_one_maximal_strain_from_neutral() {
    let z = step_asymmetric_z(0.0, Dir::Strain, 1.0);
    assert_eq!(z.to_bits(), (-0.300_000_000_000_000_04f64).to_bits());
    let k = kappa_f64(z);
    assert!((k - 0.425_557).abs() < 1e-6, "kappa {k}");
    assert!(((k / KAPPA_NEUTRAL).min(1.0) - 0.851_115).abs() < 1e-6);
    assert_eq!(status_of(z), Status::Holding);
}

// Source test `rt::predict::tests::p_c2_step_counts_between_statuses`.
#[test]
fn p_c2_step_counts_between_statuses() {
    assert_eq!(steps_until(0.0, Dir::Strain, Status::Strained), 7);
    assert_eq!(steps_until(0.0, Dir::Recover, Status::Charged), 7);
    assert_eq!(steps_until(-2.9, Dir::Recover, Status::Holding), 5);
}

// Source test `rt::predict::tests::p_c2_five_thousand_maximal_steps`.
#[test]
fn p_c2_five_thousand_maximal_steps() {
    assert_eq!(
        run(0.0, Dir::Strain, 5000).to_bits(),
        (-2.999_999_999_999_997_3f64).to_bits()
    );
    assert_eq!(
        run(0.0, Dir::Recover, 5000).to_bits(),
        1.145_898_033_750_314f64.to_bits()
    );
}

// Source test `rt::predict::tests::p_c2_weight_and_z_sanitisation`.
#[test]
fn p_c2_weight_and_z_sanitisation() {
    let leak = step_asymmetric_z(1.0, Dir::Strain, 0.0);
    assert_eq!(leak, 0.9);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
        assert_eq!(
            step_asymmetric_z(1.0, Dir::Strain, bad).to_bits(),
            leak.to_bits(),
            "w={bad}"
        );
    }
    let full = step_asymmetric_z(1.0, Dir::Strain, 1.0);
    assert_eq!(
        step_asymmetric_z(1.0, Dir::Strain, 7.0).to_bits(),
        full.to_bits()
    );
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            step_asymmetric_z(bad, Dir::Recover, 1.0).to_bits(),
            step_asymmetric_z(0.0, Dir::Recover, 1.0).to_bits()
        );
    }
}

// ---------- P-C3 open interval ----------

// Source test `rt::predict::tests::p_c3_million_maximal_steps_stay_strictly_inside`.
#[test]
fn p_c3_million_maximal_steps_stay_strictly_inside() {
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    for _ in 0..1_000_000 {
        lo = step_asymmetric_z(lo, Dir::Strain, 1.0);
        hi = step_asymmetric_z(hi, Dir::Recover, 1.0);
        assert!(lo > RAIL_LO && hi < RAIL_HI);
    }
}

// Source test `rt::predict::tests::p_c3_seeded_mixed_million_never_leaves`.
#[test]
fn p_c3_seeded_mixed_million_never_leaves() {
    let mut rng = Mix(0x5EED_0FC0_4E5A);
    let mut z = 0.0f64;
    for _ in 0..1_000_000 {
        let dir = if rng.next() & 1 == 0 {
            Dir::Strain
        } else {
            Dir::Recover
        };
        z = step_asymmetric_z(z, dir, rng.unit());
        assert!(z > RAIL_LO && z < RAIL_HI, "left the interval: {z}");
    }
}

// ---------- P-C4 Q32.31 projection ----------

// Source test `rt::predict::tests::p_c4_threshold_constants_rederive`.
#[test]
fn p_c4_threshold_constants_rederive() {
    assert_eq!(z_q(STRAINED_Z), STRAINED_Z_Q);
    assert_eq!(z_q(CHARGED_Z), CHARGED_Z_Q);
    assert_eq!(kappa_q(Q32_31::ZERO), Q32_31::HALF);
}

// Source test `rt::predict::tests::p_c4_kappa_q_error_bound_and_status_agreement`.
#[test]
fn p_c4_kappa_q_error_bound_and_status_agreement() {
    const N: usize = 10_001;
    let (a, b) = (-3.0f64, 1.146f64);
    let bound = 2f64.powi(-28);
    let mut max_err = 0.0f64;
    let mut near_threshold = Vec::new();
    for i in 0..N {
        let z = a + (b - a) * (i as f64) / ((N - 1) as f64);
        let zq = z_q(z);
        let err = (kappa_q(zq).to_f64() - kappa_f64(z)).abs();
        max_err = max_err.max(err);
        if status_q(zq) != status_of(z) {
            let d = (zq.0 - STRAINED_Z_Q.0)
                .abs()
                .min((zq.0 - CHARGED_Z_Q.0).abs());
            assert!(d <= 1, "status disagreement away from a threshold at z={z}");
            near_threshold.push(z);
        }
    }
    println!(
        "P-C4: max |kappa_q - kappa_f64| = {max_err:e} (bound {bound:e}); \
              status disagreements within one Q step of a threshold: {near_threshold:?}"
    );
    assert!(max_err <= bound, "max error {max_err:e} exceeds 2^-28");
}

// ---------- P-C6 spec_accept_dev_v2 adapter (Amendment A1.1) ----------
// Expected values are written out from the formulas, not by calling the code under test.

fn s_unit() -> f64 {
    (ASYM_RHO * ASYM_Z_MAX) / PHI
}
fn strain_impulse() -> f64 {
    -(PHI * s_unit())
}
fn recover_impulse() -> f64 {
    s_unit() / PHI
}

// Source test `rt::predict::tests::p_c6_first_observation_sets_the_level_and_takes_no_step`.
#[test]
fn p_c6_first_observation_sets_the_level_and_takes_no_step() {
    let o = observe_spec(&SpecState::FRESH, 4, 4).unwrap();
    assert_eq!(o.q, 1.0);
    assert_eq!(o.e, None);
    assert_eq!(o.state, spec(ConvState::FRESH, Some(1.0)));
}

// Source test `rt::predict::tests::p_c6_first_deviation_seeds_the_scale_at_half_weight`.
#[test]
fn p_c6_first_deviation_seeds_the_scale_at_half_weight() {
    let st = spec(ConvState::FRESH, Some(1.0));
    let o = observe_spec(&st, 4, 2).unwrap();
    let e = 0.5 - 1.0;
    assert_eq!(o.e, Some(e));
    // scale_prev = |e| = 0.5, so w = 0.5 / (2 * 0.5) = 0.5; adverse (e < 0) is a strain.
    let z = (1.0 - ASYM_RHO) * 0.0 + 0.5 * strain_impulse();
    assert_eq!(o.state.conv().z().to_bits(), z.to_bits());
    assert_eq!(o.state.conv().step(), 1);
    assert_eq!(
        o.state.conv().dev_scale().to_bits(),
        (0.5f64 + (0.5 - 0.5) / 22.0).to_bits()
    );
    assert_eq!(
        o.state.mu().unwrap().to_bits(),
        (1.0f64 + (0.5 - 1.0) / 22.0).to_bits()
    );
}

// Source test `rt::predict::tests::p_c6_zero_error_is_a_leak_only_recover_step`.
#[test]
fn p_c6_zero_error_is_a_leak_only_recover_step() {
    let st = spec(conv(-1.2, 5, 0.4), Some(0.5));
    let o = observe_spec(&st, 8, 4).unwrap();
    assert_eq!(o.e, Some(0.0));
    assert_eq!(
        o.state.conv().z().to_bits(),
        ((1.0 - ASYM_RHO) * -1.2 + 0.0 * recover_impulse()).to_bits()
    );
    assert_eq!(
        o.state.conv().dev_scale().to_bits(),
        (0.4f64 + (0.0 - 0.4) / 22.0).to_bits()
    );
    assert_eq!(o.state.mu(), Some(0.5));
}

// Source test `rt::predict::tests::p_c6_all_rejected_and_all_accepted`.
#[test]
fn p_c6_all_rejected_and_all_accepted() {
    let st = spec(conv(0.3, 3, 0.1), Some(0.6));
    // A = 0: e = -0.6, w = min(1, 0.6 / 0.2) = 1, full strain.
    let lo = observe_spec(&st, 5, 0).unwrap();
    assert_eq!(lo.q, 0.0);
    assert_eq!(
        lo.state.conv().z().to_bits(),
        ((1.0 - ASYM_RHO) * 0.3 + 1.0 * strain_impulse()).to_bits()
    );
    // A = D: e = 1 - 0.6 = 0.4 (rounded), w = min(1, 0.4 / 0.2) = 1, full recovery.
    let hi = observe_spec(&st, 5, 5).unwrap();
    assert_eq!(hi.q, 1.0);
    assert_eq!(
        hi.state.conv().z().to_bits(),
        ((1.0 - ASYM_RHO) * 0.3 + 1.0 * recover_impulse()).to_bits()
    );
}

// Source test `rt::predict::tests::p_c6_zero_first_deviation_waits_for_a_nonzero_one`.
#[test]
fn p_c6_zero_first_deviation_waits_for_a_nonzero_one() {
    let st = spec(ConvState::FRESH, Some(0.5));
    let a = observe_spec(&st, 4, 2).unwrap(); // e = 0 at step 0: w = 0, scale stays 0
    assert_eq!(
        (
            a.state.conv().z(),
            a.state.conv().step(),
            a.state.conv().dev_scale()
        ),
        (0.0, 1, 0.0)
    );
    let b = observe_spec(&a.state, 4, 1).unwrap(); // e = 0.25 - 0.5 = -0.25: seeds, w = 0.5
    assert_eq!(
        b.state.conv().z().to_bits(),
        ((1.0 - ASYM_RHO) * 0.0 + 0.5 * strain_impulse()).to_bits()
    );
    assert_eq!(
        b.state.conv().dev_scale().to_bits(),
        (0.25f64 + (0.25 - 0.25) / 22.0).to_bits()
    );
}

// Source test `rt::predict::tests::p_c6_skips_leave_no_observation`.
#[test]
fn p_c6_skips_leave_no_observation() {
    let st = spec(conv(-0.7, 2, 0.2), Some(0.4));
    assert_eq!(observe_spec(&st, 0, 0), Err(AdapterSkip::NoDrafts));
    assert_eq!(observe_spec(&st, 3, 4), Err(AdapterSkip::InvalidCounts));
    assert_eq!(
        observe_spec(&st, MAX_DRAFTS + 1, 1),
        Err(AdapterSkip::InvalidCounts)
    );
    assert!(observe_spec(&st, MAX_DRAFTS, MAX_DRAFTS).is_ok());
}

// Source test `rt::predict::tests::p_c6_any_valid_count_stream_stays_inside_the_rails`.
#[test]
fn p_c6_any_valid_count_stream_stays_inside_the_rails() {
    let mut rng = Mix(0xADA_97E2);
    let mut st = SpecState::FRESH;
    for _ in 0..200_000 {
        let d = 1 + (rng.next() % u64::from(MAX_DRAFTS)) as u32;
        let a = (rng.next() % (u64::from(d) + 1)) as u32;
        st = observe_spec(&st, d, a).unwrap().state;
        assert!(
            st.conv().z() > RAIL_LO && st.conv().z() < RAIL_HI,
            "left the interval: {}",
            st.conv().z()
        );
        assert!(st.conv().dev_scale().is_finite() && st.conv().dev_scale() >= 0.0);
    }
}

// Source test `rt::predict::tests::p_c6_step_zero_always_seeds_from_the_first_move`.
#[test]
fn p_c6_step_zero_always_seeds_from_the_first_move() {
    // Elle seeds on `step === 0 || atr === 0`: a state at step 0 with a stale non-zero scale (for
    // example a restored row) must still seed from the move itself, giving w = 0.5.
    let st = conv(0.0, 0, 0.3);
    let (o, _) = om_regulator::observe::observe_return_detail(&st, -0.1, true).unwrap();
    assert_eq!(
        o.z().to_bits(),
        ((1.0 - ASYM_RHO) * 0.0 + 0.5 * strain_impulse()).to_bits()
    );
    assert_eq!(
        o.dev_scale().to_bits(),
        (0.1f64 + (0.1 - 0.1) / 22.0).to_bits()
    );
    assert_eq!(o.step(), 1);
}
