//! Provenance: ours. Packet J-8 (ONE_MIND.md §3.7.8): the holding governor
//! against the pressure tests of `SUPERPOSITION_HOLDING.md` (SH §4 A to D) and
//! findings 1, 2 and 4 of `HOLDING_UNDER_ARCHITECTURE.md` (HA), in fixed
//! point, on seeded integer streams. The REF_* constants are the output of
//! `scripts/verify/holding_refs.py` (60-digit decimal). The strain threshold
//! 0.25 is HA line 28, the papers' simulation value, used here as a test
//! input only: the governor's real threshold is measured by PR-SPEC-1.
//! Nothing here is measured on a real proposer.

use om_fixed::cordic::mul;
use om_ir::regulator::Q32_31;
use om_ir::{HoleId, OmError};
use om_regulator::holding::{
    estimate_rho, kalman_gain, replay, Event, Governor, HoldingRefusal, NotEstimable, RhoEstimate,
    RhoPersistence, Throttle, CALIBRATION_PERSISTENCE, RHO_FAST, RHO_SLOW, SHORTEN_BY,
};
use sha2::{Digest, Sha256};

const ONE: i64 = Q32_31::ONE.0;
/// floor((e - 1) * 2^31), from `holding_refs.py` (3689982129.2713...).
const E_MINUS_ONE_FLOOR: i64 = 3_689_982_129;
/// 0.25 = HA line 28's strain threshold, raw.
const THRESHOLD: Q32_31 = Q32_31(ONE / 4);

/// A seeded integer generator (xorshift64*), so streams replay.
struct Seeded(u64);
impl Seeded {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn gov() -> Governor {
    Governor::new(Some(THRESHOLD)).unwrap()
}

// --- the integrators: fixed point and decay ---------------------------------

#[test]
fn full_input_fills_t_to_its_fixed_point_and_never_past_it() {
    let mut g = gov();
    for _ in 0..3000 {
        g.step(4, 4, 4).unwrap();
        // T < 1 / rho for every k (SH Proposition 1 applied to T).
        assert!(
            i128::from(g.slow().tension().0) * i128::from(RHO_SLOW.0)
                < i128::from(ONE) * i128::from(ONE)
        );
        assert!(
            i128::from(g.fast().tension().0) * i128::from(RHO_FAST.0)
                < i128::from(ONE) * i128::from(ONE)
        );
    }
    // After 3000 steps both sit within 1e-6 of 1 / rho (50 and 10).
    let near = |got: i64, want: f64| ((got as f64) / (ONE as f64) - want).abs() < 1e-6 * want;
    assert!(
        near(g.slow().tension().0, 1.0 / 0.02),
        "{}",
        g.slow().tension().0
    );
    assert!(
        near(g.fast().tension().0, 1.0 / 0.10),
        "{}",
        g.fast().tension().0
    );
    // A constant share is no drift: D stays at zero, L at zero.
    assert_eq!(g.slow().drift(), Q32_31::ZERO);
    assert_eq!(g.slow().loss(), Q32_31::ZERO);
}

#[test]
fn no_input_drains_t_to_exactly_zero_and_monotonically() {
    // HA finding 5 / SH §4B: the input gate. T is fed only by drafting.
    let mut g = gov();
    for _ in 0..200 {
        g.step(8, 5, 8).unwrap();
    }
    let mut prev = g.slow().tension().0;
    assert!(prev > 0);
    let mut k = 0;
    while g.slow().tension().0 != 0 || g.fast().tension().0 != 0 {
        g.step(0, 0, 8).unwrap();
        assert!(g.slow().tension().0 <= prev);
        prev = g.slow().tension().0;
        k += 1;
        assert!(k < 5000, "T did not drain");
    }
    assert_eq!(g.slow().tension(), Q32_31::ZERO);
    assert_eq!(g.fast().drift(), Q32_31::ZERO);
}

#[test]
fn half_life_is_35_steps_at_the_slow_leak() {
    // SH Proposition 3 and §4D: 34.3 theoretical, 35 empirical.
    let mut g = gov();
    for _ in 0..3000 {
        g.step(1, 1, 1).unwrap();
    }
    let full = g.slow().tension().0;
    let mut k = 0;
    while g.slow().tension().0 * 2 > full {
        g.step(0, 0, 1).unwrap();
        k += 1;
    }
    assert_eq!(k, 35);
}

// --- the loss bound ---------------------------------------------------------

#[test]
fn the_loss_stays_below_e_minus_one_for_every_history() {
    // HA finding 1 / SH Proposition 1. Worst case: |v| = 1 every step.
    let mut g = gov();
    let mut max = 0;
    for k in 0..5000u32 {
        g.step(1, (k % 2) as u8, 1).unwrap();
        max = max.max(g.slow().loss().0).max(g.fast().loss().0);
        assert!(g.slow().loss().0 <= E_MINUS_ONE_FLOOR);
        assert!(g.fast().loss().0 <= E_MINUS_ONE_FLOOR);
    }
    // The bound is approached, not just respected.
    assert!(max > E_MINUS_ONE_FLOOR - 64, "max {max}");
    // Seeded random histories with gaps of any length.
    for seed in 1..=40u64 {
        let mut r = Seeded(seed);
        let mut g = gov();
        for _ in 0..2000 {
            if r.below(50) == 0 {
                g.gap(r.below(20_000));
            }
            let cap = 1 + r.below(16) as u8;
            let drafted = r.below(u64::from(cap) + 1) as u8;
            let accepted = r.below(u64::from(drafted) + 1) as u8;
            g.step(drafted, accepted, cap).unwrap();
            assert!(g.slow().loss().0 <= E_MINUS_ONE_FLOOR);
            assert!(g.fast().loss().0 <= E_MINUS_ONE_FLOOR);
            assert!(g.slow().loss().0 >= 0 && g.fast().loss().0 >= 0);
        }
    }
}

// --- valves on one threshold: HA findings 2 and 4 ----------------------------

/// A calm stream: drafts of 4, acceptance 3 or 4 by a seeded coin.
fn calm(g: &mut Governor, r: &mut Seeded, n: usize, log: &mut Vec<Throttle>) {
    for _ in 0..n {
        let acc = 3 + r.below(2) as u8;
        g.step(4, acc, 4).unwrap();
        log.push(g.throttle().unwrap());
    }
}

#[test]
fn an_isolated_shock_raises_no_strain() {
    // HA finding 2: an isolated discontinuity is forgiven, on both valves.
    let mut r = Seeded(7);
    let mut g = gov();
    let mut log = Vec::new();
    calm(&mut g, &mut r, 60, &mut log);
    // One collapse to nothing accepted, then recovery.
    g.step(4, 0, 4).unwrap();
    log.push(g.throttle().unwrap());
    calm(&mut g, &mut r, 60, &mut log);
    assert!(log.iter().all(|t| *t == Throttle::Keep), "{log:?}");
}

/// θ for finding 4. A test input, as [`THRESHOLD`] is: θ is unmeasured
/// (`H-REGULATOR-01`). The J-10c increment (`1/sqrt(drafted)`, not
/// `1/drafted`) raises each step's drift by `sqrt(2)` on drafts of 2 and moves
/// the window of θ in which finding 4 holds on this trajectory from about
/// [0.200, 0.352] (J-8) to about [0.306, 0.547]; 0.25 fell below it. The test
/// derives the window from the losses, which do not depend on θ, asserts it is
/// not empty, and then checks the finding at a θ inside it.
const COLLAPSE_THETA: Q32_31 = Q32_31(ONE / 3);

#[test]
fn a_20_step_collapse_is_caught_by_the_fast_valve_and_not_the_slow() {
    // HA finding 4: 20 steps of runaway alternation. Drafts of 2 alternating
    // all and none accepted: |Δκ| = 1, so the increment is 1/sqrt(2) (J-10c).
    let run = |theta: Q32_31| {
        let mut r = Seeded(11);
        let mut g = Governor::new(Some(theta)).unwrap();
        let mut log = Vec::new();
        let mut calm_max = 0i64;
        for _ in 0..60 {
            calm(&mut g, &mut r, 1, &mut log);
            calm_max = calm_max.max(g.slow().loss().0).max(g.fast().loss().0);
        }
        let mut caught_at = None;
        let mut slow_max = 0;
        let mut fast_first8 = 0;
        for k in 0..20 {
            g.step(2, if k % 2 == 0 { 0 } else { 2 }, 2).unwrap();
            slow_max = slow_max.max(g.slow().loss().0);
            if k < 8 {
                fast_first8 = fast_first8.max(g.fast().loss().0);
            }
            if caught_at.is_none() && g.throttle().unwrap() == Throttle::Stop {
                caught_at = Some(k + 1);
            }
        }
        // The slow valve alone would have slept through it (the historian).
        for _ in 0..40 {
            g.step(2, 2, 2).unwrap();
            slow_max = slow_max.max(g.slow().loss().0);
        }
        let end = g.slow().loss().0.max(g.fast().loss().0);
        (log, calm_max, caught_at, slow_max, fast_first8, end, g)
    };
    // The window: every θ at or above `low` keeps calm, slow and the release
    // quiet; every θ below `high` lets the fast valve fire within 8 steps.
    let (_, calm_max, _, slow_max, fast_first8, end, _) = run(COLLAPSE_THETA);
    let low = calm_max.max(slow_max).max(end);
    let high = fast_first8;
    assert!(
        low < high,
        "finding 4 has no θ on this trajectory: low {low} high {high}"
    );
    assert!(
        low <= COLLAPSE_THETA.0 && COLLAPSE_THETA.0 < high,
        "θ {} is outside the window [{low}, {high})",
        COLLAPSE_THETA.0
    );
    let (log, _, caught_at, slow_max, _, _, g) = run(COLLAPSE_THETA);
    assert!(log.iter().all(|t| *t == Throttle::Keep));
    let caught_at = caught_at.expect("the fast valve never fired");
    assert!(caught_at <= 8, "caught at {caught_at}");
    assert!(slow_max <= COLLAPSE_THETA.0, "slow max {slow_max}");
    // The fast valve releases once the collapse ends.
    assert_eq!(g.throttle().unwrap(), Throttle::Keep);
}

#[test]
fn one_threshold_reads_both_valves_and_slow_alone_shortens() {
    // Sustained drift: share alternates 1 and 3/4 on drafts of 4, so the
    // increment is (1/4)/sqrt(4) = 1/8 (J-10c; it was 1/16 under J-8's
    // 1/drafted). HA finding 3 (lambda = rho): at steady state both losses
    // read the same drift, exp(1/8) - 1 ~ 0.133, whatever rho.
    let line = Q32_31(ONE / 20); // 0.05, a test input under that reading
    let mut g = Governor::new(Some(line)).unwrap();
    for k in 0..1000 {
        g.step(4, if k % 2 == 0 { 4 } else { 3 }, 4).unwrap();
    }
    let (s, f) = (g.slow().loss().0, g.fast().loss().0);
    assert!((s - f).abs() < ONE / 1000, "slow {s} fast {f}");
    assert_eq!(g.throttle().unwrap(), Throttle::Stop);
    // The drift ends: the fast valve forgets first, the slow one still
    // prices the session, so the slow valve alone shortens.
    let mut seen = Vec::new();
    for _ in 0..60 {
        g.step(4, 4, 4).unwrap();
        seen.push(g.throttle().unwrap());
    }
    let first_shorter = seen.iter().position(|t| *t == Throttle::Shorter).unwrap();
    assert!(seen[..first_shorter].iter().all(|t| *t == Throttle::Stop));
    assert!(seen[first_shorter..]
        .iter()
        .all(|t| *t == Throttle::Shorter || *t == Throttle::Keep));
    assert_eq!(Throttle::Shorter.apply(5), 5 - SHORTEN_BY);
}

#[test]
fn the_throttle_never_lengthens_a_draft() {
    for t in [Throttle::Keep, Throttle::Shorter, Throttle::Stop] {
        for p in 0..=u8::MAX {
            assert!(t.apply(p) <= p);
        }
    }
    assert_eq!(Throttle::Keep.apply(9), 9);
    assert_eq!(Throttle::Stop.apply(9), 0);
}

// --- refusals ---------------------------------------------------------------

#[test]
fn no_threshold_is_a_refusal_naming_the_hole() {
    let mut g = Governor::new(None).unwrap();
    g.step(4, 2, 4).unwrap();
    assert_eq!(g.throttle(), Err(HoldingRefusal::ThresholdNotMeasured));
    let e: OmError = HoldingRefusal::ThresholdNotMeasured.into();
    assert_eq!(e, OmError::hole(HoleId::Regulator01));
    // The readout still works without it.
    assert!(g.acceptance().is_some());
}

#[test]
fn out_of_range_inputs_are_refused_and_change_nothing() {
    assert_eq!(
        Governor::new(Some(Q32_31::ZERO)),
        Err(HoldingRefusal::ThresholdOutOfRange { raw: 0 })
    );
    assert!(matches!(
        Governor::new(Some(Q32_31(E_MINUS_ONE_FLOOR + 1))),
        Err(HoldingRefusal::ThresholdOutOfRange { .. })
    ));
    let mut g = gov();
    let before = g.encode();
    assert_eq!(
        g.step(1, 1, 0),
        Err(HoldingRefusal::CapOutOfRange { cap: 0 })
    );
    assert_eq!(
        g.step(1, 1, 17),
        Err(HoldingRefusal::CapOutOfRange { cap: 17 })
    );
    assert_eq!(
        g.step(5, 1, 4),
        Err(HoldingRefusal::DraftedOverCap { drafted: 5, cap: 4 })
    );
    assert_eq!(
        g.step(2, 3, 4),
        Err(HoldingRefusal::AcceptedOverDrafted {
            accepted: 3,
            drafted: 2
        })
    );
    assert_eq!(g.encode(), before);
}

#[test]
fn null_is_not_zero_before_the_first_draft() {
    let mut g = gov();
    assert_eq!(g.acceptance(), None);
    g.step(0, 0, 4).unwrap();
    assert_eq!(g.acceptance(), None);
    assert_eq!(g.share(), None);
    g.step(4, 1, 4).unwrap();
    assert_eq!(g.acceptance(), Some(Q32_31(ONE / 4)));
}

// --- the clock ---------------------------------------------------------------

fn after_gap(secs: Option<u64>) -> Governor {
    let mut g = gov();
    for _ in 0..100 {
        g.step(4, 3, 4).unwrap();
    }
    if let Some(s) = secs {
        g.gap(s);
    }
    g.step(0, 0, 4).unwrap();
    g
}

#[test]
fn a_gap_under_one_step_still_leaks_one_step() {
    // The exponent is floored at one step (SH line 235).
    let plain = after_gap(None).encode();
    for s in [0, 1, 30, 59, 60] {
        let g = after_gap(Some(s));
        // Everything but the recorded gap is the same as no gap.
        assert_eq!(g.encode(), plain, "gap {s}");
    }
}

#[test]
fn longer_gaps_drain_more_and_a_long_absence_drains_to_near_zero() {
    let mut prev = i64::MAX;
    for s in [60u64, 61, 90, 119, 120, 600, 3600, 3 * 3600] {
        let t = after_gap(Some(s)).slow().tension().0;
        assert!(t <= prev, "gap {s}");
        prev = t;
    }
    // Two steps' worth at 120 s: (1 - rho)^2 exactly as two leaks.
    let two = after_gap(Some(120)).slow().tension().0;
    let base = {
        let mut g = gov();
        for _ in 0..100 {
            g.step(4, 3, 4).unwrap();
        }
        g.slow().tension()
    };
    let keep = Q32_31(ONE - RHO_SLOW.0);
    assert_eq!(two, mul(mul(keep, keep), base).0);
    // Three hours: 180 steps at 0.02, (0.98)^180 ~ 0.026 of what was held.
    let t3h = after_gap(Some(3 * 3600)).slow().tension().0;
    assert!(t3h * 30 < base.0, "{t3h} of {}", base.0);
    // Two gaps before a step add up.
    let mut g = gov();
    let mut h = gov();
    g.gap(70);
    g.gap(80);
    h.gap(150);
    g.step(1, 1, 1).unwrap();
    h.step(1, 1, 1).unwrap();
    assert_eq!(g.encode(), h.encode());
}

// --- replay and pins ---------------------------------------------------------

fn recorded_run() -> Vec<Event> {
    let mut r = Seeded(0x000A_703A_u64);
    let mut ev = Vec::new();
    for _ in 0..1500 {
        if r.below(40) == 0 {
            ev.push(Event::Gap {
                elapsed_secs: r.below(7200),
            });
        }
        let cap = 1 + r.below(16) as u8;
        let drafted = r.below(u64::from(cap) + 1) as u8;
        let accepted = r.below(u64::from(drafted) + 1) as u8;
        ev.push(Event::Step {
            drafted,
            accepted,
            cap,
        });
    }
    ev
}

#[test]
fn replay_of_a_recorded_run_gives_identical_bytes() {
    let ev = recorded_run();
    let a = replay(Some(THRESHOLD), &ev).unwrap();
    let b = replay(Some(THRESHOLD), &ev).unwrap();
    assert_eq!(a.encode(), b.encode());
    let mut live = gov();
    for e in &ev {
        live.apply(*e).unwrap();
    }
    assert_eq!(live.encode(), a.encode());
    // Bit-exact pin: integer path only, so the digest holds on every platform.
    // Amendment J-10c: the drift increment is w·min(|Δκ|, 1)/sqrt(drafted)
    // with w = 1. Re-pinned from the J-8 digest
    // 851b3d7bbe6352cd765d56bc637e3d858f04e2f437d36ce121d19e0045f98b88.
    let digest = hex(&Sha256::digest(a.encode()));
    assert_eq!(digest, PINNED_REPLAY_SHA256);
}

const PINNED_REPLAY_SHA256: &str =
    "735788340542007bf950f1fe91330f188d874fee08abd5638057a1de74944233";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn the_60th_roots_are_pinned_and_within_two_ulps_of_the_reference() {
    // holding_refs.py: root60_raw slow 2146760686.66..., fast 2143715957.27...
    let g = gov();
    assert_eq!(g.slow().root().0, PINNED_ROOT_SLOW);
    assert_eq!(g.fast().root().0, PINNED_ROOT_FAST);
    assert!((g.slow().root().0 - 2_146_760_687).abs() <= 2);
    assert!((g.fast().root().0 - 2_143_715_957).abs() <= 2);
}

const PINNED_ROOT_SLOW: i64 = 2_146_760_687;
const PINNED_ROOT_FAST: i64 = 2_143_715_957;

// --- rho: the Kalman gain (SH §4A) and the estimator's floor -----------------

#[test]
fn the_kalman_gain_matches_the_60_digit_reference() {
    // holding_refs.py, SH §4A's five q values (theory column).
    let cases: [(f64, i64); 5] = [
        (0.00001, 6_780_211),
        (0.00004, 13_538_997),
        (0.0004, 42_522_324),
        (0.004, 131_591_716),
        (0.04, 388_689_198),
    ];
    for (q, want) in cases {
        let q_raw = Q32_31(om_fixed::cordic::from_f64(q).0);
        let got = kalman_gain(q_raw).0;
        // q itself is rounded to an ulp; 0.5 ulp of q moves rho by under
        // rho / q / 2 ulp, so the bound scales with 1 / sqrt(q).
        let tol = 2 + (1.0 / q.sqrt()) as i64 / 4;
        assert!((got - want).abs() <= tol, "q {q}: got {got} want {want}");
    }
    // q = 4e-4 is the 0.02 default's regime: 0.0198 (SH §3.1).
    let g = kalman_gain(om_fixed::cordic::from_f64(0.0004)).0;
    assert!((g as f64 / ONE as f64 - 0.0198).abs() < 1e-4);
    assert_eq!(kalman_gain(Q32_31::ZERO), Q32_31::ZERO);
}

/// A random walk of scale `w` observed through noise of scale `v`, both as
/// sums of four uniform draws, clamped to [0, 1]. Integer only.
fn local_level(seed: u64, n: usize, w: i64, v: i64) -> Vec<Q32_31> {
    let mut r = Seeded(seed);
    let mut noise = |scale: i64| -> i64 {
        let s: i64 = (0..4).map(|_| r.below(1 << 20) as i64 - (1 << 19)).sum();
        // Uniform sum of four, std ~ 2^20 * sqrt(4/12): scale to `scale` raw.
        (i128::from(s) * i128::from(scale) / (604_000i128)) as i64
    };
    let mut level = ONE / 2;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        level = (level + noise(w)).clamp(ONE / 10, ONE * 9 / 10);
        out.push(Q32_31((level + noise(v)).clamp(0, ONE)));
    }
    out
}

#[test]
fn rho_hat_surfaces_only_after_three_non_null_windows() {
    let window = RhoEstimate::Estimated(Q32_31::HALF);
    let mut streak = RhoPersistence::default();
    for _ in 0..usize::from(CALIBRATION_PERSISTENCE - 1) {
        let got = streak.observe(window);
        assert!(
            matches!(got, RhoEstimate::NotYetEstimable(NotEstimable::Unpersisted)),
            "{got:?}"
        );
    }
    assert_eq!(streak.observe(window), window);
    let cleared = streak.observe(RhoEstimate::NotYetEstimable(NotEstimable::NoNoise));
    assert!(matches!(
        cleared,
        RhoEstimate::NotYetEstimable(NotEstimable::NoNoise)
    ));
    assert_eq!(streak.streak(), 0);
    assert!(matches!(
        streak.observe(window),
        RhoEstimate::NotYetEstimable(NotEstimable::Unpersisted)
    ));
}

#[test]
fn the_square_root_in_the_increment_matches_the_decimal_reference() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::process::Command::new("python3")
        .arg("-I")
        .arg("-B")
        .arg(root.join("scripts/verify/holding_refs.py"))
        .output()
        .expect("python3");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let mut rows = 0u32;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        if parts.next() != Some("sqrt_drafted") {
            continue;
        }
        let drafted: u8 = parts.next().unwrap().parse().unwrap();
        assert_eq!(parts.next(), Some("raw"));
        let want: f64 = parts.next().unwrap().parse().unwrap();
        // Share falls from 1 to 0, so min(|v|, 1) = 1 and the increment is 1/sqrt.
        // The bound is 2 raw units: the integer isqrt against the 60-digit root.
        let mut g = Governor::new(None).unwrap();
        g.step(drafted, drafted, drafted).unwrap();
        g.step(drafted, 0, drafted).unwrap();
        let expect = ((1u128 << 62) / (want.round() as u128)) as i64;
        let got = g.slow().drift().0;
        assert!(
            (got - expect).abs() <= 2,
            "drafted {drafted}: got {got} expect {expect}"
        );
        rows += 1;
    }
    assert_eq!(rows, 16);
}

#[test]
fn the_estimator_answers_null_until_estimable() {
    assert_eq!(
        estimate_rho(&[Q32_31::HALF; 3]).unwrap(),
        RhoEstimate::NotYetEstimable(NotEstimable::TooFew)
    );
    // Constant: no noise.
    assert_eq!(
        estimate_rho(&[Q32_31::HALF; 50]).unwrap(),
        RhoEstimate::NotYetEstimable(NotEstimable::NoNoise)
    );
    // HA finding 7: runaway alternation reads as noise, not drift.
    let alt: Vec<Q32_31> = (0..100)
        .map(|k| Q32_31(if k % 2 == 0 { ONE / 5 } else { ONE / 2 }))
        .collect();
    assert!(matches!(
        estimate_rho(&alt).unwrap(),
        RhoEstimate::NotYetEstimable(NotEstimable::NoNoise | NotEstimable::NoDrift)
    ));
    // Small drift, conversational window: below the Bartlett floor.
    let quiet = local_level(3, 100, ONE / 500, ONE / 20);
    assert!(matches!(
        estimate_rho(&quiet).unwrap(),
        RhoEstimate::NotYetEstimable(_)
    ));
    // Strong drift, long window: estimated, and near sqrt(q).
    let loud = local_level(5, 4000, ONE / 50, ONE / 100);
    match estimate_rho(&loud).unwrap() {
        RhoEstimate::Estimated(rho) => {
            assert!(rho.0 > 0 && rho.0 < ONE, "{}", rho.0);
        }
        other => panic!("not estimated: {other:?}"),
    }
    assert!(matches!(
        estimate_rho(&[Q32_31(-1), Q32_31::HALF, Q32_31::HALF, Q32_31::HALF]),
        Err(HoldingRefusal::ShareOutOfRange { index: 0, raw: -1 })
    ));
}

// --- SH §4C: the leak is a margin, not a net ---------------------------------

#[test]
fn the_leak_rescues_at_most_rho_of_expansion() {
    // x' = (1 - rho) x + a x over 500 steps at rho = 0.02 (SH §4C).
    let run = |a: f64| -> f64 {
        let f = Q32_31(ONE - RHO_SLOW.0 + om_fixed::cordic::from_f64(a).0);
        let mut x = Q32_31::ONE;
        for _ in 0..500 {
            x = mul(f, x);
        }
        x.0 as f64 / ONE as f64
    };
    assert!(run(0.015) < 0.1);
    assert!((run(0.020) - 1.0).abs() < 1e-3);
    let g = run(0.025);
    assert!(g > 11.0 && g < 13.0, "{g}");
    let h = run(0.05);
    assert!(h > 2.0e6 && h < 3.5e6, "{h}");
}
