//! Gate G-REG-2: drift only widens, kappa only throttles, and the two never
//! push the same way (Amendment A1.5). The estimator itself is a hole
//! (`H-REGULATOR-01`); the law is proven over the types that carry it.
//!
//! Sweep seed 0x5EED_0D00.
//!
//! Provenance: written in this repository (first added in commit d3adf79,
//! 2026-12-13, "Regulator: typed events, sealed chained receipts, replay,
//! free-energy verdict").

mod common;

use common::*;
use om_ir::q32::Q32_31;
use om_ir::HoleId;
use om_regulator::drift::{compose, DriftEstimator, DriftReading, Throttle, Widening};
use om_regulator::fixed::{kappa_q, z_q};
use om_regulator::holding::{NotEstimable, RhoEstimate};
use om_regulator::ir::regulator::{Bases, Caps, EventBody, Mode, ThrottleRule};
use om_regulator::operator::caps_for;

/// Draft cap alone of `compose`, the other axis held at a harmless value.
fn compose_axis(base: u8, t: u8, w: u8) -> u8 {
    compose(
        Caps {
            draft: base,
            lanes: 4,
        },
        Throttle { draft: t, lanes: 0 },
        Widening { draft: w, lanes: 0 },
    )
    .draft
}

#[test]
fn compose_is_exhaustively_monotone_and_bounded_over_small_cases() {
    // Every base 0..=16 (0 is the lanes-off base), every throttle and every
    // widening 0..=17: 17 * 18 * 18 = 5508 cases per axis.
    for base in 0..=16u8 {
        let floor = base.min(1);
        for t in 0..=17u8 {
            for w in 0..=17u8 {
                let c = compose_axis(base, t, w);
                // Bounded: never below one (unless the base is zero), never
                // above the base.
                assert!(c >= floor && c <= base, "base={base} t={t} w={w} c={c}");
                // Only kappa lowers: a throttle never raises the cap.
                assert!(
                    c <= compose_axis(base, 0, w),
                    "throttle raised: base={base} t={t} w={w}"
                );
                // Only drift raises: a widening never lowers the cap.
                assert!(
                    c >= compose_axis(base, t, 0),
                    "widening lowered: base={base} t={t} w={w}"
                );
                // Monotone in each argument.
                if t < 17 {
                    assert!(compose_axis(base, t + 1, w) <= c, "not nonincreasing in t");
                }
                if w < 17 {
                    assert!(compose_axis(base, t, w + 1) >= c, "not nondecreasing in w");
                }
            }
            // Widening alone cannot lift a cap above the base, and a zero
            // throttle leaves the base whatever the widening.
        }
        for w in 0..=17u8 {
            assert_eq!(
                compose_axis(base, 0, w),
                base,
                "widening alone exceeded the base"
            );
        }
        assert_eq!(compose_axis(base, 0, 0), base);
    }
}

#[test]
fn the_two_axes_do_not_touch_each_other() {
    // Draft and lanes are composed independently.
    for t in 0..=4u8 {
        for w in 0..=4u8 {
            let both = compose(
                Caps {
                    draft: 12,
                    lanes: 4,
                },
                Throttle { draft: t, lanes: 3 },
                Widening { draft: w, lanes: 1 },
            );
            let draft_only = compose(
                Caps {
                    draft: 12,
                    lanes: 4,
                },
                Throttle { draft: t, lanes: 0 },
                Widening { draft: w, lanes: 0 },
            );
            assert_eq!(both.draft, draft_only.draft);
            assert_eq!(both.lanes, 2, "4 - 3 + 1");
        }
    }
}

#[test]
fn kappa_derived_throttles_never_push_with_a_widening_over_a_long_sweep() {
    // 60,000 z values from the splitmix stream across the whole open interval,
    // each with a random widening: the direction of the kappa term is
    // always <= 0 and of the drift term always >= 0, in total effect and per
    // step, for several bases.
    let mut rng = Rng(0x5EED_0D00);
    let mut lowered = 0u32;
    let mut raised = 0u32;
    let mut last: Vec<(i64, Throttle)> = Vec::new();
    for _ in 0..60_000 {
        let z = -3.0 + 4.1458 * (rng.below(1_000_000) as f64 / 1_000_000.0);
        if z >= 1.1458 {
            continue;
        }
        let l = 1 + rng.below(16) as u8;
        let n = rng.below(5) as u8;
        let bases = Bases::new(l, n).unwrap();
        let base = Caps { draft: l, lanes: n };
        let kq = kappa_q(z_q(z));
        let (pl, pn) = caps_for(bases, kq);
        let cap = Caps {
            draft: pl as u8,
            lanes: pn as u8,
        };
        let t = Throttle::from_caps(base, cap);
        let w = Widening {
            draft: rng.below(17) as u8,
            lanes: rng.below(5) as u8,
        };
        let throttled = compose(base, t, Widening::NONE);
        let both = compose(base, t, w);
        // Kappa's effect on the base is a decrease.
        assert!(throttled.draft <= base.draft && throttled.lanes <= base.lanes);
        // Drift's effect on the throttled caps is an increase.
        assert!(both.draft >= throttled.draft && both.lanes >= throttled.lanes);
        // And never past the base.
        assert!(both.draft <= base.draft && both.lanes <= base.lanes);
        if throttled.draft < base.draft {
            lowered += 1;
        }
        if both.draft > throttled.draft {
            raised += 1;
        }
        if l == 16 && n == 4 {
            last.push((kq.0, t));
        }
    }
    assert!(
        lowered > 10_000 && raised > 5_000,
        "lowered={lowered} raised={raised}"
    );
    // Kappa is monotone in z, and the throttle monotone in kappa: sorting by
    // kappa ascending gives a nonincreasing throttle.
    last.sort_by_key(|(k, _)| *k);
    assert!(last.len() > 100);
    for pair in last.windows(2) {
        assert!(
            pair[0].1.draft >= pair[1].1.draft,
            "a lower kappa throttled less"
        );
        assert!(pair[0].1.lanes >= pair[1].1.lanes);
    }
}

#[test]
fn every_decision_receipt_records_a_throttle_and_a_widening_that_do_not_conflict() {
    // From real runs: the recorded caps_used lies between the throttled caps
    // and the base, the widening is the zero the missing estimator gives, and
    // kappa never lifted a cap above the base.
    for (k, rule) in [ThrottleRule::StrainedBand, ThrottleRule::Proportional]
        .into_iter()
        .enumerate()
    {
        let run = random_run(policy(Mode::Shadow, rule), 0x5EED_0D10 + k as u64, 1500);
        let mut seen = 0;
        for r in run.log.receipts() {
            let EventBody::Decide(b) = &r.body().event else {
                continue;
            };
            let Some(t) = b.throttle() else { continue };
            seen += 1;
            assert_eq!((t.widening.draft, t.widening.lanes), (0, 0));
            assert!(t.caps_used.draft <= 16 && t.caps_used.lanes <= 4);
            assert!(t.caps_used.draft >= 1 && t.caps_used.lanes >= 1);
            assert!(t.caps_proportional.draft <= t.caps_band.draft);
            assert!(t.caps_proportional.lanes <= t.caps_band.lanes);
            let in_force = match rule {
                ThrottleRule::StrainedBand => t.caps_band,
                ThrottleRule::Proportional => t.caps_proportional,
            };
            assert_eq!(
                t.caps_used, in_force,
                "with no widening, used is the cap in force"
            );
        }
        assert!(seen > 50, "{seen}");
    }
}

#[test]
fn the_drift_estimator_is_a_named_hole_not_a_guess() {
    let e = DriftEstimator
        .estimate(None, None)
        .expect_err("theta is unmeasured");
    let text = e.to_string();
    assert!(text.contains("H-REGULATOR-01"), "{text}");
    assert_eq!(HoleId::Regulator01.code(), "H-REGULATOR-01");
    assert_eq!(HoleId::Regulator01.section(), "3.6");
    // The throttle type has no negative value and the widening no way to
    // lower a cap: both are unsigned amounts with one direction each.
    let _: u8 = Throttle::NONE.draft;
    let _: u8 = Widening::NONE.draft;
    assert_eq!(Q32_31::ZERO.0, 0);
}

#[test]
fn the_widening_never_exceeds_the_throttle() {
    let theta = Q32_31(1 << 20);
    let rho_yes = RhoEstimate::Estimated(Q32_31::HALF);
    let rho_no = RhoEstimate::NotYetEstimable(NotEstimable::Unpersisted);
    for draft in 0..=16u8 {
        for lanes in 0..=16u8 {
            for (rho, slow, fast) in [
                (rho_yes, Q32_31(0), Q32_31(0)),
                (rho_yes, theta, theta),
                (rho_yes, Q32_31(theta.0 + 1), Q32_31(0)),
                (rho_no, Q32_31(0), Q32_31(0)),
            ] {
                let throttle = Throttle { draft, lanes };
                let got = DriftEstimator
                    .estimate(
                        Some(theta),
                        Some(DriftReading {
                            rho,
                            slow_loss: slow,
                            fast_loss: fast,
                            throttle,
                        }),
                    )
                    .unwrap();
                assert!(got.draft <= throttle.draft, "{got:?} {throttle:?}");
                assert!(got.lanes <= throttle.lanes);
                let both_low = slow.0 <= theta.0 && fast.0 <= theta.0;
                let persisted = matches!(rho, RhoEstimate::Estimated(_));
                if both_low && persisted {
                    assert_eq!((got.draft, got.lanes), (draft, lanes));
                } else {
                    assert_eq!((got.draft, got.lanes), (0, 0));
                }
            }
        }
    }
}
