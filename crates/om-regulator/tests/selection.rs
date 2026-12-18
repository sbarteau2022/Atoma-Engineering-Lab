//! Integration tests of the in-motion selection controller (SV-8 cloud half,
//! ONE_MIND.md §8.4.9).
//!
//! Provenance: written in this repository, 2026-12-18, with the controller's
//! rewrite (`evidence/review/kernel-policy-R15.txt`). The candidates are the
//! registry's own lossless pair for `Linear`: `rt-qmv-rows`, whose rows are
//! bit-equal to `mlx-qmv`'s (`Family::EqualTo`, ledger R-036).
//!
//! Costs here are planted integers, not measurements: the tests state how the
//! rule answers a cost stream, never how fast a kernel is.

use om_ir::core::{Phase, VariantId};
use om_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::regulator::{
    Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights, Q32_31,
};
use om_regulator::selection::{
    require_receipt, Candidate, Controller, Decision, ExplorationShare, LosslessReceipt, Reason,
    SelectionTable, Site, Tuning, RECOVERY_RESPONSE_BOUND, SLOWDOWN_RESPONSE_BOUND,
};

fn policy() -> Policy {
    let weights = Weights::new(Q32_31(1 << 20), Q32_31(0), Q32_31(0), Q32_31(0)).unwrap();
    Policy::new(
        PolicyVersion(1),
        Bases::new(4, 2).unwrap(),
        Mode::Shadow,
        ThrottleRule::StrainedBand,
        128,
        Calibration::Uncalibrated {
            value: Q32_31(1 << 30),
        },
        Calibration::Uncalibrated { value: weights },
    )
    .unwrap()
}

fn site() -> Site {
    Site {
        operation: Operation::Linear.id(),
        band: Band::of(Phase::Verify, 4, 1024).unwrap().id(),
    }
}

const A: KernelVariant = KernelVariant::MlxQmv;
const B: KernelVariant = KernelVariant::RtQmvRows;

fn a() -> VariantId {
    A.id()
}
fn b() -> VariantId {
    B.id()
}

fn pair(seed_a: Option<u64>, seed_b: Option<u64>) -> Vec<Candidate> {
    vec![
        Candidate {
            variant: a(),
            receipt: LosslessReceipt::Bitwise,
            seed_cost: seed_a,
        },
        Candidate {
            variant: b(),
            receipt: LosslessReceipt::RowInvariant,
            seed_cost: seed_b,
        },
    ]
}

/// Hysteresis 5 %, cool-down 4 steps, stale after 16 steps.
fn tuning(exploration: u16) -> Tuning {
    Tuning::new(ExplorationShare::new(exploration).unwrap(), 50, 4, 16).unwrap()
}

fn controller(seed_a: Option<u64>, seed_b: Option<u64>, exploration: u16, rng: u64) -> Controller {
    Controller::new(
        &policy(),
        site(),
        pair(seed_a, seed_b),
        tuning(exploration),
        rng,
    )
    .unwrap()
}

struct Step {
    decision: Decision,
    chosen_after: VariantId,
}

/// Runs `steps` steps; `cost(step, variant)` is the planted cost.
fn run(c: &mut Controller, steps: u64, cost: impl Fn(u64, VariantId) -> u64) -> Vec<Step> {
    let first = c.step();
    (first..first + steps)
        .map(|step| {
            let decision = c.decide(step).unwrap();
            c.record(cost(step, decision.variant)).unwrap();
            Step {
                decision,
                chosen_after: c.chosen(),
            }
        })
        .collect()
}

fn switches(start: VariantId, steps: &[Step]) -> usize {
    let mut prev = start;
    let mut n = 0;
    for s in steps {
        if s.chosen_after != prev {
            n += 1;
            prev = s.chosen_after;
        }
    }
    n
}

/// A deterministic jitter of at most `per_mille` thousandths around `base`.
fn jitter(base: u64, per_mille: u64, step: u64, variant: VariantId) -> u64 {
    let mut x = step
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(u64::from(variant.0).wrapping_mul(0xD1B5_4A32_D192_ED03));
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    let span = base * per_mille / 1_000;
    base - span + x % (2 * span + 1)
}

#[test]
fn a_variant_with_no_measurement_is_run_before_it_is_ranked() {
    let mut c = controller(None, None, 0, 1);
    let steps = run(&mut c, 4, |_, v| if v == a() { 900 } else { 600 });
    assert_eq!(
        (steps[0].decision.variant, steps[0].decision.reason),
        (a(), Reason::Unmeasured)
    );
    assert_eq!(
        (steps[1].decision.variant, steps[1].decision.reason),
        (b(), Reason::Unmeasured)
    );
    // One sample is not a ranking: B is run again, then chosen.
    assert_eq!(steps[1].chosen_after, a());
    assert_eq!(
        (steps[2].decision.variant, steps[2].decision.reason),
        (b(), Reason::Confirm)
    );
    assert_eq!(steps[2].chosen_after, b());
    assert_eq!(steps[3].decision.reason, Reason::Exploit);
    let first = c.ledger().receipts()[0].body();
    assert_eq!((first.predicted, first.error), (None, 0));
}

#[test]
fn a_seed_alone_does_not_switch_the_controller() {
    // A is seeded cheaper; B has no measurement and measures cheaper. The
    // switch waits for a run of A in this run, since a seed is stale.
    let mut c = controller(Some(1_000), None, 0, 1);
    assert_eq!(c.chosen(), a());
    let steps = run(&mut c, 3, |_, v| if v == a() { 1_000 } else { 500 });
    assert_eq!(steps[0].decision.reason, Reason::Unmeasured);
    assert_eq!(steps[1].decision.reason, Reason::Confirm);
    assert_eq!(steps[1].chosen_after, a());
    assert_eq!(
        steps[2].decision,
        Decision {
            variant: a(),
            reason: Reason::Exploit
        }
    );
    assert_eq!(steps[2].chosen_after, b());
}

#[test]
fn the_controller_moves_off_a_variant_that_alone_slowed_within_the_stated_bound() {
    let mut c = controller(Some(1_000), Some(1_100), 0, 1);
    let warm = run(&mut c, 20, |_, v| if v == a() { 1_000 } else { 1_100 });
    assert!(warm.iter().all(|s| s.decision.variant == a()));
    let after = run(&mut c, u64::from(SLOWDOWN_RESPONSE_BOUND), |_, v| {
        if v == a() {
            2_000
        } else {
            1_100
        }
    });
    let at = after.iter().position(|s| s.chosen_after == b());
    assert!(
        at.is_some(),
        "still on the slowed variant after {SLOWDOWN_RESPONSE_BOUND} steps"
    );
    // The stale belief of B was confirmed by a run before the switch.
    assert!(after[..=at.unwrap()].iter().any(|s| s.decision
        == Decision {
            variant: b(),
            reason: Reason::Confirm
        }));
}

#[test]
fn a_slowdown_of_every_variant_costs_one_confirming_run_and_no_switch() {
    let mut c = controller(Some(1_000), Some(1_100), 0, 1);
    run(&mut c, 20, |_, v| if v == a() { 1_000 } else { 1_100 });
    let after = run(&mut c, 1_000, |_, v| if v == a() { 2_000 } else { 2_200 });
    assert_eq!(switches(a(), &after), 0);
    assert_eq!(
        after.iter().filter(|s| s.decision.variant == b()).count(),
        1
    );
    assert_eq!(c.chosen(), a());
}

#[test]
fn two_variants_of_equal_cost_under_jitter_do_not_flap() {
    // 3 % jitter, 5 % hysteresis, 5 % exploration, 5,000 steps.
    let mut c = controller(None, None, 50, 7);
    let steps = run(&mut c, 5_000, |step, v| jitter(1_000, 30, step, v));
    let start = steps[1].chosen_after;
    assert_eq!(switches(start, &steps[2..]), 0);
    // Exploration did run the other variant.
    assert!(steps.iter().any(|s| s.decision.reason == Reason::Explore));
}

#[test]
fn the_controller_returns_to_a_recovered_variant_once_a_run_shows_it() {
    let mut c = controller(Some(1_000), Some(1_100), 100, 3);
    run(&mut c, 20, |_, v| if v == a() { 1_000 } else { 1_100 });
    run(&mut c, 40, |_, v| if v == a() { 2_000 } else { 1_100 });
    assert_eq!(c.chosen(), b());
    let after = run(&mut c, 400, |_, v| if v == a() { 1_000 } else { 1_100 });
    let seen = after
        .iter()
        .position(|s| s.decision.variant == a())
        .expect("exploration at 10 % runs A within 400 steps");
    let back = after
        .iter()
        .position(|s| s.chosen_after == a())
        .expect("returns to A");
    assert!(
        back - seen <= RECOVERY_RESPONSE_BOUND as usize,
        "seen at {seen}, back at {back}"
    );
    assert_eq!(c.chosen(), a());
}

#[test]
fn a_confirmed_belief_that_went_stale_is_confirmed_again_before_a_switch() {
    let mut c = controller(None, None, 0, 1);
    // B is confirmed and chosen, then slows; A is confirmed and chosen back.
    run(&mut c, 6, |_, v| if v == a() { 1_000 } else { 500 });
    assert_eq!(c.chosen(), b());
    run(&mut c, 12, |_, v| if v == a() { 1_000 } else { 3_000 });
    assert_eq!(c.chosen(), a());
    // B's belief now rests on many runs. Forty steps later it is stale.
    let quiet = run(&mut c, 40, |_, v| if v == a() { 1_000 } else { 3_000 });
    assert!(quiet.iter().all(|s| s.decision.variant == a()));
    let old = c.belief(b()).unwrap();
    // A slows far past B's old belief; B in truth is slower still.
    let after = run(&mut c, 40, |_, v| if v == a() { 4 * old } else { 8 * old });
    assert!(after.iter().any(|s| s.decision
        == Decision {
            variant: b(),
            reason: Reason::Confirm
        }));
    assert_eq!(switches(a(), &after), 0);
}

#[test]
fn the_chosen_belief_is_smoothed_across_a_step_another_candidate_took() {
    let mut c = controller(None, None, 0, 1);
    let costs = [1_000, 5_000, 1_400];
    for (step, cost) in costs.into_iter().enumerate() {
        c.decide(step as u64).unwrap();
        c.record(cost).unwrap();
    }
    // Step 1 ran B. A's 1,400 at step 2 is blended into its 1,000.
    assert_eq!(c.belief(a()), Some(1_100));
}

#[test]
fn no_second_switch_is_made_inside_the_cool_down() {
    let mut c = controller(None, None, 0, 1);
    // Steps 0 and 1 measure, step 2 confirms B and switches to it.
    let first = run(&mut c, 3, |_, v| if v == a() { 1_000 } else { 500 });
    assert_eq!(first[2].chosen_after, b());
    // B is now far slower than A's fresh belief, at once.
    let after = run(&mut c, 8, |_, v| if v == a() { 1_000 } else { 9_000 });
    let back = after.iter().position(|s| s.chosen_after == a()).unwrap();
    // Switched at step 2; cool-down 4: steps 3, 4 and 5 may not switch,
    // though A is confirmed cheaper after step 5.
    assert_eq!(back, 3, "switch back is at step 6, the first cooled step");
}

#[test]
fn a_wrong_seed_is_found_by_exploration_and_not_without_it() {
    let truth = |_: u64, v: VariantId| if v == a() { 1_000 } else { 500 };
    let mut with = controller(Some(1_000), Some(5_000), 50, 11);
    run(&mut with, 400, truth);
    assert_eq!(with.chosen(), b());
    // Without exploration a seed is trusted for the run: stated, and the
    // reason a served run keeps a share above zero.
    let mut without = controller(Some(1_000), Some(5_000), 0, 11);
    let steps = run(&mut without, 400, truth);
    assert!(steps.iter().all(|s| s.decision.variant == a()));
}

#[test]
fn the_same_seed_and_stream_give_the_same_ledger_and_another_seed_does_not() {
    let stream = |step: u64, v: VariantId| jitter(1_000 + 40 * u64::from(v.0 % 3), 100, step, v);
    let go = |rng: u64| {
        let mut c = controller(None, None, 200, rng);
        run(&mut c, 600, stream);
        c.ledger().head()
    };
    assert_eq!(go(5), go(5));
    assert_ne!(go(5), go(6));
}

#[test]
fn the_receipt_carries_the_controllers_own_prediction_the_signed_error_and_the_tuning() {
    let mut c = controller(Some(1_000), Some(2_000), 0, 1);
    c.decide(0).unwrap();
    let r = c.record(1_400).unwrap();
    let body = r.body();
    assert_eq!(body.predicted, Some(1_000));
    assert_eq!(body.measured, 1_400);
    assert_eq!(body.error, 400);
    assert_eq!(
        (body.ran, body.reason, body.site),
        (a(), Reason::Exploit, site())
    );
    assert_eq!(body.tuning, tuning(0));
    // A seed is replaced by the first measurement, not blended with it.
    assert_eq!(c.belief(a()), Some(1_400));
    c.decide(1).unwrap();
    let r = c.record(1_000).unwrap();
    assert_eq!(r.body().error, -400);
    assert_eq!(c.belief(a()), Some(1_300));
    // The tuning is in the hashed bytes: another hysteresis, another digest.
    let other = Tuning::new(ExplorationShare::NONE, 51, 4, 16).unwrap();
    let mut d =
        Controller::new(&policy(), site(), pair(Some(1_000), Some(2_000)), other, 1).unwrap();
    d.decide(0).unwrap();
    assert_ne!(
        d.record(1_400).unwrap().digest(),
        c.ledger().receipts()[0].digest()
    );
}

#[test]
fn a_long_run_is_not_refused() {
    let mut c = controller(None, None, 10, 1);
    run(&mut c, 50_000, |step, v| jitter(1_000, 20, step, v));
    assert_eq!(c.step(), 50_000);
    assert_eq!(c.ledger().len(), 50_000);
}

#[test]
fn misuse_is_refused_by_name() {
    let p = policy();
    let t = tuning(0);
    let e = Controller::new(&p, site(), Vec::new(), t, 1).unwrap_err();
    assert!(e.to_string().contains("no candidate variant"), "{e}");
    let mut twice = pair(None, None);
    twice[1].variant = a();
    let e = Controller::new(&p, site(), twice, t, 1).unwrap_err();
    assert!(e.to_string().contains("listed twice"), "{e}");
    let e = Controller::new(&p, site(), pair(Some(0), None), t, 1).unwrap_err();
    assert!(e.to_string().contains("seed cost of zero"), "{e}");

    let mut c = controller(None, None, 0, 1);
    let e = c.record(5).unwrap_err();
    assert!(e.to_string().contains("no decision is pending"), "{e}");
    let e = c.decide(1).unwrap_err();
    assert!(e.to_string().contains("step mismatch"), "{e}");
    c.decide(0).unwrap();
    let e = c.decide(0).unwrap_err();
    assert!(e.to_string().contains("has no record"), "{e}");
    let e = c.record(0).unwrap_err();
    assert!(e.to_string().contains("not a measurement"), "{e}");
    c.record(7).unwrap();

    let e = require_receipt(b(), None).unwrap_err();
    assert!(e.to_string().contains("without a lossless receipt"), "{e}");
    assert_eq!(
        require_receipt(b(), Some(LosslessReceipt::RowInvariant)).unwrap(),
        LosslessReceipt::RowInvariant
    );
}

#[test]
fn the_table_holds_one_controller_per_site_and_refuses_an_unknown_site() {
    let mut table = SelectionTable::new();
    table.insert(controller(None, None, 0, 1)).unwrap();
    let e = table.insert(controller(None, None, 0, 1)).unwrap_err();
    assert!(e.to_string().contains("has a controller"), "{e}");
    assert_eq!(table.at(site()).unwrap().decide(0).unwrap().variant, a());
    let other = Site {
        operation: Operation::AttentionPaged.id(),
        band: site().band,
    };
    let e = table.at(other).unwrap_err();
    assert!(e.to_string().contains("no controller for the site"), "{e}");
    assert_eq!(table.controllers().count(), 1);
}
