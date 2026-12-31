//! Integration tests of the in-motion selection controller (SV-8 cloud half,
//! ONE_MIND.md §8.4.9).
//!
//! Provenance: written in this repository, 2026-12-18, with the controller's
//! rewrite (`evidence/review/kernel-policy-R15.txt`), and rewritten the same
//! day with its switch rule (`evidence/review/sv8-join-R15.txt`, B1 and B2).
//! The candidates are the registry's own lossless pair for `Linear`:
//! `rt-qmv-rows`, whose rows are bit-equal to `mlx-qmv`'s (`Family::EqualTo`,
//! ledger R-036). A third id, `mlx-qmm`, stands in where a test needs three
//! candidates; the controller reads ids and costs, not kernels.
//!
//! Costs here are planted integers, not measurements: the tests state how the
//! rule answers a cost stream, never how fast a kernel is.

use om_engine_ir::ids::{BandId, OperationId, Phase, VariantId};
use om_engine_ir::kernel::{Band, KernelVariant, Operation};
use om_ir::digest::Digest32;
use om_ir::q32::Q32_31;
use om_regulator::ir::regulator::{
    Bases, Calibration, Mode, Policy, PolicyVersion, ThrottleRule, Weights,
};
use om_regulator::selection::{
    Candidate, Controller, Decision, ExplorationShare, InitialRule, LosslessReceipt, Reason,
    SelectionTable, Site, Tie, Tuning, MAX_COST,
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

/// Where the planted seed costs are said to come from.
const SOURCE: Digest32 = Digest32([7; 32]);

fn source(seeds: &[Option<u64>]) -> Option<Digest32> {
    seeds.iter().any(Option::is_some).then_some(SOURCE)
}

fn pair(seed_a: Option<u64>, seed_b: Option<u64>) -> Vec<Candidate> {
    vec![
        Candidate {
            variant: a(),
            receipt: LosslessReceipt::FamilyDefinition,
            seed_cost: seed_a,
        },
        Candidate {
            variant: b(),
            receipt: LosslessReceipt::FamilyEqualRows,
            seed_cost: seed_b,
        },
    ]
}

const HYSTERESIS: u16 = 50;
const COOLDOWN: u32 = 16;
const STALE_AFTER: u32 = 64;
const WINDOW: u16 = 8;
const W: usize = WINDOW as usize;

/// Hysteresis 5 %, cool-down 16 steps, stale after 64 steps, window 8 runs.
fn tuning(exploration: u16) -> Tuning {
    Tuning::new(
        ExplorationShare::new(exploration).unwrap(),
        HYSTERESIS,
        COOLDOWN,
        STALE_AFTER,
        WINDOW,
    )
    .unwrap()
}

fn controller(seed_a: Option<u64>, seed_b: Option<u64>, exploration: u16, rng: u64) -> Controller {
    Controller::new(
        &policy(),
        site(),
        pair(seed_a, seed_b),
        tuning(exploration),
        rng,
        source(&[seed_a, seed_b]),
    )
    .unwrap()
}

struct Step {
    decision: Decision,
    chosen_after: VariantId,
    /// The dwell after the step.
    dwell: u32,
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
                dwell: c.dwell(),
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

/// A deterministic jitter of at most `per_mille` thousandths around `base`,
/// uniform, one stream per `salt`.
fn jitter(base: u64, per_mille: u64, step: u64, variant: VariantId, salt: u64) -> u64 {
    let mut x = step
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(u64::from(variant.0).wrapping_mul(0xD1B5_4A32_D192_ED03))
        .wrapping_add(salt.wrapping_mul(0x94D0_49BB_1331_11EB));
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    let span = base * per_mille / 1_000;
    base - span + x % (2 * span + 1)
}

fn reasons(steps: &[Step]) -> Vec<(VariantId, Reason)> {
    steps
        .iter()
        .map(|s| (s.decision.variant, s.decision.reason))
        .collect()
}

#[test]
fn a_variant_with_no_measurement_is_run_before_it_is_ranked_and_one_sample_is_no_ranking() {
    let mut c = controller(None, None, 0, 1);
    let steps = run(&mut c, 2 * WINDOW as u64 + 1, |_, v| {
        if v == a() {
            900
        } else {
            600
        }
    });
    let got = reasons(&steps);
    assert_eq!(got[0], (a(), Reason::Unmeasured));
    assert_eq!(got[1], (b(), Reason::Unmeasured));
    // B leads on one sample; it is run until its window is full.
    assert!(got[2..=W].iter().all(|r| *r == (b(), Reason::Confirm)));
    // Then A, the chosen one, until its window is full as well.
    assert!(got[W + 1..2 * W]
        .iter()
        .all(|r| *r == (a(), Reason::Exploit)));
    assert!(steps[..2 * W - 1].iter().all(|s| s.chosen_after == a()));
    assert_eq!(steps[2 * W - 1].chosen_after, b());
    assert_eq!(got[2 * W], (b(), Reason::Exploit));
    let first = c.ledger().receipts()[0].body();
    assert_eq!((first.predicted, first.error), (None, 0));
}

#[test]
fn a_seed_alone_does_not_switch_the_controller() {
    // A is seeded cheaper; B has no measurement and measures cheaper. The
    // switch waits for a full window of each in this run, since a seed is
    // stale.
    let mut c = controller(Some(1_000), None, 0, 1);
    assert_eq!(c.chosen(), a());
    let steps = run(&mut c, 2 * WINDOW as u64, |_, v| {
        if v == a() {
            1_000
        } else {
            500
        }
    });
    let got = reasons(&steps);
    assert_eq!(got[0], (b(), Reason::Unmeasured));
    assert!(got[1..W].iter().all(|r| *r == (b(), Reason::Confirm)));
    assert!(got[W..].iter().all(|r| *r == (a(), Reason::Exploit)));
    assert!(steps[..2 * W - 1].iter().all(|s| s.chosen_after == a()));
    assert_eq!(steps[2 * W - 1].chosen_after, b());
}

#[test]
fn the_controller_moves_off_a_variant_that_alone_slowed_within_the_stated_bound() {
    let mut c = controller(Some(1_000), Some(1_100), 0, 1);
    let warm = run(&mut c, 20, |_, v| if v == a() { 1_000 } else { 1_100 });
    assert!(warm.iter().all(|s| s.decision.variant == a()));
    let bound = u64::from(tuning(0).slowdown_response_bound());
    assert_eq!(bound, 16);
    let after = run(&mut c, bound, |_, v| if v == a() { 2_000 } else { 1_100 });
    let at = after
        .iter()
        .position(|s| s.chosen_after == b())
        .unwrap_or_else(|| panic!("still on the slowed variant after {bound} steps"));
    assert_eq!(at as u64, bound - 1);
    // The stale belief of B was confirmed by a full window before the switch.
    let confirming = after
        .iter()
        .filter(|s| {
            s.decision
                == Decision {
                    variant: b(),
                    reason: Reason::Confirm,
                }
        })
        .count();
    assert_eq!(confirming, W);
}

#[test]
fn a_candidate_exactly_at_the_edge_of_the_band_does_not_lead() {
    // Hysteresis 50 of 1000: against a chosen variant at 1,000 the edge is
    // 950. At the edge nothing leads; one below it does.
    for (b_cost, moves) in [(950u64, false), (949, true)] {
        let mut c = controller(Some(900), Some(b_cost), 0, 1);
        assert_eq!(c.chosen(), a());
        let steps = run(&mut c, 200, |_, v| if v == a() { 1_000 } else { b_cost });
        assert_eq!(
            steps.iter().any(|s| s.decision.variant == b()),
            moves,
            "{b_cost}"
        );
        assert_eq!(c.chosen() == b(), moves, "{b_cost}");
    }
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
fn two_variants_of_equal_mean_cost_do_not_flap_under_noise_wider_than_the_band() {
    // The band is 5 %. Uniform noise of 3, 6, 10 and 20 % each way, 5 % and
    // 10 % exploration, eight streams each, 5,000 steps: no switch.
    for per_mille in [30, 60, 100, 200] {
        for exploration in [50, 100] {
            for salt in 0..8 {
                let mut c = controller(None, None, exploration, 7 + salt);
                let steps = run(&mut c, 5_000, |step, v| {
                    jitter(1_000, per_mille, step, v, salt)
                });
                assert_eq!(
                    switches(a(), &steps),
                    0,
                    "noise {per_mille}/1000, exploration {exploration}/1000, stream {salt}"
                );
                // Exploration did run the other variant.
                assert!(steps.iter().any(|s| s.decision.reason == Reason::Explore));
            }
        }
    }
}

#[test]
fn a_candidate_whose_mean_is_inside_the_band_is_not_switched_to() {
    // B is chosen (the lower seed) and costs 1,000 on every run.
    // 1. A alternates 800 and 1,250 step by step: its mean, 1,025, is 2.5 %
    //    above B's, and every other sample of it is 20 % below.
    // 2. A is 3 % dearer on average under 10 % noise each way.
    // 3. A is 3 % cheaper on average under 10 % noise each way: inside the
    //    band, so B stays.
    type Cost = Box<dyn Fn(u64, VariantId, u64) -> u64>;
    let alternating: Cost = Box::new(|step, v, _| match (v == a(), step % 2) {
        (false, _) => 1_000,
        (true, 0) => 800,
        (true, _) => 1_250,
    });
    let dearer: Cost =
        Box::new(|step, v, salt| jitter(if v == a() { 1_030 } else { 1_000 }, 100, step, v, salt));
    let cheaper: Cost =
        Box::new(|step, v, salt| jitter(if v == a() { 970 } else { 1_000 }, 100, step, v, salt));
    for (name, cost) in [
        ("alternating", alternating),
        ("dearer", dearer),
        ("cheaper", cheaper),
    ] {
        for exploration in [50, 100] {
            for salt in 0..8 {
                let mut c = controller(Some(1_100), Some(1_000), exploration, 7 + salt);
                assert_eq!(c.chosen(), b());
                let steps = run(&mut c, 5_000, |step, v| cost(step, v, salt));
                assert_eq!(
                    switches(b(), &steps),
                    0,
                    "{name}, exploration {exploration}/1000, stream {salt}"
                );
                // A was run, and run to confirm, without taking B's place.
                assert!(steps.iter().any(|s| s.decision.variant == a()));
            }
        }
    }
}

/// A's cost on a square wave of `period` steps, 800 then 1,250; B's is 1,000.
fn square(period: u64) -> impl Fn(u64, VariantId) -> u64 {
    move |step, v| {
        if v != a() {
            1_000
        } else if (step / (period / 2)).is_multiple_of(2) {
            800
        } else {
            1_250
        }
    }
}

#[test]
fn a_level_shorter_than_the_window_is_never_followed() {
    // Periods 4 and 8: A holds each level for 2 and 4 runs, the window is 8.
    for period in [4, 8] {
        for exploration in [50, 100] {
            let mut c = controller(Some(1_100), Some(1_000), exploration, 7);
            let steps = run(&mut c, 5_000, square(period));
            assert_eq!(switches(b(), &steps), 0, "period {period}");
        }
    }
}

#[test]
fn a_series_that_keeps_alternating_between_two_levels_is_followed_at_most_once_per_ceiling() {
    // Periods 32 and 64: A holds each level for 16 and 32 runs, longer than
    // the window, so each level can be confirmed. Following it would switch
    // once per level, 312 and 156 times in 5,000 steps. Each choice is left
    // before it held twice the dwell, so the dwell doubles, up to its
    // ceiling (version 4: stale_after, 64), and from there the switches are
    // at least that far apart. Version 3 (no ceiling) counted 17, 9, 9 and
    // 9; version 4 counts 52, 57, 52 and 56 (SC-8, preregistered at most
    // 81: 5,000 / 64 plus the doublings from 16).
    let ceiling = tuning(0).dwell_ceiling();
    assert_eq!(ceiling, STALE_AFTER);
    for (period, exploration) in [(32, 50), (32, 100), (64, 50), (64, 100)] {
        let mut c = controller(Some(1_100), Some(1_000), exploration, 7);
        let steps = run(&mut c, 5_000, square(period));
        let n = switches(b(), &steps);
        println!("period {period}, exploration {exploration}/1000: {n} switches");
        assert!(
            (2..=81).contains(&n),
            "period {period}, exploration {exploration}/1000: {n} switches"
        );
        assert_eq!(c.dwell(), ceiling);
        // Once at the ceiling, no two switches are closer than it.
        let at: Vec<usize> = (1..steps.len())
            .filter(|&i| steps[i].chosen_after != steps[i - 1].chosen_after)
            .collect();
        let from = steps
            .iter()
            .position(|s| s.dwell == ceiling)
            .expect("the dwell reached its ceiling");
        for w in at.windows(2).filter(|w| w[0] > from) {
            assert!(w[1] - w[0] >= ceiling as usize, "switches at {w:?}");
        }
    }
}

#[test]
fn a_level_exactly_as_long_as_the_window_is_the_edge_of_the_rule() {
    // Period 16: A holds each level for 8 runs, the window. A switch to it
    // needs a confirming run that starts on the first run of a cheap level,
    // which exploration hits now and then, and A is left again only on the
    // one step in 16 on which its window holds a whole dear level. Each
    // such pair doubles the dwell, and a long hold between two of them
    // gives nothing back, up to the dwell's ceiling. Version 3 counted 9
    // and 11; version 4 (ceiling 64) counts 36 and 28, under the preregistered
    // bound of 81. While A is chosen the run pays A's mean, 2.5 % above B's:
    // inside the band, which is all a band promises.
    for exploration in [50, 100] {
        let mut c = controller(Some(1_100), Some(1_000), exploration, 7);
        let steps = run(&mut c, 5_000, square(16));
        let n = switches(b(), &steps);
        println!("square(16), exploration {exploration}/1000: {n} switches");
        assert!(n <= 81, "exploration {exploration}/1000: {n}");
    }
}

#[test]
fn the_dwell_doubles_on_a_choice_left_early_and_halves_on_one_that_held() {
    // One variant costs 1,000 and the other 2,000; the test swaps them
    // right after a switch, or after a long hold. Exploration at 20 % keeps
    // the other variant's window current.
    let mut c = controller(Some(1_000), Some(2_000), 200, 1);
    let cheap = std::cell::Cell::new(a());
    let go = |c: &mut Controller, steps: u64| {
        run(
            c,
            steps,
            |_, v| if v == cheap.get() { 1_000 } else { 2_000 },
        );
    };
    // Steps the choice was held for, from its switch to the next one.
    let until_switch = |c: &mut Controller, held: &mut u64| {
        let from = c.chosen();
        while c.chosen() == from {
            go(c, 1);
            *held += 1;
            assert!(*held < 2 * LONG);
        }
    };
    go(&mut c, 40);
    assert_eq!((c.chosen(), c.dwell()), (a(), COOLDOWN));
    // First switch: no choice was held before it, the dwell stays.
    cheap.set(b());
    until_switch(&mut c, &mut 0);
    assert_eq!((c.chosen(), c.dwell()), (b(), COOLDOWN));

    const LONG: u64 = 20_000;
    let (mut doubled, mut kept, mut halved, mut floored, mut capped) = (0, 0, 0, 0, 0);
    // Whether the choice before the present one held.
    let mut settled = true;
    // What the test does before swapping: nothing, or a long hold.
    for hold in [0, 0, 0, LONG, 0, LONG, LONG, LONG, LONG, LONG, LONG, LONG] {
        let before = c.dwell();
        let mut held = hold;
        go(&mut c, hold);
        cheap.set(if cheap.get() == a() { b() } else { a() });
        until_switch(&mut c, &mut held);
        // No switch inside the dwell.
        assert!(held >= u64::from(before), "held {held}, dwell {before}");
        let regime = held >= 2 * u64::from(before);
        let expected = if !regime && before * 2 > STALE_AFTER {
            // Version 4: the dwell stops at its ceiling.
            capped += 1;
            STALE_AFTER
        } else if !regime {
            doubled += 1;
            before * 2
        } else if !settled {
            // One long hold after a short one gives nothing back.
            kept += 1;
            before
        } else if before / 2 >= COOLDOWN {
            halved += 1;
            before / 2
        } else {
            floored += 1;
            COOLDOWN
        };
        settled = regime;
        assert_eq!(c.dwell(), expected, "held {held}, dwell before {before}");
        // The receipt carries the dwell as it stands after its step.
        assert_eq!(c.ledger().receipts().last().unwrap().body().dwell, expected);
    }
    assert!(
        doubled >= 2 && capped >= 1 && kept >= 2 && halved >= 2 && floored >= 1,
        "{doubled} {capped} {kept} {halved} {floored}"
    );
    assert_eq!(c.dwell(), COOLDOWN);
}

/// Finding N1 (evidence/review/sv8-join-R15.txt S7): deliberate swaps
/// right after each switch pump the dwell; a genuine 4x slowdown of the
/// variant chosen right after the last of them is left within
/// `worst_slowdown_response` (ceiling 64 + 2 x window = 80 steps). Version 3
/// took 32,767 steps in the review's S7. Measured: left after 64 steps, as
/// soon as the dwell (at its ceiling) passed.
#[test]
fn a_pumped_dwell_stops_at_its_ceiling_and_a_real_slowdown_is_still_left_in_bounded_steps() {
    let t = tuning(0);
    assert_eq!(
        t.worst_slowdown_response(),
        STALE_AFTER + 2 * u32::from(WINDOW)
    );
    // Exploration at 20 % keeps the other variant's window current, as in
    // the doubling test; without it a dear chosen variant is left only when
    // the other was last seen cheap.
    let mut c = controller(Some(1_000), Some(2_000), 200, 1);
    let cheap = std::cell::Cell::new(a());
    let dear = std::cell::Cell::new(2_000u64);
    let go = |c: &mut Controller| {
        run(
            c,
            1,
            |_, v| if v == cheap.get() { 1_000 } else { dear.get() },
        );
    };
    for _ in 0..40 {
        go(&mut c);
    }
    let swap = |c: &mut Controller| {
        cheap.set(if cheap.get() == a() { b() } else { a() });
        let from = c.chosen();
        let mut held = 0u64;
        while c.chosen() == from {
            go(c);
            held += 1;
            assert!(held < 100_000, "never left");
        }
        held
    };
    for _ in 0..12 {
        swap(&mut c);
    }
    assert_eq!(
        c.dwell(),
        t.dwell_ceiling(),
        "the dwell is pumped to its ceiling"
    );
    // Right after the last switch the chosen variant becomes 4x dearer.
    dear.set(4_000);
    let held = swap(&mut c);
    println!("N1: a 4x slowdown after a pumped dwell is left after {held} steps");
    assert!(
        held <= u64::from(t.worst_slowdown_response()),
        "held {held}"
    );
    assert_eq!(held, 64, "the measured response moved");
}

/// Finding N2, the incumbent lock, stated and shown: a chosen variant with
/// a cheap phase in every window is never left, whatever its mean. A at
/// 800 for 6 steps then 2,000 for 6 (mean 1,400), B steady at 1,000, A
/// chosen: kept for all 5,000 steps under exploration, paying 40 % over
/// fixed B (the review's S2 measured +36 % to +38 %). Not changed by
/// version 4; held to PR-SV8-1's kill criterion on real timings.
#[test]
fn a_chosen_variant_with_a_cheap_phase_in_every_window_is_never_left() {
    for exploration in [50, 100] {
        let mut c = controller(Some(900), Some(1_000), exploration, 7);
        let cost = |step: u64, v: VariantId| {
            if v != a() {
                1_000
            } else if (step / 6).is_multiple_of(2) {
                800
            } else {
                2_000
            }
        };
        let steps = run(&mut c, 5_000, cost);
        assert_eq!(switches(a(), &steps), 0, "exploration {exploration}/1000");
    }
}

/// Finding N3, the price of the stated limits, measured under version 4 on
/// the review's S2 series: A alternates 800 with a dear level every `half`
/// steps, B steady at 1,000, B chosen first. The excess is the
/// controller's total planted cost against the cheaper fixed arm, in
/// thousandths (negative: it beat both). Version 3's figures, from the
/// review (S2): 800/1250 at half 8 to 12, 0 to +30; at half 16 to 64, -11
/// to -35; 800/2000 at half 8 to 12, +117 to +247; at 16 to 64, +48 to +146.
#[test]
fn the_price_of_the_stated_limits_under_version_4() {
    let mut got = Vec::new();
    for (dear, half) in [(1_250u64, 8u64), (1_250, 16), (2_000, 8), (2_000, 16)] {
        for exploration in [50u16, 100] {
            let mut c = controller(Some(1_100), Some(1_000), exploration, 7);
            let cost = move |step: u64, v: VariantId| {
                if v != a() {
                    1_000
                } else if (step / half).is_multiple_of(2) {
                    800
                } else {
                    dear
                }
            };
            let first = c.step();
            let steps = run(&mut c, 5_000, cost);
            let paid: u64 = steps
                .iter()
                .enumerate()
                .map(|(i, s)| cost(first + i as u64, s.decision.variant))
                .sum();
            let fixed = |v| (first..first + 5_000).map(|k| cost(k, v)).sum::<u64>();
            let best = fixed(a()).min(fixed(b()));
            let excess = (paid as i64 - best as i64) * 1_000 / best as i64;
            println!(
                "N3: A 800/{dear}, half {half}, exploration {exploration}/1000: {} switches, excess {excess}/1000",
                switches(b(), &steps)
            );
            got.push(excess);
        }
    }
    assert_eq!(got, PRICE_V4, "the measured price moved");
}

/// Measured 2026-12-19 (SC-8): 800/1250 half 8: +7, 0; half 16: -6, -14;
/// 800/2000 half 8: +126, +116; half 16: +114, +112 (exploration 50, 100).
const PRICE_V4: [i64; 8] = [7, 0, -6, -14, 126, 116, 114, 112];

#[test]
fn the_controller_returns_to_a_recovered_variant_once_a_run_shows_it() {
    let mut c = controller(Some(1_000), Some(1_100), 100, 3);
    run(&mut c, 20, |_, v| if v == a() { 1_000 } else { 1_100 });
    run(&mut c, 60, |_, v| if v == a() { 2_000 } else { 1_100 });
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
    let bound = tuning(0).recovery_response_bound() as usize;
    assert_eq!(bound, W);
    assert_eq!(back - seen, bound - 1, "seen at {seen}, back at {back}");
    assert_eq!(c.chosen(), a());
}

#[test]
fn a_confirmed_belief_that_went_stale_is_confirmed_again_before_a_switch() {
    let mut c = controller(None, None, 0, 1);
    // B is confirmed and chosen, then slows; A is confirmed and chosen back.
    run(&mut c, 2 * WINDOW as u64, |_, v| {
        if v == a() {
            1_000
        } else {
            500
        }
    });
    assert_eq!(c.chosen(), b());
    run(&mut c, 40, |_, v| if v == a() { 1_000 } else { 3_000 });
    assert_eq!(c.chosen(), a());
    // B's window is full. A hundred steps later it is stale.
    let quiet = run(&mut c, 100, |_, v| if v == a() { 1_000 } else { 3_000 });
    assert!(quiet.iter().all(|s| s.decision.variant == a()));
    let old = c.belief(b()).unwrap();
    assert_eq!(old, 3_000);
    // A slows far past B's old belief; B in truth is slower still.
    let after = run(&mut c, 40, |_, v| if v == a() { 4 * old } else { 8 * old });
    assert_eq!(
        after
            .iter()
            .filter(|s| s.decision
                == Decision {
                    variant: b(),
                    reason: Reason::Confirm
                })
            .count(),
        1
    );
    assert_eq!(switches(a(), &after), 0);
}

#[test]
fn a_chosen_variant_that_went_stale_starts_its_window_anew_before_a_switch() {
    // Three candidates. Stale after 8 steps, window 8, cool-down 1.
    let c3 = KernelVariant::MlxQmm.id();
    let mut ids = [a(), b(), c3];
    ids.sort();
    let candidates: Vec<Candidate> = ids
        .iter()
        .map(|&variant| Candidate {
            variant,
            receipt: LosslessReceipt::FamilyDefinition,
            seed_cost: None,
        })
        .collect();
    let tuning = Tuning::new(ExplorationShare::NONE, HYSTERESIS, 1, 8, 8).unwrap();
    let mut c = Controller::new(&policy(), site(), candidates, tuning, 1, None).unwrap();
    let chosen = c.chosen();
    assert_eq!(chosen, ids[0]);
    // Steps 0 to 2 measure all three: the chosen one costs 1,000, the
    // others 500. The second leads and is confirmed on steps 3 to 10. The
    // chosen variant's one sample, of step 0, is stale by step 11, so its
    // window starts anew there and is full at step 18: the switch. Had the
    // stale sample been kept, the window would be full at step 17.
    let steps = run(&mut c, 30, |_, v| if v == chosen { 1_000 } else { 500 });
    let got = reasons(&steps);
    assert!(got[3..=10].iter().all(|r| *r == (ids[1], Reason::Confirm)));
    assert!(got[11..=18].iter().all(|r| *r == (chosen, Reason::Exploit)));
    assert_eq!(
        steps.iter().position(|s| s.chosen_after != chosen),
        Some(18)
    );
    assert_eq!(c.chosen(), ids[1]);
}

#[test]
fn the_chosen_window_slides_across_a_step_another_candidate_took() {
    let mut c = controller(None, None, 0, 1);
    let costs = [1_000, 5_000, 1_400, 1_201];
    for (step, cost) in costs.into_iter().enumerate() {
        c.decide(step as u64).unwrap();
        c.record(cost).unwrap();
    }
    // Step 1 ran B. A's window holds its steps 0, 2 and 3; the belief is
    // their mean, rounded down.
    assert_eq!(c.belief(a()), Some((1_000 + 1_400 + 1_201) / 3));
    assert_eq!(c.belief(b()), Some(5_000));
    // The window holds the last 8 runs, no more.
    run(&mut c, 8, |_, _| 2_000);
    assert_eq!(c.belief(a()), Some(2_000));
}

#[test]
fn a_window_of_a_variant_that_is_not_chosen_holds_consecutive_runs_only() {
    // B is chosen. A is explored now and then: each run that does not
    // follow a run of A starts A's window anew.
    let mut c = controller(Some(2_000), Some(1_000), 200, 5);
    let mut last_a: Option<u64> = None;
    let mut window: Vec<u64> = Vec::new();
    for step in 0..400u64 {
        let d = c.decide(step).unwrap();
        let cost = 1_500 + step;
        c.record(cost).unwrap();
        if d.variant == a() {
            if last_a != Some(step.wrapping_sub(1)) {
                window.clear();
            }
            window.push(cost);
            if window.len() > W {
                window.remove(0);
            }
            last_a = Some(step);
            assert_eq!(
                c.belief(a()),
                Some(window.iter().sum::<u64>() / window.len() as u64)
            );
        }
        assert_eq!(c.chosen(), b());
    }
    assert!(last_a.is_some());
}

#[test]
fn no_second_switch_is_made_inside_the_cool_down() {
    let mut c = controller(None, None, 0, 1);
    // Steps 0 to 15 measure and confirm; the switch to B is at step 15.
    let first = run(&mut c, 2 * WINDOW as u64, |_, v| {
        if v == a() {
            1_000
        } else {
            500
        }
    });
    assert_eq!(first[2 * W - 1].chosen_after, b());
    // B is now far dearer than A, at once. Its window shows it after 8
    // runs, A is confirmed after 8 more: 16 steps, the cool-down exactly.
    let after = run(&mut c, 40, |_, v| if v == a() { 1_000 } else { 9_000 });
    let back = after.iter().position(|s| s.chosen_after == a()).unwrap();
    assert_eq!(back, COOLDOWN as usize - 1);

    // With a cool-down of 40 the same series switches back 40 steps after
    // the first switch, not at 16.
    let long = Tuning::new(ExplorationShare::NONE, HYSTERESIS, 40, STALE_AFTER, WINDOW).unwrap();
    let mut c = Controller::new(&policy(), site(), pair(None, None), long, 1, None).unwrap();
    run(&mut c, 2 * WINDOW as u64, |_, v| {
        if v == a() {
            1_000
        } else {
            500
        }
    });
    assert_eq!(c.chosen(), b());
    let after = run(&mut c, 80, |_, v| if v == a() { 1_000 } else { 9_000 });
    let back = after.iter().position(|s| s.chosen_after == a()).unwrap();
    assert_eq!(back, 39);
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
fn candidates_are_taken_by_variant_id_whatever_order_they_are_given_in() {
    // B first, with the lower seed.
    let mut given = pair(Some(900), Some(700));
    given.reverse();
    assert_eq!(given[0].variant, b());
    let mut c = Controller::new(&policy(), site(), given, tuning(0), 1, Some(SOURCE)).unwrap();
    assert_eq!(c.chosen(), b());
    assert_eq!((c.belief(a()), c.belief(b())), (Some(900), Some(700)));
    assert_eq!(
        c.candidates().iter().map(|c| c.variant).collect::<Vec<_>>(),
        vec![a(), b()]
    );
    let d = c.decide(0).unwrap();
    assert_eq!(d.variant, b());
    let r = c.record(650).unwrap();
    assert_eq!(r.body().predicted, Some(700));
    assert_eq!(r.body().receipt, LosslessReceipt::FamilyEqualRows);
}

#[test]
fn an_exact_tie_is_named_and_never_moves_the_choice() {
    // The first choice. The header names the rule that made it.
    let rule = |seed_a, seed_b| {
        let c = controller(seed_a, seed_b, 0, 1);
        let h = c.ledger().header().clone();
        (h.initial, h.initial_rule)
    };
    assert_eq!(rule(Some(900), Some(700)), (b(), InitialRule::LowestSeed));
    assert_eq!(
        rule(Some(700), Some(700)),
        (a(), InitialRule::SeedTieByLowerId)
    );
    assert_eq!(rule(None, None), (a(), InitialRule::NoSeedByLowerId));
    assert_eq!(rule(None, Some(700)), (b(), InitialRule::LowestSeed));
    let only = Controller::new(
        &policy(),
        site(),
        pair(None, None)[1..].to_vec(),
        tuning(0),
        1,
        None,
    )
    .unwrap();
    assert_eq!(
        (
            only.ledger().header().initial,
            only.ledger().header().initial_rule
        ),
        (b(), InitialRule::Only)
    );

    // Exactly equal measured costs, with exploration: the choice never
    // moves, and no receipt reports a tie, since no candidate led.
    let mut c = controller(Some(700), Some(700), 100, 1);
    let steps = run(&mut c, 2_000, |_, _| 700);
    assert_eq!(switches(a(), &steps), 0);
    assert!(steps.iter().any(|s| s.decision.variant == b()));
    assert!(c
        .ledger()
        .receipts()
        .iter()
        .all(|r| r.body().tie == Tie::None));

    // Two leading candidates of equal cost: the lower id is confirmed and
    // switched to, and the receipts of those steps name the tie.
    let c3 = KernelVariant::MlxQmm.id();
    let mut ids = [a(), b(), c3];
    ids.sort();
    let seeds = [Some(500), Some(900), Some(900)];
    let candidates: Vec<Candidate> = ids
        .iter()
        .zip(seeds)
        .map(|(&variant, seed_cost)| Candidate {
            variant,
            receipt: LosslessReceipt::FamilyDefinition,
            seed_cost,
        })
        .collect();
    let mut c = Controller::new(&policy(), site(), candidates, tuning(0), 1, Some(SOURCE)).unwrap();
    assert_eq!(c.chosen(), ids[0]);
    // The chosen one costs 2,000 in truth, both others 900.
    let chosen = ids[0];
    let steps = run(&mut c, 2 * WINDOW as u64, |_, v| {
        if v == chosen {
            2_000
        } else {
            900
        }
    });
    assert_eq!(c.chosen(), ids[1]);
    let bodies: Vec<_> = c.ledger().receipts().iter().map(|r| *r.body()).collect();
    let mut before = chosen;
    for (s, body) in steps.iter().zip(&bodies) {
        // The tie is met where the leader is picked: on each confirming
        // run, and on the step of the switch.
        let confirm = s.decision.reason == Reason::Confirm;
        let switched = body.chosen != before;
        before = body.chosen;
        assert_eq!(
            body.tie == Tie::LeadersByLowerId,
            confirm || switched,
            "{body:?}"
        );
        if confirm {
            assert_eq!(s.decision.variant, ids[1]);
        }
    }
    assert_eq!(bodies.last().unwrap().chosen, ids[1]);
    assert_eq!(bodies.last().unwrap().tie, Tie::LeadersByLowerId);
}

#[test]
fn costs_up_to_the_largest_are_compared_without_wrapping() {
    // A product of a cost and 1,000 does not fit 64 bits here. B is chosen
    // (the only seed) and costs the largest cost; A has no seed, so it runs.
    let big = MAX_COST;
    // A at a little over 95 % of B: inside the band.
    let near = big / 1_000 * 951;
    let mut c = controller(None, Some(big - 1), 0, 1);
    assert_eq!(c.chosen(), b());
    let steps = run(&mut c, 200, |_, v| if v == a() { near } else { big });
    assert_eq!(switches(b(), &steps), 0);
    assert_eq!(c.belief(a()), Some(near));
    // A at a little under 95 %: outside it.
    let under = big / 1_000 * 949;
    let mut c = controller(None, Some(big - 1), 0, 1);
    let steps = run(&mut c, 200, |_, v| if v == a() { under } else { big });
    assert_eq!(switches(b(), &steps), 1);
    assert_eq!(c.chosen(), a());
    // The mean of a window of the largest costs does not wrap either.
    assert_eq!(c.belief(b()), Some(big));
    // The signed error of the largest miss fits the receipt.
    let mut c = controller(Some(big), None, 0, 1);
    c.decide(0).unwrap();
    c.record(big).unwrap();
    let d = c.decide(1).unwrap();
    assert_eq!(d.variant, a());
    let r = c.record(1).unwrap();
    assert_eq!(r.body().predicted, Some(big));
    assert_eq!(r.body().error, 1 - big as i64);
}

#[test]
fn the_same_seed_and_stream_give_the_same_ledger_and_another_seed_does_not() {
    let stream = |step: u64, v: VariantId| jitter(1_000 + 40 * u64::from(v.0 % 3), 100, step, v, 0);
    let go = |rng: u64| {
        let mut c = controller(None, None, 200, rng);
        run(&mut c, 600, stream);
        c.ledger().replay(&policy()).unwrap();
        c.ledger().head()
    };
    assert_eq!(go(5), go(5));
    assert_ne!(go(5), go(6));
}

#[test]
fn the_header_holds_what_a_replay_needs_and_every_part_of_it_is_hashed() {
    let c = controller(Some(1_000), Some(2_000), 30, 9);
    let h = c.ledger().header().clone();
    assert_eq!(h.site, site());
    assert_eq!(h.tuning, tuning(30));
    assert_eq!(h.rng_seed, 9);
    assert_eq!(h.seeds_from, Some(SOURCE));
    assert_eq!(h.candidates, pair(Some(1_000), Some(2_000)));
    assert_eq!((h.initial, h.initial_rule), (a(), InitialRule::LowestSeed));
    // An empty ledger's head is the header's digest.
    assert_eq!(c.ledger().head(), h.digest());

    let digest_of = |seed_b, exploration, rng, from| {
        Controller::new(
            &policy(),
            site(),
            pair(Some(1_000), seed_b),
            tuning(exploration),
            rng,
            from,
        )
        .unwrap()
        .ledger()
        .head()
    };
    let base = digest_of(Some(2_000), 30, 9, Some(SOURCE));
    assert_eq!(base, h.digest());
    // A seed that never runs, the exploration share, the rng seed, the
    // source of the seeds: each changes the header's digest.
    assert_ne!(digest_of(Some(2_001), 30, 9, Some(SOURCE)), base);
    assert_ne!(digest_of(None, 30, 9, Some(SOURCE)), base);
    assert_ne!(digest_of(Some(2_000), 31, 9, Some(SOURCE)), base);
    assert_ne!(digest_of(Some(2_000), 30, 10, Some(SOURCE)), base);
    assert_ne!(digest_of(Some(2_000), 30, 9, Some(Digest32([8; 32]))), base);
    // The receipt marker of a candidate.
    let mut other = pair(Some(1_000), Some(2_000));
    other[1].receipt = LosslessReceipt::FamilyDefinition;
    let c = Controller::new(&policy(), site(), other, tuning(30), 9, Some(SOURCE)).unwrap();
    assert_ne!(c.ledger().head(), base);
}

#[test]
fn the_receipt_carries_the_controllers_own_prediction_the_signed_error_and_the_tuning() {
    let mut c = controller(Some(1_000), Some(2_000), 0, 1);
    c.decide(0).unwrap();
    let r = c.record(1_400).unwrap();
    let body = r.body();
    assert_eq!(body.prev, c.ledger().header().digest());
    assert_eq!(body.predicted, Some(1_000));
    assert_eq!(body.measured, 1_400);
    assert_eq!(body.error, 400);
    assert_eq!(
        (body.ran, body.reason, body.site),
        (a(), Reason::Exploit, site())
    );
    assert_eq!(body.tuning, tuning(0));
    assert_eq!((body.tie, body.dwell), (Tie::None, COOLDOWN));
    // A seed is replaced by the first measurement, not averaged with it.
    assert_eq!(c.belief(a()), Some(1_400));
    c.decide(1).unwrap();
    let r = c.record(1_000).unwrap();
    assert_eq!(r.body().error, -400);
    assert_eq!(c.belief(a()), Some(1_200));
    // The tuning is in the hashed bytes of the receipt itself: with the
    // same chain behind it, another window gives another digest.
    let mut body = *c.ledger().receipts()[0].body();
    let digest = om_regulator::selection_body_digest(&body);
    assert_eq!(digest, c.ledger().receipts()[0].digest());
    body.tuning =
        Tuning::new(ExplorationShare::NONE, HYSTERESIS, COOLDOWN, STALE_AFTER, 9).unwrap();
    assert_ne!(om_regulator::selection_body_digest(&body), digest);
}

#[test]
fn a_long_run_is_not_refused() {
    let mut c = controller(None, None, 10, 1);
    run(&mut c, 50_000, |step, v| jitter(1_000, 20, step, v, 0));
    assert_eq!(c.step(), 50_000);
    assert_eq!(c.ledger().len(), 50_000);
}

#[test]
fn an_id_the_kernel_vocabulary_does_not_hold_is_refused_by_name() {
    let p = policy();
    let t = tuning(0);
    let new = |site: Site, candidates: Vec<Candidate>| {
        Controller::new(&p, site, candidates, t, 1, None)
            .unwrap_err()
            .to_string()
    };
    let e = new(
        Site {
            operation: OperationId(999),
            band: site().band,
        },
        pair(None, None),
    );
    assert!(
        e.contains("operation id is not in the kernel vocabulary"),
        "{e}"
    );
    assert!(e.contains("operation=999"), "{e}");
    let e = new(
        Site {
            operation: site().operation,
            band: BandId(65_535),
        },
        pair(None, None),
    );
    assert!(e.contains("band id is not in the kernel vocabulary"), "{e}");
    assert!(e.contains("band=65535"), "{e}");
    // The band's own refusal is kept in the text.
    assert!(e.contains("kernel.band"), "{e}");
    for unknown in [9_999, 9_998] {
        let mut candidates = pair(None, None);
        candidates[1].variant = VariantId(unknown);
        let e = new(site(), candidates);
        assert!(
            e.contains("variant id is not in the kernel vocabulary"),
            "{e}"
        );
        assert!(e.contains(&format!("variant={unknown}")), "{e}");
    }
    // Every id of the vocabulary is taken.
    for operation in Operation::ALL {
        for variant in KernelVariant::ALL {
            let site = Site {
                operation: operation.id(),
                band: site().band,
            };
            let one = vec![Candidate {
                variant: variant.id(),
                receipt: LosslessReceipt::FamilyDefinition,
                seed_cost: None,
            }];
            Controller::new(&p, site, one, t, 1, None).unwrap();
        }
    }
}

#[test]
fn misuse_is_refused_by_name() {
    let p = policy();
    let t = tuning(0);
    let e = Controller::new(&p, site(), Vec::new(), t, 1, None).unwrap_err();
    assert!(e.to_string().contains("no candidate variant"), "{e}");
    let mut twice = pair(None, None);
    twice[1].variant = a();
    let e = Controller::new(&p, site(), twice, t, 1, None).unwrap_err();
    assert!(e.to_string().contains("listed twice"), "{e}");
    let e = Controller::new(&p, site(), pair(Some(0), None), t, 1, Some(SOURCE)).unwrap_err();
    assert!(e.to_string().contains("seed cost of zero"), "{e}");
    let e = Controller::new(
        &p,
        site(),
        pair(Some(MAX_COST + 1), None),
        t,
        1,
        Some(SOURCE),
    )
    .unwrap_err();
    assert!(e.to_string().contains("above the largest cost"), "{e}");
    Controller::new(&p, site(), pair(Some(MAX_COST), None), t, 1, Some(SOURCE)).unwrap();
    // A seed with no stated source, and a source with no seed.
    let e = Controller::new(&p, site(), pair(Some(5), None), t, 1, None).unwrap_err();
    assert!(e.to_string().contains("no stated source"), "{e}");
    let e = Controller::new(&p, site(), pair(None, None), t, 1, Some(SOURCE)).unwrap_err();
    assert!(e.to_string().contains("no candidate has one"), "{e}");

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
    let e = c.record(MAX_COST + 1).unwrap_err();
    assert!(e.to_string().contains("above the largest cost"), "{e}");
    c.record(MAX_COST).unwrap();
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
}

// ------------------------------------------------- packet SC-4: widths

/// The width vocabulary: the same rule over scheduler widths. A width
/// controller measures each width once, keeps the cheapest by more than the
/// hysteresis, replays from its header and costs, and its header says
/// "width"; a kernel ledger's header bytes do not.
#[test]
fn a_width_controller_selects_and_replays_and_kernel_headers_are_unchanged() {
    use om_regulator::{Vocabulary, WIDTH_SITE};
    let mut c = Controller::new_widths(&policy(), &[1, 2, 4], None, tuning(0), 1).unwrap();
    assert_eq!(c.site(), WIDTH_SITE);
    assert_eq!(c.ledger().header().vocabulary, Vocabulary::Width);
    assert!(c
        .candidates()
        .iter()
        .all(|k| k.receipt == LosslessReceipt::RowInvariant));
    assert_eq!(c.chosen(), VariantId(1), "no seed: the lowest width first");
    // Width 2 is cheaper per row by 20 %: it is switched to.
    for step in 0..64u64 {
        let d = c.decide(step).unwrap();
        c.record(if d.variant == VariantId(2) {
            800
        } else {
            1_000
        })
        .unwrap();
    }
    assert_eq!(c.chosen(), VariantId(2));
    c.ledger().replay(&policy()).unwrap();
    let h = c.ledger().header().encode();
    assert!(h.windows(6).any(|w| w == b"-width"));
    let k = Controller::new(&policy(), site(), pair(None, None), tuning(0), 1, None).unwrap();
    assert_eq!(k.ledger().header().vocabulary, Vocabulary::Kernel);
    assert!(!k
        .ledger()
        .header()
        .encode()
        .windows(6)
        .any(|w| w == b"-width"));
}

#[test]
fn widths_and_kernel_ids_do_not_mix() {
    let e = Controller::new_widths(&policy(), &[0, 2], None, tuning(0), 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("width outside 1..=65535"), "{e}");
    let e = Controller::new_widths(&policy(), &[70_000], None, tuning(0), 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("width outside 1..=65535"), "{e}");
    let mut kernel = pair(None, None);
    kernel[0].receipt = LosslessReceipt::RowInvariant;
    let e = Controller::new(&policy(), site(), kernel, tuning(0), 1, None)
        .unwrap_err()
        .to_string();
    assert!(e.contains("row-invariant receipt names a width"), "{e}");
}

/// Packet INT-4. The widths' controller: a seeded width that the lead keeps
/// from running is run once past `stale_after`, and not before. A seed for a
/// width that is no candidate is refused.
#[test]
fn a_seeded_width_never_run_is_run_once_after_it_is_stale() {
    let widths = [1, 2, 4];
    let costs = std::collections::BTreeMap::from([(1, 500), (2, 900), (4, 900)]);
    let mut c =
        Controller::new_widths(&policy(), &widths, Some((SOURCE, &costs)), tuning(0), 1).unwrap();
    let steps = run(&mut c, 100, |_, v| if v.0 == 1 { 500 } else { 900 });
    let others: Vec<(u64, u16)> = (0..)
        .zip(&steps)
        .filter(|(_, s)| s.decision.variant.0 != 1)
        .map(|(i, s)| (i, s.decision.variant.0))
        .collect();
    let after = u64::from(STALE_AFTER) + 1;
    assert_eq!(others, [(after, 2), (after + 1, 4)]);

    let stray = std::collections::BTreeMap::from([(3, 500)]);
    let e = Controller::new_widths(&policy(), &widths, Some((SOURCE, &stray)), tuning(0), 1)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("a seed cost for a width that is no candidate"),
        "{e}"
    );
}

/// The kernels' controller is as before: a seeded variant behind the lead is
/// not run for being old.
#[test]
fn a_seeded_kernel_variant_behind_the_lead_is_not_run_for_its_age() {
    let mut c = controller(Some(500), Some(900), 0, 1);
    let steps = run(&mut c, 200, |_, _| 500);
    assert!(steps.iter().all(|s| s.decision.variant == a()));
}

/// Packet MEM-5. A controller that drops its receipts after each step decides
/// as one that keeps them, counts and chains on, and its ledger is refused as
/// something to replay.
#[test]
fn a_controller_that_drops_its_receipts_decides_the_same() {
    let build = || {
        Controller::new_widths(
            &policy(),
            &[1, 2, 4],
            None,
            Tuning::new(ExplorationShare::NONE, 32, 4, 50, 8).unwrap(),
            7,
        )
    };
    let (mut kept, mut dropped) = (build().unwrap(), build().unwrap());
    for step in 0..500u64 {
        let a = kept.decide(step).unwrap();
        let b = dropped.decide(step).unwrap();
        assert_eq!((a.variant, a.reason), (b.variant, b.reason), "step {step}");
        let cost = 100 + (u64::from(a.variant.0) * 37 + step / 90 * 53) % 120;
        assert_eq!(kept.record(cost).unwrap(), dropped.record(cost).unwrap());
        dropped.drop_receipts();
        assert!(dropped.ledger().receipts().is_empty());
    }
    assert_eq!(dropped.ledger().len(), 500);
    assert_eq!(dropped.ledger().head(), kept.ledger().head());
    kept.ledger().replay(&policy()).unwrap();
    let e = dropped.ledger().replay(&policy()).unwrap_err().to_string();
    assert!(
        e.contains("receipts were dropped") && e.contains("held=0, written=500"),
        "{e}"
    );
}

/// Every reason, tie and first rule, as words and as the sealed bytes. The
/// pin is this code's own output when the test was written.
#[test]
fn the_names_and_the_sealed_bytes_of_every_outcome_stay() {
    use om_regulator::Vocabulary;
    use sha2::{Digest, Sha256};
    let cand = |v: KernelVariant, seed| Candidate {
        variant: v.id(),
        receipt: LosslessReceipt::FamilyDefinition,
        seed_cost: seed,
    };
    let (mut out, mut reasons) = (String::new(), Vec::new());
    // Seed costs, exploration, and what the third candidate costs less.
    for (seeds, exploration, less) in [
        (vec![Some(900)], 1_000, 0),
        (vec![Some(900), Some(900)], 200, 0),
        (vec![None, None], 100, 0),
        (vec![Some(900), Some(700)], 50, 0),
        (vec![Some(900), Some(500), Some(400)], 0, 0),
        (vec![Some(300), Some(900), Some(900)], 200, 0),
        (vec![Some(300), Some(900), Some(900)], 200, 100),
    ] {
        let kinds = [A, B, KernelVariant::MlxQmm];
        let mut list: Vec<_> = seeds.iter().zip(kinds).map(|(&s, v)| cand(v, s)).collect();
        list.sort_by_key(|c| c.variant);
        let from = source(&seeds);
        let mut c = Controller::new(&policy(), site(), list, tuning(exploration), 7, from).unwrap();
        let h = c.ledger().header();
        out += &format!("{}/{} ", h.initial_rule.name(), h.vocabulary.name());
        assert!(c.ledger().is_empty());
        for step in 0..120 {
            let d = c.decide(step).unwrap();
            let cheap = (d.variant == a()) == (step > 60);
            let cost = if cheap { 500 } else { 900 };
            let cost = cost - less * u64::from(d.variant == KernelVariant::MlxQmm.id());
            let r = c.record(cost).unwrap();
            let body = r.body();
            assert_eq!(Sha256::digest(body.encode())[..], r.digest().0[..]);
            assert_eq!(body.reason.to_string(), body.reason.name());
            assert_eq!(body.receipt.to_string(), body.receipt.name());
            reasons.push((body.reason.name(), body.tie.name()));
        }
        assert!(!c.ledger().is_empty());
        out += &format!("{:?} ", c.ledger().head());
    }
    reasons.sort_unstable();
    reasons.dedup();
    out += &format!("{reasons:?} {}", ExplorationShare::new(5).unwrap());
    for v in [Vocabulary::Kernel, Vocabulary::Width] {
        out += v.name();
    }
    let got: String = Sha256::digest(out.as_bytes())[..8]
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(got, "5859b34594ee15e5", "{out}");
}
