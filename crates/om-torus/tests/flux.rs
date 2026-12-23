//! Tests of the clock as an instrument (packet FLUX-CLK-1).
//!
//! Provenance: written in this repository (packet FLUX-CLK-1, ONE_MIND.md
//! 3.7.1 W6, L7a, L7b). No source file is carried.

use om_fixed::cordic::from_f64;
use om_ir::q32::Q32_31;
use om_ir::surprise::{NoSurprise, Surprise};
use om_torus::clock;
use om_torus::flux::{
    Ac1, Flux, FluxState, Pushed, Refuse, Window, MAX_SAMPLE, MAX_WINDOW, MIN_WINDOW,
};

const STEP: f64 = 0.1;
const K: f64 = 0.16;

fn ratio(before: f64, after: f64) -> Surprise {
    Surprise::Ratio {
        before: from_f64(before),
        after: from_f64(after),
    }
}

fn flux(beta: f64, s0: f64) -> Flux {
    Flux::new(STEP, K, beta, s0).unwrap()
}

#[test]
fn flux_refusals_name_the_cause() {
    let new = |k: f64, beta: f64, s0: f64| Flux::new(STEP, k, beta, s0).unwrap_err();
    for k in [0.0, 1.0, -0.2, 1.5, f64::NAN, f64::INFINITY, 1e-12] {
        assert_eq!(new(k, 0.9, 0.5), Refuse::Coupling, "K = {k}");
    }
    for beta in [0.0, 1.0, -0.5, 2.0, f64::NAN, 1e-12, 1.0 - 1e-12] {
        assert_eq!(new(K, beta, 0.5), Refuse::Margin, "beta = {beta}");
    }
    for s0 in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-12] {
        assert_eq!(new(K, 0.9, s0), Refuse::Scale, "s0 = {s0}");
    }
    // A K that is 1 in Q32.31, and a scale past the range of Q32.31 (which
    // would saturate to one value under many names), are refused.
    assert_eq!(new(0.999_999_999_9, 0.9, 0.5), Refuse::Coupling);
    for s0 in [5e9, 1e300] {
        assert_eq!(new(K, 0.9, s0), Refuse::Scale, "s0 = {s0}");
    }
    // A step within K of half a turn could trip the sampling gate on a push
    // the bound allows (R15 review F3: at 2.99 every stalled step slipped, at
    // -3.0 every busy one). Refused when the instrument is built.
    for step in [4.0, 2.99, -3.0, 3.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            Flux::new(step, K, 0.9, 0.5).unwrap_err(),
            Refuse::Step,
            "step = {step}"
        );
    }
    for step in [2.9, -2.9, 0.0] {
        let f = Flux::new(step, K, 0.95, 0.5).unwrap();
        let mut state = f.start();
        for t in 0..600 {
            let s = if t % 2 == 0 {
                ratio(0.5, 0.5)
            } else {
                ratio(1e-6, 0.9)
            };
            state.step(&f, s).unwrap();
        }
    }
    for n in [0, MIN_WINDOW - 1, MAX_WINDOW + 1] {
        assert_eq!(Window::new(n).unwrap_err(), Refuse::Window, "n = {n}");
    }
    assert!(Window::new(MIN_WINDOW).is_ok() && Window::new(MAX_WINDOW).is_ok());

    // A receipt with no surprise field is not a zero, and a probability that
    // is not positive has no logarithm.
    assert_eq!(Flux::retired(Surprise::Absent), Err(Refuse::Absent));
    assert_eq!(Flux::retired(ratio(0.0, 0.5)), Err(Refuse::Probability));
    assert_eq!(Flux::retired(ratio(0.5, 0.0)), Err(Refuse::Probability));
    assert_eq!(Flux::retired(ratio(0.5, -0.25)), Err(Refuse::Probability));
    let f = flux(0.9, 0.5);
    let mut state = f.start();
    for bad in [Surprise::Absent, ratio(0.0, 0.5)] {
        let before = state.clone();
        assert!(state.step(&f, bad).is_err());
        assert_eq!(state, before, "a refused step changes nothing");
    }
    assert_eq!((state.steps(), state.ratio_steps()), (0, 0));

    // A state is stepped only by the arguments that started it: its bound is
    // theirs (R15 review F4: another beta took the offset to 1.43 rad against
    // a bound of asin(0.5) = 0.52).
    let narrow = flux(0.5, 0.5);
    let mut state = narrow.start();
    for other in [
        flux(0.99, 0.5),
        flux(0.5, 2.0),
        Flux::new(0.2, K, 0.5, 0.5).unwrap(),
    ] {
        let before = state.clone();
        assert_eq!(state.step(&other, ratio(0.5, 0.5)), Err(Refuse::Flux));
        assert_eq!(state, before);
    }
    state.step(&narrow, ratio(0.5, 0.5)).unwrap();

    // A sample at the limit is refused and the window keeps what it had.
    let mut w = Window::new(4).unwrap();
    w.push(Q32_31(MAX_SAMPLE - 1)).unwrap();
    w.push(Q32_31(-(MAX_SAMPLE - 1))).unwrap();
    for raw in [MAX_SAMPLE, -MAX_SAMPLE, i64::MAX, i64::MIN] {
        assert_eq!(w.push(Q32_31(raw)), Err(Refuse::Sample));
    }
    assert_eq!(w.len(), 2);
    // The same on a full window: a refused sample does not drop the oldest.
    let mut full = Window::new(4).unwrap();
    for raw in [-1i64, -1, -1, 0] {
        full.push(Q32_31(raw)).unwrap();
    }
    let before = full.clone();
    assert_eq!(full.push(Q32_31(MAX_SAMPLE)), Err(Refuse::Sample));
    assert_eq!(full, before);
    // The mean is a floor, also below zero: -3/4 reads -1, not 0.
    assert_eq!(full.stats().unwrap().mean, Q32_31(-1));
}

/// Planted fault 1, level for change: a loop is perfectly predictable, so
/// reading the level of surprise instead of what the cycle retired would score
/// a loop as doing well.
#[test]
fn flux_push_reads_the_change_not_the_level() {
    let (beta, s0) = (0.9, 0.5);
    let f = flux(beta, s0);
    // No change in the probability, at any level: nothing retired, the bound.
    for p in [0.25, 0.5, 0.9] {
        let s = Flux::retired(ratio(p, p)).unwrap().unwrap();
        assert_eq!(s, Q32_31::ZERO, "p = {p}");
        assert_eq!(f.push(s), f.bound());
    }
    // The probability doubled: ln 2 nats retired, and a push below the bound.
    let s = Flux::retired(ratio(0.25, 0.5)).unwrap().unwrap();
    assert!((s.to_f64() - std::f64::consts::LN_2).abs() < 1e-6, "{s:?}");
    let want = beta * K * (-std::f64::consts::LN_2 / s0).exp();
    let got = f.push(s);
    assert!(got.0 < f.bound().0);
    assert!(
        (got.to_f64() - want).abs() < 2f64.powi(-20),
        "{got:?} {want}"
    );
    // The same ratio retires the same amount wherever it starts.
    let again = Flux::retired(ratio(0.125, 0.25)).unwrap().unwrap();
    assert!((again.0 - s.0).abs() <= 4, "{again:?} {s:?}");
    // The bound itself is beta K.
    assert!((f.bound().to_f64() - beta * K).abs() < 2f64.powi(-30));
}

#[test]
fn flux_negative_retirement_pushes_the_bound() {
    let f = flux(0.9, 0.5);
    for (before, after) in [(0.5, 0.25), (0.9, 0.001), (0.5, 0.4999)] {
        let s = Flux::retired(ratio(before, after)).unwrap().unwrap();
        assert!(s.0 < 0, "{before} to {after}");
        assert_eq!(f.push(s), f.bound());
    }
    // Over the whole range of what can be retired the push stays inside
    // [0, bound], and a large retirement pushes nothing.
    let mut raw = 1i64;
    while raw < 1 << 40 {
        let d = f.push(Q32_31(raw));
        assert!(d.0 >= 0 && d.0 <= f.bound().0, "retired raw {raw}: {d:?}");
        raw = raw * 3 / 2 + 1;
    }
    assert_eq!(f.push(Q32_31(100 << 31)), Q32_31::ZERO);
    assert_eq!(f.push(Q32_31(i64::MAX)), Q32_31::ZERO);
}

/// Planted fault 2, held read as a step: a receipt with no probability must
/// not advance the clock and must not be read as a zero.
#[test]
fn flux_held_steps_move_nothing_and_are_counted() {
    let f = flux(0.9, 0.5);
    let mut state = f.start();
    let first = state.step(&f, ratio(0.25, 0.5)).unwrap();
    assert_eq!(first.index, 1);
    let offset = state.offset().unwrap();
    assert!(offset.0 > 0);
    let reasons = [
        NoSurprise::First,
        NoSurprise::ScaleZero,
        NoSurprise::OutOfRange,
    ];
    for (i, reason) in reasons.into_iter().enumerate() {
        let r = state.step(&f, Surprise::None(reason)).unwrap();
        assert_eq!(r.pushed, Pushed::Held(reason));
        assert_eq!(r.index, 2 + i as u64);
        assert_eq!(r.offset, offset, "a held step moves nothing");
        assert_eq!(state.offset().unwrap(), offset);
    }
    assert_eq!((state.steps(), state.ratio_steps()), (4, 1));
    // The next ratio step goes on from where the first one left the clock:
    // the same as a state that never saw the held steps.
    let mut plain = f.start();
    plain.step(&f, ratio(0.25, 0.5)).unwrap();
    let a = state.step(&f, ratio(0.5, 0.5)).unwrap();
    let b = plain.step(&f, ratio(0.5, 0.5)).unwrap();
    assert_eq!((a.offset, a.pushed), (b.offset, b.pushed));
    assert_eq!((a.index, b.index), (5, 2));
}

/// The floor of `num 2^31 / den`, checked without dividing.
fn is_floor(q: i128, num: i128, den: i128) -> bool {
    q * den <= num << 31 && (num << 31) < (q + 1) * den
}

/// Planted fault 3, window drift: the reading after every push is a recount
/// of the last `n` samples written here by plain loops.
#[test]
fn flux_window_equals_a_recount_of_the_last_n() {
    for n in [4usize, 5, 16, 64] {
        let mut w = Window::new(n).unwrap();
        let mut all: Vec<i64> = Vec::new();
        // A fixed integer sequence with a trend, a period and a kink.
        for t in 0..3 * n as i64 {
            let x = 7 * t - (t * t) % 13 + if t % 5 == 0 { 40 } else { -3 } + (t / 9) * 11;
            let x = x << 20;
            w.push(Q32_31(x)).unwrap();
            all.push(x);
            assert_eq!(w.len(), all.len().min(n));
            if all.len() < n {
                assert_eq!(w.stats(), None, "no reading before the window is full");
                continue;
            }
            let last = &all[all.len() - n..];
            let nn = n as i128;
            let s1: i128 = last.iter().map(|x| i128::from(*x)).sum();
            let e: Vec<i128> = last.iter().map(|x| nn * i128::from(*x) - s1).collect();
            let den: i128 = e.iter().map(|v| v * v).sum();
            let num: i128 = (1..n).map(|t| e[t] * e[t - 1]).sum();
            let got = w.stats().unwrap();
            assert_eq!(i128::from(got.mean.0), s1.div_euclid(nn));
            assert_eq!(i128::from(got.variance.0), (den / (nn * nn * nn)) >> 31);
            let Ac1::Value(q) = got.ac1 else {
                panic!("the sequence is not flat")
            };
            assert!(is_floor(i128::from(q.0), num, den), "n = {n}, t = {t}");
            assert!(q.0.abs() <= Q32_31::ONE.0);
        }
    }
    let one = i128::from(Q32_31::ONE.0);
    for n in [4i64, 6, 64, 1024] {
        let fill = |f: &dyn Fn(i64) -> i64| {
            let mut w = Window::new(n as usize).unwrap();
            // Twice round, so the ring has dropped a full window.
            for t in 0..2 * n {
                w.push(Q32_31(f(t % n))).unwrap();
            }
            w.stats().unwrap()
        };
        // Every sample equal: no spread, which is not a correlation of zero.
        let flat = fill(&|_| 5 << 31);
        assert_eq!(
            (flat.ac1, flat.variance.0, flat.mean.0),
            (Ac1::Flat, 0, 5 << 31)
        );
        // a, b, a, b over an even n: -(n - 1) / n.
        let alt = fill(&|t| if t % 2 == 0 { 3 << 31 } else { -(1 << 31) });
        let want = (-(i128::from(n) - 1) * one).div_euclid(i128::from(n));
        assert_eq!(alt.ac1, Ac1::Value(Q32_31(want as i64)), "n = {n}");
        assert_eq!(alt.mean, Q32_31::ONE);
        assert_eq!(alt.variance.0, 4 << 31, "(a - b)^2 / 4 = 4");
        // 0, 1, ..., n - 1: (n - 3) / n, whatever the unit (1,023 whole units
        // would pass the largest sample).
        let ramp = fill(&|t| t << 20);
        let want = ((i128::from(n) - 3) * one).div_euclid(i128::from(n));
        assert_eq!(ramp.ac1, Ac1::Value(Q32_31(want as i64)), "n = {n}");
    }
    // The largest samples a full longest window can hold still give a reading.
    let mut w = Window::new(MAX_WINDOW).unwrap();
    for t in 0..MAX_WINDOW {
        let x = if t % 2 == 0 {
            MAX_SAMPLE - 1
        } else {
            1 - MAX_SAMPLE
        };
        w.push(Q32_31(x)).unwrap();
    }
    let big = w.stats().unwrap();
    let n = MAX_WINDOW as i128;
    let want = (-(n - 1) * one).div_euclid(n);
    let Ac1::Value(q) = big.ac1 else {
        panic!("not flat")
    };
    assert!((i128::from(q.0) - want).abs() <= 1, "{q:?} {want}");
    assert_eq!(big.mean, Q32_31::ZERO);
}

/// With the push inside `[0, beta K]` the offset never decreases from rest
/// under a stall and never passes `asin(beta)`: the lock cannot slip.
#[test]
fn flux_offset_stays_inside_the_lock_range() {
    // Bounds in units of 2^-31, set from what the R15 review saw over 133
    // (K, beta) pairs: at most 5 units over the edge, a settling fall of at
    // most 3 units, and a stall ending within 6 units of asin(beta).
    const OVER: i64 = 16;
    const FALL: i64 = 4;
    for k in [K, 0.6] {
        for beta in [0.5, 0.9, 0.99] {
            let f = Flux::new(STEP, k, beta, 0.5).unwrap();
            let mut state = f.start();
            let lock = from_f64(beta.asin());
            let mut last = Q32_31::ZERO;
            for _ in 0..10_000 {
                let r = state.step(&f, ratio(0.5, 0.5)).unwrap();
                assert_eq!(
                    r.pushed,
                    Pushed::Ratio {
                        retired: Q32_31::ZERO,
                        push: f.bound()
                    }
                );
                assert!(
                    r.offset.0 >= last.0 - FALL,
                    "K = {k}, beta = {beta}: the offset fell"
                );
                assert!(
                    r.offset.0 <= lock.0 + OVER,
                    "K = {k}, beta = {beta}: {:?}",
                    r.offset
                );
                last = r.offset;
            }
            // A stall settles at the lock point of its push: sin psi* = beta.
            assert!(
                (last.0 - lock.0).abs() <= OVER,
                "K = {k}, beta = {beta}: {} units from the lock point",
                last.0 - lock.0
            );
            assert_eq!((state.steps(), state.ratio_steps()), (10_000, 10_000));
        }
    }
    // Any mix of retirements stays inside the same range, and a run that
    // retires a great deal on every cycle stays at rest.
    let f = flux(0.95, 0.5);
    let edge = Q32_31(from_f64(0.95f64.asin()).0 + 16);
    let mut state = f.start();
    let mut seed = 20_261_223u64;
    for _ in 0..5_000 {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let after = 0.05 + 0.9 * ((seed >> 40) as f64 / (1u64 << 24) as f64);
        let r = state.step(&f, ratio(0.25, after)).unwrap();
        assert!(r.offset.0 >= 0 && r.offset.0 <= edge.0, "{:?}", r.offset);
    }
    let mut busy = f.start();
    for _ in 0..1_000 {
        busy.step(&f, ratio(1e-6, 0.9)).unwrap();
    }
    assert!(busy.offset().unwrap().to_f64() < 1e-6);
}

/// The bound of the card, part 4.7 (i): the offset is a function of the
/// pushes and of nothing else, so no reading of the clock can tell apart two
/// runs that push alike.
#[test]
fn flux_offset_is_a_function_of_the_pushes_alone() {
    let f = flux(0.9, 0.5);
    // Two runs at different probability levels with the same ratios.
    let low: Vec<Surprise> = (0..400)
        .map(|t| ratio(0.001, 0.001 * (1.0 + f64::from(t % 7) / 4.0)))
        .collect();
    let high: Vec<Surprise> = (0..400)
        .map(|t| ratio(0.3, 0.3 * (1.0 + f64::from(t % 7) / 4.0)))
        .collect();
    let run = |series: &[Surprise]| -> Vec<(Q32_31, Q32_31)> {
        let mut state: FluxState = f.start();
        series
            .iter()
            .map(|s| {
                let r = state.step(&f, *s).unwrap();
                let Pushed::Ratio { push, .. } = r.pushed else {
                    panic!("a ratio step")
                };
                (push, r.offset)
            })
            .collect()
    };
    // Replaying each run's pushes through a bare clock, which has never seen
    // a probability, gives that run's offsets bit for bit.
    let bare = clock::Clock::new(STEP, K, 0.0, 0.0).unwrap();
    for series in [&low, &high] {
        let mut state = bare.start_q();
        for (push, offset) in run(series) {
            // The push crosses the clock as an f64 that carries its bits.
            assert_eq!(from_f64(push.to_f64()), push);
            let _ = state.advance(bare, push.to_f64()).unwrap();
            assert_eq!(state.offset_q().unwrap(), offset);
        }
    }
    // To first order the offset is an exponentially weighted mean of the
    // pushes: around a steady push, x' = lam x + d with lam = 1 - K cos psi*.
    let steady = f.bound().to_f64() * 0.5;
    let psi = (steady / K).asin();
    let lam = 1.0 - K * psi.cos();
    let mut state = bare.start_at_q(psi).unwrap();
    let mut ewma = 0.0;
    let mut worst: f64 = 0.0;
    for t in 0..2_000 {
        let d = 0.002 * f64::from((t * 37) % 11 - 5) / 5.0;
        let _ = state.advance(bare, steady + d).unwrap();
        ewma = lam * ewma + d;
        let x = state.offset().unwrap() - psi;
        worst = worst.max((x - ewma).abs());
    }
    // 5e-6 holds lam to about 1%: with lam = 1 - K the same loop leaves by
    // 1.07e-4 (R15 review F2, which found the first bound of 2e-4 passed it).
    assert!(worst < 5e-6, "the offset left its weighted mean by {worst}");
}
