//! Packet BLOCK-1c. The block kernel's readout stays in the hull of the stored
//! values over long runs, in both number paths.
//!
//! Provenance: written in this repository (packet BLOCK-1c, 2026-12-23). The
//! first four tests are the second R15 reviewer's, `review2_hull.rs`, which
//! failed at 960d9468 (`evidence/review/block-1-R15-second.txt`, F1 a, F1 d,
//! F2 a and F3): their inputs and tolerances are kept. The rest hold the state
//! to the bounds `om_torus::block`'s head comment derives, which have no
//! resolution line on the stored weight and, in Q32.31, no push count.
//! Caller: `cargo test -p om-torus --test block_hull`.

use om_torus::block::{BlockKernel, Refuse, F64_MIN_WEIGHT};
use std::f64::consts::PI;

/// Keys as `(count, weight, value)`, all at the phases `th`, read at their
/// exact reversal.
fn run(
    q: bool,
    (n, b): (u32, u32),
    eps: f64,
    leak: f64,
    th: &[f64],
    keys: &[(usize, f64, f64)],
) -> f64 {
    let k = BlockKernel::new(n, b, th.len() as u32, eps, leak).unwrap();
    let at: Vec<f64> = th.iter().map(|x| x + PI).collect();
    let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
    for (count, w, v) in keys {
        for _ in 0..*count {
            if q {
                qd.push(k, *w, th, *v).unwrap();
            } else {
                f.push(k, *w, th, *v).unwrap();
            }
        }
    }
    if q {
        qd.readout(k, &at).unwrap()
    } else {
        f.readout(k, &at).unwrap()
    }
}

/// The reviewer's F1 a: 10,000 keys of weight 1.5e-4 and value 0.7.
#[test]
fn q32_many_light_keys() {
    let keys = [(10_000, 1.5e-4, 0.7)];
    let r = run(true, (4, 2), 1e-3, 0.0, &[3.37, 3.78], &keys);
    assert!((r - 0.7).abs() <= 2f64.powi(-9), "read {r}");
}

/// The reviewer's F1 d: a key of weight 1, then keys of weight 0 under a leak
/// of 2^-12.
#[test]
fn q32_decayed_state() {
    let keys = [(1, 1.0, 0.7), (17_408, 0.0, 0.0)];
    for t in 0..8 {
        let th = [0.37 + 0.77 * f64::from(t), 0.78 + 0.77 * f64::from(t)];
        let r = run(true, (1, 2), 1e-3, 2f64.powi(-12), &th, &keys);
        assert!((r - 0.7).abs() <= 2f64.powi(-9), "read {r}");
    }
}

/// The reviewer's F2 a: 10,000 equal keys of ordinary weight in f64.
#[test]
fn f64_long_run() {
    let keys = [(10_000, 0.3, 0.7)];
    let r = run(false, (14, 2), 1e-3, 0.0, &[1.87, 2.28], &keys);
    assert!((r - 0.7).abs() / 0.7 <= 2f64.powi(-12), "read {r}");
}

/// The reviewer's F3: two keys at phases of 6e5 to 7.5e5 radians, n = 28,
/// where K was computed negative. There a readout that was refused was passed
/// over; here every one must be given.
#[test]
fn f64_large_phase() {
    let k = BlockKernel::new(28, 1, 1, 1e-3, 0.0).unwrap();
    let mut worst = 0.0f64;
    for i in 0..4000 {
        let th = 600_000.0 + 37.77 * f64::from(i);
        let at = th + PI + 0.3 * (f64::from(i % 13) / 6.5 - 1.0);
        let mut s = k.start();
        s.push(k, 1.0, &[th], 1.0).unwrap();
        s.push(k, 1.0, &[at + PI], 0.0).unwrap();
        let r = s.readout(k, &[at]).unwrap();
        worst = worst.max((-r).max(r - 1.0));
    }
    assert!(worst <= 2f64.powi(-12), "beyond the hull by {worst}");
}

// ---- The bounds of the head comment, on long runs ----

/// Q32.31: `2^-28 max(1, |v|)`, whatever the number of pushes.
const TOL_Q: f64 = 1.0 / (1u64 << 28) as f64;

/// f64: `(N + slots) 2^-56` of the largest magnitude, and the quotient's own
/// rounding.
fn tol_f(pushes: usize, k: BlockKernel) -> f64 {
    (pushes + k.slots()) as f64 * 2f64.powi(-56) + 2f64.powi(-51)
}

/// The smallest floor `start_q` takes, found by halving from one that it does.
fn least_floor(q: bool, n: u32, b: u32, pairs: u32) -> f64 {
    let ok = |eps: f64| match BlockKernel::new(n, b, pairs, eps, 0.0) {
        Ok(k) => !q || k.start_q().is_ok(),
        Err(_) => false,
    };
    let (mut low, mut high) = (0.0, 1.0);
    assert!(ok(high));
    for _ in 0..80 {
        let mid = 0.5 * (low + high);
        if ok(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    high
}

/// A seeded draw in `[0, 1)`.
fn draw(g: &mut u64) -> f64 {
    *g = g
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*g >> 11) as f64 / (1u64 << 53) as f64
}

/// 100,000 pushes at and near reversal: equal keys, distinct keys that all hold
/// one value (the hull is a point, the sharp case), distinct keys of two, light total weight, with and without a leak, with keys of
/// weight 0 between them under the leak, one block and several, at the smallest
/// floor each path takes and at 1e-3. Read at five points of the run. No state
/// is refused, and none is outside the hull by more than the bound.
#[test]
fn a_hundred_thousand_pushes_stay_in_the_hull() {
    const PUSHES: usize = 100_000;
    let mut g = 20_261_227u64;
    let (mut worst_f, mut worst_q) = (0.0f64, 0.0f64);
    // (n, b, P, leak, spread of the keys, the two values, weight, 1e-3 or 0 for
    // the smallest floor)
    let (one, two) = ((0.7, 0.7), (0.25, 0.75));
    let runs = [
        (4u32, 2u32, 2u32, 0.0f64, 0.0, one, 1.5e-5, 1e-3),
        (1, 2, 2, 0.0, 0.0, one, 1.5e-5, 0.0),
        (4, 2, 2, 2f64.powi(-12), 0.05, one, 1e-6, 0.0),
        (1, 2, 2, 2f64.powi(-14), 0.0, two, 1e-6, 1e-3),
        (2, 2, 4, 0.0, 0.05, two, 1.5e-5, 0.0),
        (8, 1, 3, 2f64.powi(-8), 0.05, one, 0.3, 0.0),
        (1, 1, 2, 2f64.powi(-20), 0.05, one, 3e-9, 0.0),
    ];
    for (n, b, pairs, leak, spread, (lo, hi), weight, floor) in runs {
        for q in [false, true] {
            let eps = if floor > 0.0 {
                floor
            } else {
                least_floor(q, n, b, pairs)
            };
            let k = BlockKernel::new(n, b, pairs, eps, leak).unwrap();
            let base: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
            let at: Vec<f64> = base.iter().map(|x| x + PI).collect();
            let (mut f, mut qd) = (k.start(), k.start_q());
            let mut here = 0.0f64;
            for j in 1..=PUSHES {
                let th: Vec<f64> = base
                    .iter()
                    .map(|x| x + spread * (2.0 * draw(&mut g) - 1.0))
                    .collect();
                let v = if j % 2 == 0 { lo } else { hi };
                // Under a leak two keys in five have weight 0 and a value far
                // outside the hull, which must not be seen.
                let (w, v) = if leak > 0.0 && j % 5 > 2 {
                    (0.0, -50.0)
                } else {
                    (weight * (1.0 + draw(&mut g)), v)
                };
                if q {
                    qd.as_mut().unwrap().push(k, w, &th, v).unwrap();
                } else {
                    f.push(k, w, &th, v).unwrap();
                }
                if j % (PUSHES / 5) == 0 {
                    let r = if q {
                        qd.as_ref().unwrap().readout(k, &at).unwrap()
                    } else {
                        f.readout(k, &at).unwrap()
                    };
                    let out = (lo - r).max(r - hi).max(0.0);
                    let tol = if q { TOL_Q } else { tol_f(j, k) };
                    assert!(
                        out <= tol,
                        "({n}, {b}) P={pairs} eps {eps:e} leak {leak:e} q {q}: {r} after {j}"
                    );
                    here = here.max(out);
                }
            }
            let path = if q { "Q32.31" } else { "f64" };
            println!(
                "  {path} ({n}, {b}) P={pairs} eps={eps:.2e} leak={leak:.1e} spread={spread} \
                 values {lo}, {hi}: {here:.1e}"
            );
            if q {
                worst_q = worst_q.max(here);
            } else {
                worst_f = worst_f.max(here);
            }
        }
    }
    println!("100,000 pushes, worst beyond the hull: f64 {worst_f:.1e}, Q32.31 {worst_q:.1e}");
}

/// A leak multiplies both sums of the quotient by the same number, so keys of
/// weight 0 change nothing that is read, however many there are: the same word
/// before and after 100,000 of them, at a leak that halves and at one of
/// 2^-12, though the stored weight falls below anything either path can write.
/// (The review: after 1,060 halvings f64 read 0.889 for 0.7, F3.)
#[test]
fn keys_of_weight_zero_change_no_readout() {
    let th = [0.37, 0.78];
    let queries = [[0.37 + PI, 0.78 + PI], [0.4, 0.5], [3.0, 2.0]];
    for leak in [0.5, 2f64.powi(-12)] {
        let k = BlockKernel::new(4, 2, 2, 1e-3, leak).unwrap();
        let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
        for (w, x, v) in [(1.0, 0.0, 0.7), (0.5, 3.0, -0.2), (1e-6, 1.0, 0.1)] {
            f.push(k, w, &[th[0] + x, th[1]], v).unwrap();
            qd.push(k, w, &[th[0] + x, th[1]], v).unwrap();
        }
        let read = |f: &om_torus::block::BlockRunning, qd: &om_torus::block::BlockRunningQ| {
            queries.map(|at| (f.readout(k, &at).unwrap(), qd.readout_q(k, &at).unwrap()))
        };
        let before = read(&f, &qd);
        for _ in 0..100_000 {
            f.push(k, 0.0, &th, 9.0).unwrap();
            qd.push(k, 0.0, &th, 9.0).unwrap();
        }
        assert_eq!(read(&f, &qd), before);
        // The leaked sum itself is as small as it should be.
        assert!(qd.weight_sum().to_f64() < 1e-10 && f.weight_sum() < 1e-10);
    }
}

/// What waits in the lag is taken out when a weight arrives, by as much as it
/// should be: an old heavy key against a new light one, past the exponent range
/// of an f64 factor and across the words of an i128, and an old key that is
/// gone.
#[test]
fn an_old_key_keeps_the_share_its_decay_leaves() {
    let k = BlockKernel::new(1, 1, 1, 1e-3, 0.5).unwrap();
    let share = |old: f64, halvings: i32, new: f64| {
        let old = old * 2f64.powi(-halvings / 2) * 2f64.powi(-(halvings - halvings / 2));
        old / (old + new)
    };
    // (old weight, halvings, new weight), the last halving at the new key.
    for (old, halvings, new) in [(1e300, 1050, 1e-16), (1e300, 1050, 1e-17), (1.0, 3, 0.1)] {
        let mut f = k.start();
        f.push(k, old, &[0.4], 1.0).unwrap();
        for _ in 1..halvings {
            f.push(k, 0.0, &[0.0], 0.0).unwrap();
        }
        f.push(k, new, &[0.4], 0.0).unwrap();
        let (r, want) = (f.readout(k, &[0.9]).unwrap(), share(old, halvings, new));
        assert!((r - want).abs() < 1e-12, "f64 {r} for {want}");
    }
    for (old, halvings, new) in [(1e9, 40, 1e-3), (1e9, 60, 1e-8), (1.0, 3, 0.1)] {
        let mut qd = k.start_q().unwrap();
        qd.push(k, old, &[0.4], 1.0).unwrap();
        for _ in 1..halvings {
            qd.push(k, 0.0, &[0.0], 0.0).unwrap();
        }
        qd.push(k, new, &[0.4], 0.0).unwrap();
        let (r, want) = (qd.readout(k, &[0.9]).unwrap(), share(old, halvings, new));
        // The new weight itself is a word: 1e-8 is right to 2^-32 of 1.
        let tol = 2f64.powi(-31) + 2f64.powi(-32) / new;
        assert!((r - want).abs() < tol, "Q32.31 {r} for {want}");
    }
    // Two hundred halvings are more than an i128 has bits.
    let mut qd = k.start_q().unwrap();
    qd.push(k, 1e9, &[0.4], 1.0).unwrap();
    for _ in 0..200 {
        qd.push(k, 0.0, &[0.0], 0.0).unwrap();
    }
    qd.push(k, 2f64.powi(-31), &[0.4], 0.0).unwrap();
    assert_eq!(qd.readout(k, &[0.9]).unwrap(), 0.0);
}

/// The settings the old line refused at 1e-3 and the bound accepts, against
/// the direct sum of `w (ε + K)`: 32 keys, a third of them near reversal. The
/// share of a key is right to `δ/ε`, so the readout is within `2 δ/ε` of the
/// exact one; and inside the hull.
#[test]
fn settings_that_were_refused_are_read_right() {
    let mut g = 20_261_228u64;
    for (n, b, pairs) in [
        (5u32, 2u32, 2u32),
        (8, 2, 2),
        (12, 2, 2),
        (16, 1, 1),
        (24, 1, 1),
        (2, 4, 4),
        (1, 7, 7),
        (3, 3, 6),
    ] {
        let k = BlockKernel::new(n, b, pairs, 1e-3, 0.0).unwrap();
        // The line is 2δ.
        let share = 0.5 * least_floor(true, n, b, pairs) / 1e-3;
        let (mut worst, mut worst_f, mut span) = (0.0f64, 0.0f64, 0.0f64);
        for state in 0..60 {
            let at: Vec<f64> = (0..pairs).map(|_| 6.0 * draw(&mut g)).collect();
            let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
            let (mut z, mut num) = (0.0f64, 0.0f64);
            // Two states in three hold keys near reversal only.
            for j in 0..32 {
                let near = j % 3 == 0 || state % 3 > 0;
                let spread = if near { 0.3 } else { 3.0 };
                let th: Vec<f64> = at
                    .iter()
                    .map(|x| x + PI + spread * (2.0 * draw(&mut g) - 1.0))
                    .collect();
                let (w, v) = (0.01 + draw(&mut g), 2.0 * draw(&mut g) - 1.0);
                f.push(k, w, &th, v).unwrap();
                qd.push(k, w, &th, v).unwrap();
                let away: Vec<f64> = at.iter().zip(&th).map(|(a, t)| a - t).collect();
                let a = w * (1e-3 + om_torus::block::head_value(k, &away).unwrap());
                z += a;
                num += a * v;
            }
            let (r, x) = (qd.readout(k, &at).unwrap(), f.readout(k, &at).unwrap());
            assert!(r.abs() <= 1.0, "({n}, {b}): {r} is outside the hull");
            worst = worst.max((r - num / z).abs());
            worst_f = worst_f.max((x - num / z).abs());
            span = span.max((num / z).abs());
        }
        println!(
            "  ({n}, {b}) P={pairs} at 1e-3, from the direct sum: Q32.31 {worst:.1e} \
             (bound {:.1e}), f64 {worst_f:.1e}",
            2.0 * share
        );
        assert!(worst <= 2.0 * share + 1e-8, "({n}, {b}): {worst}");
        assert!(worst_f <= 1e-3, "({n}, {b}) f64: {worst_f}");
    }
}

/// A refused push under a leak leaves the gain and its lag too.
#[test]
fn a_refusal_under_a_leak_leaves_the_whole_state() {
    let k = BlockKernel::new(2, 1, 1, 1e-3, 0.3).unwrap();
    let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
    for w in [1.0, 0.0, 0.0, 0.0] {
        f.push(k, w, &[0.1], 0.5).unwrap();
        qd.push(k, w, &[0.1], 0.5).unwrap();
    }
    assert!(qd.gain().1 > 0, "nothing waits in the lag");
    let (f0, q0) = (f.clone(), qd.clone());
    assert!(f.push(k, 1.7e308, &[0.1], 0.5).is_err());
    assert!(f.push(k, F64_MIN_WEIGHT / 2.0, &[0.1], 0.5).is_err());
    assert!(qd.push(k, 4.2e9, &[0.0], 1.0).is_err());
    assert!(qd.push(k, 1.0, &[0.0], 3.5e9).is_err());
    assert!(qd.push(k, 0.0, &[0.0], 5e9).is_err());
    assert_eq!((f, qd), (f0, q0));
}

/// A phase counts modulo a turn. Keys a whole number of turns away read as
/// the key itself does, to what the phase's own last place allows, in both
/// paths, up to 2^31 radians in Q32.31 and 1e9 in f64.
#[test]
fn a_large_phase_is_the_same_angle() {
    let tau = 2.0 * PI;
    let k = BlockKernel::new(8, 2, 2, 1e-3, 0.0).unwrap();
    for turns in [1e2, 1e5, 1.5e8] {
        let read = |far: f64| {
            let (mut f, mut qd) = (k.start(), k.start_q().unwrap());
            for (x, y, v) in [(0.2, 0.9, 1.0), (1.1, 0.3, -0.5)] {
                f.push(k, 1.0, &[x + far, y - far], v).unwrap();
                qd.push(k, 1.0, &[x + far, y - far], v).unwrap();
            }
            let at = [0.7, 0.6];
            (f.readout(k, &at).unwrap(), qd.readout(k, &at).unwrap())
        };
        let (near, far) = (read(0.0), read(turns * tau));
        // n b = 16 multiples, and the last place of the largest phase.
        let slack = 64.0 * turns * tau * 2f64.powi(-52);
        assert!((near.0 - far.0).abs() < slack, "f64 {near:?} {far:?}");
        assert!(
            (near.1 - far.1).abs() < slack + 1e-7,
            "Q32.31 {near:?} {far:?}"
        );
    }
}

/// The quotient does not see the unit its two sums are in, so a large stored
/// weight at a high peak is read too: at (14, 2) the kernel peaks at 2^28, and
/// 30,000 of weight there is a normaliser of 2^43, far past Q32.31. The first
/// form of the read refused it as `Overflow`.
#[test]
fn a_sum_past_the_word_is_still_read() {
    let k = BlockKernel::new(14, 2, 2, 1e-3, 0.0).unwrap();
    let th = [1.87, 2.28];
    let mut qd = k.start_q().unwrap();
    for (w, v) in [(3e4, 0.7), (1e4, -0.1), (2e4, 10.0)] {
        qd.push(k, w, &th, v).unwrap();
    }
    let want = (3e4 * 0.7 - 1e4 * 0.1 + 2e4 * 10.0) / 6e4;
    for d in [0.0, 0.3, 1.0, PI] {
        let r = qd.readout(k, &[th[0] + d, th[1] - d]).unwrap();
        assert!((r - want).abs() < 10.0 * TOL_Q, "at {d}: {r} for {want}");
    }
    // At the top of what a word holds, one block of the highest peak that
    // `start_q` takes at an ordinary floor, and values of 2^31.
    let k = BlockKernel::new(30, 1, 1, 1e-3, 0.0).unwrap();
    let mut qd = k.start_q().unwrap();
    let v = -(2f64.powi(31));
    qd.push(k, 2f64.powi(-14), &[0.0], v).unwrap();
    for d in [0.0, 1.0, PI] {
        let r = qd.readout(k, &[d]).unwrap();
        assert!((r / v - 1.0).abs() < TOL_Q, "at {d}: {r} for {v}");
    }
}

/// The range of a sum is that of the leaked sum, not of the word before the
/// gain: a weight just under 2^32 fits at every gain a leak passes through,
/// with the features of n = 1, none above 1, and one over it does not.
#[test]
fn the_range_is_the_leaked_sums() {
    let k = BlockKernel::new(1, 1, 1, 1e-3, 0.3).unwrap();
    for zeros in 0..6 {
        let mut qd = k.start_q().unwrap();
        for _ in 0..zeros {
            qd.push(k, 0.0, &[0.0], 0.0).unwrap();
        }
        qd.push(k, 4_294_967_290.0, &[0.0], 1.0).unwrap();
        assert!((qd.weight_sum().to_f64() - 4_294_967_290.0).abs() < 1e-5);
        assert!((qd.value_sum().to_f64() - 4_294_967_290.0).abs() < 1e-5);
        assert_eq!(qd.readout(k, &[0.5]).unwrap(), 1.0);
        // 0.7 of it stays; 1.3e9 more is over.
        assert!(qd.push(k, 1.3e9, &[0.0], 1.0).is_err());
        qd.push(k, 1.2e9, &[0.0], 1.0).unwrap();
    }
}

/// Third R15 read, F5 a: a sum of exactly 2^32 is over the range, and the
/// refused push leaves what was there.
#[test]
fn two_to_the_32_is_over() {
    let k = BlockKernel::new(1, 1, 1, 1e-3, 0.0).unwrap();
    let mut qd = k.start_q().unwrap();
    let half = 2_147_483_648.0;
    qd.push(k, half, &[0.0], 0.5).unwrap();
    assert_eq!(qd.push(k, half, &[0.0], 0.5), Err(Refuse::Overflow));
    assert_eq!(qd.weight_sum().to_f64(), half);
    // One unit of 2^-31 less is not.
    qd.push(k, half - 2f64.powi(-21), &[0.0], 0.5).unwrap();
    assert!(qd.weight_sum().to_f64() < 2.0 * half);
}

/// Third R15 read, F5 b: 1e300 is some 996 powers of two and the least weight
/// is 2^-900, so what decides between them is up to 2,000 halvings away.
#[test]
fn an_old_key_is_gone_after_two_thousand_halvings() {
    let k = BlockKernel::new(1, 1, 1, 1e-3, 0.5).unwrap();
    let mut f = k.start();
    f.push(k, 1e300, &[0.4], 1.0).unwrap();
    for _ in 1..2000 {
        f.push(k, 0.0, &[0.4], 0.0).unwrap();
    }
    f.push(k, F64_MIN_WEIGHT, &[0.4], 0.0).unwrap();
    let r = f.readout(k, &[0.9]).unwrap();
    // 1e300 2^-2000 / 2^-900.
    let right = 1e300 * 2f64.powi(-1000) * 2f64.powi(-100);
    assert!((r / right - 1.0).abs() < 0.01, "{r:e} for {right:e}");
}

/// Third R15 read, F8: a weight is taken to the nearest unit of 2^-31.
#[test]
fn a_weight_under_half_a_unit_is_refused() {
    let k = BlockKernel::new(1, 1, 1, 1e-3, 0.0).unwrap();
    let mut qd = k.start_q().unwrap();
    let unit = 2f64.powi(-31);
    assert_eq!(qd.push(k, 0.4 * unit, &[0.0], 1.0), Err(Refuse::Resolution));
    qd.push(k, 0.6 * unit, &[0.0], 1.0).unwrap();
    assert_eq!(qd.weight_sum().to_f64(), unit);
}
