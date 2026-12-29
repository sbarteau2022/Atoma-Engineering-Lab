//! Tests of PR-SIG-1's fitter and reader (packet M-9, batch V4-2).
//!
//! Provenance: the frozen block PR-SIG-1 in ONE_MIND.md §6. The graphs here
//! are built in the test (a path with a chord, a binary tree); the reader is
//! fed constructed fit lines. Each of the three planted faults named below is
//! a change a careless edit could make, and a test here fails on it.

use om_bench::signature::{
    converged, distance, draw_split_and_init, fit, fit_seed, loss_and_grad, mean_distortion,
    parse_raw, read_fits, run_bytes, FitRecord, Pairs, SigFail, SIG_EDGE_SHA256, STEPS, STOP_ABS,
    STOP_WINDOW,
};
use om_bench::signature::{fit_until, fits_of, fits_until_of, read_dir};
use om_bench::{largest_component, parse_edge_file};
use sha2::{Digest, Sha256};

fn edge_file(n: usize, mut edges: Vec<(usize, usize)>) -> Vec<u8> {
    for e in edges.iter_mut() {
        if e.0 > e.1 {
            *e = (e.1, e.0);
        }
    }
    edges.sort();
    edges.dedup();
    let mut s = format!("om-edges 1\nnodes {n}\n");
    for (u, v) in edges {
        s.push_str(&format!("{u} {v}\n"));
    }
    s.into_bytes()
}

fn binary_tree(depth: u32) -> Vec<u8> {
    let n = (1usize << (depth + 1)) - 1;
    let edges = (1..n).map(|c| ((c - 1) / 2, c)).collect();
    edge_file(n, edges)
}

fn pairs_of(bytes: &[u8]) -> (Pairs, usize) {
    let g = parse_edge_file(bytes).expect("edge file");
    let c = largest_component(&g).expect("component");
    (Pairs::of(&c), c.n)
}

#[test]
fn seed_is_the_block_formula() {
    let sha = [7u8; 32];
    let mut h = Sha256::new();
    h.update(sha);
    h.update(b"signature");
    h.update(3u64.to_le_bytes());
    let out = h.finalize();
    let want = u64::from_le_bytes(out[..8].try_into().unwrap());
    assert_eq!(fit_seed(&sha, 3), want);
    assert_ne!(fit_seed(&sha, 3), fit_seed(&sha, 4));
}

/// Planted fault 1 (a sign or factor slip in the analytic gradient, e.g.
/// dropping `dh/dσ = h` or the `sqrt(1+|y|²)/sqrt(1+|x|²)` factor) fails here.
#[test]
fn gradient_matches_finite_differences() {
    let bytes = edge_file(
        7,
        vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (1, 5),
            (0, 6),
        ],
    );
    let (pairs, n) = pairs_of(&bytes);
    let dim = 5;
    for a in [0usize, 3, 5] {
        let (_held, init) = draw_split_and_init(11, pairs.len(), n, dim);
        let coords: Vec<f64> = init.iter().map(|v| v * 20.0).collect();
        let mask = vec![false; pairs.len()];
        let sigma = 0.3;
        let mut grad = vec![0.0; coords.len()];
        let (_l, gs) = loss_and_grad(&coords, sigma, a, dim, &pairs, &mask, false, &mut grad);
        let mut scratch = vec![0.0; coords.len()];
        let eps = 1e-6;
        for k in 0..coords.len() {
            let mut up = coords.clone();
            up[k] += eps;
            let mut dn = coords.clone();
            dn[k] -= eps;
            let lu = loss_and_grad(&up, sigma, a, dim, &pairs, &mask, false, &mut scratch).0;
            let ld = loss_and_grad(&dn, sigma, a, dim, &pairs, &mask, false, &mut scratch).0;
            let fd = (lu - ld) / (2.0 * eps);
            assert!(
                (fd - grad[k]).abs() < 1e-6,
                "a {a} coord {k}: fd {fd} analytic {}",
                grad[k]
            );
        }
        if a > 0 {
            let lu = loss_and_grad(
                &coords,
                sigma + eps,
                a,
                dim,
                &pairs,
                &mask,
                false,
                &mut scratch,
            )
            .0;
            let ld = loss_and_grad(
                &coords,
                sigma - eps,
                a,
                dim,
                &pairs,
                &mask,
                false,
                &mut scratch,
            )
            .0;
            let fd = (lu - ld) / (2.0 * eps);
            assert!((fd - gs).abs() < 1e-6, "a {a} sigma: fd {fd} analytic {gs}");
        } else {
            assert_eq!(gs, 0.0);
        }
    }
}

#[test]
fn distance_is_the_product_of_the_two_factors() {
    // a = 2 of dim 3: hyperboloid points from (x1, x2), flat third coordinate.
    let x = [0.3, -0.4, 1.0];
    let y = [-0.2, 0.1, -1.0];
    let s: f64 = 1.5;
    let ax = (1.0f64 + 0.09 + 0.16).sqrt();
    let ay = (1.0f64 + 0.04 + 0.01).sqrt();
    let z = ax * ay - (0.3 * -0.2 + -0.4 * 0.1);
    let h = s * z.acosh();
    let want = (h * h + 4.0).sqrt();
    assert!((distance(&x, &y, 2, s.ln()) - want).abs() < 1e-12);
    // All-flat is Euclidean.
    let e = ((0.5f64).powi(2) + 0.25 + 4.0).sqrt();
    assert!((distance(&x, &y, 0, 0.0) - e).abs() < 1e-12);
}

#[test]
fn held_out_share_and_init_range_are_the_blocks() {
    let (held, init) = draw_split_and_init(42, 100_000, 50, 8);
    let k = held.iter().filter(|h| **h).count();
    assert!((9_000..11_000).contains(&k), "held out {k} of 100000");
    assert!(init.iter().all(|v| (-0.1..0.1).contains(v)));
    assert_eq!(init.len(), 400);
}

/// Planted fault 2 (fitting on held-out pairs, or any nondeterminism such as
/// a parallel sum) fails here: two fits replay to the same bits, and the
/// training loss falls while held-out pairs never enter it.
#[test]
fn a_fit_replays_and_never_reads_held_out_pairs() {
    let (pairs, n) = pairs_of(&binary_tree(3));
    let (held, init) = draw_split_and_init(5, pairs.len(), n, 4);
    let one = fit(&pairs, &held, &init, 4, 2, 300, 200);
    let two = fit(&pairs, &held, &init, 4, 2, 300, 200);
    assert_eq!(one.0, two.0);
    assert_eq!(one.1.to_bits(), two.1.to_bits());
    assert!(one.3 < 0.5 * one.2.max(1e-12) || one.3 < 0.05);
    // Corrupting a held-out pair's distance changes nothing in the fit.
    let mut bad = pairs.clone();
    let p = held.iter().position(|h| *h).expect("a held-out pair");
    bad.g[p] = 99.0;
    let three = fit(&bad, &held, &init, 4, 2, 300, 200);
    assert_eq!(one.0, three.0);
}

/// The test the space exists for: on a binary tree, two hyperbolic
/// dimensions keep graph distance better on held-out pairs than two flat ones.
#[test]
fn hyperbolic_beats_flat_on_a_tree() {
    let (pairs, n) = pairs_of(&binary_tree(5));
    let (held, init) = draw_split_and_init(9, pairs.len(), n, 2);
    let (xf, sf, _, _) = fit(&pairs, &held, &init, 2, 0, 1500, 1400);
    let (xh, sh, _, _) = fit(&pairs, &held, &init, 2, 2, 1500, 1400);
    let df = mean_distortion(&xf, sf, 0, 2, &pairs, &held, true);
    let dh = mean_distortion(&xh, sh, 2, 2, &pairs, &held, true);
    assert!(dh < df, "H2 {dh} not below E2 {df} on a binary tree");
}

#[test]
fn run_refuses_any_other_graph() {
    match run_bytes(&binary_tree(3)) {
        Err(SigFail::WrongGraph { .. }) => {}
        other => panic!("expected WrongGraph, got {other:?}"),
    }
}

fn rec(a: usize, r: u64, d: f64) -> FitRecord {
    FitRecord {
        a,
        r,
        held_out_pairs: 10,
        loss_check: 1.0,
        loss_final: 1.0,
        sigma: 0.0,
        d_held: d,
    }
}

fn table(d: impl Fn(usize, u64) -> f64) -> Vec<FitRecord> {
    let mut v = Vec::new();
    for r in 1..=5 {
        for a in [0usize, 2, 4, 6, 8] {
            v.push(rec(a, r, d(a, r)));
        }
    }
    v
}

#[test]
fn reader_bet_holds_when_mixed_wins_every_seed() {
    let fits = table(|a, r| {
        if a == 4 {
            0.10
        } else {
            0.20 + r as f64 * 0.001
        }
    });
    let out = read_fits(&fits).unwrap();
    assert!(out.contains("best a 4 flat 4"), "{out}");
    assert!(out.contains("vs_flat a 4 preferred to flat"), "{out}");
    assert!(out.contains("owner_bet mixed_curvature HOLDS"), "{out}");
    assert!(!out.contains("note best split"), "{out}");
}

#[test]
fn reader_bet_fails_when_all_hyperbolic_wins_every_seed() {
    let fits = table(|a, _| {
        if a == 8 {
            0.05
        } else {
            0.10 + a as f64 * 0.001
        }
    });
    let out = read_fits(&fits).unwrap();
    assert!(out.contains("best a 8 flat 0"), "{out}");
    assert!(out.contains("owner_bet mixed_curvature FAILS"), "{out}");
}

/// Planted fault 3 (reading the bet from the mean alone, ignoring the per-seed
/// margin interval) fails here: the mixed split has the least mean but loses
/// to flat on one seed, so there is no preference.
#[test]
fn reader_margin_interval_through_zero_is_no_preference() {
    let fits = table(|a, r| match (a, r) {
        (4, 1) => 0.30,
        (4, _) => 0.10,
        (0, _) => 0.20,
        _ => 0.40,
    });
    let out = read_fits(&fits).unwrap();
    assert!(out.contains("best a 4"), "{out}");
    assert!(out.contains("vs_flat no preference"), "{out}");
    assert!(
        out.contains("owner_bet mixed_curvature NO-PREFERENCE"),
        "{out}"
    );
    let flat_best = table(|a, _| if a == 0 { 0.1 } else { 0.2 });
    assert!(read_fits(&flat_best)
        .unwrap()
        .contains("vs_flat flat preferred"));
}

#[test]
fn reader_refuses_a_missing_or_repeated_fit() {
    let mut fits = table(|_, _| 0.1);
    fits.pop();
    assert!(matches!(
        read_fits(&fits),
        Err(SigFail::FitCount { a: 8, found: 4 })
    ));
    let mut fits = table(|_, _| 0.1);
    fits[0].r = 2; // a 0 now has r = 2 twice and no r = 1
    assert!(matches!(read_fits(&fits), Err(SigFail::FitCount { .. })));
}

#[test]
fn parse_refuses_another_graphs_raw_lines() {
    let raw = "om-bench sig raw 1\nedge_file_sha256 00\n";
    assert!(matches!(parse_raw(raw), Err(SigFail::WrongGraph { .. })));
    let ok = format!(
        "om-bench sig raw 1\nedge_file_sha256 {SIG_EDGE_SHA256}\nfit a 2 r 1 held_out_pairs 7 loss_3600 0.5 loss_4000 0.497 sigma 0.1 d_held 0.2\n"
    );
    let f = parse_raw(&ok).unwrap();
    assert_eq!(f.len(), 1);
    assert!(f[0].converged());
    assert!(!converged(1.0, 0.95));
}

#[test]
fn fit_until_stops_on_its_bound_or_its_ceiling_and_replays() {
    // A path of 12 nodes.
    let mut e = String::from("om-edges 1\nnodes 12\n");
    for i in 0..11 {
        e.push_str(&format!("{i} {}\n", i + 1));
    }
    let comp = largest_component(&parse_edge_file(e.as_bytes()).expect("parses")).expect("comp");
    let pairs = Pairs::of(&comp);
    let (held, init) = draw_split_and_init(7, pairs.len(), comp.n, 8);
    let a = fit_until(&pairs, &held, &init, 8, 8, 20_000);
    assert!(a.4, "a small path settles under the ceiling");
    assert!(a.3 >= STEPS && a.3.is_multiple_of(STOP_WINDOW) && a.3 <= 20_000);
    let b = fit_until(&pairs, &held, &init, 8, 8, 20_000);
    assert_eq!((a.0, a.1.to_bits(), a.3), (b.0, b.1.to_bits(), b.3));
    // A ceiling under the floor ends the fit there, not converged.
    let c = fit_until(&pairs, &held, &init, 8, 8, 800);
    assert_eq!((c.3, c.4), (800, false));
}

/// Every pair of five nodes on a path, one pair in four held out.
fn five_on_a_path() -> (Pairs, Vec<bool>, Vec<f64>) {
    let mut p = Pairs {
        i: Vec::new(),
        j: Vec::new(),
        g: Vec::new(),
    };
    for i in 0..5u32 {
        for j in i + 1..5 {
            p.i.push(i);
            p.j.push(j);
            p.g.push(f64::from(j - i));
        }
    }
    let held: Vec<bool> = (0..p.len()).map(|k| k % 4 == 3).collect();
    let init = (0..5 * 4)
        .map(|k| (((k * 7) % 11) as f64 - 5.0) * 0.013)
        .collect();
    (p, held, init)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} is not {b}");
}

/// The expected numbers come from a second program written from the block's
/// text alone: the same Adam with a complex-step gradient in Python.
#[test]
fn sixty_adam_steps_give_the_numbers_of_a_second_program() {
    let (pairs, held, init) = five_on_a_path();
    let (x, sigma, lc, lf) = fit(&pairs, &held, &init, 4, 2, 60, 40);
    close(x[0], -0.25351988861783886);
    close(x[1], 0.3593468160641671);
    close(x[3], 0.39075867513307805);
    close(x[19], 0.31099938077112316);
    close(sigma, 0.2684037584487964);
    close(lc, 0.25642859977817567);
    close(lf, 0.17788374450823657);
    // A check step at or past the end records the last loss twice.
    let (_, _, lc, lf) = fit(&pairs, &held, &init, 4, 2, 60, 60);
    assert_eq!(lc.to_bits(), lf.to_bits());
}

#[test]
fn fit_until_takes_the_steps_of_fit_and_stops_by_the_blocks_rule() {
    let (pairs, held, init) = five_on_a_path();
    // Under the floor of 4000 steps the ceiling ends it: the same point as
    // `fit` after as many steps.
    let u = fit_until(&pairs, &held, &init, 4, 2, 800);
    let f = fit(&pairs, &held, &init, 4, 2, 800, 400);
    assert_eq!((u.3, u.4), (800, false));
    assert_eq!(u.0, f.0);
    assert_eq!((u.1, u.2), (f.1, f.3));
    // From step 4000 on, a window is met when the loss moved by at most 1% of
    // itself or by at most a millionth; the first met window ends the fit.
    for dim in [1usize, 2, 4] {
        for a in [0, dim] {
            let u = fit_until(&pairs, &held, &init[..5 * dim], dim, a, 20_000);
            let mut t = STEPS;
            loop {
                let f = fit(&pairs, &held, &init[..5 * dim], dim, a, t, t - STOP_WINDOW);
                let met = converged(f.2, f.3) || (f.2 - f.3).abs() <= STOP_ABS;
                if met || t >= 20_000 {
                    assert_eq!((u.3, u.4, u.2), (t, met, f.3), "dim {dim} a {a}");
                    break;
                }
                t += STOP_WINDOW;
            }
        }
    }
}

#[test]
fn the_convergence_rule_is_relative_to_the_earlier_loss() {
    assert!(converged(10.0, 9.95), "0.5% of 10");
    assert!(!converged(0.1, 0.098), "2% of 0.1");
    assert!(converged(0.0, 0.0));
    assert!(!converged(0.0, 1.0));
    assert!(converged(1.0, 1.0));
}

#[test]
fn distortion_and_gradient_at_points_worked_by_hand() {
    let pairs = Pairs {
        i: vec![0, 0],
        j: vec![1, 2],
        g: vec![2.0, 4.0],
    };
    // Flat, two dimensions: distances 3 and 5, so |d/g - 1| is 0.5 and 0.25.
    let flat = [0.0, 0.0, 3.0, 0.0, 0.0, 5.0];
    let none = [false, false];
    let d = mean_distortion(&flat, 0.0, 0, 2, &pairs, &none, false);
    assert_eq!(d, 0.375);
    assert!(mean_distortion(&flat, 0.0, 0, 2, &pairs, &none, true).is_nan());
    // A pair that does not start at the first node: distance 5 against 2.
    let later = Pairs {
        i: vec![1],
        j: vec![2],
        g: vec![2.0],
    };
    let apart = [9.0, 9.0, 0.0, 0.0, 3.0, 4.0];
    let d = mean_distortion(&apart, 0.0, 0, 2, &later, &[false], false);
    assert_eq!(d, 1.5);
    // Two nodes on the same hyperbolic point, apart in the flat coordinate:
    // the gradient stays a number.
    let same = [0.0, 0.0, 0.0, 3.0, 0.0, 5.0];
    let mut grad = [0.0; 6];
    let (_, gsig) = loss_and_grad(&same, 0.0, 1, 2, &pairs, &none, false, &mut grad);
    assert!(
        gsig == 0.0 && grad.iter().all(|g| g.is_finite()),
        "{grad:?}"
    );
    assert!(!pairs.is_empty());
    let one = Pairs {
        i: Vec::new(),
        j: Vec::new(),
        g: Vec::new(),
    };
    assert!(one.is_empty());
}

#[test]
fn the_fits_of_any_edge_file_are_written_one_line_each() {
    let bytes = binary_tree(2);
    let lines = |raw: &str| raw.lines().map(str::to_string).collect::<Vec<_>>();
    let raw = lines(&fits_of(&bytes).expect("fits"));
    assert_eq!(raw.len(), 5 + 25);
    assert_eq!(raw[0], "om-bench sig raw 1");
    assert_eq!(raw[2..4], ["component_nodes 7", "pairs 21"]);
    assert_eq!(raw[4], "dim 8 steps 4000 check 3600 rate 0.01");
    assert!(
        raw[5].starts_with("fit a 0 r 1 held_out_pairs "),
        "{}",
        raw[5]
    );
    assert!(
        raw[29].starts_with("fit a 8 r 5 held_out_pairs "),
        "{}",
        raw[29]
    );

    let until = lines(&fits_until_of(&bytes, 400).expect("fits"));
    assert_eq!(until.len(), 5 + 25);
    assert_eq!(until[0], "om-bench sig raw 2");
    assert_eq!(
        until[4],
        "dim 8 window 400 bound 0.01 abs 0.000001 floor 4000 ceiling 400 rate 0.01"
    );
    assert!(
        until[5].contains(" steps 400 converged 0 loss "),
        "{}",
        until[5]
    );
}

#[test]
fn the_reading_is_printed_whole() {
    let mut fits = table(|a, r| match a {
        0 => 1.0,
        2 => 0.5,
        4 if r == 1 => 0.5,
        4 => 0.25,
        6 => 0.75,
        _ => 0.875,
    });
    // Two of the best split's fits and one other did not converge.
    for f in &mut fits {
        if (f.a == 4 && f.r <= 2) || (f.a == 6 && f.r == 1) {
            f.loss_final = 0.5;
        }
    }
    let want = "split a 0 flat 8 mean_d_held 1 fits 5 not_converged 0
split a 2 flat 6 mean_d_held 0.5 fits 5 not_converged 0
split a 4 flat 4 mean_d_held 0.3 fits 5 not_converged 2
split a 6 flat 2 mean_d_held 0.75 fits 5 not_converged 1
split a 8 flat 0 mean_d_held 0.875 fits 5 not_converged 0
best a 4 flat 4
margin a 0 over best min 0.5 max 0.75
margin a 2 over best min 0 max 0.25
margin a 6 over best min 0.25 max 0.5
margin a 8 over best min 0.375 max 0.625
vs_flat a 4 preferred to flat
owner_bet mixed_curvature HOLDS
note best split has 2 not-converged fits
";
    let out = read_fits(&fits).expect("reads");
    assert!(out.starts_with(want), "{out}");
    assert_eq!(out.lines().count(), want.lines().count() + 1);
}

#[test]
fn a_tie_on_one_seed_is_no_preference() {
    let read = |d: &dyn Fn(usize, u64) -> f64| read_fits(&table(d)).expect("reads");
    // The mixed split is best; flat ties it on one seed.
    let out = read(&|a, r| match (a, r) {
        (4, _) => 0.25,
        (0, 1) => 0.25,
        _ => 0.5,
    });
    assert!(out.contains("vs_flat no preference"), "{out}");
    assert!(out.contains("mixed_curvature NO-PREFERENCE"), "{out}");
    // It beats flat on every seed, and all-hyperbolic only on four.
    let out = read(&|a, r| match (a, r) {
        (4, _) => 0.25,
        (8, 1) => 0.25,
        _ => 0.5,
    });
    assert!(out.contains("mixed_curvature NO-PREFERENCE"), "{out}");
    // All-hyperbolic is best but ties one other split on one seed.
    let out = read(&|a, r| match (a, r) {
        (8, _) => 0.25,
        (2, 1) => 0.25,
        _ => 0.5,
    });
    assert!(out.contains("mixed_curvature NO-PREFERENCE"), "{out}");
    // Two splits with one mean: the first in order is the best.
    assert!(read(&|a, _| if a < 4 { 0.25 } else { 0.5 }).contains("best a 0 flat 8"));
    let mut fits = table(|_, _| 0.25);
    fits[0].r = 2;
    assert!(matches!(
        read_fits(&fits),
        Err(SigFail::FitCount { a: 0, found: 6 })
    ));
}

#[test]
fn a_directory_is_read_and_refusals_say_what() {
    let mut raw = format!("om-bench sig raw 1\nedge_file_sha256 {SIG_EDGE_SHA256}\n");
    for f in table(|_, _| 0.25) {
        raw.push_str(&format!(
            "fit a {} r {} held_out_pairs 7 loss_3600 1 loss_4000 1 sigma 0 d_held 0.25\n",
            f.a, f.r
        ));
    }
    let dir = std::env::temp_dir().join(format!("om-bench-sig-read-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    std::fs::write(dir.join("raw.txt"), &raw).expect("write");
    let out = read_dir(&dir).expect("reads");
    std::fs::remove_dir_all(&dir).expect("removed");
    assert!(out.contains("best a 0 flat 8"), "{out}");
    // Fourteen words with one key wrong.
    let wrong = raw.replacen(" sigma ", " sigmoid ", 1);
    let said = match parse_raw(&wrong) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a wrong key was read"),
    };
    assert!(
        said.starts_with("malformed sig raw lines: fit line `fit a 0 r 1"),
        "{said}"
    );
}
