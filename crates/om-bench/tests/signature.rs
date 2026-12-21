//! Tests of PR-SIG-1's fitter and reader (packet M-9, batch V4-2).
//!
//! Provenance: the frozen block PR-SIG-1 in ONE_MIND.md §6. The graphs here
//! are built in the test (a path with a chord, a binary tree); the reader is
//! fed constructed fit lines. Each of the three planted faults named below is
//! a change a careless edit could make, and a test here fails on it.

use om_bench::signature::{
    converged, distance, draw_split_and_init, fit, fit_seed, loss_and_grad, mean_distortion,
    parse_raw, read_fits, run_bytes, FitRecord, Pairs, SigFail, SIG_EDGE_SHA256,
};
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
    use om_bench::graph::{largest_component, parse_edge_file};
    use om_bench::signature::{draw_split_and_init, fit_until, Pairs, STEPS, STOP_WINDOW};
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
