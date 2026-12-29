//! PR-DIM-1's reader and its ranking, checked against cases worked by hand.
//!
//! Provenance: written in this repository (2026-12-22, packet DIST). No source
//! file is carried.

use om_bench::dims::{held_out_ap, read, run, stored, ARMS};
use om_bench::signature::Pairs;

fn raw(ap: [f64; 5], settled: bool) -> String {
    let mut t = String::from("om-bench dim raw 1\n");
    for (k, arm) in ARMS.iter().enumerate() {
        for r in 1..=5 {
            t.push_str(&format!(
                "fit {} r {r} steps 4000 converged {} loss 0.1 sigma 0 d_held 0.2 nodes_read 9 ap {}\n",
                arm.name,
                u8::from(settled),
                ap[k]
            ));
        }
    }
    t
}

fn decide(graphs: &[String]) -> String {
    // Each graph is its own edge file.
    let named: Vec<_> = graphs
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let first = "om-bench dim raw 1\n";
            let of = format!("{first}edge_file_sha256 {i:064x}\n");
            ("g".to_string(), g.replace(first, &of))
        })
        .collect();
    let text = read(&named).unwrap();
    text.lines().last().unwrap().to_string()
}

#[test]
fn a_wider_address_needs_the_gain_on_every_graph() {
    let good = raw([0.40, 0.30, 0.42, 0.50, 0.45], true);
    let small = raw([0.40, 0.30, 0.42, 0.44, 0.43], true);
    assert_eq!(
        decide(&[good.clone(), good.clone(), good.clone()]),
        "decision WIDEN H4E4"
    );
    assert_eq!(
        decide(&[good.clone(), good.clone(), small]),
        "decision KEEP H3"
    );
    let ceiling = raw([0.40, 0.30, 0.42, 0.50, 0.45], false);
    assert!(decide(&[good.clone(), good, ceiling]).starts_with("decision KEEP H3 (the gain"));
}

#[test]
fn a_missing_or_repeated_fit_is_refused() {
    let t = raw([0.4; 5], true);
    let short: String = t.lines().take(20).map(|l| format!("{l}\n")).collect();
    assert!(read(&[("g".into(), short)]).is_err());
    let twice = format!("{t}{}\n", t.lines().last().unwrap());
    assert!(read(&[("g".into(), twice)]).is_err());
}

#[test]
fn average_precision_by_hand() {
    // Node 0 at the origin; 1, 2, 3 on a line at 1, 2, 3. Held out: 0-1 (far
    // in the graph), 0-2 (a neighbour), 0-3 (a neighbour).
    let pairs = Pairs {
        i: vec![0, 0, 0, 1],
        j: vec![1, 2, 3, 2],
        g: vec![2.0, 1.0, 1.0, 1.0],
    };
    let held = [true, true, true, false];
    let (ap, read) = held_out_ap(&[0.0, 1.0, 2.0, 3.0], 1, 0, &pairs, &held);
    // Node 0: hits at ranks 2 and 3 = (1/2 + 2/3)/2. Nodes 2 and 3: 1 each.
    assert_eq!(read, 3);
    assert!((ap - ((0.5 + 2.0 / 3.0) / 2.0 + 2.0) / 3.0).abs() < 1e-12);
}

#[test]
fn the_stored_grid_folds_the_scale_and_refuses_overflow() {
    let q = stored(&[0.3, 2.0], 2.0f64.ln(), 2, 1).unwrap();
    assert!((q[0] - 0.3).abs() < 1e-9 && (q[1] - 1.0).abs() < 1e-9);
    assert!(stored(&[1e10], 0.0, 1, 1).is_none());
}

#[test]
fn a_run_is_the_same_on_one_thread_and_on_four() {
    let edges = b"om-edges 1\nnodes 7\n0 1\n0 2\n1 3\n1 4\n2 5\n2 6\n";
    assert_eq!(run(edges, 1).unwrap(), run(edges, 4).unwrap());
}

#[test]
fn a_reading_needs_three_different_graphs() {
    let good = raw([0.40, 0.30, 0.42, 0.50, 0.45], true);
    let of = |d: &str| {
        let d = d.repeat(64);
        good.replace(
            "om-bench dim raw 1\n",
            &format!("om-bench dim raw 1\nedge_file_sha256 {d}\n"),
        )
    };
    let named = |g: &[String]| -> Vec<(String, String)> {
        g.iter().map(|t| ("g".to_string(), t.clone())).collect()
    };
    for graphs in [
        vec![of("a")],
        vec![of("a"), of("b")],
        vec![of("a"), of("a"), of("a")],
        vec![of("a"), of("b"), of("a")],
        vec![good.clone(), good.clone(), good.clone()],
    ] {
        assert!(
            read(&named(&graphs)).is_err(),
            "{} graphs were read",
            graphs.len()
        );
    }
    assert!(read(&named(&[of("a"), of("b"), of("c")])).is_ok());
}

#[test]
fn a_number_no_fit_can_give_and_a_digest_that_is_none_are_refused() {
    let good = raw([0.40, 0.30, 0.42, 0.50, 0.45], true);
    let graph = |digest: String, text: &str| {
        let head = "om-bench dim raw 1\n";
        let with = text.replace(head, &format!("{head}edge_file_sha256 {digest}\n"));
        ("g".to_string(), with)
    };
    let three = |last: (String, String)| {
        read(&[
            graph("a".repeat(64), &good),
            graph("b".repeat(64), &good),
            last,
        ])
    };
    three(graph("c".repeat(64), &good)).unwrap();
    for bad in [
        good.replace("ap 0.5", "ap 999"),
        good.replace("ap 0.5", "ap -0.5"),
        good.replace("d_held 0.2", "d_held NaN"),
        good.replace("d_held 0.2", "d_held -1"),
    ] {
        assert!(three(graph("c".repeat(64), &bad)).is_err());
    }
    for digest in [
        "A".repeat(64),
        format!("{} ", "a".repeat(64)),
        "c".to_string(),
        format!("{}\nedge_file_sha256 {}", "c".repeat(64), "d".repeat(64)),
    ] {
        assert!(three(graph(digest.clone(), &good)).is_err(), "{digest:?}");
    }
}
