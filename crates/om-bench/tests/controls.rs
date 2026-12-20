//! Tests for the three controls (packet P8-02).
//!
//! Called by `cargo test -p om-bench --test controls`.
//! Provenance: ONE_MIND.md §6 PR-MEM-3 and Amendment 1; §8.4.4 packet P8-02.
//! The three planted faults each fail a test here: a disconnecting swap
//! accepted, a repeated edge accepted, the seed ignored.

use om_bench::controls::{
    build_controls, try_double_edge_swap, ACCEPTED_SWAPS_PER_EDGE, ATTEMPT_CAP_PER_EDGE,
    REALISATIONS,
};
use om_bench::{parse_edge_file, run_mem3_measure};
use std::collections::BTreeSet;

fn cycle6() -> Vec<u8> {
    b"om-edges 1\nnodes 6\n0 1\n0 5\n1 2\n2 3\n3 4\n4 5\n".to_vec()
}

fn degrees(bytes: &[u8]) -> Vec<usize> {
    let g = parse_edge_file(bytes).expect("edge file");
    (0..g.nodes()).map(|i| g.neighbours(i).len()).collect()
}

fn is_connected(bytes: &[u8]) -> bool {
    let g = parse_edge_file(bytes).expect("edge file");
    if g.nodes() == 0 {
        return false;
    }
    let mut seen = vec![false; g.nodes()];
    let mut stack = vec![0usize];
    seen[0] = true;
    let mut n = 1usize;
    while let Some(u) = stack.pop() {
        for &v in g.neighbours(u) {
            let v = v as usize;
            if !seen[v] {
                seen[v] = true;
                n += 1;
                stack.push(v);
            }
        }
    }
    n == g.nodes()
}

fn edge_count(bytes: &[u8]) -> usize {
    let g = parse_edge_file(bytes).expect("edge file");
    let mut n = 0usize;
    for u in 0..g.nodes() {
        for &v in g.neighbours(u) {
            if (v as usize) > u {
                n += 1;
            }
        }
    }
    n
}

fn built() -> om_bench::controls::BuiltControls {
    build_controls(
        &cycle6(),
        ACCEPTED_SWAPS_PER_EDGE,
        ATTEMPT_CAP_PER_EDGE,
        REALISATIONS,
    )
    .expect("controls")
}

#[test]
fn the_spanning_tree_measures_exactly_zero() {
    let built = built();
    let tree = &built.tree;
    let g = parse_edge_file(tree).expect("tree parses");
    assert_eq!(g.nodes(), 6);
    assert_eq!(edge_count(tree), 5, "a spanning tree has n − 1 edges");
    assert!(is_connected(tree));
    let text = run_mem3_measure(tree).expect("tree is measurable");
    let mut batches = 0;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("batch ") {
            let h = rest.split_whitespace().nth(2).expect("h");
            assert_eq!(h, "0", "tree batch is not exactly 0: {line}");
            batches += 1;
        }
    }
    assert_eq!(batches, 20);
}

#[test]
fn every_matched_graph_keeps_the_component() {
    let input = degrees(&cycle6());
    let built = built();
    assert_eq!(built.random.len(), 20);
    for real in &built.random {
        assert!(
            real.matched,
            "realisation {} hit the attempt cap at {}",
            real.r, real.attempts
        );
        assert_eq!(real.accepted, ACCEPTED_SWAPS_PER_EDGE * 6);
        let bytes = real.bytes.as_ref().expect("accepted graph is written");
        parse_edge_file(bytes).expect("simple: the parser rejects a repeated edge");
        assert!(
            is_connected(bytes),
            "realisation {} is disconnected",
            real.r
        );
        assert_eq!(
            degrees(bytes),
            input,
            "realisation {} changed a degree",
            real.r
        );
        assert_eq!(edge_count(bytes), 6);
    }
}

#[test]
fn the_same_input_gives_the_same_bytes_and_two_seeds_differ() {
    let a = built();
    let b = built();
    assert_eq!(a.manifest, b.manifest);
    assert_eq!(a.files, b.files);
    let mut distinct = BTreeSet::new();
    for real in &a.random {
        distinct.insert(real.bytes.clone());
    }
    assert!(
        distinct.len() > 1,
        "twenty realisations are one graph: the seed was ignored"
    );
}

#[test]
fn the_flat_control_records_points_and_edges_before_the_component() {
    let built = built();
    assert_eq!(built.flat.len(), 20);
    for real in &built.flat {
        assert_eq!(real.points, 6, "points are the component's node count");
        assert_eq!(real.edges, 6, "edges before the component is taken");
        let g = parse_edge_file(&real.bytes).expect("flat file");
        assert_eq!(g.nodes(), real.points);
        assert_eq!(edge_count(&real.bytes), real.edges);
        let (cn, ce) = independent_component(&real.bytes);
        assert_eq!(cn, real.component_nodes);
        assert_eq!(ce, real.component_edges);
        // The file is the graph before the component is taken, so it keeps
        // every point even when the component is smaller.
        assert_eq!(g.nodes(), 6);
    }
    assert!(
        built
            .manifest
            .lines()
            .any(|l| l.starts_with("flat 1 points 6 edges 6 ")),
        "{}",
        built.manifest
    );
}

fn independent_component(bytes: &[u8]) -> (usize, usize) {
    let g = parse_edge_file(bytes).unwrap();
    let n = g.nodes();
    let mut seen = vec![false; n];
    let mut best = 0usize;
    let mut best_set = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut stack = vec![start];
        seen[start] = true;
        let mut members = vec![start];
        while let Some(u) = stack.pop() {
            for &v in g.neighbours(u) {
                let v = v as usize;
                if !seen[v] {
                    seen[v] = true;
                    stack.push(v);
                    members.push(v);
                }
            }
        }
        if members.len() > best {
            best = members.len();
            best_set = members;
        }
    }
    let set: BTreeSet<usize> = best_set.into_iter().collect();
    let mut edges = 0usize;
    for u in 0..n {
        for &v in g.neighbours(u) {
            if (v as usize) > u && set.contains(&u) && set.contains(&(v as usize)) {
                edges += 1;
            }
        }
    }
    (set.len(), edges)
}

#[test]
fn a_disconnecting_swap_is_rejected() {
    // Path 0-1-2-3-4-5. Edges (0,1) and (3,4), bit 0, proposes (0,4) and (1,3).
    // Neither edge exists and neither is a loop, and the graph falls into
    // {0,4,5} and {1,2,3}. Accepting it is the planted fault.
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
    assert!(
        try_double_edge_swap(6, &edges, 0, 3, 0).is_none(),
        "a swap that disconnects was accepted"
    );
    // The other bit reconnects. If every swap were rejected the test above
    // would pass for the wrong reason.
    let kept = try_double_edge_swap(6, &edges, 0, 3, 1).expect("this swap stays connected");
    assert_eq!(kept.len(), edges.len());
    assert!(is_connected(&emit(6, &kept)));
}

#[test]
fn a_repeated_edge_is_rejected() {
    // Square 0-1-2-3-0 plus diagonal (0,2). Swapping (1,2) with (0,3) on bit 0
    // proposes (1,3) and (0,2). (0,2) is already an edge. The graph would stay
    // connected, so only the repeated-edge check rejects it.
    let edges = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3)];
    let i = edges.iter().position(|e| *e == (1, 2)).unwrap();
    let j = edges.iter().position(|e| *e == (0, 3)).unwrap();
    assert!(
        try_double_edge_swap(4, &edges, i, j, 0).is_none(),
        "a repeated edge was accepted"
    );
}

fn emit(n: usize, edges: &[(u32, u32)]) -> Vec<u8> {
    let mut edges = edges.to_vec();
    edges.sort_unstable();
    let mut out = format!("om-edges 1\nnodes {n}\n");
    for (u, v) in edges {
        out.push_str(&format!("{u} {v}\n"));
    }
    out.into_bytes()
}

/// The controls refuse on the measurer's ladder: a largest component under
/// four nodes has no quadruple and is refused by name, not built.
#[test]
fn controls_refuse_a_component_too_small_for_a_quadruple() {
    let bytes = b"om-edges 1\nnodes 5\n0 1\n1 2\n3 4\n";
    let err = build_controls(
        bytes,
        ACCEPTED_SWAPS_PER_EDGE,
        ATTEMPT_CAP_PER_EDGE,
        REALISATIONS,
    )
    .err()
    .expect("refused");
    assert!(
        matches!(
            err,
            om_bench::controls::ControlFail::Refuse(
                om_bench::graph::Refuse::ComponentTooSmallForQuadruple(3)
            )
        ),
        "{err}"
    );
}

/// Over the 8,192-node ceiling the controls refuse too, as the measurer does.
#[test]
fn controls_refuse_a_component_over_the_ceiling() {
    let n = om_bench::graph::MAX_COMPONENT_NODES + 1;
    let mut bytes = format!("om-edges 1\nnodes {n}\n").into_bytes();
    for i in 0..(n - 1) {
        bytes.extend_from_slice(format!("{i} {}\n", i + 1).as_bytes());
    }
    let err = build_controls(
        &bytes,
        ACCEPTED_SWAPS_PER_EDGE,
        ATTEMPT_CAP_PER_EDGE,
        REALISATIONS,
    )
    .err()
    .expect("refused");
    assert!(
        matches!(
            err,
            om_bench::controls::ControlFail::Refuse(
                om_bench::graph::Refuse::ComponentCeilingExceeded(c)
            ) if c == n
        ),
        "{err}"
    );
}
