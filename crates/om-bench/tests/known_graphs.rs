//! Integration tests for the PR-MEM-3 estimator (packet P8-01).
//!
//! Every assertion is on a graph whose answer is known: trees, stars, paths
//! and the complete graph give zero; cycles of `4k` nodes have largest
//! four-point value `k` by full enumeration; every connected graph on at
//! most twelve nodes from a committed list is checked against a second
//! implementation written another way (Floyd-Warshall and sorted sums).
//! Three tests cover the planted-fault requirement named in §8.4.4.
//!
//! Provenance: written in this repository (first added in commit 74c4d45,
//! 2026-12-14, "P8-01 om-bench: edge file, largest component, four-point h of
//! PR-MEM-3").

use om_bench::graph::Refuse;
use om_bench::{
    choose4, four_point_doubled, is_distinct_quad, largest_component, parse_edge_file,
    run_mem3_measure, twenty_batches, SplitMix64, BATCH_COUNT, BATCH_SIZE,
};

fn edge_file(nodes: usize, edges: &[(u32, u32)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"om-edges 1\n");
    out.extend_from_slice(format!("nodes {nodes}\n").as_bytes());
    let mut sorted = edges.to_vec();
    sorted.sort();
    sorted.dedup();
    for (u, v) in sorted {
        assert!(u < v);
        out.extend_from_slice(format!("{u} {v}\n").as_bytes());
    }
    out
}

/// Zeroed digest: enough for the deterministic seed, the digest's exact bytes
/// never need to match a hash for these unit tests.
fn flat_digest() -> [u8; 32] {
    [0_u8; 32]
}

fn measure_result(nodes: usize, edges: &[(u32, u32)]) -> (f64, u32, bool) {
    let bytes = edge_file(nodes, edges);
    let graph = parse_edge_file(&bytes).expect("parse");
    let comp = largest_component(&graph).expect("component");
    let reading = twenty_batches(&comp, &flat_digest());
    // Enumeration mode: all 20 batches equal.
    if reading.enumerated {
        for h in &reading.h {
            assert!(
                (*h - reading.h[0]).abs() < 1e-12,
                "enumeration mode: batch values diverge: {reading:?}"
            );
        }
    }
    (reading.h[0], reading.largest_doubled, reading.enumerated)
}

// ---------- Trees give exactly zero ----------

#[test]
fn star_of_6_gives_zero() {
    let edges: Vec<(u32, u32)> = (1..=5).map(|k| (0_u32, k)).collect();
    let (h, largest_doubled, enumerated) = measure_result(6, &edges);
    assert!(enumerated, "small graph should enumerate");
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

#[test]
fn path_of_6_gives_zero() {
    let edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)];
    let (h, largest_doubled, enumerated) = measure_result(6, &edges);
    assert!(enumerated);
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

#[test]
fn balanced_binary_tree_gives_zero() {
    // 7 nodes: a root with two children, each with two children.
    let edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)];
    let (h, largest_doubled, enumerated) = measure_result(7, &edges);
    assert!(enumerated);
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

// ---------- Complete graphs give exactly zero ----------

fn k_n(n: usize) -> Vec<(u32, u32)> {
    let mut edges = Vec::new();
    for u in 0..n as u32 {
        for v in (u + 1)..n as u32 {
            edges.push((u, v));
        }
    }
    edges
}

#[test]
fn k4_gives_zero() {
    let (h, largest_doubled, _) = measure_result(4, &k_n(4));
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

#[test]
fn k5_gives_zero() {
    let (h, largest_doubled, _) = measure_result(5, &k_n(5));
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

#[test]
fn k6_gives_zero() {
    let (h, largest_doubled, _) = measure_result(6, &k_n(6));
    assert_eq!(largest_doubled, 0);
    assert_eq!(h, 0.0);
}

// ---------- Cycle of 4k nodes: largest four-point value = k ----------

fn cycle_n(n: usize) -> Vec<(u32, u32)> {
    let mut edges: Vec<(u32, u32)> = (0..(n as u32 - 1)).map(|k| (k, k + 1)).collect();
    edges.push((0_u32, n as u32 - 1));
    edges
}

#[test]
fn cycle_of_4_has_largest_fp_1() {
    let (_, largest_doubled, _) = measure_result(4, &cycle_n(4));
    assert_eq!(largest_doubled, 2, "doubled four-point value for 4-cycle"); // 2·k = 2
}

#[test]
fn cycle_of_8_has_largest_fp_2() {
    let (_, largest_doubled, _) = measure_result(8, &cycle_n(8));
    assert_eq!(largest_doubled, 4); // 2·k = 4
}

#[test]
fn cycle_of_12_has_largest_fp_3() {
    let (_, largest_doubled, _) = measure_result(12, &cycle_n(12));
    assert_eq!(largest_doubled, 6); // 2·k = 6
}

#[test]
fn cycle_of_16_has_largest_fp_4() {
    let (_, largest_doubled, _) = measure_result(16, &cycle_n(16));
    assert_eq!(largest_doubled, 8); // 2·k = 8
}

// ---------- Floyd-Warshall + sorted-sums reference on every connected
//            graph of the committed list with at most 12 nodes. ----------

/// A tiny second implementation: all-pairs Floyd-Warshall on an `n × n`
/// adjacency matrix, four-point values taken by sorting the three sums.
mod reference {
    pub struct Ref {
        pub n: usize,
        pub dist: Vec<u32>, // row-major, u32::MAX for unreachable
    }

    impl Ref {
        pub fn from_edges(n: usize, edges: &[(u32, u32)]) -> Self {
            let inf = u32::MAX / 4;
            let mut dist = vec![inf; n * n];
            for i in 0..n {
                dist[i * n + i] = 0;
            }
            for &(u, v) in edges {
                let (u, v) = (u as usize, v as usize);
                dist[u * n + v] = 1;
                dist[v * n + u] = 1;
            }
            for k in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        let a = dist[i * n + k];
                        let b = dist[k * n + j];
                        if a != inf && b != inf {
                            let c = a + b;
                            if c < dist[i * n + j] {
                                dist[i * n + j] = c;
                            }
                        }
                    }
                }
            }
            Self { n, dist }
        }

        pub fn largest_component_nodes(&self) -> Vec<usize> {
            // The committed graphs are connected, so the whole node set is one component,
            // unless the test says otherwise.
            (0..self.n).collect()
        }

        pub fn d(&self, i: usize, j: usize) -> u32 {
            self.dist[i * self.n + j]
        }

        pub fn enumerate_quadruples(&self, members: &[usize]) -> (u128, u32, u128) {
            let mut sum_doubled: u128 = 0;
            let mut largest: u32 = 0;
            let mut count: u128 = 0;
            let m = members.len();
            for i in 0..m {
                for j in (i + 1)..m {
                    for k in (j + 1)..m {
                        for l in (k + 1)..m {
                            let (a, b, c, d) = (members[i], members[j], members[k], members[l]);
                            let mut s = [
                                self.d(a, b) + self.d(c, d),
                                self.d(a, c) + self.d(b, d),
                                self.d(a, d) + self.d(b, c),
                            ];
                            s.sort_unstable();
                            let v = s[2] - s[1];
                            sum_doubled += v as u128;
                            if v > largest {
                                largest = v;
                            }
                            count += 1;
                        }
                    }
                }
            }
            (sum_doubled, largest, count)
        }

        pub fn mean_distance(&self, members: &[usize]) -> f64 {
            let mut sum = 0_u64;
            let mut pairs = 0_u64;
            for i in 0..members.len() {
                for j in (i + 1)..members.len() {
                    sum += self.d(members[i], members[j]) as u64;
                    pairs += 1;
                }
            }
            sum as f64 / pairs as f64
        }
    }
}

/// A named graph: (informal name, node count, edges).
type SmallGraph = (&'static str, usize, Vec<(u32, u32)>);

/// A committed list of connected graphs with at most 12 nodes.
fn committed_small_graphs() -> Vec<SmallGraph> {
    let mut out: Vec<SmallGraph> = Vec::new();

    out.push(("path4", 4, vec![(0, 1), (1, 2), (2, 3)]));
    out.push(("star5", 5, vec![(0, 1), (0, 2), (0, 3), (0, 4)]));
    out.push(("path6", 6, vec![(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]));
    out.push((
        "path12",
        12,
        (0..11_u32).map(|k| (k, k + 1)).collect::<Vec<_>>(),
    ));

    out.push(("cycle5", 5, cycle_n(5)));
    out.push(("cycle6", 6, cycle_n(6)));
    out.push(("cycle8", 8, cycle_n(8)));
    out.push(("cycle12", 12, cycle_n(12)));

    out.push(("k4", 4, k_n(4)));
    out.push(("k5", 5, k_n(5)));
    out.push(("k6", 6, k_n(6)));
    out.push(("k7", 7, k_n(7)));

    out.push((
        "petersen",
        10,
        vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (0, 4), // outer 5-cycle
            (5, 7),
            (5, 8),
            (6, 8),
            (6, 9),
            (7, 9), // inner 5-cycle as a star of pairs
            (0, 5),
            (1, 6),
            (2, 7),
            (3, 8),
            (4, 9), // spokes
        ],
    ));

    out.push((
        "complete_bipartite_3_3",
        6,
        vec![
            (0, 3),
            (0, 4),
            (0, 5),
            (1, 3),
            (1, 4),
            (1, 5),
            (2, 3),
            (2, 4),
            (2, 5),
        ],
    ));

    out.push((
        "path_with_two_leaves_11",
        11,
        vec![
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (6, 9), // branch
            (9, 10),
        ],
    ));

    // A dense graph on 8 nodes: K_4 glued to another K_4 at a shared edge.
    out.push(("two_k4_glued", 8, {
        let mut e = Vec::new();
        for u in 0_u32..4 {
            for v in (u + 1)..4 {
                e.push((u, v));
            }
        }
        // Second K_4 on nodes {4,5,6,7} but joined via edges (2,4) and (3,5)
        for u in 4_u32..8 {
            for v in (u + 1)..8 {
                e.push((u, v));
            }
        }
        e.push((2, 4));
        e.push((3, 5));
        e
    }));

    // A cycle of 10 with a chord.
    out.push(("cycle10_with_chord", 10, {
        let mut e = cycle_n(10);
        e.push((0, 5));
        e
    }));

    out
}

#[test]
fn small_graphs_match_reference() {
    for (name, n, edges) in committed_small_graphs() {
        let bytes = edge_file(n, &edges);
        let graph = parse_edge_file(&bytes).expect(name);
        let comp = largest_component(&graph).expect(name);

        // Build the reference's node list for the component. The tests above
        // pick connected graphs, so the component is the whole node set. Map
        // the main component's local indices back to global ids via reparse.
        let refr = reference::Ref::from_edges(n, &edges);
        let members: Vec<usize> = refr.largest_component_nodes();

        let (ref_sum_doubled, ref_largest, ref_count) = refr.enumerate_quadruples(&members);
        let ref_mean = refr.mean_distance(&members);

        // Walk the main component's quadruples in its own local order. Since
        // both graphs are connected on the same node set and `largest_component`
        // sorts members ascending, the local-to-global map is the identity.
        let m = comp.n;
        assert_eq!(m, n, "{name}: component size must equal node count");
        let mut sum_doubled: u128 = 0;
        let mut largest: u32 = 0;
        let mut count: u128 = 0;
        for a in 0..m {
            for b in (a + 1)..m {
                for c in (b + 1)..m {
                    for d in (c + 1)..m {
                        let v = four_point_doubled(&comp, a, b, c, d);
                        sum_doubled += v as u128;
                        if v > largest {
                            largest = v;
                        }
                        count += 1;
                    }
                }
            }
        }
        assert_eq!(
            sum_doubled, ref_sum_doubled,
            "{name}: sum of doubled values"
        );
        assert_eq!(largest, ref_largest, "{name}: largest doubled value");
        assert_eq!(count, ref_count, "{name}: quadruple count");
        assert_eq!(count, choose4(m), "{name}: count equals C(n,4)");
        assert!(
            (comp.mean_distance() - ref_mean).abs() < 1e-12,
            "{name}: mean distance ({} vs {})",
            comp.mean_distance(),
            ref_mean
        );
    }
}

// ---------- The deterministic output: same bytes twice ----------

#[test]
fn same_file_gives_same_bytes_twice() {
    // A 50-node ring with chords. Big enough to force sampled mode.
    let mut edges: Vec<(u32, u32)> = (0..49_u32).map(|k| (k, k + 1)).collect();
    edges.push((0, 49));
    for k in 0_u32..5 {
        edges.push((k, k + 20));
    }
    edges.sort();
    edges.dedup();
    let bytes = edge_file(50, &edges);
    let a = run_mem3_measure(&bytes).unwrap();
    let b = run_mem3_measure(&bytes).unwrap();
    assert_eq!(a, b);
    assert!(a.contains("mode sample"), "n=50 must sample");
}

// ---------- Refusals ----------

#[test]
fn component_over_ceiling_refused_by_name() {
    // A path of 8,193 nodes: one component above the ceiling.
    let n = 8193u32;
    let edges: Vec<(u32, u32)> = (0..n - 1).map(|i| (i, i + 1)).collect();
    let g = parse_edge_file(&edge_file(n as usize, &edges)).unwrap();
    let err = largest_component(&g).unwrap_err();
    let text = err.to_string();
    assert!(
        matches!(err, Refuse::ComponentCeilingExceeded(8193)),
        "{err:?}"
    );
    assert!(
        text.contains("8193") && text.contains("8192"),
        "refusal must name the sizes: {text}"
    );
}

#[test]
fn the_ceiling_is_on_the_component_not_on_the_file() {
    // 9,000 nodes in the file, the largest component a path of 500.
    let edges: Vec<(u32, u32)> = (0..499u32).map(|i| (i, i + 1)).collect();
    let g = parse_edge_file(&edge_file(9000, &edges)).unwrap();
    let c = largest_component(&g).unwrap();
    assert_eq!(c.n, 500);
}

#[test]
fn malformed_bad_magic_refused_by_name() {
    let bytes = b"om-edges 2\nnodes 4\n".to_vec();
    assert!(matches!(parse_edge_file(&bytes), Err(Refuse::MissingMagic)));
}

#[test]
fn malformed_bad_node_header_refused_by_name() {
    let bytes = b"om-edges 1\nedges 4\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::MissingNodeCount)
    ));
}

#[test]
fn malformed_edge_not_ascending_refused_by_name() {
    let bytes = b"om-edges 1\nnodes 4\n1 0\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::EdgeNotAscending(3))
    ));
}

#[test]
fn malformed_edge_out_of_range_refused_by_name() {
    let bytes = b"om-edges 1\nnodes 4\n0 4\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::EdgeOutOfRange(3))
    ));
}

#[test]
fn malformed_edge_duplicate_refused_by_name() {
    let bytes = b"om-edges 1\nnodes 4\n0 1\n0 1\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::EdgeDuplicate(4))
    ));
}

#[test]
fn malformed_edge_out_of_order_refused_by_name() {
    let bytes = b"om-edges 1\nnodes 4\n1 2\n0 3\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::EdgeOutOfOrder(4))
    ));
}

#[test]
fn malformed_blank_interior_line_refused() {
    let bytes = b"om-edges 1\nnodes 4\n0 1\n\n1 2\n".to_vec();
    assert!(matches!(
        parse_edge_file(&bytes),
        Err(Refuse::TrailingGarbage)
    ));
}

// ---------- Fault 3 catcher: mean distance is on the component only. ----------

#[test]
fn mean_distance_is_over_the_component_not_the_whole_graph() {
    // The 4-cycle has one quadruple {0,1,2,3}; its sums are {2,4,2}, doubled
    // value 2, so the only four-point value is 1. The mean distance of the
    // component is 8/6 = 4/3. Therefore `h = 1 / (4/3) = 3/4` exactly.
    // A fault that divided the sum of component distances by `C(nodes,2)`
    // instead of `pair_count` would make `h = 1 / (8/10) = 5/4`.
    let bytes = edge_file(5, &[(0, 1), (1, 2), (2, 3), (0, 3)]);
    let out = run_mem3_measure(&bytes).expect("measure");
    for line in out.lines().filter(|l| l.starts_with("batch ")) {
        let h: f64 = line.rsplit_once(' ').unwrap().1.parse().unwrap();
        assert!(
            (h - 0.75).abs() < 1e-12,
            "4-cycle+isolated must give h=3/4, got: {line}"
        );
    }
    // Also pin the mean distance line.
    let mean_line = out
        .lines()
        .find(|l| l.starts_with("mean_distance "))
        .expect("mean_distance");
    let md: f64 = mean_line.rsplit_once(' ').unwrap().1.parse().unwrap();
    let expected = 8.0_f64 / 6.0_f64;
    assert!(
        (md - expected).abs() < 1e-15,
        "mean distance of component: got {md}, expected {expected}"
    );
}

// ---------- Fault 2 catcher: sampled quadruples are pairwise distinct. ----------

#[test]
fn sampled_quadruples_have_four_distinct_nodes() {
    // The sampler is called by `twenty_batches` in sampled mode; here we
    // call the distinctness check directly on the output of SplitMix64 in
    // the same way, so a fault in `is_distinct_quad` is seen.
    let mut rng = SplitMix64::new(0x1234_5678_abcd_ef01);
    let n = 50_u64;
    // Draw 200,000 quadruples the same way the sampled run draws them. None
    // may have a repeated node.
    for _ in 0..200_000 {
        let (a, b, c, d) = loop {
            let a = rng.next_u64() % n;
            let b = rng.next_u64() % n;
            let c = rng.next_u64() % n;
            let d = rng.next_u64() % n;
            if is_distinct_quad(a as usize, b as usize, c as usize, d as usize) {
                break (a, b, c, d);
            }
        };
        assert!(
            a != b && a != c && a != d && b != c && b != d && c != d,
            "sampled quadruple has a repeated node: ({a},{b},{c},{d})"
        );
    }
}

// ---------- Choose4 check ----------

#[test]
fn choose4_basics() {
    assert_eq!(choose4(0), 0);
    assert_eq!(choose4(3), 0);
    assert_eq!(choose4(4), 1);
    assert_eq!(choose4(5), 5);
    assert_eq!(choose4(12), 495);
    assert_eq!(choose4(40), 91_390);
    assert_eq!(choose4(41), 101_270);
}

// ---------- Mode boundary check ----------

#[test]
fn mode_boundary_at_choose4_equals_100_000() {
    // n=40 is at or below 100,000 → enumeration.
    let bytes = edge_file(40, &cycle_n(40));
    let graph = parse_edge_file(&bytes).unwrap();
    let comp = largest_component(&graph).unwrap();
    let reading = twenty_batches(&comp, &flat_digest());
    assert!(reading.enumerated, "n=40 must enumerate (C(40,4)=91,390)");
    assert_eq!(reading.per_batch, 91_390);

    // n=41 is just above → sampled.
    let bytes = edge_file(41, &cycle_n(41));
    let graph = parse_edge_file(&bytes).unwrap();
    let comp = largest_component(&graph).unwrap();
    let reading = twenty_batches(&comp, &flat_digest());
    assert!(!reading.enumerated, "n=41 must sample");
    assert_eq!(reading.per_batch, BATCH_SIZE as u64);
    assert_eq!(reading.h.len(), BATCH_COUNT);
}

/// PR-MEM-3 Amendment 1 fixes the seed. The expected value is computed here
/// with `sha2` directly, on a digest that is not all zero, so a seed formed
/// any other way (the digest's prefix combined with the batch number, say)
/// does not match.
#[test]
fn the_batch_seed_is_the_amendment_s() {
    use sha2::{Digest, Sha256};
    let mut file = [0u8; 32];
    for (i, b) in file.iter_mut().enumerate() {
        *b = i as u8 + 1;
    }
    for batch in [1u64, 2, 20] {
        let mut input = file.to_vec();
        input.extend_from_slice(&batch.to_le_bytes());
        let digest = Sha256::digest(&input);
        let want = u64::from_le_bytes(digest[..8].try_into().unwrap());
        assert_eq!(om_bench::hyperbolicity::batch_seed(&file, batch), want);
        let prefix = u64::from_le_bytes(file[..8].try_into().unwrap());
        assert_ne!(want, prefix ^ batch);
    }
    assert_ne!(
        om_bench::hyperbolicity::batch_seed(&file, 1),
        om_bench::hyperbolicity::batch_seed(&file, 2)
    );
}

#[test]
fn a_node_draw_is_the_top_bits_drawn_again_when_out_of_range() {
    // PR-MEM-3 Amendment 1. Written out a second way: for n = 5 the draw is
    // the top three bits of each output, skipping values 5, 6 and 7.
    use om_bench::hyperbolicity::SplitMix64;
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    for _ in 0..1000 {
        let want = loop {
            let r = b.next_u64() >> 61;
            if r < 5 {
                break r;
            }
        };
        assert_eq!(a.below(5), want);
    }
    // A power of two takes exactly one output per draw.
    let mut c = SplitMix64::new(7);
    let mut d = SplitMix64::new(7);
    for _ in 0..100 {
        assert_eq!(c.below(8192), d.next_u64() >> 51);
    }
    assert_eq!(SplitMix64::new(1).below(1), 0);
}

/// Two components of equal size: the one discovered first from node 0 is
/// kept, the rule the controls' `component_graph` and `component_counts`
/// follow. `Iterator::max_by_key` would keep the last; the measurer used it
/// until c6bc45c, which disagreed with the controls on a tie (recorded on
/// the flat-02 control of code-atoma-vite in evidence/mem3/run-v4).
#[test]
fn a_size_tie_keeps_the_component_found_first() {
    // Nodes 0..3: a 4-cycle (4 edges). Nodes 4..7: a path (3 edges).
    let first = edge_file(8, &[(0, 1), (1, 2), (2, 3), (0, 3), (4, 5), (5, 6), (6, 7)]);
    let c = largest_component(&parse_edge_file(&first).unwrap()).unwrap();
    assert_eq!((c.n, c.edges), (4, 4));
    // Swap the roles: the path now holds node 0, so it is kept.
    let second = edge_file(8, &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (4, 7)]);
    let c = largest_component(&parse_edge_file(&second).unwrap()).unwrap();
    assert_eq!((c.n, c.edges), (4, 3));
}

#[test]
fn a_node_count_past_u32_is_refused_before_allocation() {
    let bytes = b"om-edges 1\nnodes 4294967296\n0 1\n";
    assert!(matches!(
        parse_edge_file(bytes),
        Err(Refuse::NodeCountTooLarge(4_294_967_296))
    ));
    let text = Refuse::NodeCountTooLarge(4_294_967_296).to_string();
    assert!(text.contains("4294967295"), "{text}");
}

#[test]
fn a_node_count_that_no_graph_of_this_tool_has_is_refused_before_it_is_held() {
    for nodes in [1u64 << 24, 4_294_967_295] {
        let file = format!("om-edges 1\nnodes {nodes}\n");
        let e = parse_edge_file(file.as_bytes()).expect_err("held a list for every node");
        assert!(e.to_string().contains("above the ceiling"), "{e}");
    }
}

/// The published test vectors of SplitMix64 for seed zero: every sampled
/// figure depends on this stream.
#[test]
fn the_draw_is_splitmix64() {
    let mut rng = SplitMix64::new(0);
    assert_eq!(rng.next_u64(), 0xe220_a839_7b1d_cdaf);
    assert_eq!(rng.next_u64(), 0x6e78_9e6a_a1b9_65f4);
    assert_eq!(rng.next_u64(), 0x06c4_5d18_8009_454f);
}

#[test]
fn a_file_at_the_node_ceiling_is_read() {
    let ceiling = om_bench::graph::MAX_FILE_NODES;
    assert!(om_bench::graph::parse_edge_file(&edge_file(ceiling, &[])).is_ok());
    assert!(om_bench::graph::parse_edge_file(&edge_file(ceiling + 1, &[])).is_err());
}
