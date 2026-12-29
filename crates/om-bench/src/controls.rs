//! The three controls of PR-MEM-3, built from the largest component.
//!
//! Called by the `om-bench` binary (`mem3 controls`) and by [`crate::mem3`]
//! (`mem3 run`) (packet P8-02, ONE_MIND.md §6, §8.4.4).
//!
//! Provenance: PR-MEM-3 block "Controls" and Amendment 1 (the stop rule and
//! [`crate::control_seed`]). A matched realisation stops at 10 × (edge count)
//! accepted double-edge swaps, or at 100 × (edge count) attempts, whichever
//! comes first. The flat control decides nothing. Nothing here trains or
//! measures quality.
//!
//! Limit, kept because a change would build other controls than the recorded
//! ones: a swap of two edges that share a node can give the same graph back and
//! is counted as accepted, 94 of 3,000 accepted swaps on the recorded
//! `code-elle-worker` component (392 nodes, 933 edges). A matched realisation
//! is mixed that much less than its count says.
//!
//! Graphs are rebuilt by walking [`Graph::neighbours`]. Edge-file bytes are
//! emitted and parsed back with [`parse_edge_file`]. `Graph` fields stay private.

use crate::graph::{parse_edge_file, Graph, Refuse, MAX_COMPONENT_NODES};
use crate::hyperbolicity::{control_seed, SplitMix64};
use crate::sha256_hex;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, BinaryHeap, VecDeque};
use std::fs;
use std::io;
use std::path::Path;

/// Accepted swaps per edge. PR-MEM-3: "10 × (edge count) accepted double-edge swaps".
pub const ACCEPTED_SWAPS_PER_EDGE: u64 = 10;

/// Attempt cap per edge. Amendment 1: "at most 100 × (edge count) swap attempts".
pub const ATTEMPT_CAP_PER_EDGE: u64 = 100;

/// Realisations. PR-MEM-3: "twenty realisations with seeds 1 to 20".
pub const REALISATIONS: u64 = 20;

/// Why building or writing the controls failed. Only [`ControlFail::Io`] can
/// come after a file was written.
#[derive(Debug)]
pub enum ControlFail {
    /// The parser refused an edge file, or the largest component has fewer
    /// than 4 nodes or more than [`MAX_COMPONENT_NODES`].
    Refuse(Refuse),
    /// The breadth-first spanning tree did not span the component.
    TreeDidNotSpan { nodes: usize, edges: usize },
    /// A directory or a file could not be written.
    Io(io::Error),
}

impl std::fmt::Display for ControlFail {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ControlFail::Refuse(r) => write!(f, "{r}"),
            ControlFail::TreeDidNotSpan { nodes, edges } => write!(
                f,
                "spanning tree has {edges} edges on {nodes} nodes, not a spanning tree"
            ),
            ControlFail::Io(e) => write!(f, "controls output: {e}"),
        }
    }
}

impl std::error::Error for ControlFail {}

/// One matched-random realisation. `bytes` is `None` when the attempt cap
/// was hit first (`matched` is false): no edge file is written for it.
pub struct RandomOut {
    pub r: u64,
    pub accepted: u64,
    pub attempts: u64,
    pub matched: bool,
    pub bytes: Option<Vec<u8>>,
}

/// One flat realisation. `bytes` is the graph before the largest component
/// is taken. `points` and `edges` are that graph; `component_nodes` and
/// `component_edges` are the component that remains.
pub struct FlatOut {
    pub r: u64,
    pub bytes: Vec<u8>,
    pub points: usize,
    pub edges: usize,
    pub component_nodes: usize,
    pub component_edges: usize,
}

/// Files the command writes, held in memory so a caller can measure them
/// before they touch the disk.
pub struct BuiltControls {
    /// `manifest.txt` body, ending in a newline.
    pub manifest: String,
    /// `(relative name, bytes)` in write order. Names are `tree.edges`,
    /// `random-01.edges` (only when the realisation accepted), `flat-01.edges`.
    pub files: Vec<(String, Vec<u8>)>,
    pub component_nodes: usize,
    pub component_edges: usize,
    pub tree: Vec<u8>,
    pub random: Vec<RandomOut>,
    pub flat: Vec<FlatOut>,
}

/// Build the tree, the matched-random realisations and the flat realisations.
///
/// `accepted_per_edge`, `attempt_cap_per_edge` and `realisations` are required:
/// the command passes [`ACCEPTED_SWAPS_PER_EDGE`], [`ATTEMPT_CAP_PER_EDGE`] and
/// [`REALISATIONS`]. Seeds are [`control_seed`] of the input bytes, `r = 1..=realisations`.
pub fn build_controls(
    edge_bytes: &[u8],
    accepted_per_edge: u64,
    attempt_cap_per_edge: u64,
    realisations: u64,
) -> Result<BuiltControls, ControlFail> {
    let graph = parse_edge_file(edge_bytes).map_err(ControlFail::Refuse)?;
    let comp = component_graph(&graph);
    // Keep the controls on the same refusal ladder as the measurer: the
    // largest component is the thing whose size is bounded and measured.
    if comp.n > MAX_COMPONENT_NODES {
        return Err(ControlFail::Refuse(Refuse::ComponentCeilingExceeded(
            comp.n,
        )));
    }
    if comp.n < 4 {
        return Err(ControlFail::Refuse(Refuse::ComponentTooSmallForQuadruple(
            comp.n,
        )));
    }
    let digest: [u8; 32] = Sha256::digest(edge_bytes).into();
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut random = Vec::new();
    let mut flat = Vec::new();
    let mut manifest = String::new();
    manifest.push_str("om-bench mem3 controls 1\n");
    manifest.push_str(&format!("edge_file_sha256 {}\n", sha256_hex(edge_bytes)));

    let tree_edges = spanning_tree(comp.n, &comp.adj);
    if tree_edges.len() + 1 != comp.n {
        return Err(ControlFail::TreeDidNotSpan {
            nodes: comp.n,
            edges: tree_edges.len(),
        });
    }
    let tree_bytes = emit_and_reparse(comp.n, &tree_edges)?;
    manifest.push_str(&format!(
        "tree nodes {} edges {} sha256 {}\n",
        comp.n,
        tree_edges.len(),
        sha256_hex(&tree_bytes)
    ));
    let tree = tree_bytes.clone();
    files.push(("tree.edges".to_string(), tree_bytes));

    for r in 1..=realisations {
        // Each realisation starts from the component, not from the previous one.
        let seed = control_seed(&digest, r);
        let (edges, accepted, attempts, matched) = matched_random(
            comp.n,
            &comp.edges,
            seed,
            accepted_per_edge,
            attempt_cap_per_edge,
        );
        if matched {
            let bytes = emit_and_reparse(comp.n, &edges)?;
            let name = format!("random-{r:02}.edges");
            manifest.push_str(&format!(
                "random {r} accepted {accepted} attempts {attempts} sha256 {}\n",
                sha256_hex(&bytes)
            ));
            random.push(RandomOut {
                r,
                accepted,
                attempts,
                matched: true,
                bytes: Some(bytes.clone()),
            });
            files.push((name, bytes));
        } else {
            manifest.push_str(&format!(
                "random {r} no-matched-control attempts {attempts}\n"
            ));
            random.push(RandomOut {
                r,
                accepted,
                attempts,
                matched: false,
                bytes: None,
            });
        }
    }

    for r in 1..=realisations {
        let seed = control_seed(&digest, r);
        let flat_edges = flat_graph(comp.n, comp.edges.len(), seed);
        let bytes = emit_and_reparse(comp.n, &flat_edges)?;
        let (cn, ce) = component_counts(comp.n, &flat_edges);
        manifest.push_str(&format!(
            "flat {r} points {} edges {} component_nodes {cn} component_edges {ce} sha256 {}\n",
            comp.n,
            flat_edges.len(),
            sha256_hex(&bytes)
        ));
        flat.push(FlatOut {
            r,
            points: comp.n,
            edges: flat_edges.len(),
            component_nodes: cn,
            component_edges: ce,
            bytes: bytes.clone(),
        });
        files.push((format!("flat-{r:02}.edges"), bytes));
    }

    Ok(BuiltControls {
        manifest,
        files,
        component_nodes: comp.n,
        component_edges: comp.edges.len(),
        tree,
        random,
        flat,
    })
}

/// Write [`build_controls`] into `out_dir` using the counts fixed by PR-MEM-3
/// and Amendment 1.
pub fn write_controls(edge_bytes: &[u8], out_dir: &Path) -> Result<(), ControlFail> {
    let built = build_controls(
        edge_bytes,
        ACCEPTED_SWAPS_PER_EDGE,
        ATTEMPT_CAP_PER_EDGE,
        REALISATIONS,
    )?;
    fs::create_dir_all(out_dir).map_err(ControlFail::Io)?;
    for (name, bytes) in &built.files {
        fs::write(out_dir.join(name), bytes).map_err(ControlFail::Io)?;
    }
    fs::write(out_dir.join("manifest.txt"), built.manifest.as_bytes()).map_err(ControlFail::Io)?;
    Ok(())
}

/// One double-edge swap on a simple undirected graph.
///
/// `edges[i] = (a, b)` and `edges[j] = (c, d)`, each stored with the smaller
/// end first. Bit 0 proposes `(a, d)` and `(c, b)`; a non-zero bit proposes
/// `(a, c)` and `(b, d)`. Returns the new edge list when the swap is a
/// self-loop-free, simple, connected graph, and `None` when it is rejected.
pub fn try_double_edge_swap(
    n: usize,
    edges: &[(u32, u32)],
    i: usize,
    j: usize,
    bit: u64,
) -> Option<Vec<(u32, u32)>> {
    if i == j || i >= edges.len() || j >= edges.len() || n == 0 {
        return None;
    }
    let (a, b) = edges[i];
    let (c, d) = edges[j];
    let (p, q) = if bit == 0 {
        (canon(a, d)?, canon(c, b)?)
    } else {
        (canon(a, c)?, canon(b, d)?)
    };
    if p == q {
        return None;
    }
    let e1 = canon(a, b)?;
    let e2 = canon(c, d)?;
    let mut next: Vec<(u32, u32)> = edges
        .iter()
        .copied()
        .filter(|&e| e != e1 && e != e2)
        .collect();
    next.push(p);
    next.push(q);
    next.sort_unstable();
    // A repeated edge is one already in the graph. Dedup drops it and the
    // length is then short of the edge count, so the swap is rejected.
    // Putting an old edge back is not a new simple edge.
    next.dedup();
    if next.len() != edges.len() {
        return None;
    }
    if !is_connected(n, &next) {
        return None;
    }
    Some(next)
}

struct Comp {
    n: usize,
    adj: Vec<BTreeSet<u32>>,
    edges: Vec<(u32, u32)>,
}

/// Largest connected component, by walking [`Graph::neighbours`].
///
/// Tie on size: the component discovered first when nodes are scanned from 0,
/// the same rule [`crate::graph::largest_component`] follows (first
/// strictly larger candidate). Members are renumbered `0..n` in order
/// of their original id, lowest id first, so the spanning-tree root is local 0.
fn component_graph(g: &Graph) -> Comp {
    let n_total = g.nodes();
    let mut seen = vec![false; n_total];
    let mut best: Vec<u32> = Vec::new();
    for start in 0..n_total {
        if seen[start] {
            continue;
        }
        let mut members = Vec::new();
        let mut stack = vec![start as u32];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            members.push(u);
            for &v in g.neighbours(u as usize) {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    stack.push(v);
                }
            }
        }
        if members.len() > best.len() {
            best = members;
        }
    }
    best.sort_unstable();
    let n = best.len();
    let mut local_of = vec![u32::MAX; n_total];
    for (i, &g_id) in best.iter().enumerate() {
        local_of[g_id as usize] = i as u32;
    }
    let mut edges = Vec::new();
    let mut adj = vec![BTreeSet::new(); n];
    for &g_id in &best {
        let u = local_of[g_id as usize];
        for &nb in g.neighbours(g_id as usize) {
            let v = local_of[nb as usize];
            if v == u32::MAX || v <= u {
                continue;
            }
            edges.push((u, v));
            adj[u as usize].insert(v);
            adj[v as usize].insert(u);
        }
    }
    edges.sort_unstable();
    Comp { n, adj, edges }
}

fn spanning_tree(n: usize, adj: &[BTreeSet<u32>]) -> Vec<(u32, u32)> {
    let mut edges = Vec::new();
    if n == 0 {
        return edges;
    }
    let mut seen = vec![false; n];
    let mut q = VecDeque::new();
    seen[0] = true;
    q.push_back(0u32);
    while let Some(u) = q.pop_front() {
        for &v in &adj[u as usize] {
            if !seen[v as usize] {
                seen[v as usize] = true;
                edges.push(if u < v { (u, v) } else { (v, u) });
                q.push_back(v);
            }
        }
    }
    edges.sort_unstable();
    edges
}

fn matched_random(
    n: usize,
    start: &[(u32, u32)],
    seed: u64,
    accepted_per_edge: u64,
    attempt_cap_per_edge: u64,
) -> (Vec<(u32, u32)>, u64, u64, bool) {
    let m = start.len();
    let target = accepted_per_edge.saturating_mul(m as u64);
    let cap = attempt_cap_per_edge.saturating_mul(m as u64);
    let mut edges = start.to_vec();
    let mut rng = SplitMix64::new(seed);
    let mut accepted: u64 = 0;
    let mut attempts: u64 = 0;
    while accepted < target && attempts < cap {
        attempts += 1;
        if m < 2 {
            continue;
        }
        let (i, j) = loop {
            let i = rng.below(m as u64) as usize;
            let j = rng.below(m as u64) as usize;
            if i != j {
                break (i, j);
            }
        };
        let bit = rng.below(2);
        if let Some(next) = try_double_edge_swap(n, &edges, i, j, bit) {
            edges = next;
            accepted += 1;
        }
    }
    let matched = accepted == target;
    (edges, accepted, attempts, matched)
}

/// `n` points in the unit square. Each coordinate is the top 53 bits of one
/// [`SplitMix64`] output, read as a dyadic rational in `[0, 1)`. The `m`
/// shortest Euclidean pairs are kept; ties break by `(u, v)` ascending.
/// Squared distance is compared as an integer on those 53-bit coordinates, so
/// the choice does not depend on floating rounding. The returned edges are the
/// graph before the largest component is taken.
///
/// The pair list is never materialised in full: only the `m` best pairs are
/// kept in a heap, so the memory is `O(n + m)` instead of `O(n²)`.
fn flat_graph(n: usize, m: usize, seed: u64) -> Vec<(u32, u32)> {
    if n < 2 || m == 0 {
        return Vec::new();
    }
    let mut rng = SplitMix64::new(seed);
    let mut x = vec![0u64; n];
    let mut y = vec![0u64; n];
    for i in 0..n {
        x[i] = rng.next_u64() >> 11;
        y[i] = rng.next_u64() >> 11;
    }
    // The heap holds only the best `m` pairs.
    let mut heap: BinaryHeap<FlatPair> = BinaryHeap::with_capacity(m);
    for u in 0..n as u32 {
        for v in (u + 1)..n as u32 {
            let dx = x[u as usize] as i128 - x[v as usize] as i128;
            let dy = y[u as usize] as i128 - y[v as usize] as i128;
            let item = FlatPair {
                dist: dx * dx + dy * dy,
                u,
                v,
            };
            if heap.len() < m {
                heap.push(item);
            } else if let Some(best_worst) = heap.peek() {
                // BinaryHeap is a max-heap under FlatPair's ordering, so the
                // root is the largest (worst) of the kept pairs. Replace it
                // only when the new pair is strictly smaller.
                if item.cmp(best_worst) == std::cmp::Ordering::Less {
                    heap.pop();
                    heap.push(item);
                }
            }
        }
    }
    let mut items: Vec<FlatPair> = heap.into_vec();
    items.sort_unstable();
    let mut edges: Vec<(u32, u32)> = items.into_iter().map(|p| (p.u, p.v)).collect();
    edges.sort_unstable();
    edges
}

/// One candidate pair in [`flat_graph`], ordered so that a *larger* tuple is
/// the worse candidate (max-heap root = worst of the kept set).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct FlatPair {
    dist: i128,
    u: u32,
    v: u32,
}

impl Ord for FlatPair {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.dist
            .cmp(&other.dist)
            .then(self.u.cmp(&other.u))
            .then(self.v.cmp(&other.v))
    }
}

impl PartialOrd for FlatPair {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Largest-component size of an edge list on nodes `0..n`, same tie-break as
/// `component_graph`. Returns `(component nodes, component edges)`.
pub fn component_counts(n: usize, edges: &[(u32, u32)]) -> (usize, usize) {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        if (u as usize) < n && (v as usize) < n && u != v {
            adj[u as usize].push(v);
            adj[v as usize].push(u);
        }
    }
    let mut seen = vec![false; n];
    let mut best: Vec<u32> = Vec::new();
    for start in 0..n {
        if seen[start] {
            continue;
        }
        let mut members = Vec::new();
        let mut stack = vec![start as u32];
        seen[start] = true;
        while let Some(u) = stack.pop() {
            members.push(u);
            for &v in &adj[u as usize] {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    stack.push(v);
                }
            }
        }
        if members.len() > best.len() {
            best = members;
        }
    }
    let set: BTreeSet<u32> = best.iter().copied().collect();
    let mut ce = 0usize;
    for &(u, v) in edges {
        if set.contains(&u) && set.contains(&v) && u != v {
            ce += 1;
        }
    }
    (set.len(), ce)
}

fn is_connected(n: usize, edges: &[(u32, u32)]) -> bool {
    if n == 0 {
        return false;
    }
    let (cn, _) = component_counts(n, edges);
    cn == n
}

fn canon(u: u32, v: u32) -> Option<(u32, u32)> {
    if u == v {
        None
    } else if u < v {
        Some((u, v))
    } else {
        Some((v, u))
    }
}

fn emit_and_reparse(n: usize, edges: &[(u32, u32)]) -> Result<Vec<u8>, ControlFail> {
    let bytes = emit_edge_file(n, edges);
    // Round-trip through the parser so a self-loop or a repeated edge cannot
    // leave this function as a file the measurer would accept by accident.
    let graph = parse_edge_file(&bytes).map_err(ControlFail::Refuse)?;
    if graph.nodes() != n {
        return Err(ControlFail::Refuse(Refuse::EdgeMalformed(2)));
    }
    Ok(bytes)
}

fn emit_edge_file(n: usize, edges: &[(u32, u32)]) -> Vec<u8> {
    let mut sorted = edges.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut out = String::new();
    out.push_str("om-edges 1\n");
    out.push_str(&format!("nodes {n}\n"));
    for (u, v) in sorted {
        let (a, b) = if u < v { (u, v) } else { (v, u) };
        if a != b {
            out.push_str(&format!("{a} {b}\n"));
        }
    }
    out.into_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full-sort selection `flat_graph` used before c6bc45c, kept here as
    /// the reference the bounded heap must equal.
    fn flat_graph_full_sort(n: usize, m: usize, seed: u64) -> Vec<(u32, u32)> {
        if n < 2 || m == 0 {
            return Vec::new();
        }
        let mut rng = SplitMix64::new(seed);
        let mut x = vec![0u64; n];
        let mut y = vec![0u64; n];
        for i in 0..n {
            x[i] = rng.next_u64() >> 11;
            y[i] = rng.next_u64() >> 11;
        }
        let mut pairs: Vec<(i128, u32, u32)> = Vec::new();
        for u in 0..n as u32 {
            for v in (u + 1)..n as u32 {
                let dx = x[u as usize] as i128 - x[v as usize] as i128;
                let dy = y[u as usize] as i128 - y[v as usize] as i128;
                pairs.push((dx * dx + dy * dy, u, v));
            }
        }
        pairs.sort_unstable();
        let mut edges: Vec<(u32, u32)> =
            pairs.into_iter().take(m).map(|(_, u, v)| (u, v)).collect();
        edges.sort_unstable();
        edges
    }

    #[test]
    fn bounded_heap_selects_the_same_edges_as_the_full_sort() {
        for n in [0usize, 1, 2, 3, 5, 17, 64, 150] {
            let total = n * n.saturating_sub(1) / 2;
            for m in [
                0usize,
                1,
                2,
                n,
                2 * n,
                total.saturating_sub(1),
                total,
                total + 7,
            ] {
                for seed in [0u64, 1, 0x9e37_79b9_7f4a_7c15] {
                    assert_eq!(
                        flat_graph(n, m, seed),
                        flat_graph_full_sort(n, m, seed),
                        "n {n} m {m} seed {seed}"
                    );
                }
            }
        }
    }

    /// Equal distances must break on `(u, v)` as the tuple sort did. Four
    /// points on a unit square give six pairs in two distance classes.
    #[test]
    fn flat_pair_order_breaks_distance_ties_on_ids() {
        let a = FlatPair {
            dist: 5,
            u: 0,
            v: 3,
        };
        let b = FlatPair {
            dist: 5,
            u: 1,
            v: 2,
        };
        let c = FlatPair {
            dist: 4,
            u: 2,
            v: 3,
        };
        let mut v = vec![a, b, c];
        v.sort_unstable();
        assert_eq!(v, vec![c, a, b]);
    }

    fn set(n: usize, edges: &[(u32, u32)]) -> Vec<BTreeSet<u32>> {
        let mut adj = vec![BTreeSet::new(); n];
        for &(u, v) in edges {
            adj[u as usize].insert(v);
            adj[v as usize].insert(u);
        }
        adj
    }

    #[test]
    fn a_component_is_counted_over_the_edges_that_are_on_its_nodes() {
        // A self loop, an end out of range and a second component.
        let edges = [(0, 1), (1, 1), (0, 3), (3, 1), (1, 2)];
        assert_eq!(component_counts(3, &edges), (3, 2));
        assert_eq!(component_counts(4, &[(0, 1), (4, 0), (2, 3)]), (2, 1));
    }

    #[test]
    fn a_swap_of_no_two_edges_is_none() {
        let path = [(0, 1), (1, 2), (2, 3)];
        for (n, i, j) in [(4, 1, 1), (4, 3, 0), (4, 0, 3), (0, 0, 2)] {
            assert_eq!(try_double_edge_swap(n, &path, i, j, 1), None, "{n} {i} {j}");
        }
        // A path of four nodes and a ring of four: the first is counted.
        let two = [(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7), (4, 7)];
        assert_eq!(component_counts(8, &two), (4, 3));
    }

    #[test]
    fn of_two_components_of_one_size_the_first_is_taken() {
        let g = parse_edge_file(b"om-edges 1\nnodes 8\n0 1\n1 2\n2 3\n4 5\n4 6\n4 7\n")
            .expect("parses");
        let comp = component_graph(&g);
        assert_eq!(comp.edges, [(0, 1), (1, 2), (2, 3)]);
        assert_eq!(comp.adj, set(4, &comp.edges));
        assert_eq!(spanning_tree(4, &comp.adj), comp.edges);
    }

    #[test]
    fn matched_random_stops_at_its_target_or_its_cap() {
        // On the complete graph a swap either repeats an edge or puts both
        // back, and the second kind is counted (BE-6 in the notes).
        let k4 = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let (edges, accepted, attempts, matched) = matched_random(4, &k4, 1, 2, 100);
        assert_eq!((edges.as_slice(), accepted, matched), (&k4[..], 12, true));
        assert!((12..600).contains(&attempts), "{attempts}");
        // One edge has nothing to swap with.
        let (_, accepted, attempts, matched) = matched_random(2, &[(0, 1)], 1, 2, 5);
        assert_eq!((accepted, attempts, matched), (0, 5, false));
        let ring = [(0, 1), (0, 5), (1, 2), (2, 3), (3, 4), (4, 5)];
        let (_, accepted, attempts, matched) = matched_random(6, &ring, 1, 2, 100);
        assert_eq!((accepted, matched), (12, true));
        assert!((12..600).contains(&attempts), "{attempts}");
    }

    #[test]
    fn the_controls_are_written_whole_and_refusals_say_why() {
        let ring = b"om-edges 1\nnodes 6\n0 1\n0 5\n1 2\n2 3\n3 4\n4 5\n";
        let dir = std::env::temp_dir().join(format!("om-bench-ctl-{}", std::process::id()));
        write_controls(ring, &dir).expect("written");
        let built = build_controls(
            ring,
            ACCEPTED_SWAPS_PER_EDGE,
            ATTEMPT_CAP_PER_EDGE,
            REALISATIONS,
        )
        .expect("built");
        let read = |name: &str| fs::read(dir.join(name)).expect("read");
        assert_eq!(read("manifest.txt"), built.manifest.as_bytes());
        for (name, bytes) in &built.files {
            assert_eq!(&read(name), bytes, "{name}");
        }
        fs::remove_dir_all(&dir).expect("removed");
        let said = ControlFail::TreeDidNotSpan { nodes: 4, edges: 2 }.to_string();
        assert_eq!(
            said,
            "spanning tree has 2 edges on 4 nodes, not a spanning tree"
        );
        let said = ControlFail::Io(io::Error::other("full")).to_string();
        assert_eq!(said, "controls output: full");
    }
}
