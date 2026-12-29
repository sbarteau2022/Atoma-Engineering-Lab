//! Edge-file parse, largest connected component, exact all-pairs distances.
//!
//! Called by [`crate::run_mem3_measure`] (packet P8-01, ONE_MIND.md §6,
//! §8.4.4), by the controls and the fits of this crate, and by `om-reuse`.
//!
//! Provenance: the format and the component rule are from PR-MEM-3 in §6
//! (block "Graph" and block "Procedure"). The 64-node exclusion is a rule of
//! the decision reader, not of the measurement; this module does not enforce
//! it. The 8,192-node ceiling is here because the distance matrix is held
//! exactly. This module trains nothing and measures no quality.

use std::fmt;

/// Hard ceiling on component size. §6: "one with more than 8,192 is refused
/// by the tool by name (all-pairs distances are held exactly)".
pub const MAX_COMPONENT_NODES: usize = 8192;

/// Most nodes an edge file may declare. A list is held for every declared
/// node, so the count is bounded before any is made; the recorded graphs
/// declare under a thousand.
pub const MAX_FILE_NODES: usize = 1 << 20;

/// A simple, undirected, unweighted graph, built from an edge file.
#[derive(Debug)]
pub struct Graph {
    nodes: usize,
    /// Count of undirected edges, one per edge line.
    edges_total: usize,
    /// Zero-based adjacency. Each neighbour list is deduplicated and sorted.
    adj: Vec<Vec<u32>>,
}

impl Graph {
    /// Node count declared by the file.
    pub fn nodes(&self) -> usize {
        self.nodes
    }
    /// Number of edge lines; the file declares no edge count.
    pub fn edges_total(&self) -> usize {
        self.edges_total
    }
    /// Neighbours of node `i`, as a slice sorted ascending.
    pub fn neighbours(&self, i: usize) -> &[u32] {
        &self.adj[i]
    }
}

/// A connected subgraph with its exact all-pairs shortest-path distances.
#[derive(Debug)]
pub struct Component {
    /// Node count of the component.
    pub n: usize,
    /// Edge count of the component (subgraph of the parent's declared edges).
    pub edges: usize,
    /// Diameter: the largest shortest-path distance in the component.
    pub diameter: u16,
    /// Sum of shortest-path distances over all unordered node pairs of the component.
    pub sum_distances: u64,
    /// Number of unordered node pairs = `n·(n-1)/2`.
    pub pair_count: u64,
    /// `n·n` row-major distance matrix. Local indices only.
    dist: Vec<u16>,
}

impl Component {
    /// Shortest-path distance between component-local indices `i` and `j`.
    pub fn distance(&self, i: usize, j: usize) -> u16 {
        self.dist[i * self.n + j]
    }
    /// Mean of shortest-path distances over the component's unordered pairs.
    pub fn mean_distance(&self) -> f64 {
        self.sum_distances as f64 / self.pair_count as f64
    }
}

/// Why a call was refused. The name is the cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refuse {
    /// Line 1 was not exactly `om-edges 1`.
    MissingMagic,
    /// Line 2 was not `nodes <N>` with `N` a decimal `usize`.
    MissingNodeCount,
    /// An edge line could not be parsed as `u v` with two decimal integers (line is 1-based).
    EdgeMalformed(usize),
    /// An edge line has `u >= v` (line is 1-based).
    EdgeNotAscending(usize),
    /// `u` or `v` was not in `0..nodes` (line is 1-based).
    EdgeOutOfRange(usize),
    /// Edges were not sorted ascending by `(u, v)` (line is 1-based).
    EdgeOutOfOrder(usize),
    /// Two edge lines held the same `(u, v)` (line is 1-based of the second).
    EdgeDuplicate(usize),
    /// A blank line stands between the lines of the file.
    TrailingGarbage,
    /// A carriage return (byte 0x0D) is in the file; the number is its 1-based line.
    /// The file's only line separator is `\n`.
    CarriageReturn(usize),
    /// The file does not end in a newline. One graph has one byte form, so
    /// one digest and one set of seeds: the file ends in exactly one `\n`.
    MissingFinalNewline,
    /// The file ends in two or more newlines. See [`Refuse::MissingFinalNewline`].
    ExtraFinalNewline,
    /// The file declared `0` nodes; no component can be taken.
    ZeroNodes,
    /// The largest component has more nodes than [`MAX_COMPONENT_NODES`], the
    /// ceiling the exact all-pairs matrix is sized for. Carries its node
    /// count. §6 "the tool refuses by name".
    ComponentCeilingExceeded(usize),
    /// The largest component has fewer than four nodes; no quadruple exists.
    ComponentTooSmallForQuadruple(usize),
    /// The declared node count is larger than a node id can name.
    NodeCountTooLarge(usize),
    /// The declared node count is above [`MAX_FILE_NODES`].
    NodeCountOverCeiling(usize),
}

impl fmt::Display for Refuse {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refuse::MissingMagic => write!(f, "malformed edge file: line 1 must be `om-edges 1`"),
            Refuse::MissingNodeCount => {
                write!(f, "malformed edge file: line 2 must be `nodes <N>`")
            }
            Refuse::EdgeMalformed(k) => {
                write!(f, "malformed edge file: line {k} is not `u v`")
            }
            Refuse::EdgeNotAscending(k) => {
                write!(f, "malformed edge file: line {k} does not have u < v")
            }
            Refuse::EdgeOutOfRange(k) => {
                write!(f, "malformed edge file: line {k} names a node out of range")
            }
            Refuse::EdgeOutOfOrder(k) => {
                write!(f, "malformed edge file: line {k} is out of ascending order")
            }
            Refuse::EdgeDuplicate(k) => {
                write!(
                    f,
                    "malformed edge file: line {k} duplicates an earlier edge"
                )
            }
            Refuse::TrailingGarbage => {
                write!(f, "malformed edge file: a blank line between the lines")
            }
            Refuse::CarriageReturn(k) => {
                write!(
                    f,
                    "malformed edge file: line {k} holds a carriage return; the separator is `\\n` only"
                )
            }
            Refuse::MissingFinalNewline => {
                write!(
                    f,
                    "malformed edge file: the file must end in exactly one newline, it ends in none"
                )
            }
            Refuse::ExtraFinalNewline => {
                write!(
                    f,
                    "malformed edge file: the file must end in exactly one newline, it ends in two or more"
                )
            }
            Refuse::ZeroNodes => write!(f, "malformed edge file: `nodes 0`"),
            Refuse::ComponentCeilingExceeded(n) => {
                write!(
                    f,
                    "largest component has {n} nodes, above the ceiling {MAX_COMPONENT_NODES}"
                )
            }
            Refuse::ComponentTooSmallForQuadruple(n) => {
                write!(f, "component too small for a quadruple: {n} nodes")
            }
            Refuse::NodeCountTooLarge(n) => {
                write!(
                    f,
                    "declared node count {n} exceeds the addressable limit {limit}",
                    limit = u32::MAX
                )
            }
            Refuse::NodeCountOverCeiling(n) => {
                write!(
                    f,
                    "declared node count {n} is above the ceiling {MAX_FILE_NODES}"
                )
            }
        }
    }
}

impl std::error::Error for Refuse {}

/// Parse an edge file.
///
/// The format is strict: `\n` line separator, no blank lines, and the file
/// ends in exactly one `\n` (none, two or more, and any `\r` are refused by a
/// named error), so one graph has one byte form and one SHA-256. Line 1 is
/// exactly `om-edges 1`. Line 2 is `nodes N` with `N` a decimal `usize`. Each remaining line is `u v` with `u < v`, decimal
/// integers in `0..N`, in ascending `(u, v)` order, no duplicates.
pub fn parse_edge_file(bytes: &[u8]) -> Result<Graph, Refuse> {
    if let Some(at) = bytes.iter().position(|&b| b == b'\r') {
        let line = 1 + bytes[..at].iter().filter(|&&b| b == b'\n').count();
        return Err(Refuse::CarriageReturn(line));
    }
    if bytes.last() != Some(&b'\n') {
        // An empty file has no magic line either; name that one.
        if bytes.is_empty() {
            return Err(Refuse::MissingMagic);
        }
        return Err(Refuse::MissingFinalNewline);
    }
    if bytes.ends_with(b"\n\n") {
        return Err(Refuse::ExtraFinalNewline);
    }
    let mut lines = bytes.split(|&b| b == b'\n');

    let first = lines.next().ok_or(Refuse::MissingMagic)?;
    if first != b"om-edges 1" {
        return Err(Refuse::MissingMagic);
    }

    let second = lines.next().ok_or(Refuse::MissingNodeCount)?;
    let nodes = parse_node_count(second).ok_or(Refuse::MissingNodeCount)?;
    if nodes > u32::MAX as usize {
        return Err(Refuse::NodeCountTooLarge(nodes));
    }
    if nodes == 0 {
        return Err(Refuse::ZeroNodes);
    }
    if nodes > MAX_FILE_NODES {
        return Err(Refuse::NodeCountOverCeiling(nodes));
    }
    let mut adj: Vec<Vec<u32>> = vec![Vec::new(); nodes];
    let mut last: Option<(u32, u32)> = None;
    let mut edges_total: usize = 0;

    let mut line_no: usize = 2;
    for raw in lines {
        line_no += 1;
        if raw.is_empty() {
            // The last split element after a terminating `\n` is empty; that
            // one is the only empty permitted, and only as the final piece.
            // We check this by refusing on any later non-empty line.
            continue;
        }
        let (u, v) = parse_edge(raw).ok_or(Refuse::EdgeMalformed(line_no))?;
        if u >= v {
            return Err(Refuse::EdgeNotAscending(line_no));
        }
        if (v as usize) >= nodes {
            return Err(Refuse::EdgeOutOfRange(line_no));
        }
        if let Some(prev) = last {
            if (u, v) < prev {
                return Err(Refuse::EdgeOutOfOrder(line_no));
            }
            if (u, v) == prev {
                return Err(Refuse::EdgeDuplicate(line_no));
            }
        }
        last = Some((u, v));
        adj[u as usize].push(v);
        adj[v as usize].push(u);
        edges_total += 1;
    }

    // Reject non-final empty lines: scan again cheaply by checking that
    // bytes contain at most one trailing `\n`. (The split above may have
    // produced an empty tail for a file that ends with `\n`.)
    reject_interior_blank_lines(bytes)?;

    for list in &mut adj {
        list.sort_unstable();
        list.dedup();
    }

    Ok(Graph {
        nodes,
        edges_total,
        adj,
    })
}

/// Nodes of the largest connected component of `g`, without its distances.
pub(crate) fn largest_component_size(g: &Graph) -> usize {
    let mut seen = vec![false; g.nodes()];
    let mut largest = 0;
    for start in 0..g.nodes() {
        if std::mem::replace(&mut seen[start], true) {
            continue;
        }
        let (mut size, mut stack) = (0, vec![start]);
        while let Some(u) = stack.pop() {
            size += 1;
            for &v in g.neighbours(u) {
                if !std::mem::replace(&mut seen[v as usize], true) {
                    stack.push(v as usize);
                }
            }
        }
        largest = largest.max(size);
    }
    largest
}

/// Build the largest connected component of `g` with its exact distance matrix.
pub fn largest_component(g: &Graph) -> Result<Component, Refuse> {
    let n_total = g.nodes();
    let mut comp_of = vec![u32::MAX; n_total];
    let mut comps: Vec<Vec<u32>> = Vec::new();

    for start in 0..n_total {
        if comp_of[start] != u32::MAX {
            continue;
        }
        let id = comps.len() as u32;
        let mut members: Vec<u32> = Vec::new();
        let mut queue: Vec<u32> = vec![start as u32];
        comp_of[start] = id;
        while let Some(x) = queue.pop() {
            members.push(x);
            for &y in g.neighbours(x as usize) {
                if comp_of[y as usize] == u32::MAX {
                    comp_of[y as usize] = id;
                    queue.push(y);
                }
            }
        }
        members.sort_unstable();
        comps.push(members);
    }

    // Tie on size: the component discovered first when nodes are scanned from 0.
    // `Iterator::max_by_key` returns the *last* maximum, so walk the
    // candidates and keep the first strictly larger one by hand.
    let largest = comps
        .into_iter()
        .reduce(
            |best, next| {
                if next.len() > best.len() {
                    next
                } else {
                    best
                }
            },
        )
        .ok_or(Refuse::ZeroNodes)?;

    let n = largest.len();
    // PR-MEM-3: the ceiling is on the largest component, the thing whose
    // all-pairs distances are held, not on the file's node count.
    if n > MAX_COMPONENT_NODES {
        return Err(Refuse::ComponentCeilingExceeded(n));
    }
    if n < 4 {
        return Err(Refuse::ComponentTooSmallForQuadruple(n));
    }

    // Map global id → local id. Local ids are the members' positions in
    // `largest` after a sort; this makes the all-pairs matrix layout
    // deterministic for a given input.
    let mut local_of = vec![u32::MAX; n_total];
    for (local, &global) in largest.iter().enumerate() {
        local_of[global as usize] = local as u32;
    }

    // Count edges of the component (each undirected edge exactly once) by
    // scanning only one direction per pair.
    let mut edges_local: usize = 0;
    for &global in &largest {
        for &nb in g.neighbours(global as usize) {
            if nb > global {
                edges_local += 1;
            }
        }
    }

    // All-pairs BFS from each component node.
    let mut dist = vec![u16::MAX; n * n];
    for (i, &global) in largest.iter().enumerate() {
        bfs_from(g, &local_of, i, global, n, &mut dist);
    }

    let mut diameter: u16 = 0;
    let mut sum_distances: u64 = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let d = dist[i * n + j];
            if d > diameter {
                diameter = d;
            }
            sum_distances += d as u64;
        }
    }
    let pair_count = (n as u64) * ((n as u64) - 1) / 2;

    Ok(Component {
        n,
        edges: edges_local,
        diameter,
        sum_distances,
        pair_count,
        dist,
    })
}

fn bfs_from(
    g: &Graph,
    local_of: &[u32],
    source_local: usize,
    source_global: u32,
    n: usize,
    dist: &mut [u16],
) {
    let row = source_local * n;
    dist[row + source_local] = 0;
    let mut frontier: Vec<u32> = vec![source_global];
    let mut next: Vec<u32> = Vec::new();
    let mut depth: u16 = 0;
    while !frontier.is_empty() {
        depth += 1;
        for &x in &frontier {
            for &y in g.neighbours(x as usize) {
                let ly = local_of[y as usize];
                if ly == u32::MAX {
                    continue;
                }
                let idx = row + ly as usize;
                if dist[idx] == u16::MAX {
                    dist[idx] = depth;
                    next.push(y);
                }
            }
        }
        std::mem::swap(&mut frontier, &mut next);
        next.clear();
    }
}

fn parse_node_count(line: &[u8]) -> Option<usize> {
    let rest = line.strip_prefix(b"nodes ")?;
    parse_usize(rest)
}

fn parse_edge(line: &[u8]) -> Option<(u32, u32)> {
    let mut split = line.splitn(2, |&b| b == b' ');
    let left = split.next()?;
    let right = split.next()?;
    if left.is_empty() || right.is_empty() {
        return None;
    }
    if right.contains(&b' ') {
        return None;
    }
    let u = parse_u32(left)?;
    let v = parse_u32(right)?;
    Some((u, v))
}

fn parse_usize(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut n: usize = 0;
    for &b in bytes {
        let d = (b as char).to_digit(10)?;
        n = n.checked_mul(10)?.checked_add(d as usize)?;
    }
    Some(n)
}

fn parse_u32(bytes: &[u8]) -> Option<u32> {
    if bytes.is_empty() {
        return None;
    }
    let mut n: u32 = 0;
    for &b in bytes {
        let d = (b as char).to_digit(10)?;
        n = n.checked_mul(10)?.checked_add(d)?;
    }
    Some(n)
}

/// Refuse any `\n\n` (interior blank line) anywhere in the file.
fn reject_interior_blank_lines(bytes: &[u8]) -> Result<(), Refuse> {
    for window in bytes.windows(2) {
        if window == b"\n\n" {
            return Err(Refuse::TrailingGarbage);
        }
    }
    Ok(())
}
