//! Scoped recall over the current engineering DAG. A tile groups nodes with
//! the same kind and outgoing relation types. It is a structural address,
//! independent of spelling, distinct from the content id of one revision.
//! Provenance: written in this repository (2026-12-30, the PLE harness).
use crate::context::{Edge, Graph, Kind, Node};
use om_tile::TileWord;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

pub(crate) fn tile(node: &Node) -> String {
    // Two faces per symbol. Keep enum order stable within this chart version.
    let mut path = TileWord::default();
    let relations: BTreeSet<_> = node.edges.iter().map(|(edge, _)| *edge as u8).collect();
    for symbol in std::iter::once(node.kind as u8).chain(relations) {
        path.push(symbol >> 3).unwrap();
        path.push(symbol & 7).unwrap();
    }
    let mut key = format!("@{}-", path.steps());
    for byte in path.packed() {
        let _ = write!(key, "{byte:02x}");
    }
    key
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
}

// Q32 log2((N+1)/(df+1/2)). Changing log base scales all scores equally.
// Normalize the ratio to [1, 2) in Q63. Each square fits in 128 bits.
fn rarity(count: usize, hits: usize) -> u128 {
    debug_assert!(hits > 0 && hits <= count);
    let mut x = ((count as u128 + 1) << 64) / (2 * hits as u128 + 1);
    let exponent = x.ilog2() - 63;
    x >>= exponent;
    let mut score = u128::from(exponent) << 32;
    for bit in (0..32).rev() {
        x = (x * x) >> 63;
        if x >= 1 << 64 {
            x >>= 1;
            score |= 1 << bit;
        }
    }
    score
}

fn bm25(graph: &Graph, scope: &BTreeSet<usize>, query: &str) -> Vec<usize> {
    let terms: BTreeSet<_> = words(query).collect();
    let mut df = BTreeMap::new();
    let mut total = 0u128;
    let mut docs = Vec::new();
    for &i in scope {
        let node = &graph.nodes[i];
        let mut tf = BTreeMap::new();
        let mut length = 0;
        for term in words(&node.name).chain(words(&node.text)) {
            length += 1;
            if terms.contains(&term) {
                *tf.entry(term).or_insert(0usize) += 1;
            }
        }
        for term in tf.keys() {
            *df.entry(term.clone()).or_insert(0usize) += 1;
        }
        total += length;
        if !tf.is_empty() {
            docs.push((i, length, tf));
        }
    }
    let weights: BTreeMap<_, _> = df
        .into_iter()
        .map(|(term, hits)| (term, rarity(scope.len(), hits)))
        .collect();
    let mut ranked = Vec::new();
    for (i, length, tf) in docs {
        // Multiply through by ten times total words for k1=1.2 and b=0.75.
        let norm = 3 * total + 9 * length * scope.len() as u128;
        let score = tf
            .into_iter()
            .map(|(term, freq)| {
                let scaled = freq as u128 * total;
                weights[&term] * 22 * scaled / (10 * scaled + norm)
            })
            .sum::<u128>();
        ranked.push((score, i));
    }
    ranked.sort_by_key(|&(score, i)| (std::cmp::Reverse(score), i));
    ranked.into_iter().take(5).map(|(_, i)| i).collect()
}

pub(crate) fn about(graph: &Graph, scope: &BTreeSet<usize>, query: &str) -> String {
    let q = query.trim();
    if q.is_empty() {
        return String::new();
    }
    let select = |test: &dyn Fn(&Node) -> bool| {
        scope
            .iter()
            .copied()
            .filter(|&i| test(&graph.nodes[i]))
            .collect::<Vec<_>>()
    };
    let address = if q.starts_with(['@', '%']) {
        q.to_owned()
    } else {
        format!("%{q}")
    };
    let mut seeds: Vec<usize> = graph
        .addresses
        .get(&address)
        .into_iter()
        .flatten()
        .filter(|i| scope.contains(i))
        .copied()
        .collect();
    let mut out = String::new();
    if seeds.is_empty() {
        if q.starts_with(['%', '@']) {
            return out;
        }
        seeds = select(&|n| n.name == q);
        if seeds.is_empty() {
            seeds = select(&|n| n.name.contains(q));
        }
        if seeds.is_empty() {
            seeds = bm25(graph, scope, q);
            if seeds.is_empty() {
                return out;
            }
            out.push_str("Text candidates only. Verify sources and units.\n");
        }
    }
    // The reverse index and corpus statistics both stay inside the packet.
    let mut back = BTreeMap::<usize, Vec<usize>>::new();
    for &i in scope {
        for &(edge, to) in &graph.nodes[i].edges {
            if edge != Edge::Serves && scope.contains(&to) {
                back.entry(to).or_default().push(i);
            }
        }
    }
    let mut seen = BTreeSet::new();
    let mut frontier = seeds;
    for depth in 0..=4 {
        let mut next = Vec::new();
        let mut heading = false;
        for i in frontier {
            if !seen.insert(i) {
                continue;
            }
            if seen.len() > 40 {
                out.push_str("[more matches omitted]\n");
                return out;
            }
            if depth > 0 && !heading {
                let _ = writeln!(out, "What rests on it and its dependencies (hop {depth}):");
                heading = true;
            }
            let _ = writeln!(out, "{}", graph.line(i, depth <= 1, scope));
            if graph.nodes[i].kind == Kind::Objective {
                continue;
            }
            next.extend(back.get(&i).into_iter().flatten().copied());
            next.extend(graph.nodes[i].edges.iter().filter_map(|&(edge, to)| {
                (edge != Edge::Serves && scope.contains(&to)).then_some(to)
            }));
        }
        frontier = next;
    }
    out
}

#[test]
fn rarity_tracks_frequency_and_exact_octaves() {
    assert_eq!(rarity(2, 1), 1 << 32);
    assert_eq!(rarity(5, 1), 2 << 32);
    for count in 2..128 {
        assert!(rarity(count, count) > 0);
        for hits in 1..count {
            assert!(rarity(count, hits) > rarity(count, hits + 1));
        }
    }
}
