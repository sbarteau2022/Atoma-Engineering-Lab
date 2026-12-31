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

// Scores order candidate text only. Engineering quantities never use floats.
#[allow(clippy::float_arithmetic)]
fn bm25(graph: &Graph, scope: &BTreeSet<usize>, query: &str) -> Vec<usize> {
    let terms: BTreeSet<_> = words(query).collect();
    let mut df = BTreeMap::new();
    let mut total = 0;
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
    let count = scope.len() as f64;
    let mut ranked = Vec::new();
    for (i, length, tf) in docs {
        let norm = 1.2 * (0.25 + 0.75 * length as f64 * count / total as f64);
        let score = tf
            .into_iter()
            .map(|(term, freq)| {
                let idf = ((count + 1.) / (df[&term] as f64 + 0.5)).ln();
                idf * freq as f64 * 2.2 / (freq as f64 + norm)
            })
            .sum::<f64>();
        ranked.push((score, i));
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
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
