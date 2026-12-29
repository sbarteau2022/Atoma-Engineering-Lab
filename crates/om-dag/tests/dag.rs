//! Tests of the typed context DAG against the rules of ONE_MIND.md §3.5.2.
//!
//! Provenance: written in this repository with the crate (packet DAG-1).

use om_dag::{path_of, Dag, Node, Policy};
use om_ir::text::{Span, SpanKind};

fn span(kind: SpanKind, start: u32, end: u32) -> Span {
    Span { kind, start, end }
}

/// A system prompt (ids 0..4), a document (4..8) and a user turn (8..10).
fn conversation(user: [u32; 2]) -> (Vec<Span>, Vec<u32>) {
    let spans = vec![
        span(SpanKind::System, 0, 4),
        span(SpanKind::Document, 4, 8),
        span(SpanKind::UserTurn, 8, 10),
    ];
    let mut ids = vec![1, 2, 3, 4, 50, 51, 52, 53];
    ids.extend(user);
    (spans, ids)
}

#[test]
fn a_shared_prefix_is_found_and_the_first_difference_stops_the_walk() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let (spans2, ids2) = conversation([7, 9]);
    let hit = dag.lookup(&path_of(&spans2, &ids2, b"").unwrap()).unwrap();
    assert_eq!((hit.reusable, hit.reusable_ids), (2, 8));
    let same = dag.lookup(&path_of(&spans, &ids, b"").unwrap()).unwrap();
    assert_eq!((same.reusable, same.reusable_ids), (3, 10));
}

#[test]
fn the_same_document_after_another_system_prompt_is_another_node() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let mut other = ids.clone();
    other[0] = 99;
    let hit = dag.lookup(&path_of(&spans, &other, b"").unwrap()).unwrap();
    assert_eq!(hit.reusable, 0, "a node names its whole prefix");
    let salted = dag
        .lookup(&path_of(&spans, &ids, b"tenant").unwrap())
        .unwrap();
    assert_eq!(salted.reusable, 0, "a salt separates tenants");
}

#[test]
fn a_path_that_disagrees_with_a_node_is_refused() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let mut path = path_of(&spans, &ids, b"").unwrap();
    path[1].end += 1;
    assert!(dag.lookup(&path).is_err());
    let mut path = path_of(&spans, &ids, b"").unwrap();
    path[0].kind = SpanKind::Code;
    assert!(dag.lookup(&path).is_err());
    let path = path_of(&spans, &ids, b"").unwrap();
    let swapped = [path[1], path[0]];
    assert!(
        dag.lookup(&swapped).is_err(),
        "a node found under the wrong parent"
    );
}

#[test]
fn reuse_is_counted_by_kind_and_cannot_exceed_the_reusable_prefix() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let path = path_of(&spans, &ids, b"").unwrap();
    assert!(dag.record_reuse(&path, 4).is_err());
    dag.record_reuse(&path, 2).unwrap();
    dag.record_reuse(&path, 2).unwrap();
    assert_eq!(dag.kind_counts(SpanKind::System), (1, 1));
    assert_eq!(dag.kind_counts(SpanKind::Document), (1, 1));
    assert_eq!(dag.kind_counts(SpanKind::UserTurn), (1, 0));
    assert_eq!(dag.get(&path[0].id).unwrap().hits, 2);
}

#[test]
fn eviction_takes_leaves_only_spares_pins_and_refuses_when_nothing_can_go() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    assert_eq!(dag.held_ids(), 10);
    let gone = dag.evict(Policy::Lru, 6).unwrap();
    assert_eq!(gone, vec![path[2], path[1]], "leaf first, then its parent");
    assert_eq!(dag.held_ids(), 4);
    dag.pin(&[path[0]]).unwrap();
    assert!(dag.evict(Policy::Lru, 0).is_err());
    assert_eq!(dag.len(), 1);
    dag.unpin(&[path[0]]).unwrap();
    assert!(dag.unpin(&[path[0]]).is_err());
    assert_eq!(dag.evict(Policy::Value, 0).unwrap(), vec![path[0]]);
    assert!(dag.is_empty());
}

#[test]
fn value_keeps_the_kind_that_is_reused_where_recency_would_not() {
    // Root system prompt; two leaves of equal length: a tool result (reused)
    // inserted first, then a document (never reused) inserted later.
    let mut dag = Dag::new();
    let sys = [span(SpanKind::System, 0, 2)];
    dag.insert_prompt(&sys, &[1, 2], b"").unwrap();
    let a_spans = [
        span(SpanKind::System, 0, 2),
        span(SpanKind::ToolResult, 2, 6),
    ];
    let a = dag
        .insert_prompt(&a_spans, &[1, 2, 10, 11, 12, 13], b"")
        .unwrap();
    dag.record_reuse(&path_of(&a_spans, &[1, 2, 10, 11, 12, 13], b"").unwrap(), 2)
        .unwrap();
    let b_spans = [span(SpanKind::System, 0, 2), span(SpanKind::Document, 2, 6)];
    let b = dag
        .insert_prompt(&b_spans, &[1, 2, 20, 21, 22, 23], b"")
        .unwrap();
    // The system node is now the most recent; the tool result is older than
    // the document.
    let mut lru = dag.clone();
    assert_eq!(lru.evict(Policy::Lru, 6).unwrap(), vec![a[1]]);
    assert_eq!(dag.evict(Policy::Value, 6).unwrap(), vec![b[1]]);
}

#[test]
fn value_weighs_the_ids_a_leaf_would_cost_to_recompute() {
    let mut dag = Dag::new();
    let short = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 3)];
    let long = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 9)];
    let s = dag.insert_prompt(&short, &[1, 5, 6], b"").unwrap();
    dag.insert_prompt(&long, &[1, 7, 7, 7, 7, 7, 7, 7, 7], b"")
        .unwrap();
    assert_eq!(dag.evict(Policy::Value, 9).unwrap(), vec![s[1]]);
}

#[test]
fn an_insert_and_a_reuse_both_refresh_a_node_for_lru() {
    // Two documents under one system prompt: d0 then d1.
    let make = |d: u32| {
        (
            [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 3)],
            [1, 10 + d, 20],
        )
    };
    let mut dag = Dag::new();
    let (s0, i0) = make(0);
    let (s1, i1) = make(1);
    let d0 = dag.insert_prompt(&s0, &i0, b"").unwrap()[1];
    let d1 = dag.insert_prompt(&s1, &i1, b"").unwrap()[1];
    let mut by_insert = dag.clone();
    by_insert.insert_prompt(&s0, &i0, b"").unwrap();
    assert_eq!(by_insert.evict(Policy::Lru, 3).unwrap(), vec![d1]);
    let mut by_reuse = dag.clone();
    by_reuse
        .record_reuse(&path_of(&s0, &i0, b"").unwrap(), 2)
        .unwrap();
    assert_eq!(by_reuse.evict(Policy::Lru, 3).unwrap(), vec![d1]);
    assert_eq!(dag.evict(Policy::Lru, 3).unwrap(), vec![d0]);
}

#[test]
fn eviction_below_the_pinned_floor_evicts_nothing() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    let other = [span(SpanKind::System, 0, 4), span(SpanKind::Code, 4, 9)];
    dag.insert_prompt(&other, &[1, 2, 3, 4, 5, 6, 7, 8, 9], b"")
        .unwrap();
    dag.pin(&[path[1]]).unwrap();
    // Floor: the document and the system prompt, 8 ids; held 15.
    let held = |d: &Dag| d.nodes().copied().collect::<Vec<Node>>();
    let before = held(&dag);
    assert!(dag.evict(Policy::Lru, 7).is_err());
    assert_eq!(held(&dag), before, "nothing evicted by a refused call");
    assert_eq!(dag.evict(Policy::Lru, 8).unwrap().len(), 2);
    assert_eq!(dag.held_ids(), 8);
}

#[test]
fn a_node_named_twice_is_pinned_and_released_twice() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    dag.pin(&[path[2]]).unwrap();
    assert!(dag.unpin(&[path[2], path[2]]).is_err());
    assert_eq!(
        dag.get(&path[2]).unwrap().pins,
        1,
        "a refused call changes nothing"
    );
    dag.pin(&[path[2], path[2]]).unwrap();
    assert_eq!(dag.get(&path[2]).unwrap().pins, 3);
    dag.unpin(&[path[2], path[2]]).unwrap();
    assert_eq!(dag.get(&path[2]).unwrap().pins, 1);
}

#[test]
fn value_counts_reuse_per_kind_and_breaks_ties_by_age() {
    // Three documents never reused, one tool result reused once, all four ids
    // long under one system prompt. P(document) = 1/5, P(tool result) = 2/3.
    let mut dag = Dag::new();
    let mut docs = Vec::new();
    for d in 0..3u32 {
        let spans = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 5)];
        let ids = [1, 10 + d, 20, 21, 22];
        docs.push(dag.insert_prompt(&spans, &ids, b"").unwrap()[1]);
    }
    let t_spans = [
        span(SpanKind::System, 0, 1),
        span(SpanKind::ToolResult, 1, 5),
    ];
    let t_ids = [1, 30, 31, 32, 33];
    let tool = dag.insert_prompt(&t_spans, &t_ids, b"").unwrap()[1];
    dag.record_reuse(&path_of(&t_spans, &t_ids, b"").unwrap(), 2)
        .unwrap();
    assert_eq!(dag.kind_counts(SpanKind::Document), (3, 0));
    assert_eq!(dag.kind_counts(SpanKind::ToolResult), (1, 1));
    // Equal value among the documents: the oldest goes first, then the next.
    let gone = dag.evict(Policy::Value, 9).unwrap();
    assert_eq!(gone, vec![docs[0], docs[1]]);
    assert!(dag.get(&tool).is_some());
    assert_eq!(dag.evict(Policy::Value, 5).unwrap(), vec![docs[2]]);
}

/// Packet DAG-2b (owner 2026-12-17): the shared starts of a span. Every
/// sibling that shares an id is returned (packet B1-DAG, review N4: the caller
/// asks which is still cached), longest first, and of two that share as many
/// ids the smaller identity first, so the answer does not depend on the order
/// of inserts.
#[test]
fn a_shared_start_is_matched_against_the_siblings_of_the_span() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    // A prompt whose assistant turn starts [20, 21, 30], after one that
    // held [20, 21, 22]: shared to 12.
    let mut asks = ids.clone();
    asks.extend([20, 21, 30]);
    let turn = span(SpanKind::AssistantTurn, 10, 13);
    let none = dag.shared_starts(Some(path[2]), &turn, &asks, b"");
    assert_eq!(none.unwrap(), vec![]);
    let mut full = spans.clone();
    full.push(turn);
    let mut prefilled = ids.clone();
    prefilled.extend([20, 21, 22]);
    let pre = dag.insert_prompt(&full, &prefilled, b"").unwrap();
    let got = dag.shared_starts(Some(path[2]), &turn, &asks, b"").unwrap();
    assert_eq!(got, vec![(pre[3], 12)]);
    // Another salt or another kind is not a sibling.
    let salted = dag.shared_starts(Some(path[2]), &turn, &asks, b"tenant");
    assert_eq!(salted.unwrap(), vec![]);
    let other = span(SpanKind::ToolResult, 10, 13);
    let got = dag.shared_starts(Some(path[2]), &other, &asks, b"");
    assert_eq!(got.unwrap(), vec![]);
    // The prompt's own span, once a node, is among its shared starts, whole.
    let own = dag
        .shared_starts(Some(path[2]), &turn, &prefilled, b"")
        .unwrap();
    assert_eq!(own, vec![(pre[3], 13)]);
    // An evicted node is no sibling.
    dag.evict(Policy::Lru, 10).unwrap();
    let got = dag.shared_starts(Some(path[2]), &turn, &asks, b"");
    assert_eq!(got.unwrap(), vec![]);

    // Documents after the system prompt: [50, 51, 60, 61] and
    // [50, 51, 70, 71] each share two ids with [50, 51, 80, 81], and
    // [50, 80, 90, 91] one.
    let mut two = Dag::new();
    let doc = |a: u32, b: u32| {
        let mut v = vec![1, 2, 3, 4];
        v.extend([50, a, b, b + 1]);
        v
    };
    let doc_spans = vec![span(SpanKind::System, 0, 4), span(SpanKind::Document, 4, 8)];
    let p0 = two.insert_prompt(&doc_spans, &doc(80, 90), b"").unwrap();
    let p1 = two.insert_prompt(&doc_spans, &doc(51, 60), b"").unwrap();
    let p2 = two.insert_prompt(&doc_spans, &doc(51, 70), b"").unwrap();
    let (smaller, larger) = (p1[1].min(p2[1]), p1[1].max(p2[1]));
    let got = two
        .shared_starts(Some(p1[0]), &doc_spans[1], &doc(51, 80), b"")
        .unwrap();
    assert_eq!(got, vec![(smaller, 6), (larger, 6), (p0[1], 5)]);
}

#[test]
fn an_outside_order_keeps_the_leaf_rule_the_floor_and_the_refusal() {
    // Two conversations that share the system prompt and the document.
    let mut a = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let p1 = a.insert_prompt(&spans, &ids, b"").unwrap();
    let (_, ids2) = conversation([9, 9]);
    let p2 = a.insert_prompt(&spans, &ids2, b"").unwrap();
    assert_eq!(a.held_ids(), 12);
    let mut b = a.clone();
    // The newest first: the order is the caller's, the leaf rule the DAG's.
    let gone = a.evict_by(6, |x, y| y.last_use.cmp(&x.last_use)).unwrap();
    assert_eq!(
        gone,
        vec![p2[2], p1[2], p1[1]],
        "a parent goes only once a leaf"
    );
    assert_eq!(a.held_ids(), 4);
    // An order that ties everything falls back to the identity, so the
    // victim never depends on map order.
    let tie = b.evict_by(10, |_, _| std::cmp::Ordering::Equal).unwrap();
    assert_eq!(tie, vec![p1[2].min(p2[2])]);
    // The pinned floor refuses as evict does, and evicts nothing.
    let kept = if tie[0] == p1[2] { &p2 } else { &p1 };
    b.pin(kept).unwrap();
    assert_eq!(b.floor_ids(), 10);
    let held = b.held_ids();
    assert!(b.evict_by(9, |_, _| std::cmp::Ordering::Equal).is_err());
    assert_eq!(b.held_ids(), held);
    assert_eq!(b.nodes().count(), b.len());
}

/// One system prompt with `n` documents under it, all leaves.
fn star(n: u32) -> (Dag, om_ir::text::SpanId) {
    let mut dag = Dag::new();
    let spans = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 3)];
    let mut root = None;
    for i in 0..n {
        root = Some(dag.insert_prompt(&spans, &[1, 1000 + i, 0], b"").unwrap()[0]);
    }
    (dag, root.unwrap())
}

/// DAG-3 of the crate audit: many victims in one call do not compare every
/// leaf once per victim.
#[test]
fn many_victims_in_one_call_do_not_rescan_every_leaf() {
    let (mut dag, _) = star(500);
    let mut asked = 0u32;
    let gone = dag
        .evict_by(dag.held_ids() - 200, |a, b| {
            asked += 1;
            a.last_use.cmp(&b.last_use)
        })
        .unwrap();
    assert_eq!(gone.len(), 100);
    assert!(asked < 5_000, "{asked} comparisons for 100 of 500 leaves");
}

/// DAG-1 of the crate audit: the cost of a shared start does not grow with the
/// nodes elsewhere in the DAG. The margin is wide so that a loaded machine
/// does not fail it: a scan of every node is about a thousand times over.
#[test]
fn a_shared_start_does_not_read_the_nodes_elsewhere_in_the_dag() {
    let asked = [1, 900, 0];
    let doc = span(SpanKind::Document, 1, 3);
    let time = |dag: &Dag, root| {
        let at = std::time::Instant::now();
        for _ in 0..200 {
            let got = dag.shared_starts(Some(root), &doc, &asked, b"").unwrap();
            assert_eq!(got.len(), 0);
        }
        at.elapsed()
    };
    let (small, root) = star(10);
    let alone = time(&small, root);
    // The same small DAG beside 20,000 nodes under other system prompts.
    let (mut large, root) = star(10);
    let spans = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 3)];
    for i in 0..10_000u32 {
        large
            .insert_prompt(&spans, &[5_000 + i, 2, 0], b"")
            .unwrap();
    }
    let beside = time(&large, root);
    assert!(
        beside < alone * 20 + std::time::Duration::from_millis(50),
        "alone {alone:?}, beside 20,000 other nodes {beside:?}"
    );
}

/// The same bits on every machine (`scripts/verify/crate_bits.sh`): the
/// identities a path gives its nodes, and the order they are evicted in under
/// `Value`, which compares products of counts.
#[test]
fn identities_and_the_value_order_are_pinned() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    let other = [span(SpanKind::System, 0, 4), span(SpanKind::Code, 4, 9)];
    let code = dag
        .insert_prompt(&other, &[1, 2, 3, 4, 5, 6, 7, 8, 9], b"")
        .unwrap();
    let first: String = path[0]
        .as_bytes()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        first,
        "5690fc714cb2ddf3a3d7706f2a26330a3dfdff686774bbbf8f784fc31a2ff237"
    );
    let gone = dag.evict(Policy::Value, 0).unwrap();
    assert_eq!(gone, vec![path[2], path[1], code[1], path[0]]);
}

#[test]
fn many_victims_come_out_lowest_first_and_a_parent_takes_its_turn_when_it_is_a_leaf() {
    // Sixty leaves, fifty under one node and ten under another, in an order
    // that is neither that of the inserts nor that of the identities.
    let mut dag = Dag::new();
    for i in 0..60u32 {
        let spans = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 2)];
        let ids = [u32::from(i < 50), (i * 37) % 60 + 100];
        dag.insert_prompt(&spans, &ids, b"").unwrap();
    }
    let scrambled = |n: &Node| (n.start == 0, (n.last_use * 37) % 61);
    let mut leaves: Vec<Node> = dag.nodes().filter(|n| n.children == 0).copied().collect();
    leaves.sort_by_key(scrambled);
    let want: Vec<_> = leaves.iter().map(|n| n.id).collect();
    let roots: Vec<_> = dag.nodes().filter(|n| n.children > 0).copied().collect();
    let out = dag
        .evict_by(0, |a, b| scrambled(a).cmp(&scrambled(b)))
        .unwrap();
    assert_eq!(out.len(), 62);
    let (roots_out, leaves_out): (Vec<_>, Vec<_>) = out
        .iter()
        .copied()
        .partition(|id| roots.iter().any(|r| r.id == *id));
    assert_eq!(leaves_out, want);
    assert_eq!(roots_out.len(), 2);
    assert!(dag.is_empty() && dag.held_ids() == 0);
}

#[test]
fn a_parent_freed_by_an_eviction_goes_next_when_it_is_the_lowest() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    let other = [span(SpanKind::System, 0, 2)];
    let last = dag.insert_prompt(&other, &[9, 9], b"").unwrap();
    let out = dag.evict_by(0, |a, b| a.last_use.cmp(&b.last_use)).unwrap();
    assert_eq!(out, [path[2], path[1], path[0], last[0]]);
}

#[test]
fn the_clock_counts_inserts_and_reuses_and_an_empty_dag_says_so() {
    let mut dag = Dag::new();
    assert!(dag.is_empty());
    assert_eq!((dag.len(), dag.clock()), (0, 0));
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    dag.record_reuse(&path_of(&spans, &ids, b"").unwrap(), 1)
        .unwrap();
    assert!(!dag.is_empty());
    assert_eq!((dag.len(), dag.clock()), (3, 3));
}

#[test]
fn a_span_outside_its_prompt_is_refused_and_an_empty_one_matches_nothing() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let starts = |s, e| dag.shared_starts(None, &span(SpanKind::System, s, e), &ids, b"");
    let end = ids.len() as u32;
    assert!(starts(3, 2).is_err());
    assert!(starts(0, end + 1).is_err());
    assert!(starts(end + 1, end + 2).is_err());
    assert!(starts(0, 0).unwrap().is_empty());
    assert!(starts(end, end).unwrap().is_empty());
    assert_eq!(starts(0, end).unwrap()[0].1, 4);
}

#[test]
fn a_turn_edge_is_named_once_and_only_by_the_span_it_lies_inside() {
    let spans = [
        span(SpanKind::System, 0, 64),
        span(SpanKind::UserTurn, 64, 70),
        span(SpanKind::UserTurn, 70, 130),
    ];
    assert_eq!(om_dag::turn_edges(&spans, 64), [64, 128]);
}
