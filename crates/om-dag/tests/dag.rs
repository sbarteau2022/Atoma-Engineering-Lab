//! Tests of the typed context DAG against the rules of ONE_MIND.md §3.5.2.
//!
//! Provenance: written in this repository with the crate (packet DAG-1).

use om_dag::{chunk_ends, path_of, Dag, Policy, Writer};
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
    assert_eq!(
        (hit.found, hit.found_ids, hit.reusable, hit.reusable_ids),
        (2, 8, 2, 8)
    );
    let same = dag.lookup(&path_of(&spans, &ids, b"").unwrap()).unwrap();
    assert_eq!((same.found, same.reusable_ids), (3, 10));
}

#[test]
fn the_same_document_after_another_system_prompt_is_another_node() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    dag.insert_prompt(&spans, &ids, b"").unwrap();
    let mut other = ids.clone();
    other[0] = 99;
    let hit = dag.lookup(&path_of(&spans, &other, b"").unwrap()).unwrap();
    assert_eq!(hit.found, 0, "a node names its whole prefix");
    let salted = dag
        .lookup(&path_of(&spans, &ids, b"tenant").unwrap())
        .unwrap();
    assert_eq!(salted.found, 0, "a salt separates tenants");
}

#[test]
fn a_reply_written_by_decode_is_found_but_not_reused_until_prefilled() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    let reply = dag
        .insert_reply(
            path.last().unwrap(),
            SpanKind::AssistantTurn,
            &[20, 21, 22],
            b"",
        )
        .unwrap();
    assert_eq!(dag.get(&reply).unwrap().writer, Writer::Decode);

    // The next turn's prompt holds the reply and a new user turn.
    let mut next_spans = spans.clone();
    next_spans.push(span(SpanKind::AssistantTurn, 10, 13));
    next_spans.push(span(SpanKind::UserTurn, 13, 15));
    let mut next_ids = ids.clone();
    next_ids.extend([20, 21, 22, 30, 31]);
    let next = path_of(&next_spans, &next_ids, b"").unwrap();
    assert_eq!(
        next[3].id, reply,
        "the tokenizer's path names the stored reply"
    );
    let hit = dag.lookup(&next).unwrap();
    assert_eq!((hit.found, hit.found_ids), (4, 13));
    assert_eq!(
        (hit.reusable, hit.reusable_ids),
        (3, 10),
        "decode bytes are not a prefill's"
    );

    dag.insert_prompt(&next_spans, &next_ids, b"").unwrap();
    assert_eq!(dag.get(&reply).unwrap().writer, Writer::Prefill);
    let again = dag.lookup(&next).unwrap();
    assert_eq!((again.reusable, again.reusable_ids), (5, 15));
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
fn records_round_trip_and_a_tampered_record_is_refused_by_index() {
    let mut dag = Dag::new();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"k").unwrap();
    dag.insert_reply(&path[2], SpanKind::AssistantTurn, &[40, 41], b"k")
        .unwrap();
    let records = dag.export();
    assert_eq!(records.len(), 4);
    let mut back = Dag::new();
    back.import(&records).unwrap();
    assert_eq!(back.export(), records);
    assert_eq!(back.held_ids(), dag.held_ids());

    let mut bad = records.clone();
    bad[2].ids[0] ^= 1;
    let err = Dag::new().import(&bad).unwrap_err().to_string();
    assert!(err.contains("record=2"), "{err}");
    let orphan = &records[1..];
    assert!(
        Dag::new().import(orphan).is_err(),
        "a parent must come first"
    );
}

#[test]
fn the_chunk_plan_of_a_shared_prefix_does_not_depend_on_what_follows() {
    let (spans, _) = conversation([0, 0]);
    for chunk in 1..6u32 {
        let base = chunk_ends(&spans[..2], 8, chunk).unwrap();
        for tail in 1..12u32 {
            let mut longer = spans[..2].to_vec();
            longer.push(span(SpanKind::UserTurn, 8, 8 + tail));
            let ends = chunk_ends(&longer, (8 + tail) as usize, chunk).unwrap();
            assert_eq!(&ends[..base.len()], &base[..], "chunk={chunk}, tail={tail}");
            assert!(ends.contains(&8), "a node's end is always a cut");
        }
    }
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
