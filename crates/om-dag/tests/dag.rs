//! Tests of the typed context DAG against the rules of ONE_MIND.md §3.5.2.
//!
//! Provenance: written in this repository with the crate (packet DAG-1).

use om_dag::{path_of, Dag, NodeRecord, Policy, Store, Writer};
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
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
    assert!(dag.record_reuse(&next, 4).is_err(), "found is not reusable");

    dag.insert_prompt(&next_spans, &next_ids, b"").unwrap();
    assert_eq!(dag.get(&reply).unwrap().writer, Writer::Prefill);
    let again = dag.lookup(&next).unwrap();
    assert_eq!((again.reusable, again.reusable_ids), (5, 15));
}

#[test]
fn a_path_that_disagrees_with_a_node_is_refused() {
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
    let short = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 3)];
    let long = [span(SpanKind::System, 0, 1), span(SpanKind::Document, 1, 9)];
    let s = dag.insert_prompt(&short, &[1, 5, 6], b"").unwrap();
    dag.insert_prompt(&long, &[1, 7, 7, 7, 7, 7, 7, 7, 7], b"")
        .unwrap();
    assert_eq!(dag.evict(Policy::Value, 9).unwrap(), vec![s[1]]);
}

#[test]
fn records_round_trip_and_a_tampered_record_is_refused_by_index() {
    let mut dag = Dag::new(64).unwrap();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"k").unwrap();
    dag.insert_reply(&path[2], SpanKind::AssistantTurn, &[40, 41], b"k")
        .unwrap();
    let store = dag.export();
    assert_eq!(store.records.len(), 4);
    let back = Dag::from_store(&store, 64).unwrap();
    assert_eq!(back.export(), store);
    assert_eq!(back.held_ids(), dag.held_ids());

    // A changed id with its digest written again: the identity is re-derived.
    let mut bad = store.clone();
    bad.records[2].ids[0] ^= 1;
    bad.records[2] = bad.records[2].clone().sealed();
    let err = Dag::from_store(&bad, 64).unwrap_err().to_string();
    assert!(
        err.contains("record=2") && err.contains("identity"),
        "{err}"
    );
    let mut orphan = store.clone();
    orphan.records.remove(0);
    assert!(
        Dag::from_store(&orphan, 64).is_err(),
        "a parent must come first"
    );
}

/// One store with a reused prefix, a reply and an evicted node, for the
/// restart tests.
fn used_store() -> (Dag, Store) {
    let mut dag = Dag::new(64).unwrap();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    dag.record_reuse(&path_of(&spans, &ids, b"").unwrap(), 2)
        .unwrap();
    let reply = dag
        .insert_reply(&path[2], SpanKind::AssistantTurn, &[40, 41], b"")
        .unwrap();
    // Evicted nodes stay counted: a second document, then gone.
    let s2 = [span(SpanKind::System, 0, 4), span(SpanKind::Document, 4, 6)];
    let gone = dag.insert_prompt(&s2, &[1, 2, 3, 4, 90, 91], b"").unwrap()[1];
    dag.record_reuse(&path_of(&s2, &[1, 2, 3, 4, 90, 91], b"").unwrap(), 2)
        .unwrap();
    dag.pin(&[reply]).unwrap();
    assert_eq!(dag.evict(Policy::Lru, 12).unwrap(), vec![gone]);
    dag.unpin(&[reply]).unwrap();
    let store = dag.export();
    (dag, store)
}

#[test]
fn a_restart_keeps_counts_hits_and_use_times() {
    let (dag, store) = used_store();
    assert_eq!(dag.kind_counts(SpanKind::Document), (2, 2));
    let back = Dag::from_store(&store, 64).unwrap();
    assert_eq!(
        back.kind_counts(SpanKind::Document),
        (2, 2),
        "an evicted reused node stays counted"
    );
    assert_eq!(back.kind_counts(SpanKind::System), (1, 1));
    assert_eq!(back.export(), store, "clock, counts, hits and times kept");
    for r in &store.records {
        let n = back.get(&r.id).unwrap();
        assert_eq!((n.hits, n.last_use, n.pins), (r.hits, r.last_use, 0));
    }
}

#[test]
fn a_store_under_another_chunk_length_or_with_short_counts_is_refused() {
    let (_, store) = used_store();
    assert!(Dag::from_store(&store, 32).is_err(), "other bytes");
    let mut short = store.clone();
    short.seen[SpanKind::UserTurn.index() as usize] = 0;
    assert!(Dag::from_store(&short, 64).is_err(), "seen below held");
    let mut over = store.clone();
    over.reused[SpanKind::Code.index() as usize] = 1;
    assert!(Dag::from_store(&over, 64).is_err(), "reused above seen");
    let mut late = store.clone();
    late.records[0].last_use = store.clock + 1;
    late.records[0] = late.records[0].clone().sealed();
    assert!(Dag::from_store(&late, 64).is_err(), "used after the clock");
    let mut twice = store.clone();
    let unused = twice.records.iter().find(|r| r.hits == 0).unwrap().clone();
    twice.records.push(unused);
    assert!(Dag::from_store(&twice, 64).is_err(), "a record held twice");
    assert!(Dag::new(0).is_err());
}

#[test]
fn a_record_must_start_where_its_parent_ends_and_a_first_span_at_0() {
    let (_, store) = used_store();
    let mut moved = store.clone();
    moved.records[1].start += 1;
    moved.records[1] = moved.records[1].clone().sealed();
    let err = Dag::from_store(&moved, 64).unwrap_err().to_string();
    assert!(err.contains("record=1"), "{err}");
    let root = store
        .records
        .iter()
        .position(|r| r.parent.is_none())
        .unwrap();
    let mut first = store.clone();
    first.records[root].start = 3;
    first.records[root] = first.records[root].clone().sealed();
    let err = Dag::from_store(&first, 64).unwrap_err().to_string();
    assert!(err.contains(&format!("record={root}")), "{err}");
}

#[test]
fn a_start_near_the_end_of_the_id_range_is_refused_not_overflowed() {
    let (_, store) = used_store();
    let mut far = store.clone();
    let last = far.records.len() - 1;
    far.records[last].start = u32::MAX - 1;
    far.records[last] = far.records[last].clone().sealed();
    let err = Dag::from_store(&far, 64).unwrap_err().to_string();
    assert!(err.contains("past the id range"), "{err}");
}

#[test]
fn a_prefill_node_under_a_decode_node_is_refused() {
    let (_, store) = used_store();
    // The reply is decode-written; relabel its parent's child chain so a
    // prefill record sits under it.
    let reply = store
        .records
        .iter()
        .position(|r| r.writer == Writer::Decode)
        .unwrap();
    let r = &store.records[reply];
    let child_ids = vec![60, 61];
    let child = NodeRecord {
        parent: Some(r.id),
        kind: SpanKind::UserTurn,
        start: r.start + r.ids.len() as u32,
        salt: r.salt.clone(),
        ids: child_ids.clone(),
        writer: Writer::Prefill,
        id: om_transduce::span_identity(Some(&r.id), SpanKind::UserTurn, &r.salt, &child_ids),
        hits: 0,
        last_use: 0,
        digest: [0; 32],
    }
    .sealed();
    let mut bad = store.clone();
    bad.seen[SpanKind::UserTurn.index() as usize] += 1;
    bad.records.push(child.clone());
    let err = Dag::from_store(&bad, 64).unwrap_err().to_string();
    assert!(err.contains("decode-written parent"), "{err}");
    let mut ok = store.clone();
    ok.seen[SpanKind::UserTurn.index() as usize] += 1;
    ok.records.push(
        NodeRecord {
            writer: Writer::Decode,
            ..child
        }
        .sealed(),
    );
    Dag::from_store(&ok, 64).unwrap();
}

#[test]
fn prefilling_a_reply_is_written_to_its_record() {
    let mut dag = Dag::new(64).unwrap();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    dag.insert_reply(&path[2], SpanKind::AssistantTurn, &[20, 21], b"")
        .unwrap();
    let mut next_spans = spans.clone();
    next_spans.push(span(SpanKind::AssistantTurn, 10, 12));
    let mut next_ids = ids.clone();
    next_ids.extend([20, 21]);
    dag.insert_prompt(&next_spans, &next_ids, b"").unwrap();
    let store = dag.export();
    assert!(store.records.iter().all(|r| r.writer == Writer::Prefill));
    let back = Dag::from_store(&store, 64).unwrap();
    let hit = back
        .lookup(&path_of(&next_spans, &next_ids, b"").unwrap())
        .unwrap();
    assert_eq!(hit.reusable_ids, 12, "reusable after a restart");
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
    let mut dag = Dag::new(64).unwrap();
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
    let mut dag = Dag::new(64).unwrap();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    let other = [span(SpanKind::System, 0, 4), span(SpanKind::Code, 4, 9)];
    dag.insert_prompt(&other, &[1, 2, 3, 4, 5, 6, 7, 8, 9], b"")
        .unwrap();
    dag.pin(&[path[1]]).unwrap();
    // Floor: the document and the system prompt, 8 ids; held 15.
    let before = dag.export();
    assert!(dag.evict(Policy::Lru, 7).is_err());
    assert_eq!(dag.export(), before, "nothing evicted by a refused call");
    assert_eq!(dag.evict(Policy::Lru, 8).unwrap().len(), 2);
    assert_eq!(dag.held_ids(), 8);
}

#[test]
fn a_node_named_twice_is_pinned_and_released_twice() {
    let mut dag = Dag::new(64).unwrap();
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
fn value_evicts_a_decode_written_leaf_first() {
    // A reused tool result (old) and a newer, longer reply written by decode.
    let mut dag = Dag::new(64).unwrap();
    let t_spans = [
        span(SpanKind::System, 0, 1),
        span(SpanKind::ToolResult, 1, 3),
    ];
    let t_ids = [1, 30, 31];
    let tool = dag.insert_prompt(&t_spans, &t_ids, b"").unwrap();
    let reply = dag
        .insert_reply(&tool[0], SpanKind::AssistantTurn, &[5, 6, 7, 8], b"")
        .unwrap();
    // Make the assistant kind look reused, so only the writer can decide.
    let a_spans = [
        span(SpanKind::System, 0, 1),
        span(SpanKind::AssistantTurn, 1, 2),
    ];
    dag.insert_prompt(&a_spans, &[1, 9], b"").unwrap();
    dag.record_reuse(&path_of(&a_spans, &[1, 9], b"").unwrap(), 2)
        .unwrap();
    dag.record_reuse(&path_of(&t_spans, &t_ids, b"").unwrap(), 2)
        .unwrap();
    assert_eq!(dag.evict(Policy::Value, 4).unwrap()[0], reply);
}

#[test]
fn value_counts_reuse_per_kind_and_breaks_ties_by_age() {
    // Three documents never reused, one tool result reused once, all four ids
    // long under one system prompt. P(document) = 1/5, P(tool result) = 2/3.
    let mut dag = Dag::new(64).unwrap();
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

/// Packet DAG-2b (§3.5.2 d). Every field the span identity does not cover is
/// under the record digest: a writer flipped from decode to prefill, a start,
/// a hit count or a use time changed is refused by index before it is read.
#[test]
fn a_record_changed_outside_its_identity_is_refused_by_its_digest() {
    let (_, store) = used_store();
    let reply = store
        .records
        .iter()
        .position(|r| r.writer == Writer::Decode)
        .unwrap();
    type Change = (&'static str, fn(&mut NodeRecord));
    let changes: [Change; 6] = [
        ("writer", |r| r.writer = Writer::Prefill),
        ("start", |r| r.start += 1),
        ("hits", |r| r.hits += 1),
        ("last use", |r| r.last_use = r.last_use.saturating_sub(1)),
        ("digest", |r| r.digest[31] ^= 1),
        ("zero digest", |r| r.digest = [0; 32]),
    ];
    for (what, change) in changes {
        let mut bad = store.clone();
        change(&mut bad.records[reply]);
        let err = Dag::from_store(&bad, 64).unwrap_err().to_string();
        assert!(
            err.contains("digest") && err.contains(&format!("record={reply}")),
            "{what}: {err}"
        );
    }
    // The digest is over the fields alone: the same record sealed again is the
    // same record.
    for r in &store.records {
        assert_eq!(r.clone().sealed(), *r);
        assert_eq!(om_dag::record_digest(r), r.digest);
    }
}

/// Packet DAG-2b (owner 2026-12-17): the shared starts of a span. Only a
/// prefill-written sibling is matched; every one that shares an id is
/// returned (packet B1-DAG, review N4: the caller asks which is still
/// cached), longest first, and of two that share as many ids the smaller
/// identity first, so the answer does not depend on the order of inserts.
#[test]
fn a_shared_start_is_matched_against_prefill_written_siblings_only() {
    let mut dag = Dag::new(64).unwrap();
    let (spans, ids) = conversation([7, 8]);
    let path = dag.insert_prompt(&spans, &ids, b"").unwrap();
    // A decode-written reply after the user turn: [20, 21, 22].
    dag.insert_reply(&path[2], SpanKind::AssistantTurn, &[20, 21, 22], b"")
        .unwrap();
    // A prompt whose assistant turn starts [20, 21, 30]: the reply shares two
    // ids but was written by decode, so nothing is matched.
    let mut asks = ids.clone();
    asks.extend([20, 21, 30]);
    let turn = span(SpanKind::AssistantTurn, 10, 13);
    assert_eq!(
        dag.shared_starts(Some(path[2]), &turn, &asks, b"").unwrap(),
        vec![]
    );
    // The same reply prefilled as part of a prompt is matched: shared to 12.
    let mut full = spans.clone();
    full.push(turn);
    let mut prefilled = ids.clone();
    prefilled.extend([20, 21, 22]);
    let pre = dag.insert_prompt(&full, &prefilled, b"").unwrap();
    let got = dag.shared_starts(Some(path[2]), &turn, &asks, b"").unwrap();
    assert_eq!(got, vec![(pre[3], 12)]);
    // The prompt's own span, once a node, is among its shared starts, whole.
    let own = dag
        .shared_starts(Some(path[2]), &turn, &prefilled, b"")
        .unwrap();
    assert_eq!(own, vec![(pre[3], 13)]);

    // Documents after the system prompt: [50, 51, 60, 61] and
    // [50, 51, 70, 71] each share two ids with [50, 51, 80, 81], and
    // [50, 80, 90, 91] one.
    let mut two = Dag::new(64).unwrap();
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
    let mut a = Dag::new(64).unwrap();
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
