//! Tests of the typed-DAG prefix index (packet DAG-2, version a; ONE_MIND.md
//! §3.5.2 and §8.4.13): reuse by span path at a planned cut, never of
//! decode-written state, whole planned chunks whatever the load, and a log
//! that replays.
//!
//! Provenance: written in this repository with packet DAG-2. The engine is
//! the scripted one of `support.rs`: input data for a state machine, not
//! evidence about any engine.

use super::support::*;
use super::*;
use crate::log::Body;
use crate::types::PrefixIndex;
use om_ir::text::SpanKind;

fn sp(kind: SpanKind, start: u32, end: u32) -> Span {
    Span { kind, start, end }
}

/// System 0..4, document 4..12, user turn 12..12+u.
fn chat(doc: u32, user: &[u32]) -> (Vec<u32>, Vec<Span>) {
    let mut ids = vec![1, 2, 3, 4];
    ids.extend((0..8).map(|i| doc + i));
    ids.extend(user);
    let n = ids.len() as u32;
    let spans = vec![
        sp(SpanKind::System, 0, 4),
        sp(SpanKind::Document, 4, 12),
        sp(SpanKind::UserTurn, 12, n),
    ];
    (ids, spans)
}

/// The hit of the last admission of `request`.
fn hit_of(s: &Session, request: u64) -> u32 {
    decisions(s)
        .iter()
        .rev()
        .find_map(|d| match d {
            Decision::Admitted {
                request: r,
                hit_tokens,
                ..
            } if *r == request => Some(*hit_tokens),
            _ => None,
        })
        .expect("admitted")
}

fn run_one(s: &mut Session, r: Request, spans: Option<Vec<Span>>) -> Vec<Completion> {
    match spans {
        Some(sp) => s.submit_typed(r, sp).unwrap(),
        None => s.submit(r).unwrap(),
    }
    run(s, scripted_answers).0
}

#[test]
fn the_dag_index_needs_the_prefix_cache() {
    let c = SchedulerConfig {
        prefix_cache: false,
        ..dag_cfg(false)
    };
    let (pages, snaps) = pool(&c);
    let r = Session::open(c, pages, snaps, Box::new(crate::policy::FcfsLazyLru))
        .err()
        .expect("refused");
    assert_eq!(r.kind, RefusalKind::ConfigPrefixIndex);
}

#[test]
fn a_typed_submit_is_refused_without_the_dag_or_with_spans_that_do_not_tile() {
    let (ids, spans) = chat(100, &[7, 8]);
    let mut pages = session(cfg(false, true));
    let r = pages.submit_typed(req(1, ids.clone(), 2), spans.clone());
    assert_eq!(r.unwrap_err().kind, RefusalKind::TypedNeedsDag);

    let mut s = session(dag_cfg(false));
    let before = fingerprint(s.core());
    let mut gap = spans.clone();
    gap[1].start = 5;
    let r = s.submit_typed(req(1, ids.clone(), 2), gap);
    assert_eq!(r.unwrap_err().kind, RefusalKind::SpansNotTiled);
    let short = vec![sp(SpanKind::System, 0, 4)];
    let r = s.submit_typed(req(1, ids, 2), short);
    assert_eq!(r.unwrap_err().kind, RefusalKind::SpansNotTiled);
    assert_eq!(fingerprint(s.core()), before, "a refusal changes nothing");
}

#[test]
fn a_shared_system_prompt_and_document_are_reused_up_to_their_page_aligned_end() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    assert_eq!(hit_of(&s, 1), 0);
    let (b, b_spans) = chat(100, &[9, 9, 9]);
    run_one(&mut s, req(2, b, 2), Some(b_spans));
    // Cuts of b (chunk 6, pages of 4): 4, 6, 12, 15. Page edges among them
    // within the reusable spans: 4 and 12. All 3 blocks are cached.
    assert_eq!(hit_of(&s, 2), 12);
}

#[test]
fn the_same_document_after_another_system_prompt_is_not_reused() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    let (mut b, b_spans) = chat(100, &[7, 8]);
    b[0] = 50;
    run_one(&mut s, req(2, b, 2), Some(b_spans));
    assert_eq!(hit_of(&s, 2), 0);
}

#[test]
fn state_written_by_decode_is_never_reused_where_the_page_index_would() {
    // Request 1 generates 4 tokens after its 14-id prompt; the block
    // 12..16 then holds 2 prompt ids and 2 decode-written ids.
    let reply = |c: &[Completion]| c.iter().find(|x| x.id == 1).unwrap().tokens.clone();
    let (a, a_spans) = chat(100, &[7, 8]);
    let mut hits = Vec::new();
    for index in [PrefixIndex::Pages, PrefixIndex::Dag] {
        let mut s = session(SchedulerConfig {
            prefix_index: index,
            ..cfg(false, true)
        });
        let typed = index == PrefixIndex::Dag;
        let done = run_one(&mut s, req(1, a.clone(), 4), typed.then(|| a_spans.clone()));
        let r = reply(&done);
        // The next turn: the prompt, the reply's first 2 ids, a user turn.
        let mut b = a.clone();
        b.extend(&r[..2]);
        b.extend([30, 31]);
        let b_spans = vec![
            a_spans[0],
            a_spans[1],
            a_spans[2],
            sp(SpanKind::AssistantTurn, 14, 16),
            sp(SpanKind::UserTurn, 16, 18),
        ];
        run_one(&mut s, req(2, b, 2), typed.then_some(b_spans));
        hits.push(hit_of(&s, 2));
    }
    assert_eq!(
        hits,
        vec![16, 12],
        "pages reuse decode bytes, the DAG does not"
    );
}

#[test]
fn prefill_runs_whole_planned_chunks_whatever_the_load() {
    // Three typed requests at once with a budget of 8: chunks that do not
    // fit what is left are skipped, never trimmed to fit.
    // Budget 8 = chunk 6 + 2 other decodes: the least `open` accepts.
    let mut s = session(SchedulerConfig {
        token_budget: 8,
        max_running: 3,
        ..dag_cfg(false)
    });
    let mut plans = BTreeMap::new();
    for (id, user) in [(1u64, vec![7, 8]), (2, vec![9; 5]), (3, vec![5; 3])] {
        let (ids, spans) = chat(100 + 10 * id as u32, &user);
        let cuts = planned_cuts(ids.len(), 6);
        plans.insert(id, (ids.len() as u32, cuts));
        s.submit_typed(req(id, ids, 3), spans).unwrap();
    }
    let mut ends: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    let mut skipped_over_budget = false;
    while let Some(plan) = s.next_step().unwrap() {
        for row in plan.seqs() {
            let (len, _) = &plans[&row.seq_id];
            let end = row.context_len + row.query_len;
            if end <= *len {
                ends.entry(row.seq_id).or_default().push(end);
            }
        }
        let a = scripted_answers(&plan);
        s.complete_step(result_of(&plan, &a)).unwrap();
        skipped_over_budget |= s.decision_log().receipts().iter().any(|r| {
            matches!(
                r.body().decision,
                Decision::Skipped {
                    reason: SkipReason::OverBudget,
                    ..
                }
            )
        });
    }
    for (id, (_, cuts)) in &plans {
        assert_eq!(&ends[id], cuts, "request {id} prefilled by its plan");
    }
    assert!(skipped_over_budget, "the load did press on the budget");
}

#[test]
fn an_untyped_prompt_is_one_span_and_reused_only_whole() {
    let mut s = session(dag_cfg(false));
    let a: Vec<u32> = (1..=13).collect();
    run_one(&mut s, req(1, a.clone(), 2), None);
    run_one(&mut s, req(2, a.clone(), 2), None);
    // One span 0..13: cuts 6, 12, 13; the deepest page edge below 13 is 12.
    assert_eq!(hit_of(&s, 2), 12);
    let mut b = a.clone();
    b[11] = 99;
    run_one(&mut s, req(3, b, 2), None);
    assert_eq!(
        hit_of(&s, 3),
        0,
        "a shared prefix inside one span is not a node"
    );
}

#[test]
fn a_recurrent_model_reuses_only_where_a_checkpoint_is_stored() {
    let mut s = session(dag_cfg(true));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    let (b, b_spans) = chat(100, &[9, 9, 9]);
    s.submit_typed(req(2, b, 2), b_spans).unwrap();
    let plan = s.next_step().unwrap().unwrap();
    let row = &plan.seqs()[0];
    assert_eq!(hit_of(&s, 2), 12);
    assert_eq!(row.context_len, 12);
    assert_ne!(
        row.snapshot_in.generation, 0,
        "the checkpoint at 12 is read"
    );
    let a = scripted_answers(&plan);
    s.complete_step(result_of(&plan, &a)).unwrap();
    run(&mut s, scripted_answers);
}

#[test]
fn a_typed_log_replays_to_the_same_decisions() {
    let mut s = session(dag_cfg(true));
    for (id, user) in [(1u64, vec![7, 8]), (2, vec![9; 5]), (3, vec![7, 8])] {
        let (ids, spans) = chat(100, &user);
        s.submit_typed(req(id, ids, 3), spans).unwrap();
    }
    s.submit(req(4, (1..=9).collect(), 2)).unwrap();
    run(&mut s, scripted_answers);
    crate::replay::verify(
        s.input_log(),
        s.decision_log(),
        Box::new(crate::policy::FcfsLazyLru),
    )
    .unwrap();
}

#[test]
fn reuse_stops_at_a_planned_cut_not_at_any_page_edge() {
    // System 0..4, document 4..17, user turn 17..19. Chunk 6, pages of 4:
    // cuts 6, 12, 18, 19. Page edge 16 lies inside the reusable spans but is
    // not a cut, so the reuse is 12, not 16.
    let spans = vec![
        sp(SpanKind::System, 0, 4),
        sp(SpanKind::Document, 4, 17),
        sp(SpanKind::UserTurn, 17, 19),
    ];
    let mut s = session(dag_cfg(false));
    let a: Vec<u32> = (1..=19).collect();
    run_one(&mut s, req(1, a.clone(), 2), Some(spans.clone()));
    let mut b = a[..17].to_vec();
    b.extend([40, 41]);
    run_one(&mut s, req(2, b, 2), Some(spans));
    assert_eq!(hit_of(&s, 2), 12);
}

#[test]
fn an_identical_prompt_leaves_its_last_chunk_to_compute() {
    // 24 ids in two spans, both reusable: the reuse stops below 24 at a
    // planned page edge (12), so the step that samples has ids to compute.
    let spans = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 24)];
    let a: Vec<u32> = (1..=24).collect();
    let mut s = session(dag_cfg(false));
    run_one(&mut s, req(1, a.clone(), 2), Some(spans.clone()));
    let done = run_one(&mut s, req(2, a, 2), Some(spans));
    assert_eq!(hit_of(&s, 2), 12);
    assert_eq!(done.len(), 1);
}

#[test]
fn a_page_filled_by_a_chunk_the_prompt_cut_short_is_not_reused() {
    // Chunk 6, pages of 4. The first prompt is 10 ids: its chunk 6..10 stops
    // short of the cut at 12 and fills page 4..8 (with 0..6) and not 8..12.
    // A prompt that goes on past 12 writes ids 6..8 in a chunk 6..12.
    let a: Vec<u32> = (1..=20).collect();
    let spans = |n: u32| vec![sp(SpanKind::System, 0, 10), sp(SpanKind::Document, 10, n)];
    for (index, third) in [(PrefixIndex::DagDecoded, 0), (PrefixIndex::Dag, 12)] {
        let mut s = session(SchedulerConfig {
            prefix_index: index,
            ..dag_cfg(false)
        });
        run_one(
            &mut s,
            req(1, a[..10].to_vec(), 1),
            Some(vec![sp(SpanKind::System, 0, 10)]),
        );
        run_one(&mut s, req(2, a.clone(), 2), Some(spans(20)));
        assert_eq!(hit_of(&s, 2), 0);
        // Page 4..8 stayed the short prompt's until packet MEM-7.
        run_one(&mut s, req(3, a.clone(), 2), Some(spans(20)));
        assert_eq!(hit_of(&s, 3), third);
    }
}

#[test]
fn a_recurrent_model_reuses_only_up_to_its_deepest_checkpoint_at_a_cut() {
    // A recurrent model plans chunks of one page (4): every page edge is a
    // cut. Checkpoints every `stride` pages: stride 2 keeps 8 and 16, so the
    // reuse is 8 (12 has none); stride 4 keeps 16 only, beyond the reusable
    // spans, so nothing is reused.
    for (stride, want) in [(2u32, 8u32), (4, 0)] {
        let mut s = session(SchedulerConfig {
            checkpoint_stride: Some(stride),
            ..dag_cfg(true)
        });
        let (a, a_spans) = chat(100, &[7, 8]);
        run_one(&mut s, req(1, a, 2), Some(a_spans));
        let (b, b_spans) = chat(100, &[9, 9, 9]);
        run_one(&mut s, req(2, b, 2), Some(b_spans));
        assert_eq!(hit_of(&s, 2), want, "stride={stride}");
    }
}

/// A policy that trims every prefill chunk by one id.
struct Trims;

impl crate::policy::Policy for Trims {
    fn id(&self) -> crate::policy::PolicyId {
        crate::policy::PolicyId {
            name: "test-trims",
            version: 1,
        }
    }
    fn rules(&self) -> &'static str {
        "delegates to fcfs-lazy-lru, but trims every planned prefill chunk by one id"
    }
    fn admission(&self, v: &crate::policy::AdmissionView) -> crate::policy::Admission {
        crate::policy::FcfsLazyLru.admission(v)
    }
    fn evict(&self, v: &crate::policy::EvictionView<'_>) -> Vec<crate::policy::Victim> {
        crate::policy::FcfsLazyLru.evict(v)
    }
    fn take(&self, v: &crate::policy::SeqView) -> crate::policy::Take {
        match (crate::policy::FcfsLazyLru.take(v), v.cut) {
            (crate::policy::Take::Query(q), Some(_)) if q > 1 => crate::policy::Take::Query(q - 1),
            (t, _) => t,
        }
    }
    fn preempt(&self, v: &crate::policy::PreemptView<'_>) -> Option<usize> {
        crate::policy::FcfsLazyLru.preempt(v)
    }
}

#[test]
fn a_policy_that_trims_a_planned_chunk_is_refused() {
    let mut s = session_with(dag_cfg(false), Box::new(Trims));
    let (a, a_spans) = chat(100, &[7, 8]);
    s.submit_typed(req(1, a, 2), a_spans).unwrap();
    let r = s.next_step().unwrap_err();
    assert_eq!(r.kind, RefusalKind::PolicyAnswer);
}

#[test]
fn a_small_pool_under_preemption_keeps_the_plan_and_the_outputs() {
    // 10 pages of 4 ids for up to 4 running requests of 13 to 17 ids that
    // share system prompts and documents: requests are preempted and
    // recomputed, blocks are evicted, DAG nodes come and go. Every planned
    // chunk stays whole, every reuse is checked against the token chain in
    // the core, and the outputs equal a run with no cache and a large pool.
    let small = SchedulerConfig {
        page_count: 10,
        token_budget: 8,
        max_running: 3,
        ..dag_cfg(false)
    };
    let work: Vec<(u64, Vec<u32>, Vec<Span>, u32)> = (1..=12u64)
        .map(|id| {
            let doc = if id % 3 == 0 { 200 } else { 100 };
            let user: Vec<u32> = (0..1 + (id % 5) as u32).map(|i| 40 + i).collect();
            let (mut ids, spans) = chat(doc, &user);
            if id % 4 == 0 {
                ids[0] = 9; // another system prompt
            }
            // Up to 14 new ids: a request preempted late recomputes more
            // than one chunk past its prompt.
            (id, ids, spans, 2 + 3 * (id % 5) as u32)
        })
        .collect();

    let mut reference = session(SchedulerConfig {
        page_count: 64,
        ..cfg(false, false)
    });
    for (id, ids, _, n) in &work {
        reference.submit(req(*id, ids.clone(), *n)).unwrap();
    }
    let want: BTreeMap<u64, Vec<u32>> = run(&mut reference, scripted_answers)
        .0
        .into_iter()
        .map(|c| (c.id, c.tokens))
        .collect();

    let mut s = session(small);
    let mut cuts = BTreeMap::new();
    let mut total = BTreeMap::new();
    let mut orig = BTreeMap::new();
    for (id, ids, spans, n) in &work {
        cuts.insert(*id, planned_cuts(ids.len(), 6));
        total.insert(*id, ids.len() as u32);
        orig.insert(*id, ids.len() as u32);
        s.submit_typed(req(*id, ids.clone(), *n), spans.clone())
            .unwrap();
    }
    let mut got = BTreeMap::new();
    for _ in 0..10_000 {
        let Some(plan) = s.next_step().unwrap() else {
            break;
        };
        for row in plan.seqs() {
            let id = row.seq_id;
            let end = row.context_len + row.query_len;
            assert!(row.query_len <= 6, "request {id}: a chunk longer than 6");
            assert!(end <= total[&id], "request {id}: past its tokens");
            if row.context_len < orig[&id] {
                assert!(
                    cuts[&id].contains(&end)
                        || (end > orig[&id] && (end % 6 == 0 || end == total[&id])),
                    "request {id}: {end} is no cut"
                );
            } else {
                assert!(
                    end % 6 == 0 || end == total[&id],
                    "request {id}: recompute chunk ends at {end}"
                );
            }
            if end == total[&id] {
                *total.get_mut(&id).unwrap() += 1;
            }
        }
        let a = scripted_answers(&plan);
        for c in s.complete_step(result_of(&plan, &a)).unwrap() {
            got.insert(c.id, c.tokens);
        }
        for c in s.take_stray_completions() {
            got.insert(c.id, c.tokens);
        }
        s.check_conservation().unwrap();
    }
    assert!(s.is_idle());
    assert_eq!(got, want, "the outputs equal a run with no cache");
    let st = s.core().stats();
    assert!(st.preemptions > 0, "the pool did preempt: {st:?}");
    assert!(st.prefix_hit_tokens > 0, "the DAG did reuse: {st:?}");
    crate::replay::verify(
        s.input_log(),
        s.decision_log(),
        Box::new(crate::policy::FcfsLazyLru),
    )
    .unwrap();
}

#[test]
fn a_listed_block_that_is_not_this_prompt_s_chain_is_a_typed_fault() {
    // Plant a fault: block 0 of the shared nodes is listed under block 1's
    // hash, which is cached. The core re-derives the chain and refuses.
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    let lists = s.core.typed.as_mut().unwrap().blocks_mut();
    let h1 = lists.values().find_map(|l| l.get(&1).copied()).unwrap();
    for l in lists.values_mut() {
        if let Some(h) = l.get_mut(&0) {
            *h = h1;
        }
    }
    let (b, b_spans) = chat(100, &[9, 9, 9]);
    s.submit_typed(req(2, b, 2), b_spans).unwrap();
    let r = s.next_step().unwrap_err();
    assert_eq!(r.kind, RefusalKind::Invariant);
    assert_eq!(r.detail, [InvariantSite::Dag.code(), 2, 6]);
}

/// Review B1-DAG F4: when the index's lookup refuses, the latched fault
/// keeps the index's own text (what disagreed, with its values), not only
/// the site. Planted: the second request's path states another end for its
/// first span than the node the first request stored.
#[test]
fn a_lookup_the_index_refuses_latches_a_fault_that_keeps_the_index_s_text() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    let (b, b_spans) = chat(100, &[9, 9, 9]);
    s.submit_typed(req(2, b, 2), b_spans).unwrap();
    let path = s.core.typed.as_mut().unwrap().path_mut(2).unwrap();
    assert_eq!(path[0].end, 4, "the system span ends at 4");
    path[0].end = 5;
    let r = s.next_step().unwrap_err();
    assert_eq!(r.kind, RefusalKind::Invariant);
    assert_eq!(r.detail, [InvariantSite::Dag.code(), 2, 2]);
    assert_eq!(s.core().fault(), Some(r));
    let cause = s
        .core()
        .fault_cause()
        .expect("the index's text is kept")
        .to_string();
    assert!(
        cause.contains("a path disagrees with a node it finds")
            && cause.contains("held_end=4")
            && cause.contains("path_end=5"),
        "{cause}"
    );
    // A later input is refused as faulted; the first cause stays.
    assert_eq!(s.next_step().unwrap_err().kind, RefusalKind::Faulted);
    assert_eq!(s.core().fault_cause(), Some(cause.as_str()));
}

#[test]
fn a_dag_budget_that_cannot_hold_a_chunk_beside_the_decodes_is_refused() {
    // Chunk 6 and 3 other decodes need a budget of 9 (review N1: a budget of
    // 6 held a prompt back 29 steps).
    for (budget, refused) in [(6u32, true), (8, true), (9, false)] {
        let c = SchedulerConfig {
            token_budget: budget,
            ..dag_cfg(false)
        };
        let (pages, snaps) = pool(&c);
        let r = Session::open(c, pages, snaps, Box::new(crate::policy::FcfsLazyLru));
        match r {
            Err(r) => {
                assert!(refused, "budget {budget}");
                assert_eq!(r.kind, RefusalKind::ConfigDagBudget);
                assert_eq!(r.detail, [u64::from(budget), 6, 4]);
            }
            Ok(_) => assert!(!refused, "budget {budget}"),
        }
    }
}

#[test]
fn an_input_log_of_version_1_is_refused_by_its_version() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    s.submit_typed(req(1, a, 2), a_spans).unwrap();
    let mut bytes = s.input_log().receipts()[0].body().encode();
    bytes[crate::record::INPUT_MAGIC.len()] = 1;
    bytes[crate::record::INPUT_MAGIC.len() + 1] = 0;
    let e = crate::log::InputBody::decode(&bytes, 0).unwrap_err();
    assert!(e.to_string().contains("version=1"), "{e}");
}

#[test]
fn the_input_log_keeps_each_span_s_kind_and_bounds() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    s.submit_typed(req(1, a, 2), a_spans.clone()).unwrap();
    let body = s.input_log().receipts().last().unwrap().body().clone();
    let back = crate::log::InputBody::decode(&body.encode(), 0).unwrap();
    match back.event {
        crate::record::InputEvent::SubmitTyped { spans, .. } => assert_eq!(spans, a_spans),
        e => panic!("{e:?}"),
    }
}

#[test]
fn a_cancelled_or_finished_request_leaves_no_path() {
    let mut s = session(SchedulerConfig {
        max_running: 1,
        token_budget: 6,
        ..dag_cfg(false)
    });
    let (a, a_spans) = chat(100, &[7, 8]);
    let (b, b_spans) = chat(200, &[7, 8]);
    s.submit_typed(req(1, a, 2), a_spans).unwrap();
    s.submit_typed(req(2, b, 2), b_spans).unwrap();
    step(&mut s);
    s.cancel(2).unwrap(); // still waiting behind request 1
    assert_eq!(s.core.typed.as_ref().unwrap().sizes().0, 1);
    run(&mut s, scripted_answers);
    assert_eq!(s.core.typed.as_ref().unwrap().sizes().0, 0);
}

#[test]
fn reuse_is_counted_in_the_dag_and_the_dag_stays_under_the_pool() {
    let mut s = session(dag_cfg(false));
    let (a, a_spans) = chat(100, &[7, 8]);
    run_one(&mut s, req(1, a, 2), Some(a_spans));
    let (b, b_spans) = chat(100, &[9, 9, 9]);
    run_one(&mut s, req(2, b, 2), Some(b_spans));
    let store = s.core.typed.as_ref().unwrap().sizes().2;
    let hits: u64 = store.records.iter().map(|r| r.hits).sum();
    assert_eq!(hits, 2, "system and document each reused once");
    // Many distinct prompts: the DAG never holds more ids than the pool.
    for id in 3..40u64 {
        let (p, sp) = chat(100 + 10 * id as u32, &[7, 8]);
        run_one(&mut s, req(id, p, 1), Some(sp));
        let store = s.core.typed.as_ref().unwrap().sizes().2;
        let ids: usize = store.records.iter().map(|r| r.ids.len()).sum();
        assert!(ids <= 32 * 4, "{ids} ids in the DAG");
        assert!(s.core.typed.as_ref().unwrap().sizes().1 <= 32, "listings");
    }
}

/// The same with a disk that has a budget, where nodes that list a block must
/// stay: the DAG is cut back to the ceiling, or to those nodes, whenever it
/// has grown by an eighth.
#[test]
fn with_a_disk_budget_the_dag_grows_by_an_eighth_at_most() {
    let mut k = dag_cfg(true);
    k.spill_snapshots = true;
    let mut s = session(k);
    s.disk_budget(0, 1, 1).unwrap();
    let mut most = 0;
    for id in 1..80u64 {
        let (p, sp) = chat(20 + 6 * id as u32, &[7, 8]);
        run_one(&mut s, req(id, p, 1), Some(sp));
        let t = s.core.typed.as_ref().unwrap();
        let ids: usize = t.sizes().2.records.iter().map(|r| r.ids.len()).sum();
        most = most.max(ids);
        let needed = t.needed();
        for (span, n) in &needed {
            let r = t.sizes().2;
            let r = r.records.iter().find(|r| r.id == *span).unwrap();
            assert_eq!(r.ids.len(), *n as usize, "a node counts its own ids");
        }
    }
    assert_eq!(most, 32 * 4 * 9 / 8);
}

/// The end of every step each request took, in order, its decode steps too.
fn step_ends(c: SchedulerConfig, work: &[(Vec<u32>, Vec<Span>)]) -> (Vec<Vec<u32>>, Vec<u32>) {
    let cached = c.prefix_cache;
    let typed = cached || c.piece_tokens.is_some();
    let mut s = session(c);
    let mut ends = vec![Vec::new(); work.len()];
    for (i, (ids, spans)) in work.iter().enumerate() {
        let r = req(i as u64 + 1, ids.clone(), 3);
        if typed {
            s.submit_typed(r, spans.clone()).unwrap();
        } else {
            s.submit(r).unwrap();
        }
        // Two live at once: the next arrives while this one is at work.
        for _ in 0..2 {
            step_into(&mut s, &mut ends);
        }
    }
    while !s.is_idle() {
        step_into(&mut s, &mut ends);
    }
    let hits = (0..work.len())
        .map(|i| if cached { hit_of(&s, i as u64 + 1) } else { 0 })
        .collect();
    (ends, hits)
}

fn step_into(s: &mut Session, ends: &mut [Vec<u32>]) {
    if let Some(plan) = s.next_step().unwrap() {
        for row in plan.seqs() {
            ends[row.seq_id as usize - 1].push(row.context_len + row.query_len);
        }
        let a = scripted_answers(&plan);
        s.complete_step(result_of(&plan, &a)).unwrap();
    }
}

#[test]
fn a_prompt_is_cut_at_the_same_ids_with_the_dag_and_without() {
    // Packet dag-equal-cuts. Spans end inside pages and inside chunks. With
    // the DAG a request may skip whole leading chunks; every step it does
    // take ends where the same step ends with no prefix cache.
    for (recurrent, piece_tokens) in [(false, None), (true, None), (true, Some(8))] {
        let dag = SchedulerConfig {
            piece_tokens,
            resume_value: false,
            byte_budget: None,
            token_budget: 16,
            ..dag_cfg(recurrent)
        };
        let work: Vec<_> = [
            (100, 1u32),
            (100, 5),
            (200, 2),
            (100, 9),
            (200, 14),
            (100, 9),
        ]
        .into_iter()
        .map(|(doc, n)| chat(doc, &(0..n).map(|i| 40 + i).collect::<Vec<_>>()))
        .collect();
        let off = SchedulerConfig {
            prefix_cache: false,
            prefix_index: PrefixIndex::Pages,
            ..dag.clone()
        };
        let (want, _) = step_ends(off, &work);
        let (got, hits) = step_ends(dag, &work);
        for (i, hit) in hits.iter().enumerate() {
            let rest: Vec<u32> = want[i].iter().copied().filter(|e| e > hit).collect();
            assert_eq!(
                got[i], rest,
                "request {i}, recurrent={recurrent}, hit={hit}"
            );
        }
        assert!(hits.iter().any(|h| *h > 0), "nothing was reused: {hits:?}");
    }
}

/// Packet B1-DAG (review N4 of DAG-2b), through the core. X's prompt is
/// cached, then a request that writes its whole reply by decode takes every
/// page of the pool, so X's pages leave the cache while X's nodes stay in the
/// DAG. Y shares X's first four document ids and writes those pages again,
/// listed under its own node. Z shares six document ids with X and four with
/// Y: X is the longest shared start and its pages are gone; Y's are cached,
/// and Z reuses them. Dense and recurrent (stride 1).
#[test]
fn a_shared_start_whose_pages_are_gone_leaves_a_shorter_cached_one_to_reuse() {
    for recurrent in [false, true] {
        let mut s = session(SchedulerConfig {
            page_count: 12,
            prefill_chunk: 4,
            snapshot_count: 12,
            ..dag_cfg(recurrent)
        });
        let doc = |d: [u32; 8], user: u32| -> (Vec<u32>, Vec<Span>) {
            let mut ids = vec![1, 2, 3, 4];
            ids.extend(d);
            ids.push(user);
            let spans = vec![
                sp(SpanKind::System, 0, 4),
                sp(SpanKind::Document, 4, 12),
                sp(SpanKind::UserTurn, 12, 13),
            ];
            (ids, spans)
        };
        let (x, xs) = doc([10, 11, 12, 13, 14, 15, 16, 17], 7);
        run_one(&mut s, req(1, x, 1), Some(xs));
        // 48 positions: every page of the pool, written by decode.
        run_one(&mut s, req(2, vec![200], 47), None);
        let (y, ys) = doc([10, 11, 12, 13, 30, 31, 32, 33], 8);
        run_one(&mut s, req(3, y, 1), Some(ys));
        assert_eq!(
            hit_of(&s, 3),
            0,
            "recurrent={recurrent}: X's pages are gone"
        );
        let (z, zs) = doc([10, 11, 12, 13, 14, 15, 98, 97], 9);
        run_one(&mut s, req(4, z, 1), Some(zs));
        assert_eq!(
            hit_of(&s, 4),
            8,
            "recurrent={recurrent}: Y's blocks 0 and 1, though X shares more"
        );
        assert!(s.core.typed.as_ref().unwrap().sibling_blocks() > 0);
    }
}

/// PR-PIECE-PLAN. Pieces of 12 on pages of 4. X's document runs 4..22, so its
/// piece 12..20 ends at the last page edge in it; Y's ends at 17, so Y's ends
/// at 16. They share ids 0..17, but block 12..16 was computed in different
/// pieces: Y reuses 12 of X's ids, keeps its own block beside X's, and each
/// prompt with a turn more resumes from its own.
#[test]
fn the_same_ids_computed_in_other_pieces_are_other_blocks() {
    let mut s = session(SchedulerConfig {
        piece_tokens: Some(12),
        resume_value: false,
        byte_budget: None,
        token_budget: 16,
        ..dag_cfg(true)
    });
    let x: Vec<u32> = (1..=22).collect();
    let xs = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 22)];
    let y = x[..17].to_vec();
    let ys = vec![sp(SpanKind::System, 0, 4), sp(SpanKind::Document, 4, 17)];
    let more = |ids: &[u32], spans: &[Span]| {
        let (mut ids, mut spans) = (ids.to_vec(), spans.to_vec());
        let at = ids.len() as u32;
        ids.extend([70, 71]);
        spans.push(sp(SpanKind::UserTurn, at, at + 2));
        (ids, spans)
    };
    run_one(&mut s, req(1, x.clone(), 2), Some(xs.clone()));
    run_one(&mut s, req(2, y.clone(), 2), Some(ys.clone()));
    let (ids, spans) = more(&y, &ys);
    run_one(&mut s, req(3, ids, 2), Some(spans));
    let (ids, spans) = more(&x, &xs);
    run_one(&mut s, req(4, ids, 2), Some(spans));
    assert_eq!([2, 3, 4].map(|id| hit_of(&s, id)), [12, 16, 20]);
}

/// Each condition of `piece_tokens`, and that a run which reuses nothing may
/// have it and takes spans.
#[test]
fn pieces_that_end_at_spans_are_refused_where_they_cannot_hold() {
    let good = SchedulerConfig {
        piece_tokens: Some(8),
        resume_value: false,
        byte_budget: None,
        token_budget: 16,
        ..dag_cfg(true)
    };
    let kind = |c: SchedulerConfig| {
        let (pages, snaps) = pool(&c);
        SchedulerCore::open(c, pages, snaps, Box::new(crate::policy::FcfsLazyLru))
            .err()
            .map(|r| r.kind)
    };
    assert_eq!(kind(good.clone()), None);
    let off = SchedulerConfig {
        prefix_cache: false,
        prefix_index: PrefixIndex::Pages,
        ..good.clone()
    };
    let (ids, spans) = chat(100, &[1]);
    run_one(&mut session(off.clone()), req(1, ids, 1), Some(spans));
    let bad = |change: &dyn Fn(&mut SchedulerConfig)| {
        let mut c = good.clone();
        change(&mut c);
        kind(c)
    };
    let no = Some(RefusalKind::ConfigPieces);
    assert_eq!(bad(&|c| c.piece_tokens = Some(0)), no);
    assert_eq!(bad(&|c| c.piece_tokens = Some(6)), no);
    assert_eq!(bad(&|c| c.has_recurrent = false), no);
    assert_eq!(bad(&|c| c.checkpoint_stride = Some(2)), no);
    assert_eq!(bad(&|c| c.prefix_index = PrefixIndex::Pages), no);
    assert_eq!(bad(&|c| c.prefix_index = PrefixIndex::DagDecoded), no);
    let budget = Some(RefusalKind::ConfigDagBudget);
    assert_eq!(bad(&|c| c.token_budget = 8), budget);
    assert_eq!(
        kind(SchedulerConfig {
            token_budget: 8,
            ..off
        }),
        budget
    );
}
