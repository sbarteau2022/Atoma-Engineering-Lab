//! Packet B1-BATCH (ONE_MIND.md §8.4.15): on the reference engine, through
//! the scheduler and the driver, a plan that holds several decode sequences
//! gives each sequence exactly the tokens of its solo run.
//!
//! What already existed, and what this file adds. `native/rt/tests`
//! (`test_reference_executor.cpp` and `test_engine.cpp`, `batch_invariance`)
//! check one plan of one prefill step against the same sequence alone. The
//! om-server test `many_clients_each_get_exactly_one_outcome...` checks forty
//! HTTP clients' tokens against the driver run alone, but never says how many
//! sequences any plan held, so it passes whether or not two decodes ever
//! shared a plan. `isolation.rs` compares a batch with an undisturbed batch.
//! None runs whole requests through `om-sched` and `om-drive` at a stated
//! width and checks, from the decision log, that the width was reached. Here
//! the same four requests (prompts of 6, 13, 22 and 35 tokens, so the
//! sequences of one decode plan sit at different context lengths and page
//! counts; requests 1 and 3 seeded, 2 and 4 greedy) are served at 1, 2 and
//! 4 sequences a plan, on the dense model and on the model with a
//! gated-delta layer, and each request's tokens and finish reason must equal
//! its run alone. The width is proved from the log: at width w > 1 at least
//! three plans hold w decode rows (query length 1) whose context lengths are
//! pairwise different; at width 1 no plan holds two sequences. A planted
//! fault (one sequence's pages overwritten by another's mid-run, the leak a
//! batching bug makes) is caught by the same comparison and blamed on that
//! request alone.
//!
//! Limit, measured while writing this file: tokens are a coarse detector on
//! this stand-in. On the gated-delta model an offset of 1e-2 times a hash
//! added to every logit of a shared plan left every token unchanged (the
//! recurrent term dominates its logits), and one overwritten page did too
//! while only request 3 was seeded, which is why requests 1 and 3 are seeded
//! now (the one page is then caught). A change to the recurrent update, a
//! row read from another sequence and a sampler keyed by row were caught. Bit equality of logits, pages and state is the
//! Mac's gate (`crates/om-server/tests/rows.rs`, S-7c), not this file's.
//!
//! The reference executor is the CPU stand-in of `om-engine-sys`; its tokens
//! are not a model's output.
//!
//! Provenance: written in this repository (2026-12-18, packet B1-BATCH).

mod common;
use common::*;
use om_drive::{Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::regulator::Mode;
use om_sched::abi::PageRef;
use om_sched::record::Decision;
use om_sched::types::{FinishReason, Request, RequestSampling};
use std::collections::{BTreeMap, BTreeSet};

/// Prompt length and new tokens of each request. With 4-token pages the four
/// prompts end in pages 2, 4, 6 and 9, and every request is still decoding
/// when the longest prompt's prefill ends.
const SPEC: [(u64, u32, u32); 4] = [(1, 6, 14), (2, 13, 12), (3, 22, 16), (4, 35, 10)];

fn requests() -> Vec<Request> {
    SPEC.iter()
        .map(|&(id, len, max_new)| {
            let mut r = request(id, prompt(id as u32 + 70, len), max_new);
            if id % 2 == 1 {
                r.sampling = RequestSampling::Seeded {
                    seed: 4240 + id,
                    temperature: 0.8,
                    top_p: 0.9,
                    top_k: 40,
                };
            }
            r
        })
        .collect()
}

/// `width` sequences a plan at most. The pool holds every request's pages at
/// once and the prefix cache is off, so no request is preempted or starts
/// from a cached prefix, and a sequence's context is the sum of its query
/// lengths so far.
fn shape(width: u32) -> Shape {
    Shape {
        pages: 64,
        max_running: width,
        max_seqs_per_step: width,
        token_budget: 64,
        prefill_chunk: 8,
        max_waiting: 64,
        prefix_cache: false,
    }
}

type Got = BTreeMap<u64, (Vec<u32>, FinishReason)>;

fn finish(d: &mut Driver) -> Got {
    run_checked(d).unwrap();
    assert!(d.core().is_idle(), "the run stalled");
    d.take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.reason)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect()
}

/// Each request served on a driver of its own: every plan holds it alone.
fn solo(f: &Fixture) -> Got {
    let mut out = Got::new();
    for r in requests() {
        let id = r.id;
        let mut d = open(f, shape(1), Mode::Shadow);
        d.submit(r).unwrap();
        let got = finish(&mut d);
        assert_eq!(got.len(), 1);
        let plans = plans(&d);
        assert!(plans.iter().all(|p| p.len() == 1 && p[0].0 == id));
        out.extend(got);
    }
    out
}

/// Every plan of the run as (sequence, query length, context length) rows,
/// the context taken from the sum of that sequence's earlier query lengths.
fn plans(d: &Driver) -> Vec<Vec<(u64, u32, u32)>> {
    let mut context: BTreeMap<u64, u32> = BTreeMap::new();
    let mut out = Vec::new();
    for r in d.decision_log().receipts() {
        match &r.body().decision {
            Decision::Planned { entries, .. } => {
                out.push(
                    entries
                        .iter()
                        .map(|e| {
                            let c = context.entry(e.seq_id).or_insert(0);
                            let row = (e.seq_id, e.query_len, *c);
                            *c += e.query_len;
                            row
                        })
                        .collect(),
                );
            }
            Decision::Preempted { victim, .. } => {
                panic!("request {victim} was preempted; the context sums would be wrong")
            }
            Decision::Admitted { hit_tokens, .. } => assert_eq!(*hit_tokens, 0),
            _ => {}
        }
    }
    out
}

/// Plans whose every row is one decode token, of `w` sequences at `w`
/// different context lengths.
fn decode_plans_at(plans: &[Vec<(u64, u32, u32)>], w: usize) -> Vec<&Vec<(u64, u32, u32)>> {
    plans
        .iter()
        .filter(|p| {
            let contexts: BTreeSet<u32> = p.iter().map(|r| r.2).collect();
            p.len() == w && p.iter().all(|r| r.1 == 1) && contexts.len() == w
        })
        .collect()
}

/// The requests whose tokens or finish reason differ from their solo run.
fn differing(batched: &Got, alone: &Got) -> BTreeSet<u64> {
    assert_eq!(
        batched.keys().collect::<Vec<_>>(),
        alone.keys().collect::<Vec<_>>()
    );
    batched
        .iter()
        .filter(|(id, got)| alone[id] != **got)
        .map(|(id, _)| *id)
        .collect()
}

fn widths(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let alone = solo(&f);
    for (id, (tokens, reason)) in &alone {
        let max_new = SPEC.iter().find(|s| s.0 == *id).unwrap().2;
        assert!(!tokens.is_empty(), "request {id} generated nothing alone");
        assert!(tokens.len() <= max_new as usize);
        assert!(
            matches!(reason, FinishReason::Length | FinishReason::Stop),
            "request {id} ended alone by {reason:?}"
        );
    }
    for w in [1u32, 2, 4] {
        let mut d = open(&f, shape(w), Mode::Shadow);
        for r in requests() {
            d.submit(r).unwrap();
        }
        let got = finish(&mut d);
        let p = plans(&d);
        let widest = p.iter().map(Vec::len).max().unwrap();
        assert_eq!(widest, w as usize, "width {w}: widest plan {widest}");
        let full = decode_plans_at(&p, w as usize);
        if w == 1 {
            assert!(p.iter().all(|plan| plan.len() == 1));
        } else {
            assert!(
                full.len() >= 3,
                "width {w}: only {} plans of {w} decode rows at {w} context lengths",
                full.len()
            );
        }
        println!(
            "recurrent={recurrent} width={w}: plans={} full_decode_plans={} first={:?}",
            p.len(),
            full.len(),
            full.first()
        );
        assert_eq!(
            differing(&got, &alone),
            BTreeSet::new(),
            "recurrent={recurrent} width={w}: a request's tokens differ from its solo run"
        );
        let dir = Dir::new(&format!("batch-solo-{recurrent}-{w}"));
        let rec = d.finish(&dir.file("run")).unwrap();
        om_drive::verify_run(&rec.dir, rec.digest, &f.spec, None).unwrap();
    }
}

#[test]
fn dense_decode_rows_in_one_plan_equal_their_solo_runs_at_1_2_and_4() {
    widths(false);
}

#[test]
fn gated_delta_decode_rows_in_one_plan_equal_their_solo_runs_at_1_2_and_4() {
    widths(true);
}

/// The pages the decision log granted to `seq`, in grant order.
fn granted(d: &Driver, seq: u64) -> Vec<PageRef> {
    d.decision_log()
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Granted { seq: s, pages } if *s == seq => Some(pages.clone()),
            _ => None,
        })
        .flatten()
        .collect()
}

fn page(p: PageRef) -> PageId {
    PageId {
        index: p.index,
        generation: p.generation,
    }
}

/// The leak a batching bug makes, planted: once all four requests decode in
/// one plan, every page request 1 holds is overwritten with the page request
/// 4 holds at the same place in its context, as a row that read another
/// row's K/V would see it. The comparison with the solo runs must name request 1 and no
/// other request.
fn planted(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let alone = solo(&f);
    // Depth 1: the plant writes pages between steps, which a step in flight
    // (depth 2) holds pinned.
    let mut d = open_serial(&f, shape(4), Mode::Shadow);
    for r in requests() {
        d.submit(r).unwrap();
    }
    // Bounded by step calls, not by plans run: a step that plans nothing must
    // not spin here.
    let mut calls = 0;
    while decode_plans_at(&plans(&d), 4).is_empty() {
        assert!(
            calls < 40 && !d.core().is_idle(),
            "never four decode rows at four context lengths in one plan (calls={calls})"
        );
        d.step().unwrap();
        calls += 1;
    }
    let (victims, donors) = (granted(&d, 1), granted(&d, 4));
    assert!(victims.len() >= 2 && donors.len() >= victims.len());
    for (victim, donor) in victims.into_iter().zip(donors) {
        let bytes = d.engine_mut().read_page(page(donor)).unwrap();
        assert_ne!(d.engine_mut().read_page(page(victim)).unwrap(), bytes);
        d.engine_mut().write_page(page(victim), &bytes).unwrap();
    }
    let got = finish(&mut d);
    assert_eq!(
        differing(&got, &alone),
        BTreeSet::from([1]),
        "the planted page is blamed on its request alone"
    );
}

#[test]
fn a_page_leaked_between_rows_of_one_plan_is_caught_and_named_dense() {
    planted(false);
}

#[test]
fn a_page_leaked_between_rows_of_one_plan_is_caught_and_named_gated_delta() {
    planted(true);
}
