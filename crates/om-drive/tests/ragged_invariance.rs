//! Packet G-BATCH-C1 (ONE_MIND.md §3.4.1.2): the contract a generalized,
//! ragged batched step must keep, stated on the reference engine through the
//! scheduler and the driver, as Vosti's four variations (FRONTIER
//! LIT-A-DET-10): batch composition, chunked prefill, prefill against decode,
//! and prefix reuse.
//!
//! What `batch_solo.rs` already checks: decode rows (query length 1) of up to
//! four sequences in one plan give each request its solo tokens. What this
//! file adds is the rest of a ragged step, which the MLX executor does not run
//! in one pass today (`rt_mlx_model_executor.cpp`, `is_row`: query length 1,
//! no drafts, no embeds; every other sequence of a plan is its own pass):
//!
//! - *Mixed plans.* Prefill pieces of some requests in the same plan as
//!   decode rows of others. The log must show at least three such plans.
//! - *Chunked prefill and prefill against decode.* The same prompt computed
//!   whole (one 64-token piece), in pieces of 3 and 8, and one token a step
//!   (piece 1, so every prompt token is computed as a decode step is). Each
//!   request's tokens, and the bytes of every page its prompt fills, must be
//!   the same in every arrangement. Page bytes are the K/V itself, so this is
//!   the property token-level reuse from the typed DAG needs: a token's K/V
//!   does not depend on how its prompt was cut or what shared its step.
//! - *Prefix reuse.* A request whose first 16 tokens another request already
//!   computed starts from the cached pages and must give its cold tokens.
//!
//! Limits. The reference executor is the CPU stand-in of `om-engine-sys`
//! (its tokens are not a model's output), and it computes every row in a
//! fixed order, so this file states the contract and proves the scheduler
//! and driver keep it; it does not prove any GPU kernel keeps it. That proof
//! is the Mac's (`crates/om-server/tests/rows.rs`, extended by packet
//! G-BATCH-M5). Recurrent snapshots are not compared byte for byte here;
//! tokens and the attention layers' pages are.
//!
//! Provenance: written in this repository (2026-12-18, packet G-BATCH-C1).

mod common;
use common::*;
use om_drive::{Driver, Outcome};
use om_engine_sys::engine::PageId;
use om_ir::regulator::Mode;
use om_sched::abi::PageRef;
use om_sched::record::Decision;
use om_sched::types::{FinishReason, Request};
use std::collections::BTreeMap;

const PAGE_TOKENS: u32 = 4;

/// Prompt length and new tokens of each request. Different lengths so that
/// short prompts decode while long ones are still in prefill.
const SPEC: [(u64, u32, u32); 4] = [(1, 6, 14), (2, 13, 12), (3, 22, 16), (4, 35, 10)];

fn requests() -> Vec<Request> {
    SPEC.iter()
        .map(|&(id, len, max_new)| {
            let p = prompt(id as u32 + 90, len);
            if id % 2 == 1 {
                seeded(id, p, max_new, 5150 + id)
            } else {
                request(id, p, max_new)
            }
        })
        .collect()
}

fn shape(width: u32, budget: u32, chunk: u32, prefix_cache: bool) -> Shape {
    Shape {
        pages: 64,
        max_running: width,
        max_seqs_per_step: width,
        token_budget: budget,
        prefill_chunk: chunk,
        max_waiting: 64,
        prefix_cache,
    }
}

type Got = BTreeMap<u64, (Vec<u32>, FinishReason)>;
/// The bytes of each page a request's prompt fills, in context order.
type Pages = BTreeMap<u64, Vec<Vec<u8>>>;
/// Every plan as (sequence, query length) rows.
type Plans = Vec<Vec<(u64, u32)>>;

/// Every plan as (sequence, query length) rows.
fn plans(d: &Driver) -> Plans {
    d.decision_log()
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Planned { entries, .. } => {
                Some(entries.iter().map(|e| (e.seq_id, e.query_len)).collect())
            }
            Decision::Preempted { victim, .. } => {
                panic!("request {victim} was preempted; this file assumes no preemption")
            }
            _ => None,
        })
        .collect()
}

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

/// Tokens computed so far for each sequence: the sum of its query lengths.
fn computed(d: &Driver) -> BTreeMap<u64, u32> {
    let mut c = BTreeMap::new();
    for p in plans(d) {
        for (seq, q) in p {
            *c.entry(seq).or_insert(0) += q;
        }
    }
    c
}

/// Runs `reqs` at depth 1 (pages are read between steps), reading each
/// request's full prompt pages as soon as its whole prompt is computed and
/// before it can end and free them.
fn run(f: &Fixture, s: Shape, reqs: Vec<Request>) -> (Got, Pages, Plans) {
    let lens: BTreeMap<u64, u32> = reqs.iter().map(|r| (r.id, r.prompt.len() as u32)).collect();
    let mut d = open_serial(f, s, Mode::Shadow);
    for r in reqs {
        d.submit(r).unwrap();
    }
    let mut pages = Pages::new();
    let mut calls = 0u32;
    while !d.core().is_idle() {
        calls += 1;
        assert!(calls < 2_000, "the run did not end");
        let r = d.step().unwrap();
        d.check_conservation().unwrap();
        if let om_drive::StepKind::NoPlan(_) = r.kind {
            break;
        }
        for (seq, done) in computed(&d) {
            let len = lens[&seq];
            if done < len || pages.contains_key(&seq) {
                continue;
            }
            let full = (len / PAGE_TOKENS) as usize;
            let refs = granted(&d, seq);
            assert!(
                refs.len() >= full,
                "request {seq}: {} pages for {len} tokens",
                refs.len()
            );
            let bytes = refs[..full]
                .iter()
                .map(|p| {
                    d.engine_mut()
                        .read_page(PageId {
                            index: p.index,
                            generation: p.generation,
                        })
                        .unwrap()
                })
                .collect();
            pages.insert(seq, bytes);
        }
    }
    assert!(d.core().is_idle(), "the run stalled");
    let got = d
        .take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.reason)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect();
    let p = plans(&d);
    (got, pages, p)
}

/// Plans that hold a prefill piece (query length above 1) beside a decode row.
fn mixed(plans: &Plans) -> usize {
    plans
        .iter()
        .filter(|p| p.iter().any(|r| r.1 > 1) && p.iter().any(|r| r.1 == 1))
        .count()
}

fn arrangements(recurrent: bool) {
    let f = Fixture::new(recurrent);
    // (name, width, token budget, prefill piece). The first is the reference:
    // each request alone, its prompt whole.
    let arms: [(&str, u32, u32, u32); 5] = [
        ("alone-whole", 1, 64, 64),
        ("alone-token-by-token", 1, 64, 1),
        ("alone-pieces-of-3", 1, 64, 3),
        ("four-wide-pieces-of-3", 4, 12, 3),
        ("four-wide-pieces-of-8", 4, 16, 8),
    ];
    let mut reference: Option<(Got, Pages)> = None;
    for (name, width, budget, chunk) in arms {
        let (got, pages, plans) = if width == 1 {
            // One driver a request, so no plan ever holds two sequences.
            let (mut got, mut pages, mut all) = (Got::new(), Pages::new(), Vec::new());
            for r in requests() {
                let (g, p, pl) = run(&f, shape(1, budget, chunk, false), vec![r]);
                got.extend(g);
                pages.extend(p);
                all.extend(pl);
            }
            (got, pages, all)
        } else {
            let (g, p, pl) = run(&f, shape(width, budget, chunk, false), requests());
            (g, p, pl)
        };
        let widest = plans.iter().map(Vec::len).max().unwrap();
        assert_eq!(widest, width as usize, "{name}: widest plan {widest}");
        // On the recurrent fixture the scheduler cuts every piece at a page end
        // (a state is kept each page, `checkpoint_stride` 1), so its pieces are
        // never longer than a page whatever `prefill_chunk` says; the dense
        // fixture takes the piece it is given.
        if chunk == 1 && !recurrent {
            assert!(
                plans.iter().all(|p| p.iter().all(|r| r.1 == 1)),
                "{name}: a piece above 1 token"
            );
        }
        if width > 1 {
            let m = mixed(&plans);
            assert!(
                m >= 3,
                "{name}: only {m} plans hold a prefill piece beside a decode row"
            );
        }
        let longest = plans.iter().flatten().map(|r| r.1).max().unwrap();
        println!(
            "recurrent={recurrent} {name}: plans={} mixed={} longest_piece={longest}",
            plans.len(),
            mixed(&plans)
        );
        assert_eq!(
            pages.len(),
            SPEC.len(),
            "{name}: prompt pages not read for every request"
        );
        match &reference {
            None => reference = Some((got, pages)),
            Some((g0, p0)) => {
                for (id, want) in g0 {
                    assert_eq!(
                        &got[id], want,
                        "recurrent={recurrent} {name}: request {id}'s tokens"
                    );
                }
                for (id, want) in p0 {
                    let have = &pages[id];
                    assert_eq!(have.len(), want.len());
                    for (k, (a, b)) in have.iter().zip(want).enumerate() {
                        assert!(a == b, "recurrent={recurrent} {name}: request {id} prompt page {k} bytes differ");
                    }
                }
            }
        }
    }
}

#[test]
fn dense_tokens_and_prompt_kv_do_not_depend_on_pieces_or_neighbours() {
    arrangements(false);
}

#[test]
fn gated_delta_tokens_and_prompt_kv_do_not_depend_on_pieces_or_neighbours() {
    arrangements(true);
}

/// Prefix reuse: request 6 shares request 5's first 16 tokens (four pages).
/// Served after 5 with the prefix cache on, it starts from cached pages, and
/// its tokens equal its cold run.
fn prefix(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let shared = prompt(77, 16);
    let mut p6 = shared.clone();
    p6.extend(prompt(78, 9));
    let mut p5 = shared;
    p5.extend(prompt(79, 5));
    let cold = run(
        &f,
        shape(1, 64, 8, false),
        vec![seeded(6, p6.clone(), 12, 61)],
    )
    .0;
    let mut d = open_serial(&f, shape(2, 16, 8, true), Mode::Shadow);
    d.submit(seeded(5, p5, 8, 60)).unwrap();
    run_checked(&mut d).unwrap();
    d.submit(seeded(6, p6, 12, 61)).unwrap();
    run_checked(&mut d).unwrap();
    let hit = d
        .decision_log()
        .receipts()
        .iter()
        .find_map(|r| match &r.body().decision {
            Decision::Admitted {
                request,
                hit_tokens,
                ..
            } if *request == 6 => Some(*hit_tokens),
            _ => None,
        })
        .unwrap();
    assert!(
        hit >= PAGE_TOKENS,
        "recurrent={recurrent}: request 6 reused {hit} tokens"
    );
    let warm: Got = d
        .take_ended()
        .into_iter()
        .filter(|e| e.request == 6)
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.reason)),
            other => panic!("request 6 did not complete: {other:?}"),
        })
        .collect();
    println!("recurrent={recurrent} prefix: hit_tokens={hit}");
    assert_eq!(
        warm, cold,
        "recurrent={recurrent}: a warm start changed request 6's tokens"
    );
}

#[test]
fn dense_prefix_reuse_gives_cold_tokens() {
    prefix(false);
}

#[test]
fn gated_delta_prefix_reuse_gives_cold_tokens() {
    prefix(true);
}
