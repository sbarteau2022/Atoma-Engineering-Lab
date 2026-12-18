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
//!   whole, in pieces of 3 and 8, and one token a step (piece 1, so every
//!   prompt token is computed as a decode step is). Each request's tokens,
//!   the bytes of every full page its prompt fills, and on the recurrent
//!   fixture every recurrent state taken at the same token count, must be the
//!   same in every arrangement. Page bytes are the K/V itself, so this is the
//!   property token-level reuse from the typed DAG needs: a token's K/V does
//!   not depend on how its prompt was cut or what shared its step. Each alone
//!   arm must cut the prompts unlike the reference, and at least one wide arm
//!   must too, so no arm can silently repeat the reference's pieces. A
//!   recurrent model's piece is at most a page whatever `prefill_chunk` says
//!   (om-sched `eff_chunk`), so the alone arms also cut by the token budget.
//! - *Prefix reuse.* A request whose first 16 tokens another request already
//!   computed (cut in pieces of 8) starts from the cached pages; its tokens,
//!   own pages and states must equal its cold run (cut in pieces of 3), and
//!   the reused pages must hold the cold run's bytes.
//!
//! Limits. The reference executor is the CPU stand-in of `om-engine-sys`
//! (its tokens are not a model's output, and its K/V are a function of token
//! and position), and it computes every row in a fixed order, so this file
//! states the contract and proves the scheduler and driver keep it; it does
//! not prove any GPU kernel keeps it. That proof is the Mac's
//! (`crates/om-server/tests/rows.rs`, extended by packet G-BATCH-M5). The
//! partial last page of each prompt is checked only through tokens. Planted
//! faults caught (2026-12-18, each reverted): K scaled when a piece is longer
//! than one token, the recurrent update scaled by 1.001 or 3 when a piece is
//! longer than one token, K scaled by the piece length (caught by the prefix
//! test too).
//!
//! Provenance: written in this repository (2026-12-18, packet G-BATCH-C1).

mod common;
use common::*;
use om_drive::{Driver, Outcome};
use om_engine_sys::engine::{PageId, SnapshotId};
use om_ir::regulator::Mode;
use om_sched::abi::{PageRef, SnapRef};
use om_sched::record::{Decision, InputEvent};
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
/// The bytes of each full page a request's own steps filled with its prompt,
/// by page number in its context. Pages it took from the prefix cache are not
/// granted to it, so they are not here.
type Pages = BTreeMap<u64, BTreeMap<usize, Vec<u8>>>;
/// Each recurrent state a step handed back for a request, keyed by the number
/// of its tokens computed when it was taken.
type Snaps = BTreeMap<u64, BTreeMap<u32, Vec<u8>>>;
/// Every plan as (sequence, query length) rows.
type Plans = Vec<Vec<(u64, u32)>>;

/// What one run gives back.
struct Out {
    got: Got,
    pages: Pages,
    snaps: Snaps,
    plans: Plans,
    /// Prefix-cache hit of each admitted request, in tokens.
    hits: BTreeMap<u64, u32>,
}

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

/// Tokens computed so far for each sequence: the prefix-cache hit plus the
/// sum of its query lengths.
fn computed(d: &Driver) -> BTreeMap<u64, u32> {
    let mut c = hits(d);
    for p in plans(d) {
        for (seq, q) in p {
            *c.entry(seq).or_insert(0) += q;
        }
    }
    c
}

fn hits(d: &Driver) -> BTreeMap<u64, u32> {
    d.decision_log()
        .receipts()
        .iter()
        .filter_map(|r| match &r.body().decision {
            Decision::Admitted {
                request,
                hit_tokens,
                ..
            } => Some((*request, *hit_tokens)),
            _ => None,
        })
        .collect()
}

/// The recurrent states the last applied step handed back, by sequence.
fn last_snapshots(d: &Driver) -> Vec<(u64, SnapRef)> {
    d.input_log()
        .receipts()
        .iter()
        .rev()
        .find_map(|r| match &r.body().event {
            InputEvent::StepResult(sr) => Some(
                sr.seqs
                    .iter()
                    .filter(|s| s.snapshot_out != SnapRef::NONE)
                    .map(|s| (s.seq_id, s.snapshot_out))
                    .collect(),
            ),
            _ => None,
        })
        .unwrap_or_default()
}

/// Runs each batch of requests to idle in turn on one driver at depth 1
/// (pages and states are read between steps). Each request's full prompt
/// pages are read as soon as its whole prompt is computed, before it can end
/// and free them; every recurrent state a step hands back is read at once,
/// before its slot can be used again.
fn run(f: &Fixture, s: Shape, batches: Vec<Vec<Request>>) -> Out {
    let mut d = open_serial(f, s, Mode::Shadow);
    let mut lens = BTreeMap::new();
    let mut pages = Pages::new();
    let mut snaps = Snaps::new();
    for batch in batches {
        for r in batch {
            lens.insert(r.id, r.prompt.len() as u32);
            d.submit(r).unwrap();
        }
        let mut calls = 0u32;
        while !d.core().is_idle() {
            calls += 1;
            assert!(calls < 2_000, "the run did not end");
            let r = d.step().unwrap();
            d.check_conservation().unwrap();
            if let om_drive::StepKind::NoPlan(_) = r.kind {
                break;
            }
            let done = computed(&d);
            for (seq, snap) in last_snapshots(&d) {
                let bytes = d
                    .engine_mut()
                    .read_snapshot(SnapshotId {
                        index: snap.index,
                        generation: snap.generation,
                    })
                    .unwrap();
                snaps.entry(seq).or_default().insert(done[&seq], bytes);
            }
            for (&seq, &n) in &done {
                let len = lens[&seq];
                if n < len || pages.contains_key(&seq) {
                    continue;
                }
                let full = (len / PAGE_TOKENS) as usize;
                let first = (hits(&d).get(&seq).copied().unwrap_or(0) / PAGE_TOKENS) as usize;
                let refs = granted(&d, seq);
                assert!(
                    first + refs.len() >= full,
                    "request {seq}: {} pages after {first} cached for {len} tokens",
                    refs.len()
                );
                let bytes = refs[..full - first]
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        let b = d
                            .engine_mut()
                            .read_page(PageId {
                                index: p.index,
                                generation: p.generation,
                            })
                            .unwrap();
                        (first + i, b)
                    })
                    .collect();
                pages.insert(seq, bytes);
            }
        }
        assert!(d.core().is_idle(), "the run stalled");
    }
    let got = d
        .take_ended()
        .into_iter()
        .map(|e| match e.outcome {
            Outcome::Completed(c) => (e.request, (c.tokens, c.reason)),
            other => panic!("request {} did not complete: {other:?}", e.request),
        })
        .collect();
    Out {
        got,
        pages,
        snaps,
        plans: plans(&d),
        hits: hits(&d),
    }
}

/// Plans that hold a prefill piece (query length above 1) beside a decode row.
fn mixed(plans: &Plans) -> usize {
    plans
        .iter()
        .filter(|p| p.iter().any(|r| r.1 > 1) && p.iter().any(|r| r.1 == 1))
        .count()
}

/// Each request's pieces, in order: how its tokens were cut into steps.
fn cuts(plans: &Plans) -> BTreeMap<u64, Vec<u32>> {
    let mut c: BTreeMap<u64, Vec<u32>> = BTreeMap::new();
    for p in plans {
        for &(seq, q) in p {
            c.entry(seq).or_default().push(q);
        }
    }
    c
}

/// `have` must equal `want` byte for byte: tokens, prompt pages, and every
/// recurrent state both runs took at the same token count. On the recurrent
/// fixture at least one state a request must be compared.
fn same(what: &str, recurrent: bool, want: &Out, have: &Out, ids: &[u64]) {
    for id in ids {
        assert_eq!(have.got[id], want.got[id], "{what}: request {id}'s tokens");
        let (a, b) = (&have.pages[id], &want.pages[id]);
        assert!(!a.is_empty(), "{what}: no prompt page of request {id}");
        for (k, x) in a {
            assert!(
                b.get(k) == Some(x),
                "{what}: request {id} prompt page {k} bytes differ"
            );
        }
        let empty = BTreeMap::new();
        let (sa, sb) = (
            have.snaps.get(id).unwrap_or(&empty),
            want.snaps.get(id).unwrap_or(&empty),
        );
        let mut compared = 0;
        for (at, x) in sa {
            if let Some(y) = sb.get(at) {
                assert!(
                    x == y,
                    "{what}: request {id}'s recurrent state after {at} tokens differs"
                );
                compared += 1;
            }
        }
        if recurrent {
            assert!(
                compared > 0,
                "{what}: no recurrent state of request {id} compared"
            );
        }
    }
}

fn arrangements(recurrent: bool) {
    let f = Fixture::new(recurrent);
    // (name, width, token budget, prefill piece). The first is the reference:
    // each request alone, its prompt whole. A recurrent model's piece is at
    // most a page whatever `prefill_chunk` says (om-sched `eff_chunk`), so
    // the width-1 arms cut by the token budget too, which binds on both.
    let arms: [(&str, u32, u32, u32); 5] = [
        ("alone-whole", 1, 64, 64),
        ("alone-token-by-token", 1, 1, 1),
        ("alone-pieces-of-3", 1, 3, 3),
        ("four-wide-pieces-of-3", 4, 12, 3),
        ("four-wide-pieces-of-8", 4, 10, 8),
    ];
    let ids: Vec<u64> = SPEC.iter().map(|s| s.0).collect();
    let mut reference: Option<Out> = None;
    let mut cut_differs = 0;
    for (name, width, budget, chunk) in arms {
        let what = format!("recurrent={recurrent} {name}");
        let out = if width == 1 {
            // One driver a request, so no plan ever holds two sequences.
            let mut all = Out {
                got: Got::new(),
                pages: Pages::new(),
                snaps: Snaps::new(),
                plans: Vec::new(),
                hits: BTreeMap::new(),
            };
            for r in requests() {
                let o = run(&f, shape(1, budget, chunk, false), vec![vec![r]]);
                all.got.extend(o.got);
                all.pages.extend(o.pages);
                all.snaps.extend(o.snaps);
                all.plans.extend(o.plans);
            }
            all
        } else {
            run(&f, shape(width, budget, chunk, false), vec![requests()])
        };
        let widest = out.plans.iter().map(Vec::len).max().unwrap();
        assert_eq!(widest, width as usize, "{what}: widest plan {widest}");
        if chunk == 1 {
            assert!(
                out.plans.iter().all(|p| p.iter().all(|r| r.1 == 1)),
                "{what}: a piece above 1 token"
            );
        }
        if width > 1 {
            let m = mixed(&out.plans);
            assert!(
                m >= 3,
                "{what}: only {m} plans hold a prefill piece beside a decode row"
            );
        }
        let longest = out.plans.iter().flatten().map(|r| r.1).max().unwrap();
        let states: usize = out.snaps.values().map(BTreeMap::len).sum();
        println!(
            "{what}: plans={} mixed={} longest_piece={longest} states={states} cuts={:?}",
            out.plans.len(),
            mixed(&out.plans),
            cuts(&out.plans)
        );
        assert_eq!(out.pages.len(), SPEC.len(), "{what}: prompt pages not read");
        match &reference {
            None => reference = Some(out),
            Some(r0) => {
                let differs = cuts(&out.plans) != cuts(&r0.plans);
                // An alone arm only varies how prompts are cut, so its cuts
                // must differ from the reference's; a wide arm varies what
                // shares a step and may keep the reference's cuts.
                assert!(
                    differs || width > 1,
                    "{what}: cuts every request as the reference does"
                );
                cut_differs += usize::from(differs && width > 1);
                same(&what, recurrent, r0, &out, &ids);
            }
        }
    }
    assert!(
        cut_differs > 0,
        "recurrent={recurrent}: no wide arm cuts a prompt unlike the reference"
    );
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
/// Served after 5 with the prefix cache on, it starts from the cached pages,
/// and its tokens, prompt pages and recurrent states equal its cold run. The
/// cold run cuts the prompt in pieces of 3, the donor in pieces of 8, so a
/// reused page was computed under a different cut from the cold one.
fn prefix(recurrent: bool) {
    let f = Fixture::new(recurrent);
    let shared = prompt(77, 16);
    let mut p6 = shared.clone();
    p6.extend(prompt(78, 9));
    let mut p5 = shared;
    p5.extend(prompt(79, 5));
    let cold = run(
        &f,
        shape(1, 3, 3, false),
        vec![vec![seeded(6, p6.clone(), 12, 61)]],
    );
    let warm = run(
        &f,
        shape(2, 16, 8, true),
        vec![vec![seeded(5, p5, 8, 60)], vec![seeded(6, p6, 12, 61)]],
    );
    let hit = warm.hits[&6];
    println!(
        "recurrent={recurrent} prefix: hit_tokens={hit} cold cuts={:?} warm cuts={:?}",
        cuts(&cold.plans)[&6],
        cuts(&warm.plans)[&6]
    );
    assert_eq!(
        hit, 16,
        "recurrent={recurrent}: request 6 reused {hit} tokens"
    );
    // The shared 16 tokens were cut one way by the donor and another by the
    // cold run; otherwise the reused-page check below proves nothing about cuts.
    let first16 = |c: &[u32]| {
        let mut n = 0;
        c.iter()
            .take_while(|&&q| {
                let more = n < 16;
                n += q;
                more
            })
            .copied()
            .collect::<Vec<u32>>()
    };
    assert_ne!(
        first16(&cuts(&warm.plans)[&5]),
        first16(&cuts(&cold.plans)[&6]),
        "recurrent={recurrent}: the donor cut the shared prefix as the cold run did"
    );
    let what = format!("recurrent={recurrent} prefix");
    same(&what, recurrent, &cold, &warm, &[6]);
    // The four reused pages were computed by request 5, cut in pieces of 8:
    // they must hold the bytes request 6's cold run, cut in pieces of 3, wrote.
    for k in 0..(hit / PAGE_TOKENS) as usize {
        assert!(
            warm.pages[&5].contains_key(&k) && warm.pages[&5].get(&k) == cold.pages[&6].get(&k),
            "{what}: reused page {k} differs from the cold page"
        );
    }
}

#[test]
fn dense_prefix_reuse_gives_cold_tokens() {
    prefix(false);
}

#[test]
fn gated_delta_prefix_reuse_gives_cold_tokens() {
    prefix(true);
}
