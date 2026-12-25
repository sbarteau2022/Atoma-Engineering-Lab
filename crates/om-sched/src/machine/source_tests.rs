//! The source's `scheduler::tests`, ported.
//!
//! Provenance: the tests are the source's `scheduler::tests` in
//! `sandbox/scheduler/src/rt/scheduler.rs` at `e2ef7dc524` of
//! `sbarteau2022/Rust-TS-Tokio-Inference-Engine` (record IR-A-SCHED-01),
//! ported with the changes of form listed below.
//!
//! Each test names its source test and line (`sandbox/scheduler/src/rt/
//! scheduler.rs` at commit e2ef7dc524) and asserts what the source test
//! asserted, with these changes of form only: the core is driven through a
//! [`Session`], an engine answer is a typed [`StepResult`], and a test that
//! called a flag or a private method of the source calls this crate's
//! equivalent. The scripted engine is input data for a pure state machine,
//! not evidence about any engine.
//!
//! Two tests here are not the source's (packet SV-2, the checkpoint stride):
//! `a_recurrent_plan_without_a_checkpoint_stride_is_refused` and
//! `a_model_without_recurrent_layers_does_not_need_a_stride`.
//!
//! # Disposition of the 47 source tests
//!
//! Ported, 28, here: `b4_srpt_off_and_ties_keep_admission_order` (the
//! flag-off half), `b4_prefixhit_off_keeps_fcfs_order`,
//! `b4_prefixhit_requeue_cancel_front`,
//! `b4_prefixhit_requeue_preempt_twice_with_arrivals` (without the flag),
//! `submit_rejects_invalid_requests`,
//! `single_request_runs_to_length_and_returns_every_page`,
//! `stop_token_ends_early`, `decode_first_then_prefill_within_budget`,
//! `token_budget_and_seq_cap_hold`, `prefix_hit_reuses_cached_pages_and_skips_compute`,
//! `fully_cached_prompt_still_computes_one_token`, `different_salt_never_shares`,
//! the three `recurrent_*`, `eviction_frees_cached_blocks_for_new_admissions`,
//! `head_of_line_waits_for_pages`,
//! `lazy_assignment_preempts_and_matches_unpressured_greedy_and_seeded`,
//! `engine_error_finishes_only_that_request`, `mismatched_results_are_rejected`,
//! `replay_is_deterministic`, `persist_off_emits_nothing`,
//! `persist_emits_each_new_block_once_with_its_chain`,
//! `adopted_blocks_serve_prefix_hits_like_computed_ones`,
//! `adopt_block_refuses_bad_records`, `adopt_keeps_two_snapshots_free`,
//! `b4_velserve_budget_override_off_is_default`, `b4_chunk_default_is_page_sized`.
//!
//! Where a ported test changed, and why:
//!
//! - `token_budget_and_seq_cap_hold`: the source ran `max_running` 4 with
//!   `max_seqs_per_step` 2, a configuration the audit's F17 says must be
//!   refused. It runs with `max_running` 2; the original configuration is
//!   refused in `defect_tests::f17_configurations_the_source_accepted_are_refused`.
//! - `mismatched_results_are_rejected`: the source's message says the failed
//!   result "consumed the in-flight step" (stale text, audit F21); the
//!   assertion is the same and holds because the step is still in flight. The
//!   test then also applies the right result.
//! - `submit_rejects_invalid_requests`: `is_err` is strengthened to the typed
//!   refusal kind; the 200-token prompt is refused by the F2 pool bound.
//! - `b4_prefixhit_requeue_*`: the private `preempt` is called on the core,
//!   and `cancel_waiting` (a bool) became the typed cancel input.
//!
//! No ported test asserted a defect that was fixed, so none had its assertion
//! inverted: the source's defects (F2, F4, F5, F6, F7, ...) were not pinned by
//! any source test (audit F23: "driver error paths untested"). The inverted
//! forms, each failing on the source's behaviour, are new tests in
//! `defect_tests.rs`, named by finding.
//!
//! Dropped, 19, with the reason:
//!
//! - flag-dependent, the flag is not carried (audit F11): `b4_srpt_shorter_prefill_goes_first`,
//!   `b4_prefixhit_higher_hit_admitted_first`, `b4_superpage_receipt_api_checks_plan_id`,
//!   `b4_prefixhit_cache_lookups_amortized`,
//!   `b4_prefixhit_block_event_touches_only_affected_requests`,
//!   `b4_prefixhit_keys_match_lookup_with_evictions`,
//!   `b4_prefixhit_keys_match_lookup_recurrent_snapshots`,
//!   `b4_prefixhit_order_matches_uncached_on_mixed_trace`,
//!   `b4_velserve_budget_override_caps_step`, `b4_chunk_budget_sized_recurrent_aligned`;
//! - the weighted step budget, not carried: `weighted_step_budget_accounts_for_decode_prefill_and_context_depth`;
//! - simulation printouts that assert almost nothing (audit F23):
//!   `b4_candidate_differs_from_baseline`, `b4_replay_runs_and_prints`,
//!   `b4_replay_is_deterministic`;
//! - M6 session hazard and spill, not carried: `m6_open_session_tail_protected_while_tool_call_pending`,
//!   `m6_finished_session_tail_ages_out`, `m6_deterministic_and_leaf_first_under_pressure`
//!   (leaf-first is tested here by `lru_evicts_the_block_that_was_used_least_recently`
//!   and the eviction tests), `m6_flag_off_reproduces_h0_exactly`,
//!   `m6_spill_decision_wires_to_the_io_queue_at_eviction_not_creation`.
//!
//! The 5 tests of `determinism.rs` are ported in `crate::determinism`.

use super::support::*;
use super::*;
use std::collections::BTreeMap;

// source: scheduler::tests::b4_srpt_off_and_ties_keep_admission_order
// (scheduler.rs:2013), the "flag off: admission order" half. The tie half
// runs with the SRPT flag on and the flag is not carried.
#[test]
fn b4_srpt_off_and_ties_keep_admission_order() {
    let mut off = session(cfg(false, false));
    off.submit(req(1, (1..=20).collect(), 2)).unwrap();
    off.submit(req(2, vec![1, 2, 3], 2)).unwrap();
    let p = off.next_step().unwrap().unwrap();
    assert_eq!(p.seqs()[0].seq_id, 1, "flag off: admission order");
}

// source: scheduler::tests::b4_prefixhit_off_keeps_fcfs_order (scheduler.rs:2042)
#[test]
fn b4_prefixhit_off_keeps_fcfs_order() {
    let mut c = session(cfg(false, true));
    c.submit(req(1, (1..=12).collect(), 1)).unwrap();
    run(&mut c, scripted_answers);
    c.submit(req(2, (100..=111).collect(), 1)).unwrap();
    let mut shared: Vec<u32> = (1..=12).collect();
    shared.extend([50, 51]);
    c.submit(req(3, shared, 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seqs()[0].seq_id, 2, "flag off: FCFS");
}

// source: scheduler::tests::b4_prefixhit_requeue_cancel_front (scheduler.rs:2191).
// The source called `preempt(0)` and `cancel_waiting(1)` (a bool). Here the
// preemption is the core's private method and the cancel is the typed input;
// it returns the completion, which also carries the one token generated
// before the preemption.
#[test]
fn b4_prefixhit_requeue_cancel_front() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 4)).unwrap();
    step(&mut c);
    c.submit(req(2, vec![4, 5, 6], 4)).unwrap();
    c.core.preempt(0, 0).unwrap();
    assert_eq!(c.waiting_ids(), vec![1, 2]);
    let done = c.cancel(1).unwrap();
    assert_eq!(done.len(), 1, "requeued request at the front is cancelled");
    assert_eq!(done[0].reason, FinishReason::Cancelled);
    assert_eq!(
        done[0].tokens.len(),
        1,
        "the token generated before the preemption"
    );
    assert_eq!(c.waiting_ids(), vec![2]);
    assert!(c.core.requeued.is_empty());
    assert_eq!(
        c.cancel(1).unwrap_err().kind,
        RefusalKind::UnknownRequest,
        "second cancel finds nothing"
    );
    c.check_conservation().unwrap();
}

// source: scheduler::tests::b4_prefixhit_requeue_preempt_twice_with_arrivals
// (scheduler.rs:2207), without the hit-order flag and its reorder call: the
// assertion that requeued requests stay in front and arrivals go after them
// holds under plain FCFS.
#[test]
fn b4_prefixhit_requeue_preempt_twice_with_arrivals() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 4)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 4)).unwrap();
    step(&mut c);
    c.core.preempt(0, 0).unwrap(); // id 1
    c.core.preempt(0, 0).unwrap(); // id 2, now in front of 1
    assert_eq!(
        c.waiting_ids(),
        vec![2, 1],
        "later preemption goes in front"
    );
    assert_eq!(c.core.requeued.len(), 2);
    c.submit(req(3, vec![7, 8, 9], 4)).unwrap();
    assert_eq!(
        c.waiting_ids(),
        vec![2, 1, 3],
        "requeued stay in front, arrivals after"
    );
    c.cancel(3).unwrap();
    c.submit(req(3, vec![7, 8, 9], 4)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(
        p.seqs()[0].seq_id,
        2,
        "front requeued request admitted first"
    );
    assert!(c.waiting_ids().is_empty(), "all three admitted in one pass");
    assert!(
        c.core.requeued.is_empty(),
        "admission removes every requeued id"
    );
}

// source: scheduler::tests::submit_rejects_invalid_requests (scheduler.rs:2231).
// Every assertion is kept; the 200-token prompt is now refused by name
// (finding F2's bound, which also covers it), and the source's `is_err` is
// strengthened to the typed kind.
#[test]
fn submit_rejects_invalid_requests() {
    let mut c = session(cfg(false, false));
    assert_eq!(
        c.submit(req(1, vec![], 4)).unwrap_err().kind,
        RefusalKind::EmptyPrompt
    );
    assert_eq!(
        c.submit(req(1, vec![1], 0)).unwrap_err().kind,
        RefusalKind::ZeroMaxNew
    );
    assert_eq!(
        c.submit(req(1, vec![512], 4)).unwrap_err().kind,
        RefusalKind::TokenOutOfVocab
    );
    assert_eq!(
        c.submit(req(1, vec![1; 200], 1)).unwrap_err().kind,
        RefusalKind::ExceedsPool,
        "needs 50 pages, pool has 32"
    );
    let mut r = req(1, vec![1], 1);
    r.sampling = RequestSampling::Seeded {
        seed: 1,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
    };
    assert_eq!(c.submit(r).unwrap_err().kind, RefusalKind::BadSampling);
    c.submit(req(1, vec![1, 2], 2)).unwrap();
    assert_eq!(
        c.submit(req(1, vec![3], 2)).unwrap_err().kind,
        RefusalKind::DuplicateId,
        "duplicate id"
    );
}

// source: scheduler::tests::single_request_runs_to_length_and_returns_every_page (scheduler.rs:2245)
#[test]
fn single_request_runs_to_length_and_returns_every_page() {
    let mut c = session(cfg(false, false));
    c.submit(req(7, (1..=10).collect(), 5)).unwrap();
    let (done, digests) = run(&mut c, scripted_answers);
    assert_eq!(done.len(), 1);
    assert_eq!(done[0].reason, FinishReason::Length);
    assert_eq!(done[0].tokens.len(), 5);
    // prefill 10 tokens in chunks of 6 -> 2 steps, then 4 decode steps.
    assert_eq!(digests.len(), 6);
    assert_eq!(done[0].steps, 6);
    assert_eq!(c.free_page_count(), 32);
    assert_eq!(c.stats().prefill_tokens, 10);
    assert_eq!(c.stats().decode_tokens, 4);
}

// source: scheduler::tests::stop_token_ends_early (scheduler.rs:2261)
#[test]
fn stop_token_ends_early() {
    let mut c = session(cfg(false, false));
    let mut r = req(3, vec![5, 6, 7], 50);
    let first = scripted_answers(&{
        let mut probe = session(cfg(false, false));
        probe.submit(req(3, vec![5, 6, 7], 50)).unwrap();
        probe.next_step().unwrap().unwrap()
    })[0]
        .2[0];
    r.stop_tokens = vec![first];
    c.submit(r).unwrap();
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done[0].reason, FinishReason::Stop);
    assert_eq!(done[0].tokens, vec![first]);
}

// source: scheduler::tests::decode_first_then_prefill_within_budget (scheduler.rs:2278)
#[test]
fn decode_first_then_prefill_within_budget() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2], 8)).unwrap();
    step(&mut c);
    c.submit(req(2, (1..=30).collect(), 2)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let rows = p.seqs();
    assert_eq!(rows[0].seq_id, 1, "decoding sequence first");
    assert_eq!(rows[0].query_len, 1);
    assert_eq!(rows[1].seq_id, 2);
    assert_eq!(rows[1].query_len, 6, "prefill_chunk caps the chunk");
    assert!(p.tokens().len() as u32 <= 16);
}

// source: scheduler::tests::token_budget_and_seq_cap_hold (scheduler.rs:2295)
#[test]
fn token_budget_and_seq_cap_hold() {
    let mut k = cfg(false, false);
    k.token_budget = 5;
    k.max_seqs_per_step = 2;
    k.max_running = 2; // the source allowed 4 running with 2 per step; see F17
    let mut c = session(k);
    for id in 1..=4 {
        c.submit(req(id, (1..=9).collect(), 1)).unwrap();
    }
    while let Some(p) = c.next_step().unwrap() {
        assert!(p.tokens().len() <= 5);
        assert!(p.seqs().len() <= 2);
        let a = scripted_answers(&p);
        c.complete_step(result_of(&p, &a)).unwrap();
    }
    assert!(c.is_idle());
}

// source: scheduler::tests::prefix_hit_reuses_cached_pages_and_skips_compute (scheduler.rs:2313)
#[test]
fn prefix_hit_reuses_cached_pages_and_skips_compute() {
    let mut c = session(cfg(false, true));
    let prompt: Vec<u32> = (1..=11).collect(); // 2 full blocks + 3
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    let (a, _) = run(&mut c, scripted_answers);
    let mut b = prompt.clone();
    b.extend([400, 401]);
    c.submit(req(2, b, 2)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seqs()[0].context_len, 8, "two cached blocks reused");
    assert_eq!(p.seqs()[0].query_len, 5);
    let r = scripted_answers(&p);
    c.complete_step(result_of(&p, &r)).unwrap();
    let (rest, _) = run(&mut c, scripted_answers);
    assert_eq!(rest[0].prefix_hit_tokens, 8);
    assert_eq!(a[0].prefix_hit_tokens, 0);
    assert_eq!(c.stats().prefix_hit_tokens, 8);
}

// source: scheduler::tests::fully_cached_prompt_still_computes_one_token (scheduler.rs:2333)
#[test]
fn fully_cached_prompt_still_computes_one_token() {
    let mut c = session(cfg(false, true));
    let prompt: Vec<u32> = (1..=8).collect(); // exactly 2 blocks
    c.submit(req(1, prompt.clone(), 3)).unwrap();
    run(&mut c, scripted_answers);
    c.submit(req(2, prompt, 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(
        p.seqs()[0].context_len,
        4,
        "hit capped to leave the last block's tokens"
    );
    assert_eq!(p.seqs()[0].query_len, 4);
}

// source: scheduler::tests::different_salt_never_shares (scheduler.rs:2345)
#[test]
fn different_salt_never_shares() {
    let mut c = session(cfg(false, true));
    let prompt: Vec<u32> = (1..=9).collect();
    c.submit(req(1, prompt.clone(), 1)).unwrap();
    run(&mut c, scripted_answers);
    let mut r = req(2, prompt, 1);
    r.cache_salt = b"other-model".to_vec();
    c.submit(r).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seqs()[0].context_len, 0);
}

#[test]
fn a_recurrent_plan_without_a_checkpoint_stride_is_refused() {
    let mut k = cfg(true, true);
    k.checkpoint_stride = None;
    let (pages, snaps) = pool(&k);
    let opened = Session::open(k, pages, snaps, Box::new(crate::policy::FcfsLazyLru));
    let err = match opened {
        Err(e) => e,
        Ok(_) => panic!("a recurrent plan without a stride was accepted"),
    };
    assert!(
        err.to_string().contains("checkpoint stride is absent"),
        "{err}"
    );
}

#[test]
fn a_model_without_recurrent_layers_does_not_need_a_stride() {
    let mut k = cfg(false, true);
    k.checkpoint_stride = None;
    let _ = session(k);
}

// source: scheduler::tests::recurrent_align_mode_chunks_on_boundaries_and_resumes_from_snapshot (scheduler.rs:2358)
#[test]
fn recurrent_align_mode_chunks_on_boundaries_and_resumes_from_snapshot() {
    let mut k = cfg(true, true);
    k.prefill_chunk = 6;
    let mut c = session(k);
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    let mut ends = Vec::new();
    while let Some(p) = c.next_step().unwrap() {
        let s = p.seqs()[0];
        ends.push(s.context_len + s.query_len);
        let r = scripted_answers(&p);
        c.complete_step(result_of(&p, &r)).unwrap();
        c.check_conservation().unwrap();
    }
    // M1b: every chunk that crosses a page boundary is trimmed to it, so the
    // final 5-token tail (8..13) becomes 4 + 1 and its boundary (12) is
    // cached; then the 1-token tail (13) finishes the prompt; then decode (14).
    assert_eq!(ends, vec![4, 8, 12, 13, 14]);
    assert_eq!(
        c.cached_snapshot_count(),
        3,
        "states at positions 4, 8 and 12"
    );
    let mut b = prompt.clone();
    b.push(99);
    c.submit(req(2, b, 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let s = p.seqs()[0];
    // M1b caches a boundary snapshot at 12, so a hybrid model resumes at 12
    // rather than 8.
    assert_eq!(s.context_len, 12);
    assert_ne!(s.snapshot_in.generation, 0, "from a cached snapshot");
    assert_ne!(s.snapshot_out, s.snapshot_in);
}

// source: scheduler::tests::recurrent_resume_uses_the_state_written_at_that_exact_position (scheduler.rs:2390)
#[test]
fn recurrent_resume_uses_the_state_written_at_that_exact_position() {
    let mut c = session(cfg(true, true));
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    // position at the end of each step -> snapshot that step wrote
    let mut written: BTreeMap<u32, SnapRef> = BTreeMap::new();
    while let Some(p) = c.next_step().unwrap() {
        let s = p.seqs()[0];
        written.insert(s.context_len + s.query_len, s.snapshot_out);
        let r = scripted_answers(&p);
        c.complete_step(result_of(&p, &r)).unwrap();
    }
    let mut b = prompt.clone();
    b.push(99);
    c.submit(req(2, b, 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let s = p.seqs()[0];
    assert_eq!(s.context_len, 12);
    assert_eq!(
        s.snapshot_in, written[&12],
        "must resume from the state written after exactly 12 tokens"
    );
    assert_ne!(s.snapshot_in, written[&8]);
}

// source: scheduler::tests::recurrent_hit_without_snapshot_is_not_used (scheduler.rs:2413).
// The source ran this on a 2-snapshot pool; that is still a legal pool for a
// recurrent model (finding F17 requires at least 2).
#[test]
fn recurrent_hit_without_snapshot_is_not_used() {
    let mut k = cfg(true, true);
    k.snapshot_count = 2; // no spare snapshot to cache boundary states
    let mut c = session(k);
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 1)).unwrap();
    run(&mut c, scripted_answers);
    assert_eq!(c.cached_snapshot_count(), 0);
    c.submit(req(2, prompt, 1)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(
        p.seqs()[0].context_len,
        0,
        "cached KV without state cannot resume a hybrid model"
    );
}

// source: scheduler::tests::eviction_frees_cached_blocks_for_new_admissions (scheduler.rs:2427)
#[test]
fn eviction_frees_cached_blocks_for_new_admissions() {
    let mut k = cfg(false, true);
    k.page_count = 6;
    let mut c = session(k);
    c.submit(req(1, (1..=17).collect(), 1)).unwrap(); // 17 positions -> 5 pages, 4 cached
    run(&mut c, scripted_answers);
    assert_eq!(c.free_page_count(), 2);
    assert_eq!(c.reclaimable_pages(), 6);
    c.submit(req(2, (100..=120).collect(), 1)).unwrap(); // 21 positions -> 6 pages
    let (done, _) = run(&mut c, scripted_answers);
    assert_eq!(done.len(), 1);
    assert_eq!(c.stats().evicted_pages, 4);
    assert_eq!(
        c.stats().host_placements_dropped,
        4,
        "LRU asked for host tier; v1 drops"
    );
}

// source: scheduler::tests::head_of_line_waits_for_pages (scheduler.rs:2443).
// Under finding F2's bound the 12-token prompt with one new token needs 3
// pages of a 3-page pool, so the request is still accepted.
#[test]
fn head_of_line_waits_for_pages() {
    let mut k = cfg(false, false);
    k.page_count = 3;
    let mut c = session(k);
    c.submit(req(1, (1..=12).collect(), 1)).unwrap(); // first chunk (6 tokens) needs 2 of 3 pages
    c.submit(req(2, (1..=8).collect(), 1)).unwrap(); // first chunk needs 2 pages: must wait FCFS
    c.submit(req(3, vec![1], 1)).unwrap(); // needs 1 page (would fit), but FCFS
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seq_ids(), vec![1]);
    let a = scripted_answers(&p);
    let mut done = c.complete_step(result_of(&p, &a)).unwrap();
    let (more, _) = run(&mut c, scripted_answers);
    done.extend(more);
    let order: Vec<u64> = done.iter().map(|d| d.id).collect();
    assert_eq!(order[0], 1);
    assert_eq!(done.len(), 3);
}

// source: scheduler::tests::lazy_assignment_preempts_and_matches_unpressured_greedy_and_seeded (scheduler.rs:2465)
#[test]
fn lazy_assignment_preempts_and_matches_unpressured_greedy_and_seeded() {
    let workload = || {
        let mk = |id: u64, base: u32, sampling: RequestSampling| Request {
            id,
            prompt: (base..base + 10).collect(),
            max_new_tokens: 10,
            sampling,
            stop_tokens: vec![],
            cache_salt: b"t6".to_vec(),
            deadline: None,
            lane: crate::types::Lane::interactive(),
        };
        vec![
            mk(1, 1, RequestSampling::Greedy),
            mk(
                2,
                20,
                RequestSampling::Seeded {
                    seed: 99,
                    temperature: 0.8,
                    top_p: 0.9,
                    top_k: 20,
                },
            ),
            mk(
                3,
                40,
                RequestSampling::Seeded {
                    seed: 77,
                    temperature: 0.7,
                    top_p: 0.95,
                    top_k: 10,
                },
            ),
        ]
    };
    let mut k_big = cfg(false, false);
    k_big.page_count = 64;
    let mut c_big = session(k_big);
    for r in workload() {
        c_big.submit(r).unwrap();
    }
    let (mut want, _) = run(&mut c_big, scripted_answers);
    want.sort_by_key(|c| c.id);

    let mut k_small = cfg(false, false);
    k_small.page_count = 8;
    let mut c_small = session(k_small);
    for r in workload() {
        c_small.submit(r).unwrap();
    }
    let (mut got, _) = run(&mut c_small, scripted_answers);
    got.sort_by_key(|c| c.id);
    assert!(
        c_small.stats().preemptions > 0,
        "small pool must force recompute preemption"
    );
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(&want) {
        assert_eq!(g.id, w.id);
        assert_eq!(
            g.tokens, w.tokens,
            "request {} diverged under preemption",
            g.id
        );
    }
}

// source: scheduler::tests::engine_error_finishes_only_that_request (scheduler.rs:2520)
#[test]
fn engine_error_finishes_only_that_request() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1, 2, 3], 3)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 3)).unwrap();
    let (done, _) = run(&mut c, |p: &StepPlan| {
        let mut r = scripted_answers(p);
        for x in &mut r {
            if x.0 == 2 {
                x.1 = crate::abi::RT_UNSUPPORTED;
            }
        }
        r
    });
    let two = done.iter().find(|d| d.id == 2).unwrap();
    assert_eq!(two.reason, FinishReason::Engine(crate::abi::RT_UNSUPPORTED));
    let one = done.iter().find(|d| d.id == 1).unwrap();
    assert_eq!(one.reason, FinishReason::Length);
    assert_eq!(c.free_page_count(), 32);
}

// source: scheduler::tests::mismatched_results_are_rejected (scheduler.rs:2541).
// The three source assertions are kept (a wrong plan id and an empty result
// set are errors, and `next_step` then returns None). The reason for the last
// one is the opposite of the source's: the source's message says the failed
// result "consumed the in-flight step"; here the step is still in flight, so
// no new plan is made, and the correct result is then accepted (findings
// F4/F7; the inverted form is `f4_*` in defect_tests.rs).
#[test]
fn mismatched_results_are_rejected() {
    let mut c = session(cfg(false, false));
    c.submit(req(1, vec![1], 2)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let ok = result_of(&p, &scripted_answers(&p));
    let wrong_id = StepResult::from_answers(p.plan_id() + 1, &scripted_answers(&p));
    assert!(c.complete_step(wrong_id).is_err());
    assert!(c
        .complete_step(StepResult::from_answers(p.plan_id(), &[]))
        .is_err());
    assert!(
        c.next_step().unwrap().is_none(),
        "the step is still in flight: no second plan"
    );
    assert!(
        c.complete_step(ok).is_ok(),
        "the right result still applies"
    );
}

// source: scheduler::tests::replay_is_deterministic (scheduler.rs:2551)
#[test]
fn replay_is_deterministic() {
    let work = |c: &mut Session| {
        for id in 1..=6u64 {
            let mut p: Vec<u32> = (1..=9).collect();
            p.push(id as u32 * 10);
            let mut r = req(id, p, 3 + id as u32);
            if id % 2 == 0 {
                r.sampling = RequestSampling::Seeded {
                    seed: 42,
                    temperature: 0.8,
                    top_p: 0.9,
                    top_k: 20,
                };
            }
            c.submit(r).unwrap();
        }
    };
    let mut k = cfg(true, true);
    k.snapshot_count = 16; // spare snapshots so boundary states get cached
    let mut a = session(k.clone());
    work(&mut a);
    let (da, pa) = run(&mut a, scripted_answers);
    let mut b = session(k);
    work(&mut b);
    let (db, pb) = run(&mut b, scripted_answers);
    assert_eq!(pa, pb, "identical plan sequence");
    assert_eq!(da, db, "identical completions");
    assert!(
        a.stats().prefix_hit_tokens > 0,
        "later requests reuse the shared 8-token prefix"
    );
}

// source: scheduler::tests::persist_off_emits_nothing (scheduler.rs:2577)
#[test]
fn persist_off_emits_nothing() {
    let mut c = session(cfg(true, true));
    c.submit(req(1, (1..=13).collect(), 2)).unwrap();
    run(&mut c, scripted_answers);
    assert!(c.take_io().is_empty());
}

// source: scheduler::tests::persist_emits_each_new_block_once_with_its_chain (scheduler.rs:2585)
#[test]
fn persist_emits_each_new_block_once_with_its_chain() {
    let mut k = cfg(true, true);
    k.persist = true;
    let mut c = session(k);
    let prompt: Vec<u32> = (1..=13).collect();
    c.submit(req(1, prompt.clone(), 2)).unwrap();
    // Drain after every step, as the driver does.
    let mut io = Vec::new();
    while let Some(plan) = c.next_step().unwrap() {
        let r = scripted_answers(&plan);
        c.complete_step(result_of(&plan, &r)).unwrap();
        io.extend(c.take_io());
    }
    let blocks: Vec<_> = io
        .iter()
        .filter_map(|a| match a {
            IoAction::PersistBlock {
                hash,
                parent,
                block_index,
                tokens,
                salt,
                ..
            } => Some((*hash, *parent, *block_index, tokens.clone(), salt.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(
        blocks.len(),
        3,
        "13 prompt + 1 fed-back token -> 3 full blocks"
    );
    let mut parent = None;
    for (i, (h, p, bi, toks, salt)) in blocks.iter().enumerate() {
        assert_eq!(*bi, i as u32);
        assert_eq!(*p, parent);
        assert_eq!(*h, BlockManager::chain_hash(p.as_ref(), toks, salt));
        parent = Some(*h);
    }
    assert_eq!(blocks[0].3, vec![1, 2, 3, 4]);
    let states = io
        .iter()
        .filter(|a| matches!(a, IoAction::PersistSnapshot { .. }))
        .count();
    assert_eq!(
        states as u64,
        c.stats().cached_snapshots,
        "one state record per cached boundary state"
    );
    assert!(states > 0);

    // A second identical request hits the cache and persists nothing new.
    c.submit(req(2, prompt, 2)).unwrap();
    run(&mut c, scripted_answers);
    assert!(c.take_io().iter().all(|a| !matches!(
        a,
        IoAction::PersistBlock {
            block_index: 0..=2,
            ..
        }
    )));
}

// source: scheduler::tests::adopted_blocks_serve_prefix_hits_like_computed_ones (scheduler.rs:2626)
#[test]
fn adopted_blocks_serve_prefix_hits_like_computed_ones() {
    // Reference run: compute, then a second request hits the cache.
    let mut k = cfg(false, true);
    k.persist = true;
    let prompt: Vec<u32> = (1..=13).collect();
    let mut a = session(k.clone());
    a.submit(req(1, prompt.clone(), 2)).unwrap();
    run(&mut a, scripted_answers);
    let records: Vec<_> = a
        .take_io()
        .into_iter()
        .filter_map(|x| match x {
            IoAction::PersistBlock {
                parent,
                tokens,
                salt,
                ..
            } => Some((parent, tokens, salt)),
            _ => None,
        })
        .collect();
    a.submit(req(2, prompt.clone(), 3)).unwrap();
    let (da, _) = run(&mut a, scripted_answers);

    // "Restart": a fresh core adopts the persisted blocks, then serves request 2.
    let mut b = session(k);
    for (parent, tokens, salt) in &records {
        b.adopt_block(*parent, tokens, salt, false).unwrap();
    }
    b.check_conservation().unwrap();
    assert_eq!(b.stats().adopted_blocks, 3);
    b.submit(req(2, prompt, 3)).unwrap();
    let (db, _) = run(&mut b, scripted_answers);
    assert_eq!(da, db, "same completion and prefix hit after restart");
    assert_eq!(db[0].prefix_hit_tokens, 12);
}

// source: scheduler::tests::adopt_block_refuses_bad_records (scheduler.rs:2659)
#[test]
fn adopt_block_refuses_bad_records() {
    let mut c = session(cfg(true, true));
    let toks = [1u32, 2, 3, 4];
    assert_eq!(
        c.adopt_block(Some([9u8; 32]), &toks, b"test", true)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptParentMissing,
        "unknown parent"
    );
    assert_eq!(
        c.adopt_block(None, &toks[..3], b"test", true)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptBlockSize,
        "partial block"
    );
    assert_eq!(
        c.adopt_block(None, &[1, 2, 3, 512], b"test", true)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptTokenOutOfVocab,
        "token >= vocab"
    );
    let (h, _, s) = c.adopt_block(None, &toks, b"test", true).unwrap();
    assert!(s.is_some(), "recurrent block carries a state slot");
    assert_eq!(
        c.adopt_block(None, &toks, b"test", true).unwrap_err().kind,
        RefusalKind::AdoptDuplicate,
        "duplicate"
    );
    let (_, _, s2) = c
        .adopt_block(Some(h), &[5, 6, 7, 8], b"test", false)
        .unwrap();
    assert!(s2.is_none());
    c.check_conservation().unwrap();
    let mut off = session(cfg(false, false));
    assert_eq!(
        off.adopt_block(None, &toks, b"test", false)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptCacheOff,
        "prefix cache off"
    );
    let mut busy = session(cfg(false, true));
    busy.submit(req(1, vec![1, 2], 1)).unwrap();
    assert_eq!(
        busy.adopt_block(None, &toks, b"test", false)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptNotIdle,
        "not idle"
    );
}

// source: scheduler::tests::adopt_keeps_two_snapshots_free (scheduler.rs:2679)
#[test]
fn adopt_keeps_two_snapshots_free() {
    let mut k = cfg(true, true);
    k.snapshot_count = 4;
    let mut c = session(k);
    let (h0, _, s0) = c.adopt_block(None, &[1, 2, 3, 4], b"x", true).unwrap();
    let (_, _, s1) = c.adopt_block(Some(h0), &[5, 6, 7, 8], b"x", true).unwrap();
    assert!(s0.is_some() && s1.is_some());
    assert_eq!(
        c.adopt_block(None, &[9, 9, 9, 9], b"x", true)
            .unwrap_err()
            .kind,
        RefusalKind::AdoptNoRoom,
        "would leave < 2 free"
    );
    c.check_conservation().unwrap();
}

fn chunk_trace(c: &mut Session) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    while let Some(p) = c.next_step().unwrap() {
        let s = p.seqs()[0];
        out.push((s.context_len, s.query_len));
        let r = scripted_answers(&p);
        c.complete_step(result_of(&p, &r)).unwrap();
        c.check_conservation().unwrap();
    }
    out
}

// source: scheduler::tests::b4_velserve_budget_override_off_is_default (scheduler.rs:2944).
// The override itself is a B4 flag and is not carried; this is its default half.
#[test]
fn b4_velserve_budget_override_off_is_default() {
    let mut k = cfg(false, false);
    k.prefill_chunk = 6;
    let mut c = session(k);
    c.submit(req(1, (1..=13).collect(), 2)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert_eq!(p.seqs()[0].query_len, 6, "no override: configured chunk");
}

// source: scheduler::tests::b4_chunk_default_is_page_sized (scheduler.rs:2962)
#[test]
fn b4_chunk_default_is_page_sized() {
    let mut c = session(cfg(true, false));
    c.submit(req(1, (1..=13).collect(), 2)).unwrap();
    assert_eq!(
        chunk_trace(&mut c),
        vec![(0, 4), (4, 4), (8, 4), (12, 1), (13, 1)]
    );
}
