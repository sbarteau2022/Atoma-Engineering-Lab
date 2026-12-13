// Intake IR-A-SCHED-01, stage I3/I4: audit probes. Ours, not source.
// Each probe drives the UNCHANGED scheduler (and, where it says so, the unchanged
// C++ reference engine) through its public API and prints one line "PROBE Pn ..."
// with what it measured. An assertion states the behaviour found in the source at
// e2ef7dc524; if the source is ever fixed the assertion fails and says so.
// Run: cd sandbox/scheduler/harness && cargo test --test audit_probes -- --nocapture --test-threads=1

use sandbox_scheduler_harness::rt::abi;
use sandbox_scheduler_harness::rt::determinism::{derive_seed, Mode};
use sandbox_scheduler_harness::rt::discover::{reference_test_model, ModelDesc};
use sandbox_scheduler_harness::rt::engine::{Engine, ExecutorKind, PoolConfig};
use sandbox_scheduler_harness::rt::pages;
use sandbox_scheduler_harness::rt::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use sandbox_scheduler_harness::rt::policy::LruPolicy;
use sandbox_scheduler_harness::rt::scheduler::driver::spawn;
use sandbox_scheduler_harness::rt::scheduler::{
    Request, RequestSampling, SchedulerConfig, SchedulerCore, SeqResult,
};
use std::sync::Arc;
use std::time::Duration;

fn attention_only() -> ModelDesc {
    let mut m = reference_test_model();
    m.layers[2] = m.layers[0];
    m.recurrent_state_bytes = 0;
    m
}

fn pool(page_count: u32) -> PoolConfig {
    PoolConfig { page_tokens: 4, page_count, host_page_count: 0, snapshot_count: 16, max_in_flight: 2, executor: ExecutorKind::Reference }
}

fn cfg(model: &ModelDesc, page_count: u32) -> SchedulerConfig {
    SchedulerConfig {
        page_tokens: 4,
        page_count,
        snapshot_count: 16,
        vocab_size: model.vocab_size,
        has_recurrent: model.has_recurrent(),
        mode: Mode::Deterministic,
        max_running: 4,
        max_seqs_per_step: 8,
        token_budget: 24,
        prefill_chunk: 6,
        prefix_cache: true,
    }
}

fn req(id: u64, prompt: Vec<u32>, max_new: u32, seeded: bool) -> Request {
    Request {
        id,
        prompt,
        max_new_tokens: max_new,
        sampling: if seeded {
            RequestSampling::Seeded { seed: 7, temperature: 0.9, top_p: 0.95, top_k: 40 }
        } else {
            RequestSampling::Greedy
        },
        stop_tokens: vec![],
        cache_salt: b"probe".to_vec(),
    }
}

fn core(model: &ModelDesc, page_count: u32) -> SchedulerCore {
    let pages = (0..page_count).map(|i| abi::rt_page_ref { index: i, generation: 1 }).collect();
    let snaps = (0..16).map(|i| abi::rt_snapshot_ref { index: i, generation: 1 }).collect();
    SchedulerCore::new(cfg(model, page_count), pages, snaps, Box::new(LruPolicy::new())).unwrap()
}

fn ok_results(plan: &StepPlan) -> Vec<SeqResult> {
    plan.seqs().iter().map(|s| SeqResult { seq_id: s.seq_id, tokens: vec![(s.seq_id as u32 * 7 + s.context_len) % 500 + 1], status: abi::RT_OK }).collect()
}

/// P1 (core). A request whose prompt fits the pool but whose generation does not makes
/// next_step return Err for the whole core: no per-request outcome exists for this case.
#[test]
fn p1_pool_exhaustion_during_generation_is_a_core_error() {
    let m = attention_only();
    let mut c = core(&m, 4); // 4 pages x 4 tokens = 16 token positions
    c.submit(req(1, (1..=8).collect(), 100, false)).expect("prompt needs 2 pages <= 4: accepted at submit");
    let mut steps = 0;
    let err = loop {
        match c.next_step() {
            Ok(Some(p)) => {
                steps += 1;
                let r = ok_results(&p);
                c.complete_step(p.plan_id(), &r).unwrap();
            }
            Ok(None) => panic!("went idle"),
            Err(e) => break e,
        }
    };
    println!("PROBE P1 core: next_step Err after {steps} steps: {err}");
    assert!(err.0.contains("page pool exhausted during generation"));
}

/// P1 (driver). The same request through the driver: the driver task ends with that error,
/// and the caller of generate() sees only "driver dropped the request".
#[tokio::test]
async fn p1_driver_pool_exhaustion_kills_the_driver_and_hides_the_cause_from_the_caller() {
    let m = attention_only();
    let engine = Arc::new(Engine::create(&m, &pool(4)).unwrap());
    let (h, task) = spawn(engine, cfg(&m, 4), Box::new(LruPolicy::new())).unwrap();
    let a = h.generate(req(1, (1..=8).collect(), 100, false)).await;
    let late = h.generate(req(2, vec![1, 2], 1, false)).await;
    let joined = task.await.unwrap();
    println!("PROBE P1 driver: generate(1) = {:?}; generate(2, submitted after) = {:?}; task result = {:?}", a, late, joined);
    assert!(a.is_err() && late.is_err() && joined.is_err());
}

/// P2. complete_step applies results in plan order and returns Err in the middle on a bad token.
/// After that the in-flight step is gone and the first sequence has been advanced already.
#[test]
fn p2_complete_step_error_after_partial_application() {
    let m = attention_only();
    let mut c = core(&m, 32);
    c.submit(req(1, vec![1, 2, 3], 5, false)).unwrap();
    c.submit(req(2, vec![4, 5, 6], 5, false)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    let mut r = ok_results(&p);
    r[1].tokens = vec![512]; // == vocab_size
    let e = c.complete_step(p.plan_id(), &r).unwrap_err();
    println!("PROBE P2: complete_step Err: {e}; has_in_flight after = {}", c.has_in_flight());
    assert!(!c.has_in_flight());
    let conservation = c.check_conservation();
    let next = c.next_step();
    println!("PROBE P2: conservation after = {:?}; next_step after = {:?}", conservation, next.as_ref().map(|o| o.as_ref().map(|p| p.seq_ids())));
}

/// P3. A rejected result set restores the in-flight step, yet last_plan_id was already set,
/// so a measured receipt is accepted for a plan that has not completed.
#[test]
fn p3_receipt_accepted_for_a_plan_whose_results_were_rejected() {
    let m = attention_only();
    let mut c = core(&m, 32);
    c.submit(req(1, vec![1, 2, 3], 2, false)).unwrap();
    let p = c.next_step().unwrap().unwrap();
    assert!(c.complete_step(p.plan_id(), &[]).is_err());
    assert!(c.has_in_flight(), "the rejected result set left the step in flight");
    let r = c.observe_step_receipt(p.plan_id(), 123);
    println!("PROBE P3: observe_step_receipt for an uncompleted plan = {:?}", r);
    assert!(r.is_ok());
}

/// P4. Engine::run turns a per-sequence refusal into a step-level Err, so the per-sequence
/// status path of complete_step (FinishReason::Engine) is not reachable through the driver.
#[tokio::test]
async fn p4_engine_run_reports_a_sequence_refusal_as_a_step_error() {
    let m = attention_only();
    let e = Engine::create(&m, &pool(16)).unwrap();
    let pages = e.alloc_pages(4).unwrap();
    let c = e.caps();
    let limits = PlanLimits { page_tokens: c.page_tokens, page_count: c.page_count, snapshot_count: c.snapshot_count, vocab_size: m.vocab_size, has_recurrent: false };
    let bad = SeqStep {
        seq_id: 9,
        tokens: vec![1, 2, 3],
        context_len: 0,
        pages: pages[..pages::pages_needed(0, 3 + 2, 4) as usize].to_vec(),
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts: vec![5, 6], // the CPU oracle refuses drafts with RT_UNSUPPORTED (ABI header)
        emit_logits: false,
        embed_spans: Vec::new(),
    };
    let plan = StepPlan::build(1, Mode::Deterministic, vec![bad], &limits).unwrap();
    let out = e.run(&plan).await;
    println!("PROBE P4: Engine::run with one refused sequence = {:?}", out.as_ref().map(|o| o.seqs.len()).map_err(|e| (e.status, e.message.clone())));
    assert!(out.is_err());
}

/// P5. Dropping the generate() future does not cancel the request: it runs to completion.
#[tokio::test]
async fn p5_dropped_generate_future_does_not_cancel() {
    let m = attention_only();
    let engine = Arc::new(Engine::create(&m, &pool(64)).unwrap());
    let (h, task) = spawn(engine, cfg(&m, 64), Box::new(LruPolicy::new())).unwrap();
    let r = tokio::time::timeout(Duration::from_millis(0), h.generate(req(1, (1..=9).collect(), 40, false))).await;
    println!("PROBE P5: caller gave up: timeout result is_err = {}", r.is_err());
    drop(h);
    let stats = task.await.unwrap().unwrap();
    println!("PROBE P5: driver stats after the caller left: finished={} decode_tokens={} prefill_tokens={}", stats.finished, stats.decode_tokens, stats.prefill_tokens);
    assert_eq!(stats.finished, 1);
}

/// P6. The typed trie keeps a node per submitted request path after the request has finished.
#[test]
fn p6_trie_grows_with_requests_served() {
    let m = attention_only();
    let mut c = core(&m, 64);
    for id in 1..=500u64 {
        let prompt: Vec<u32> = (0..6).map(|k| ((id * 31 + k * 17) % 500 + 1) as u32).collect();
        c.submit(req(id, prompt, 1, false)).unwrap();
        loop {
            match c.next_step().unwrap() {
                Some(p) => {
                    let r = ok_results(&p);
                    c.complete_step(p.plan_id(), &r).unwrap();
                }
                None => break,
            }
        }
    }
    println!("PROBE P6: after 500 finished requests: idle={} trie nodes={}", c.is_idle(), c.trie().len());
    assert!(c.is_idle() && c.trie().len() >= 500);
}

/// P7. Preemption plus seeded sampling against the REAL (reference) engine: each concurrent
/// request's tokens must equal its cold solo run. The source's own preemption test uses a fake
/// engine that ignores the seed; this runs the engine.
#[tokio::test]
async fn p7_preemption_with_seeded_requests_equals_cold_on_the_reference_engine() {
    let m = attention_only();
    let work = || {
        vec![
            req(1, (1..=10).collect(), 10, false),
            req(2, (20..=29).collect(), 10, true),
            req(3, (40..=49).collect(), 10, true),
        ]
    };
    let engine = Arc::new(Engine::create(&m, &pool(8)).unwrap());
    let (h, task) = spawn(engine, cfg(&m, 8), Box::new(LruPolicy::new())).unwrap();
    let joins: Vec<_> = work().into_iter().map(|r| { let h = h.clone(); tokio::spawn(async move { h.generate(r).await }) }).collect();
    let mut got = Vec::new();
    for j in joins {
        got.push(j.await.unwrap());
    }
    drop(h);
    let stats = task.await.unwrap();
    println!("PROBE P7: concurrent run result stats = {:?}", stats);
    let mut all_equal = true;
    for (g, r) in got.iter().zip(work()) {
        let engine = Arc::new(Engine::create(&m, &pool(64)).unwrap());
        let (h, task) = spawn(engine, cfg(&m, 64), Box::new(LruPolicy::new())).unwrap();
        let cold = h.generate(r.clone()).await.unwrap();
        drop(h);
        task.await.unwrap().unwrap();
        match g {
            Ok(c) => {
                let eq = c.tokens == cold.tokens;
                all_equal &= eq;
                println!("PROBE P7: request {} equal_to_cold={} steps={}", c.id, eq, c.steps);
            }
            Err(e) => {
                all_equal = false;
                println!("PROBE P7: request {} failed: {e}", r.id);
            }
        }
    }
    println!("PROBE P7: preemptions={} all_equal={all_equal}", stats.as_ref().map(|s| s.preemptions).unwrap_or(u64::MAX));
}

/// P8. The plan sequence of the driver depends on when requests arrive relative to engine steps;
/// nothing records the arrival order. Same two requests, two arrival patterns.
async fn arrival_run(delay_yields: usize) -> (Vec<u32>, u64) {
    let m = attention_only();
    let engine = Arc::new(Engine::create(&m, &pool(64)).unwrap());
    let (h, task) = spawn(engine, cfg(&m, 64), Box::new(LruPolicy::new())).unwrap();
    let h2 = h.clone();
    let a = tokio::spawn(async move { h2.generate(req(1, (1..=20).collect(), 12, false)).await });
    for _ in 0..delay_yields {
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let b = h.generate(req(2, (50..=60).collect(), 12, false)).await.unwrap();
    let a = a.await.unwrap().unwrap();
    drop(h);
    let stats = task.await.unwrap().unwrap();
    (vec![a.steps, b.steps], stats.steps)
}

#[tokio::test]
async fn p8_driver_plan_sequence_depends_on_arrival_timing() {
    let together = arrival_run(0).await;
    let later = arrival_run(3).await;
    println!("PROBE P8: arrival together: per-request steps {:?}, total steps {}; B arrives later: per-request steps {:?}, total steps {}", together.0, together.1, later.0, later.1);
}

/// P9. derive_seed against an independent SplitMix64 written here from the formula in determinism.rs:1-17.
#[test]
fn p9_derive_seed_matches_an_independent_implementation() {
    fn sm(x: u64) -> u64 {
        let mut z = x.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    let mut n = 0u64;
    for r in [0u64, 1, 42, u64::MAX] {
        for s in [0u64, 1, 7, u64::MAX] {
            for t in [0u64, 3, 1 << 40, u64::MAX] {
                assert_eq!(derive_seed(r, s, t), sm(sm(sm(r) ^ s) ^ t));
                n += 1;
            }
        }
    }
    println!("PROBE P9: {n} derive_seed values equal the independent formula; derive_seed(0,0,0)={:#018x}", derive_seed(0, 0, 0));
}

/// P10. Host cost of one decode step on the Rust side (next_step incl. StepPlan::build, and
/// complete_step) against context length, one running sequence, page_tokens 16 as in the source's
/// examples. Wall clock of THIS harness (not the source's; the core reads none). Build with --release.
#[test]
fn p10_scheduler_cost_per_decode_step_against_context() {
    use std::time::Instant;
    let m = attention_only();
    for ctx in [16u32, 8_192, 32_768] {
        let pc = 8192u32;
        let c = SchedulerConfig {
            page_tokens: 16,
            page_count: pc,
            snapshot_count: 16,
            vocab_size: m.vocab_size,
            has_recurrent: false,
            mode: Mode::Deterministic,
            max_running: 4,
            max_seqs_per_step: 4,
            token_budget: 2048,
            prefill_chunk: 2048,
            prefix_cache: true,
        };
        let pages = (0..pc).map(|i| abi::rt_page_ref { index: i, generation: 1 }).collect();
        let snaps = (0..16).map(|i| abi::rt_snapshot_ref { index: i, generation: 1 }).collect();
        let mut core = SchedulerCore::new(c, pages, snaps, Box::new(LruPolicy::new())).unwrap();
        let prompt: Vec<u32> = (0..ctx).map(|i| (i * 7 % 500 + 1) as u32).collect();
        core.submit(req(1, prompt, 400, false)).unwrap();
        // prefill to the end of the prompt, then one decode step
        loop {
            let p = core.next_step().unwrap().unwrap();
            let r = ok_results(&p);
            let decode = p.seqs()[0].query_len == 1;
            core.complete_step(p.plan_id(), &r).unwrap();
            if decode {
                break;
            }
        }
        let mut ns_next = Vec::new();
        let mut ns_done = Vec::new();
        for _ in 0..200 {
            let t = Instant::now();
            let p = core.next_step().unwrap().unwrap();
            ns_next.push(t.elapsed().as_nanos() as u64);
            let r = ok_results(&p);
            let t = Instant::now();
            core.complete_step(p.plan_id(), &r).unwrap();
            ns_done.push(t.elapsed().as_nanos() as u64);
        }
        ns_next.sort_unstable();
        ns_done.sort_unstable();
        println!(
            "PROBE P10: context ~{ctx} tokens: next_step median {} us (min {} us, max {} us); complete_step median {} us",
            ns_next[100] / 1000, ns_next[0] / 1000, ns_next[199] / 1000, ns_done[100] / 1000
        );
    }
}
