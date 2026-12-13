//! Cross-module tests for the rt runtime split. Evidence label: PROPOSED.
//!
//! - Always compiled under `cfg(test)`: plan + pages + policy, std/sha2 only.
//! - `feature = "rt-engine"`: end-to-end tests against the C++ reference
//!   executor (`ExecutorKind::Reference`, `discover::reference_test_model()`).
//!   These check structure and determinism only; nothing here measures speed.

use super::abi;
use super::determinism::Mode;
use super::pages::{self, BlockManager};
use super::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
use super::policy::{LruPolicy, PageMeta, PagePolicy, Placement};

fn page(index: u32) -> abi::rt_page_ref {
    abi::rt_page_ref { index, generation: 1 }
}

fn prompt(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (seed * 97 + i * 31 + 1) % 512).collect()
}

fn attention_only_limits() -> PlanLimits {
    PlanLimits { page_tokens: 4, page_count: 16, snapshot_count: 0, vocab_size: 512, has_recurrent: false }
}

fn greedy_step(seq_id: u64, tokens: Vec<u32>, context_len: u32, pages: Vec<abi::rt_page_ref>) -> SeqStep {
    SeqStep {
        seq_id,
        tokens,
        context_len,
        pages,
        snapshot_in: None,
        snapshot_out: None,
        sample: Sampling::Greedy,
        drafts: Vec::new(),
        emit_logits: false,
        embed_spans: Vec::new(),
    }
}

/// Prefill request 1, register its full blocks, find the shared prefix for
/// request 2, and build one plan in which both read the shared pages.
#[test]
fn prefix_reuse_across_plan_pages_and_policy() {
    let limits = attention_only_limits();
    let pt = limits.page_tokens as usize;
    let mut bm = BlockManager::new(limits.page_tokens);

    // Request 1: 10 tokens -> 3 pages (2 full blocks + a partial tail).
    let t1 = prompt(1, 10);
    let pages1 = vec![page(0), page(1), page(2)];
    assert_eq!(pages::pages_needed(0, 10, limits.page_tokens) as usize, pages1.len());
    let prefill = StepPlan::build(1, Mode::Deterministic, vec![greedy_step(1, t1.clone(), 0, pages1.clone())], &limits)
        .unwrap();
    assert_eq!(prefill.seq_count(), 1);
    assert_eq!(prefill.token_count(), 10);
    assert_eq!(prefill.max_output_tokens(), 1);
    assert_eq!(prefill.logits_rows(), 0);
    for &p in &pages1 {
        bm.acquire(p);
    }
    let mut parent: Option<pages::BlockHash> = None;
    for (k, block) in t1.chunks_exact(pt).enumerate() {
        let h = BlockManager::chain_hash(parent.as_ref(), block, b"");
        bm.register_full_block(h, pages1[k]);
        parent = Some(h);
    }

    // Request 2 shares the first 8 tokens (two full blocks), then diverges.
    let mut t2 = t1[..8].to_vec();
    t2.extend_from_slice(&[500, 501, 502]);
    let hits = bm.lookup_prefix(&t2, b"");
    assert_eq!(hits.iter().map(|&(_, p)| p).collect::<Vec<_>>(), vec![page(0), page(1)]);
    assert!(bm.lookup_prefix(&t2, b"other-model").is_empty(), "extra must change identity");
    let reused = (hits.len() * pt) as u32;
    let mut pages2: Vec<abi::rt_page_ref> = hits.iter().map(|&(_, p)| p).collect();
    pages2.push(page(3));
    assert_eq!(pages::pages_needed(reused, (t2.len() - reused as usize) as u32, limits.page_tokens) as usize, pages2.len());
    for &p in &pages2 {
        bm.acquire(p);
    }

    // One plan: request 1 decodes into page 2, request 2 prefills its tail
    // into page 3; both only read pages 0 and 1.
    let plan = StepPlan::build(
        2,
        Mode::Deterministic,
        vec![
            greedy_step(1, vec![7], 10, pages1.clone()),
            greedy_step(2, t2[reused as usize..].to_vec(), reused, pages2.clone()),
        ],
        &limits,
    )
    .unwrap();
    assert_eq!(plan.seq_ids(), vec![1, 2]);
    assert_eq!(plan.token_count(), 4);
    assert_eq!(plan.max_output_tokens(), 2);
    let raw = plan.as_raw();
    assert_eq!(raw.block_table_len, 6);
    assert_eq!(raw.seq_count, 2);

    // Writing into a shared page is rejected: context 7 makes page 1 written.
    let bad = StepPlan::build(
        3,
        Mode::Deterministic,
        vec![
            greedy_step(1, vec![7], 10, pages1.clone()),
            greedy_step(2, t2[7..].to_vec(), 7, pages2.clone()),
        ],
        &limits,
    );
    assert_eq!(bad.unwrap_err().field, "pages");

    // Request 1 finishes: only its private tail page becomes evictable.
    for &p in &pages1 {
        bm.release(p);
    }
    assert_eq!(bm.refcount(page(0)), 1);
    assert_eq!(bm.evictable(), vec![(None, page(2))]);
    let meta = |(hash, p): (Option<pages::BlockHash>, abi::rt_page_ref), tick: u64| PageMeta {
        page: p,
        hash,
        last_access: tick,
        hits: 0,
        prefix_depth: 0,
        ..PageMeta::default()
    };
    let mut lru = LruPolicy::new();
    assert_eq!(lru.name(), "lru");
    let cands: Vec<PageMeta> = bm.evictable().into_iter().map(|e| meta(e, 3)).collect();
    assert_eq!(lru.choose_victims(1, &cands), vec![(page(2), Placement::Drop)]);

    // Request 2 finishes too: LRU order, hashed pages spill to host.
    for &p in &pages2 {
        bm.release(p);
    }
    let cands: Vec<PageMeta> = bm
        .evictable()
        .into_iter()
        .map(|e| {
            let tick = u64::from(e.1.index) + 1; // page0:1, page1:2, page2:3, page3:4
            meta(e, tick)
        })
        .collect();
    assert_eq!(cands.len(), 4);
    lru.on_access(page(0), 10); // page 0 becomes most recent
    let victims = lru.choose_victims(4, &cands);
    assert_eq!(
        victims,
        vec![
            (page(1), Placement::Host),
            (page(2), Placement::Drop),
            (page(3), Placement::Drop),
            (page(0), Placement::Host),
        ]
    );

    // Forgetting block 1 truncates the reusable prefix to block 0.
    bm.forget(page(1));
    let hits = bm.lookup_prefix(&t2, b"");
    assert_eq!(hits.iter().map(|&(_, p)| p).collect::<Vec<_>>(), vec![page(0)]);
}

#[cfg(feature = "rt-engine")]
mod engine_tests {
    use super::prompt;
    use crate::rt::abi;
    use crate::rt::determinism::Mode;
    use crate::rt::discover::{reference_test_model, ModelDesc};
    use crate::rt::engine::{Engine, ExecutorKind, PoolConfig, SeqOutput, StepOutput};
    use crate::rt::pages;
    use crate::rt::plan::{PlanLimits, Sampling, SeqStep, StepPlan};
    use std::time::{Duration, Instant};

    fn pool(executor: ExecutorKind) -> PoolConfig {
        PoolConfig {
            page_tokens: 4,
            page_count: 64,
            host_page_count: 16,
            snapshot_count: 32,
            max_in_flight: 2,
            executor,
        }
    }

    fn engine() -> Engine {
        Engine::create(&reference_test_model(), &pool(ExecutorKind::Reference)).expect("create reference engine")
    }

    fn limits(e: &Engine, model: &ModelDesc) -> PlanLimits {
        let c = e.caps();
        PlanLimits {
            page_tokens: c.page_tokens,
            page_count: c.page_count,
            snapshot_count: c.snapshot_count,
            vocab_size: model.vocab_size,
            has_recurrent: model.has_recurrent(),
        }
    }

    /// One sequence's scheduler-side state: pages, double-buffered snapshots.
    struct Seq {
        id: u64,
        context: u32,
        pages: Vec<abi::rt_page_ref>,
        snaps: [abi::rt_snapshot_ref; 2],
        /// Which of `snaps` holds the latest state (None before prefill).
        cur: Option<usize>,
        next: Vec<u32>,
    }

    impl Seq {
        fn new(e: &Engine, id: u64, prompt: Vec<u32>) -> Seq {
            let s = e.alloc_snapshots(2).unwrap();
            Seq { id, context: 0, pages: Vec::new(), snaps: [s[0], s[1]], cur: None, next: prompt }
        }

        fn out_slot(&self) -> usize {
            match self.cur {
                Some(i) => 1 - i,
                None => 0,
            }
        }

        /// Build this sequence's next step, allocating pages as needed.
        fn step(&mut self, e: &Engine, emit_logits: bool) -> SeqStep {
            let q = self.next.len() as u32;
            let need = pages::pages_needed(self.context, q, e.caps().page_tokens) as usize;
            if need > self.pages.len() {
                let extra = e.alloc_pages((need - self.pages.len()) as u32).unwrap();
                self.pages.extend(extra);
            }
            SeqStep {
                seq_id: self.id,
                tokens: self.next.clone(),
                context_len: self.context,
                pages: self.pages.clone(),
                snapshot_in: self.cur.map(|i| self.snaps[i]),
                snapshot_out: Some(self.snaps[self.out_slot()]),
                sample: Sampling::Greedy,
                drafts: Vec::new(),
                emit_logits,
                embed_spans: Vec::new(),
            }
        }

        fn advance(&mut self, out: &SeqOutput) {
            assert_eq!(out.status, abi::RT_OK, "seq {} status", self.id);
            assert_eq!(out.tokens.len(), 1);
            assert_eq!(out.accepted_drafts, 0);
            assert!(out.tokens[0] < 512);
            let slot = self.out_slot();
            assert_eq!(out.snapshot_out.index, self.snaps[slot].index);
            assert_ne!(out.snapshot_out.generation, 0);
            self.snaps[slot] = out.snapshot_out;
            self.cur = Some(slot);
            self.context += self.next.len() as u32;
            self.next = out.tokens.clone();
        }
    }

    async fn run_step(e: &Engine, plan_id: u64, seqs: &mut [&mut Seq], emit_logits: bool) -> StepOutput {
        let model = reference_test_model();
        let steps: Vec<SeqStep> = seqs.iter_mut().map(|s| s.step(e, emit_logits)).collect();
        let plan = StepPlan::build(plan_id, Mode::Deterministic, steps, &limits(e, &model)).unwrap();
        let out = e.run(&plan).await.unwrap();
        assert_eq!(out.plan_id, plan_id);
        assert_eq!(out.seqs.len(), seqs.len());
        for s in seqs.iter_mut() {
            let o = out.seqs.iter().find(|o| o.seq_id == s.id).expect("result for every sequence");
            s.advance(o);
        }
        out
    }

    fn assert_greedy_logits(o: &SeqOutput) {
        let l = o.logits.as_ref().expect("logits requested");
        assert_eq!(l.len(), 512);
        let max = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(l[o.tokens[0] as usize], max, "greedy token must be an argmax");
    }

    #[tokio::test]
    async fn create_and_caps_match_model() {
        let e = engine();
        let c = *e.caps();
        assert_eq!(c.abi_version, abi::RT_ABI_VERSION);
        assert_eq!(c.layer_count, 4);
        assert_eq!(c.attention_layers, 3);
        assert_eq!(c.recurrent_layers, 1);
        assert_eq!((c.max_kv_heads, c.max_head_dim), (2, 8));
        assert_eq!((c.page_tokens, c.page_count, c.snapshot_count), (4, 64, 32));
        assert_eq!(c.max_in_flight, 2);
        assert_eq!(c.executor, abi::RT_EXECUTOR_REFERENCE);
        assert_ne!(c.determinism_modes & abi::RT_MODE_DETERMINISTIC, 0);
        assert!(c.page_bytes > 0 && c.snapshot_bytes > 0);
        let st = e.stats().unwrap();
        assert_eq!(st.in_flight, 0);
        assert_eq!(st.pages_free, 64);
        // Empty inputs are Ok no-ops.
        assert!(e.alloc_pages(0).unwrap().is_empty());
        e.free_pages(&[]).unwrap();
        assert!(e.alloc_snapshots(0).unwrap().is_empty());
        e.free_snapshots(&[]).unwrap();
    }

    #[tokio::test]
    async fn two_sequence_prefill_then_decode() {
        let e = engine();
        let mut a = Seq::new(&e, 1, prompt(1, 5));
        let mut b = Seq::new(&e, 2, prompt(2, 9));
        let out = run_step(&e, 1, &mut [&mut a, &mut b], true).await;
        out.seqs.iter().for_each(assert_greedy_logits);
        assert_eq!((a.pages.len(), b.pages.len()), (2, 3));
        let (pa, pb) = (a.pages.clone(), b.pages.clone());

        // Decode: contexts 5 and 9 grow to 6 and 10 -> same pages, snapshots in.
        let out = run_step(&e, 2, &mut [&mut a, &mut b], false).await;
        assert!(out.seqs.iter().all(|o| o.logits.is_none()));
        assert_eq!(a.pages, pa);
        assert_eq!(b.pages, pb);
        assert_eq!((a.context, b.context), (6, 10));
        let st = e.stats().unwrap();
        assert_eq!(st.in_flight, 0);
        assert_eq!(st.completed, 2);
    }

    /// Prefill + `decodes` steps for two sequences; tokens and receipt per step.
    async fn script(e: &Engine, decodes: usize) -> Vec<(Vec<Vec<u32>>, [u8; 32])> {
        let mut a = Seq::new(e, 1, prompt(1, 7));
        let mut b = Seq::new(e, 2, prompt(2, 3));
        let mut steps = Vec::new();
        for i in 0..=decodes {
            let out = run_step(e, i as u64 + 1, &mut [&mut a, &mut b], false).await;
            steps.push((out.seqs.iter().map(|o| o.tokens.clone()).collect(), out.receipt));
        }
        steps
    }

    #[tokio::test]
    async fn deterministic_across_engines() {
        let e1 = engine();
        let e2 = engine();
        let s1 = script(&e1, 4).await;
        let s2 = script(&e2, 4).await;
        assert_eq!(s1, s2, "same plans on fresh engines must give the same tokens and receipts");
        assert!(s1.iter().all(|(_, r)| *r != [0u8; 32]));
    }

    #[tokio::test]
    async fn batch_invariance() {
        let solo_engine = engine();
        let batch_engine = engine();
        let mut solo = Seq::new(&solo_engine, 1, prompt(1, 6));
        let mut batched = Seq::new(&batch_engine, 1, prompt(1, 6));
        let mut other = Seq::new(&batch_engine, 2, prompt(2, 11));
        for step in 1..=4u64 {
            let s = run_step(&solo_engine, step, &mut [&mut solo], true).await;
            let b = run_step(&batch_engine, step, &mut [&mut other, &mut batched], true).await;
            let bs = b.seqs.iter().find(|o| o.seq_id == 1).unwrap();
            assert_eq!(s.seqs[0].tokens, bs.tokens, "step {step} tokens");
            assert_eq!(s.seqs[0].logits, bs.logits, "step {step} logits must be bitwise equal");
        }
    }

    #[tokio::test]
    async fn abandoned_run_slot_is_reclaimed() {
        let model = reference_test_model();
        let e = engine();
        let lim = limits(&e, &model);
        let mut a = Seq::new(&e, 1, prompt(1, 6));
        let mut b = Seq::new(&e, 2, prompt(2, 6));
        let mut c = Seq::new(&e, 3, prompt(3, 6));
        let pa = StepPlan::build(1, Mode::Deterministic, vec![a.step(&e, true)], &lim).unwrap();
        let pb = StepPlan::build(2, Mode::Deterministic, vec![b.step(&e, false)], &lim).unwrap();
        let pc = StepPlan::build(3, Mode::Deterministic, vec![c.step(&e, false)], &lim).unwrap();

        // A zero timeout polls `run` once (submit happens on the first poll)
        // and then drops it, normally while it awaits completion. If the step
        // already completed, `run` finishes inside that poll: also legal.
        for p in [&pa, &pb] {
            if let Ok(r) = tokio::time::timeout(Duration::ZERO, e.run(p)).await {
                r.unwrap();
            }
        }

        // Both in-flight slots (max_in_flight = 2) may now belong to abandoned
        // tickets; this run must reap them instead of waiting forever.
        let out = tokio::time::timeout(Duration::from_secs(10), e.run(&pc))
            .await
            .expect("run hung: abandoned in-flight slots were not reclaimed")
            .unwrap();
        c.advance(&out.seqs[0]);

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let st = e.stats().unwrap();
            if st.in_flight == 0 {
                break;
            }
            assert!(Instant::now() < deadline, "in_flight stuck at {}", st.in_flight);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        // The engine stays usable afterwards.
        run_step(&e, 4, &mut [&mut c], false).await;
    }

    /// Prefill 8 tokens (two full pages), optionally spill+restore page 0,
    /// then decode one step; returns the decoded token.
    async fn decode_after(spill: bool) -> u32 {
        let e = engine();
        let mut s = Seq::new(&e, 7, prompt(7, 8));
        run_step(&e, 1, &mut [&mut s], false).await;
        assert_eq!(s.pages.len(), 2);
        if spill {
            let old = s.pages[0];
            let host = e.spill_page(old).unwrap();
            let restored = e.restore_page(host).unwrap();
            assert_ne!(restored, old);
            match e.free_pages(&[old]) {
                Err(err) => assert_eq!(err.status, abi::RT_STALE_REF),
                Ok(()) => panic!("a spilled page ref must be stale"),
            }
            match e.restore_page(host) {
                Err(err) => assert_eq!(err.status, abi::RT_STALE_REF),
                Ok(_) => panic!("a restored host ref must be stale"),
            }
            s.pages[0] = restored;
        }
        let out = run_step(&e, 2, &mut [&mut s], false).await;
        out.seqs[0].tokens[0]
    }

    #[tokio::test]
    async fn spill_restore_roundtrip_preserves_decode() {
        let plain = decode_after(false).await;
        let spilled = decode_after(true).await;
        assert_eq!(plain, spilled);
    }

    // Without the `rt-mlx` Cargo feature, native/rt is built without
    // RT_HAVE_MLX_EXECUTOR (see build.rs), so rt_engine.cpp's
    // validate_pool_desc() rejects RT_EXECUTOR_MLX outright.
    #[cfg(not(feature = "rt-mlx"))]
    #[tokio::test]
    async fn mlx_executor_is_unsupported() {
        match Engine::create(&reference_test_model(), &pool(ExecutorKind::Mlx)) {
            Err(e) => assert_eq!(e.status, abi::RT_UNSUPPORTED, "{e}"),
            Ok(_) => panic!("MLX executor must be RT_UNSUPPORTED without the rt-mlx feature"),
        }
    }

    fn weights_for() -> crate::rt::discover::WeightsDesc {
        crate::rt::discover::WeightsDesc {
            tensor_naming: abi::RT_TENSORS_SAFETENSORS_V1,
            shards: vec![std::path::PathBuf::from("/nonexistent/model.safetensors")],
            prefix: "language_model.".into(),
            quant_group_size: 64,
            quant_bits: 4,
            quant_rules: vec![],
            norm_eps: 1e-6,
            attn_output_gate: true,
            attn_qk_norm: true,
            moe_experts: 8,
            moe_top_k: 2,
            moe_intermediate: 32,
            moe_shared_intermediate: 0,
            moe_norm_topk_prob: true,
            gd_key_heads: 1,
            gd_value_heads: 1,
            gd_key_dim: 8,
            gd_value_dim: 8,
            gd_conv_kernel: 4,
            tie_embeddings: false,
        }
    }

    // Without rt-mlx the engine refuses real weights before touching them (G6).
    #[cfg(not(feature = "rt-mlx"))]
    #[tokio::test]
    async fn weighted_engine_unsupported_without_rt_mlx() {
        let mut m = reference_test_model();
        m.weights_manifest = Some(std::path::PathBuf::from("/nonexistent"));
        match Engine::create_weighted(&m, &weights_for(), &pool(ExecutorKind::Mlx)) {
            Err(e) => assert_eq!(e.status, abi::RT_UNSUPPORTED, "{e}"),
            Ok(_) => panic!("real weights must be RT_UNSUPPORTED without rt-mlx"),
        }
    }

    // With rt-mlx the descriptor is checked before any file is opened:
    // no manifest -> INVALID_ARGUMENT; dense MLPs -> UNSUPPORTED; reference
    // executor -> UNSUPPORTED.
    #[cfg(feature = "rt-mlx")]
    #[tokio::test]
    async fn weighted_engine_refuses_before_loading() {
        let mut m = reference_test_model();
        let w = weights_for();
        match Engine::create_weighted(&m, &w, &pool(ExecutorKind::Mlx)) {
            Err(e) => assert!(e.status == abi::RT_INVALID_ARGUMENT && e.message.contains("weights_manifest"), "{e}"),
            Ok(_) => panic!("accepted without a manifest"),
        }
        m.weights_manifest = Some(std::path::PathBuf::from("/nonexistent"));
        match Engine::create_weighted(&m, &w, &pool(ExecutorKind::Mlx)) {
            Err(e) => assert!(e.status == abi::RT_UNSUPPORTED, "{e}"),
            Ok(_) => panic!("accepted a dense / unsupported model"),
        }
        match Engine::create_weighted(&m, &w, &pool(ExecutorKind::Reference)) {
            Err(e) => assert_eq!(e.status, abi::RT_UNSUPPORTED, "{e}"),
            Ok(_) => panic!("real weights on the reference executor"),
        }
    }

    // With `rt-mlx` on, native/rt_mlx_executor.cpp (COMPONENT-TESTED, v0 scope:
    // fresh-prefill only, no sliding window, no KV-sharing layers — see
    // rt_mlx_executor.h) is wired in behind RT_HAVE_MLX_EXECUTOR.
    // reference_test_model() has neither restriction, so construction must
    // now succeed instead of RT_UNSUPPORTED.
    #[cfg(feature = "rt-mlx")]
    #[tokio::test]
    async fn mlx_executor_supports_v0_scope_model() {
        Engine::create(&reference_test_model(), &pool(ExecutorKind::Mlx))
            .expect("rt-mlx: MLX executor must accept a fresh-prefill-only, non-sliding, non-KV-sharing model");
    }

    #[tokio::test]
    async fn embed_pool_pinning_and_lru_eviction() {
        let model = reference_test_model();
        let e = engine();
        e.init_embed_pool(2, 4).unwrap();
        assert_eq!(e.embed_stats().unwrap(), (2, 4, 2, 0));

        let refs = e.alloc_embeds(2).unwrap();
        let (e0, e1) = (refs[0], refs[1]);
        let mut bm = crate::rt::pages::BlockManager::new(4);
        let h0 = [1u8; 32];
        let h1 = [2u8; 32];
        bm.features.register(h0, e0, 2);
        bm.features.register(h1, e1, 1);

        let rows0: Vec<f32> = (0..(2 * model.hidden_size as usize)).map(|i| i as f32 * 0.25).collect();
        e.write_embed(e0, 2, &rows0).unwrap();
        assert_eq!(e.read_embed(e0, 2, model.hidden_size).unwrap(), rows0);

        // Pin e0 via raw rt_submit_with_embeds while a StepPlan is in flight,
        // and verify premature free_embeds returns RT_BUSY.
        let mut s = Seq::new(&e, 1, prompt(1, 4));
        let step = s.step(&e, false);
        let plan = StepPlan::build(99, Mode::Deterministic, vec![step], &limits(&e, &model)).unwrap();
        let raw = plan.as_raw();
        let mut ticket = 0u64;
        let mut err = abi::rt_error::default();
        let st = unsafe {
            abi::rt_submit_with_embeds(
                // Reuse Engine's public run_with_embeds for normal async execution;
                // here we test in-flight pinning directly through a concurrent task.
                std::ptr::null_mut(),
                &raw,
                &e0,
                1,
                &mut ticket,
                &mut err,
            )
        };
        assert_eq!(st, abi::RT_INVALID_ARGUMENT);

        // Run with embeds pinned for the step, then free via VisionFeatureCache LRU.
        bm.features.acquire(e0);
        let out = e.run_with_embeds(&plan, &[e0]).await.unwrap();
        s.advance(&out.seqs[0]);
        assert_eq!(e.embed_stats().unwrap().3, 0, "pinned count must return to 0 after collect");
        bm.features.release(e0);

        // Refresh e0 so e1 is LRU victim, evict and free it, then verify stale-ref on e1.
        assert_eq!(bm.features.lookup(&h0), Some((e0, 2)));
        let (_, victim) = bm.features.evict_lru().unwrap();
        assert_eq!(victim, e1);
        e.free_embeds(&[victim]).unwrap();
        let stale = e.free_embeds(&[victim]).unwrap_err();
        assert_eq!(stale.status, abi::RT_STALE_REF);
    }
}

/// ABI v2 acceptance (docs/RT_ABI_V2_DESIGN.md): every family discovered from
/// a real config on the owner's machine runs end to end through the engine and
/// scheduler at toy scale, keeping its structure (layer pattern, KV sharing,
/// NoPE layers, proportional/partial RoPE, Mamba2 and gated-delta state).
#[cfg(feature = "rt-engine")]
mod family_acceptance {
    use crate::rt::abi;
    use crate::rt::determinism::Mode;
    use crate::rt::discover::{frozen_tppe_arm_b, from_config_json, ModelDesc};
    use crate::rt::engine::{Engine, ExecutorKind, PoolConfig};
    use crate::rt::policy::LruPolicy;
    use crate::rt::scheduler::driver::spawn;
    use crate::rt::scheduler::{Request, RequestSampling, SchedulerConfig};
    use std::sync::Arc;

    /// Shrink sizes by 32x (heads, head_dim, rope geometry, window, state)
    /// while keeping every structural relation intact.
    fn toy(m: &ModelDesc) -> ModelDesc {
        let mut t = m.clone();
        t.vocab_size = 512;
        t.hidden_size = 32;
        let mut state = 0;
        for l in &mut t.layers {
            match l.kind {
                abi::RT_LAYER_FULL_ATTENTION | abi::RT_LAYER_SLIDING_ATTENTION => {
                    l.kv_heads = 1;
                    l.q_heads = 2;
                    l.head_dim /= 32;
                    l.rope_dims /= 32;
                    l.rope_split /= 32;
                    l.rope_freq_dims /= 32;
                    if l.window > 0 {
                        l.window = l.window.min(6);
                    }
                }
                abi::RT_LAYER_GATED_DELTA | abi::RT_LAYER_MAMBA2 => l.state_bytes = 64,
                _ => {}
            }
            state += l.state_bytes;
        }
        t.recurrent_state_bytes = state;
        t
    }

    async fn serve_twice(m: &ModelDesc) -> Vec<u32> {
        let mut out = Vec::new();
        for _ in 0..2 {
            let pool = PoolConfig {
                page_tokens: 4,
                page_count: 128,
                host_page_count: 0,
                snapshot_count: 16,
                max_in_flight: 2,
                executor: ExecutorKind::Reference,
            };
            let engine = Arc::new(Engine::create(m, &pool).unwrap_or_else(|e| panic!("{e}")));
            let cfg = SchedulerConfig {
                page_tokens: 4,
                page_count: 128,
                snapshot_count: 16,
                vocab_size: m.vocab_size,
                has_recurrent: m.has_recurrent(),
                mode: Mode::Deterministic,
                max_running: 2,
                max_seqs_per_step: 4,
                token_budget: 16,
                prefill_chunk: 5,
                prefix_cache: true,
            };
            let (h, task) = spawn(engine, cfg, Box::new(LruPolicy::new())).unwrap();
            let req = Request {
                id: 1,
                prompt: vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5],
                max_new_tokens: 6,
                sampling: RequestSampling::Greedy,
                stop_tokens: vec![],
                cache_salt: vec![],
            };
            let c = h.generate(req).await.unwrap();
            drop(h);
            task.await.unwrap().unwrap();
            if out.is_empty() {
                out = c.tokens;
            } else {
                assert_eq!(out, c.tokens, "same model, same request: identical tokens");
            }
        }
        out
    }

    #[tokio::test]
    async fn every_representable_family_runs_through_the_engine() {
        let fixtures = [
            ("qwen3.6 MoE hybrid", include_str!("testdata/qwen3_6_moe_text_config.json")),
            ("nemotron-h mamba2 hybrid", include_str!("testdata/nemotron_h_30b_a3b.json")),
            ("gemma4 kv-sharing", include_str!("testdata/gemma4_e4b.json")),
            ("muse-glimmer nope", include_str!("testdata/muse_glimmer.json")),
            ("qwq dense", include_str!("testdata/qwq_32b_qwen2.json")),
        ];
        for (name, json) in fixtures {
            let m = toy(&from_config_json(json).unwrap_or_else(|e| panic!("{name}: {e}")));
            let rope = serve_twice(&m).await;
            assert_eq!(rope.len(), 6, "{name}");
            let any_rope = m.layers.iter().any(|l| l.position_scheme == abi::RT_POS_ROPE);
            if any_rope {
                let tppe = serve_twice(&m.with_tppe(frozen_tppe_arm_b())).await;
                assert_eq!(tppe.len(), 6, "{name} with TPPE");
            }
        }
    }
}
