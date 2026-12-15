# oMLX — pinned 21d750ab8ff4ca4f100a23c184f43a88a5426b49 (2026-12-15), repo https://github.com/jundot/omlx
Scope read: omlx/engine_core.py (executor/thread model, decode burst), omlx/scheduler.py (18.3k lines: header, SchedulerConfig, step() head, fairness/chunk sizing functions; most of the file UNREAD), omlx/cache/{paged_cache (hash, manager init), paged_ssd_cache (constants, signature, numerics revisions, file layout, startup scan, GDN sidecar index), boundary_snapshot_store (header, codecs), prefix_cache (store/reconstruct docs)}.py, process_memory_enforcer.py (header), memory_monitor.py (SDPA-route-aware peak estimator), utils/{hardware,proc_memory,fatal}.py, custom_kernels/{_loader, nax, quant_matmul/fast (NAX detect), attention/gated_delta (header)}.py, patches/{m1_verify_mma, row_exact_qmv, row_exact_gemv, qwen35_gdn_verify_fused, qwen35_verify_qmm, qwen35_verify_sdpa_split, mlx_lm_mtp/{batch_generator, cache_rollback, batch_policy}} docstrings, engine_pool.py header, turboquant_kv.py header, oq.py header. About 3k lines read of ~500k. Python on mlx-lm / mlx-vlm with many monkey-patches and JIT Metal kernels (mx.fast.metal_kernel) plus optional native extensions.

## D1 Process/thread topology and the step loop
- One Python process; FastAPI/uvicorn asyncio loop on the main thread; each EngineCore owns a single-worker ThreadPoolExecutor plus its own `mx.new_thread_local_stream`, so different models can step concurrently (READ omlx/engine_core.py:428-437). A legacy global single MLX thread serialized all GPU work "to prevent Metal command buffer races that cause segfaults" (READ engine_core.py:281-295).
- `_engine_loop` hands `scheduler.step()` to the executor via run_in_executor; idle wait 50 ms (READ engine_core.py:346, 619-642).
- Decode burst: several step() calls per hand-off under a time budget, to stop GIL ping-pong between the MLX thread and the event loop; comment cites ~80 vs ~74 tok/s EXTERNAL (READ engine_core.py:349-358, 555-575).
- Scheduler.step order: publish decode activity (cross-engine registry) → pending aborts → memory requeue → prefill helper sync → between-turn reclaim → async store_cache completions → memory pressure check → alternate admission vs in-flight chunked prefill → BatchGenerator decode step (READ scheduler.py:16669-16800).

## D2 Scheduler
- vLLM-shaped waiting/running sets on top of mlx-lm BatchGenerator; defaults max_num_seqs 256, max_num_batched_tokens 8192, completion_batch_size 32, prefill_step_size 2048, policy FCFS, chunked_prefill off by default (READ scheduler.py:2115-2140).
- Decode fairness (default on): every prefill chunk accrues decode-time debt = chunk_seconds × share (0.5, or adaptive to hold each running row at a 10 tok/s floor); further prefill chunks wait until running decodes repay it with measured decode wall time. When another engine decodes, a process-wide hold deadline is shared (READ scheduler.py:1948-1971, 1992, 6999-7050).
- Contended prefill chunks are sized in TIME: cap = 500 ms × best measured prefill tok/s, rounded to a 64-token grid, floor 256 (READ scheduler.py:1952-1971, 6975-6985). Short prompts that fit one chunk go ahead of an in-flight long prefill when nothing decodes (READ scheduler.py:16720-16740). Up to 4 requests' prefill chunks can be packed in one forward (READ scheduler.py:1974).
- Admission is memory-gated: per-request estimate of KV for new tokens + SDPA transient, compared with the hard ceiling (READ memory_monitor.py:864-930; scheduler.py:5358-5410 names). Memory admission stalls produce explicit outputs (`_memory_admission_stall_output`) (READ scheduler.py:6340 name).
- Session/agent awareness: "exact prefix" and "tail" blocks for conversations (store_exact_prefix, shared tails) (READ cache/prefix_cache.py:980-1030, 1804-1990 names). No preemption by priority found (searched: priority in SchedulerConfig; only FCFS).

## D3 KV memory
- Active KV during generation is mlx-lm's contiguous per-request caches inside BatchGenerator ("When None, no oMLX caching (mlx-lm BatchGenerator manages KV internally)") (READ scheduler.py:2156-2159). The "paged" layer is a block index for prefix reuse and SSD storage: on store, tensors are sliced into blocks; on hit, blocks are loaded and concatenated per layer back into cache objects (READ cache/prefix_cache.py:980-1030, 3347-3370).
- Block size 256 tokens by default (SchedulerConfig.paged_cache_block_size), manager default 64 (READ scheduler.py:2148; paged_cache.py:509-511). vLLM-v1 block pool: doubly-linked free queue for O(1) LRU, ref counts, COW, null block 0 (READ paged_cache.py:1-20, 200-370, 540-546).
- Block hash: SHA-256 over model_name, parent hash (or b"omlx-root"), `str(tuple(token_ids))`, and extra keys (LoRA, multimodal, segmented VLM ranges) (READ paged_cache.py:84-125, 46-81). This is the same chained-SHA-256 scheme as ours, plus a model-name salt.
- Hybrid/recurrent: non-sliceable layers (ArraysCache for GDN) are snapshotted at block boundaries during prefill and spilled to an SSD boundary store immediately to free GPU memory, then attached to blocks at request end (READ cache/boundary_snapshot_store.py:1-12). Mixed CacheList layers are split per member ("slice" vs "boundary") to avoid storing the cumulative KV prefix in every block, which was quadratic (READ prefix_cache.py:57-80).
- GDN state can be stored as separate "sidecar" checkpoints keyed by (signature digest, source block hash), with codecs fp32, bf16, int8 row-wise, RHT-int8 and RHT-int16 (randomized Hadamard, seed 0); format version "2" (READ boundary_snapshot_store.py:55-70; paged_ssd_cache.py:1488-1530; scheduler.py:2171-2176).
- MTP rollback: ArraysCache gets a `rollback_state` slot holding (conv_state, ssm_state) after the confirmed prefix; rotating KV caches get an undo log for multi-token verify (READ patches/mlx_lm_mtp/cache_rollback.py:2-23).

## D4 KV tiers and persistence
- Tiers: GPU (live mlx caches) → RAM hot cache with a process-wide shared budget (`SharedHotCacheBudget`) → SSD safetensors files (READ paged_ssd_cache.py:1640-1824; scheduler.py:2156-2170). Write-through option (READ scheduler.py:2163-2166).
- SSD layout: `<cache_dir>/<first hex char>/<sha256 hex>.safetensors`, max 100 GB default, LRU index (READ paged_ssd_cache.py:2401-2416, 1258-1480; scheduler.py:2167).
- Writes: tensors converted to raw bytes on the inference thread (Metal-safe), queued, written by a background thread with temp file + fsync of parent dir; queue depth sized to 10% of RAM by bytes, hard 30%, floor 32, ceiling 256; saturation falls back to inline writes (READ paged_ssd_cache.py:62-130, 979-1067).
- Survives restart: startup scan indexes compatible files, leaves incompatible ones for other models, cleans stale tmp files older than 600 s (READ paged_ssd_cache.py:2544-2570, 87).
- Compatibility signature per block: JSON of model_name, num_layers, block_size, layer cache types, TurboQuant bits, CacheList subtypes, payload layout, GDN sidecar dtype, and a `numerics` revision (READ paged_ssd_cache.py:295-340). `_NUMERICS_REVISIONS` maps model modules whose forward changed under a dependency update (e.g. "mlx_lm.models.qwen3_5": "gdn-qk-norm-2"), plus YaRN scale, fp16 recast, LoRA signature, A8 prefill flags; blocks from another numerics revision are not reused (READ paged_ssd_cache.py:342-450).
- Cross-node KV transfer: not found in the cache path (searched: rdma, transfer in cache/); multi-node is a separate pipeline deployment (D9).

## D5 Execution model
- MLX lazy graphs through mlx-lm/mlx-vlm with monkey-patched model classes (~100 files in omlx/patches) and JIT Metal kernels via `mx.fast.metal_kernel` (READ custom_kernels/attention/gated_delta.py:1-40). No persistent step program; host work per step is the large Python scheduler (READ scheduler.py:16669-16800).
- Periodic `mx.clear_cache()` every 512 steps; optional gc interval (READ scheduler.py:2182-2183).
- GDN prefill kernel: production path `gated_delta_pipelined` (exact sequential recurrence, 8 lanes per value row, 16-row threadgroups, software-pipelined 12-token block), fallback `gated_delta_blocked_seq`; an FLA chunked WY kernel pair kept as an experiment; fp32 state and accumulation (READ custom_kernels/attention/gated_delta.py:1-30, 564, 881-910).

## D6 Hardware identification and kernel selection
- Probes: chip via `/usr/sbin/sysctl machdep.cpu.brand_string` (absolute paths because launchd PATH lacks /usr/sbin and detection "silently degrades" to M1) (READ utils/hardware.py:36-75); RAM via `sysctl hw.memsize`; GPU cores via `system_profiler SPDisplaysDataType`; working set from `mx.device_info()["max_recommended_working_set_size"]`, else 0.75 × RAM, else 8 GB default with warning (READ hardware.py:124-156, 257-276).
- GPU generation from MLX `architecture` string `applegpu_gNN`: 13 = M1 ("no native bf16"), 14 M2, 15 M3, 16 M4, 17 M5; 0 if unknown (READ hardware.py:279-297). This integer gates kernels: M1 verify MMA and multi-row qmv only on gen 13 (READ patches/m1_verify_mma.py:340-352; m1_verify_qmv.py:56); fp16 instead of bf16 for FA256 on gen 13 (READ patches/qwen35_fa256_attention.py:131, 192); fused GDN verify on gen ≥ 17 (READ patches/qwen35_gdn_verify_fused.py:649); Metal-4 tensor ops paths gen ≥ 17 (READ patches/qwen35_verify_sdpa_split.py:598).
- M5 NAX (tensor unit): requires macOS ≥ 26.2 and arch regex `applegpu_g(\d+)([a-z])` with generation check, AND the installed mlx metallib shipping NAX kernels (READ custom_kernels/quant_matmul/fast.py:73, 97-172). NAX qmm is never requested for 2-bit, because a kernel-lookup failure latches `nax_qmm_runtime_ok=false` process-wide and demotes every layer (READ fast.py:197-204).
- Native extension loading: probe ABI once with `abi_probe(mx.zeros(1))`; on nanobind ABI mismatch disable native kernels with one warning; if a built `_ext*.so` fails to import, warn and use the "silent-slow-path" (READ custom_kernels/_loader.py:24-75). So unsupported means fallback with a log line, not refusal.
- Memory model mirrors MLX's SDPA routing (fused vector kernel when q_len×gqa ≤ 32 and head_dim supported; fused full for supported head dims; tiled-prefill patch bounds; else unfused score matrix) to predict transient bytes for admission (READ memory_monitor.py:798-862).

## D7 Quantization
- Weights: MLX affine checkpoints plus oQ "universal dynamic quantization" levels oQ2…oQ8 (mixed precision by layer position, selective non-quantization, MSE-optimal clipping) (READ oq.py:2-10). Dequant inside MLX qmm or custom kernels (verify-shape qmm, M1 MMA with weights as the A operand of 8×8 simdgroup matrices, nibble fields masked in place against pre-scaled inputs) (READ patches/m1_verify_mma.py:33-45; qwen35_verify_qmm.py:20-46).
- KV: TurboQuant via mlx_vlm.turboquant (codecs and Metal kernels live in mlx-vlm, not this repo); bits ∈ {2, 2.5, 3, 3.5, 4, 6, 8}; batch wrapper `BatchTurboQuantKVCache` for continuous batching (READ turboquant_kv.py:1-80, 384; model_settings.py:211-213). Persisted blocks record TurboQuant bits in the signature (READ paged_ssd_cache.py:314-319).
- Recurrent state quant for persistence only (GDN sidecar codecs, D3).

## D8 Speculative decoding / MTP
- Native MTP for Qwen/GLM with shared verification forwards across the batch; DeepSeek V4.1 verifies per request; per-UID draft history and acceptance (READ patches/mlx_lm_mtp/batch_generator.py:2-11). Draft depth chosen per UID cohort from whole-batch measured cost vs ordinary decode; parks after 4 decisions below 0.9 of decode throughput (READ patches/mlx_lm_mtp/batch_policy.py:2-14). DFlash drafter and specprefill also exist (READ dir listing speculative/dflash, specprefill).
- Verify path kernels: verify-shape qmm (split-K, multi-simdgroup for N ≥ 100k, mma tile kernel for 7–24 rows that dequantizes 16-column weight tiles once into threadgroup memory and multiplies all rows), armed only around the MTP verify forward by a thread-local flag (READ patches/qwen35_verify_qmm.py:20-46); verify attention collapsed into ceil(L/limit) causal vector-SDPA calls instead of L single-row calls (READ patches/qwen35_verify_sdpa_split.py:6-35); fused GDN verify with deferred state commit: store k/v/a/b rows instead of per-position states (~1 GB per verify on 27B EXTERNAL), commit = lazy replay applied in registers by the next verify launch (READ patches/qwen35_gdn_verify_fused.py:5-25).

## D9 Multi-device and distributed
- Cluster mode: "unequal-memory planning for contiguous MLX-LM pipeline stages", node performance profiles, SSH launch of an isolated MLX distributed job proxied as an engine (READ cluster/planner.py:2; engine/distributed.py:2). Not read in depth (UNREAD: planner algorithm).
- Multi-model on one machine: EnginePool with pre-load memory check, LRU eviction, pinning, TTL, measured post-load footprint (READ engine_pool.py:1-10, 381-423).

## D10 Determinism and reproducibility
- Row-exact kernels: multi-row quantized and dense projections that reproduce MLX's one-row qmv/gemv traversal bit for bit, so a speculative verify row equals the serial decode step for the same token (stock MLX switches kernels by row count and changes summation order) (READ patches/row_exact_qmv.py:2-22; row_exact_gemv.py:2-12). Pinned to MLX 0.32.4 kernel traversal.
- Fused GDN verify is bit-exact on M3+ and may differ by one ulp on M1/M2 because MLX softplus rounds small values differently (READ patches/qwen35_gdn_verify_fused.py:20-25). Verify-shape qmm is NOT bit-exact; greedy outputs can diverge at bf16 tail ULP (READ qwen35_verify_qmm.py:47-49).
- Persisted KV is guarded by the numerics revision (D4), a reproducibility mechanism for cached state.

## D11 Failure behaviour and observability
- Loud: Metal command-buffer errors call `fatal_exit` (exit code 70, faulthandler) (READ utils/fatal.py:13-36); invalid TurboQuant bits raise (READ model_settings.py:211-213).
- Silent/soft: step() on cache corruption clears all cache and reschedules for re-prefill without raising (READ scheduler.py:16672-16681 docstring); native kernels disabled with one warning; NAX runtime failure latches off process-wide; reconstruct uses only the valid prefix of blocks (READ prefix_cache.py:3367-3368); working set default 8 GB (READ hardware.py:34, 150-155).
- Memory guard: process-level enforcer with tiers safe/balanced/aggressive/custom reserving 20%/8%/2% of RAM (min 6/3/1.5 GB) and a ceiling = min(static, dynamic incl. reclaimable other-app memory, Metal cap + CPU footprint); footprint from `proc_pid_rusage` ri_phys_footprint because RSS under-reports Metal memory (READ process_memory_enforcer.py:1-80; utils/proc_memory.py:6-51). On an 8 GB Mac the "safe" tier leaves 2 GB.
- Config surface is very large (SchedulerConfig alone ~40 fields; per-model settings; admin UI) (READ scheduler.py:2115-2185).

## D12 What is distinctive and worth taking
1. Row-exact verify kernels: verify rows computed with the one-row decode traversal so spec-decode is replay-identical to serial decode (patches/row_exact_qmv.py:2-22). For us: the verify kernel and the decode kernel must share reduction order, or determinism/replay breaks under spec decode. READ.
2. Deferred GDN state commit in verify: keep k/v/a/b rows, commit by lazy replay fused into the next launch, no per-position state stores (patches/qwen35_gdn_verify_fused.py:5-25). Direct fit for our 18 gated-delta layers; cuts bytes per verify. READ.
3. M1-specific verify matmul on simdgroup 8×8 with weights as operand A, no threadgroup staging (patches/m1_verify_mma.py:33-45), gated by `applegpu_g13` (m1_verify_mma.py:348). Our measurement box is an M1: this is the "matrix kernels in spec-decode verify" item. READ.
4. GPU generation integer from `applegpu_gNN` as the primary hardware key, with explicit facts per generation (g13 no native bf16 → fp16 path) (utils/hardware.py:279-297). Adopt as a resolver input; unlike oMLX, refuse instead of falling back when the needed kernel is missing. READ.
5. Persisted-KV compatibility signature with a numerics revision table (paged_ssd_cache.py:295-450). Our SHA-256 page chain should be salted with a numerics/kernel-set revision so a kernel change invalidates stored pages. READ.
6. Recurrent-state persistence codecs (bf16, int8 row-wise, randomized-Hadamard int8/int16) for snapshot store bytes (boundary_snapshot_store.py:55-70). READ.
7. Time-based prefill chunking and decode-time debt (scheduler.py:1948-1971, 6975-7050): chunk size in ms derived from measured prefill rate; good single-box fairness rule for agent workloads. READ.
8. SDPA-route-aware memory admission (memory_monitor.py:798-930): the memory estimate follows the kernel that will actually run. Our resolver knows the kernel set, so it can compute transients exactly. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-omlx
- aspect: Apple-silicon serving for agent workloads: SSD KV tiers, memory guard, hybrid GDN state, MTP verify kernels
- title: oMLX source audit (paged SSD prefix cache, decode fairness, row-exact verify, M1 verify MMA)
- authors: jundot and contributors
- venue: GitHub source
- date: 2026-12-15 (pinned commit)
- links: https://github.com/jundot/omlx
- evidence: code (pinned 21d750ab8ff4ca4f100a23c184f43a88a5426b49)
- claims: SSD-persisted chained-SHA-256 KV blocks with compatibility signatures; tiered memory guard; time-sliced prefill fairness; bit-exact verify kernels; GDN deferred-commit verify; TurboQuant KV
- value_to_us: high (closest to our box: Apple silicon, Qwen3.5 GDN, M1 kernels, determinism under spec decode)
- disposition: take items 1-8; do not copy the monkey-patch architecture or soft fallbacks
- repro: not run (read-only audit)
- conflicts: "paged" naming vs implementation: live decode KV is contiguous mlx-lm cache; paging applies to prefix storage only (scheduler.py:2156-2159; prefix_cache.py:3347-3370)
- read_by: Claude (cloud session, subagent), 2026-12-15
