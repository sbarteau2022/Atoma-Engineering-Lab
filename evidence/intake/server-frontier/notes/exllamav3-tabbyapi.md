# ExLlamaV3 + TabbyAPI — pinned exllamav3 813d9d3f13379770e260b9178a465fcb75ddf6fc (2026-12-13), repo https://github.com/turboderp-org/exllamav3; tabbyapi 9c601088440e225979cc217473a767878beb024b (2026-12-13), repo https://github.com/theroyallab/tabbyAPI

Scope read: exllamav3: generator/{generator.py (iterate, iterate_start_jobs, iterate_gen, recurrent_checkpoint, requeue), job.py, async_generator.py, pagetable.py, cpu_cache.py, disk_cache.py}, cache/{recurrent.py, quant.py}, constants.py, modules/gated_delta_net.py (rewind/GDNState), modules/attention_fn/dispatch.py, modules/hyperconnections.py (det paths), model/{model.py (warmup), model_tp.py (head)}, exllamav3_ext/{graph.cuh, graph.cu, libtorch/mlp.cpp (graph use), quant/{exl3_dq.cuh, codebook.cuh, exl3_kernel_map.cu, exl3_gemm.cu (dispatch/autotune), coop_autotune.cu}, cache/q_cache_kernels.cuh, det_gemm.cuh (head)}. tabbyapi: backends/exllamav3/model.py (load, cache/draft config, error recovery), common/{metrics.py, config_models.py (field count), concurrency.py}, endpoints/ (listing). UNREAD: moe_cpu_host.py / block_sparse_mlp_cpu.py internals, parallel/ all-reduce kernels beyond names, quantizer (convert) path, tabbyapi vision/grammar/tool-call code, Infinity embeddings backend.

## D1 Process/thread topology & step loop
- READ exllamav3/generator/generator.py:728-911 `iterate()` is one synchronous step: `iterate_start_jobs` → prefill (at most one prefilling job per iteration while others generate; `shared_chunk_size`, `prefill_cooldown`, rotation, :806-839) → `recurrent_checkpoint` (:1155-1158) → pipeline flush → drafting (draft model / MTP / DFlash / n-gram, :848-871) → hybrid suffix draft → `iterate_gen` batched decode (:1790-1953) → disk-tier write-behind.
- READ generator/async_generator.py: one asyncio task drives `iterate()`; delivery to consumers never blocks the loop (comment references issue #227); on idle it runs disk flush steps. Exception in the loop sets `self.error`, aborts the disk tier and fails all jobs (latched state).
- READ generator.py:792-803 cache `owner_serial` check: if another generator took ownership of the cache, the loop raises rather than writing into it.
- READ TabbyAPI uses `iterate_in_threadpool` (common/concurrency.py) for blocking calls; the HTTP layer is FastAPI endpoints under endpoints/ (OAI, Kobold, core, ui listed; not read in detail).
- READ Logit filters (grammar etc.) run on a background thread pool overlapping the GPU step (generator.py iterate_gen region); sampling is still per job ("TODO: Batch sampling", generator.py:1942).

## D2 Scheduler
- READ generator.py:2371-2430 `iterate_start_jobs`: FIFO queue; a job is skipped if the batch is full or there are not enough unreferenced pages; `max_skips` bounds how often a head job can be bypassed (fairness).
- READ job.py:139-142 + generator.py:2311-2325 `max_rq_tokens`: a long-running job can be requeued (prefix pages remain hashed so it resumes by cache hit).
- READ Prefill is chunked and interleaved: one prefilling job per iteration when decode jobs exist, with a cooldown so decode steps are not starved (:806-839).
- READ Decode batch: block table padded to a multiple of 16 pages, staged through a pinned host arena (:1808-1813) and uploaded by `ext.generator_stage_decode` (one C++ call per step).
- absent: priority classes, SLO-aware scheduling, preemption by swap (searched: priority, deadline, slo, preempt in generator/).

## D3 KV memory
- READ constants.py:2 `PAGE_SIZE = 256`. Paged KV with a page table and per-page ref counts.
- READ generator/pagetable.py:23-50, 60-100 page hash = blake2b(digest_size=16) over (prev_hash, token ids), chained; an optional per-tenant `salt_hash` is folded into the root so tenants do not share prefixes.
- READ pagetable.py:445-520 `build_eviction_order`: empty pages first, then orphaned subtrees, then rooted trees ordered by root LRU, pruning leaf-first so a parent is never evicted before its children; protected hashes are skipped. Alternative flat "lru" policy selectable.
- READ pagetable.py:587-640 `allocate_pages`: reuse referenced or unreferenced pages by hash, restore from CPU tier, and — for hybrid models — cap usable prefix to the longest prefix for which both KV pages and a recurrent checkpoint exist. `defrag` at :907.
- READ Recurrent state: cache/recurrent.py:21-60, 180-208 `RecurrentCache` (OrderedDict LRU, default max 4 GiB) of stashed recurrent checkpoints keyed by page hash, with a `HostPool` of reusable host buffers, optional disk write-through, metrics (stash_evictions etc.). generator.py:440-446 `recurrent_checkpoint_interval` default 2048, must be a multiple of PAGE_SIZE.

## D4 KV tiers & persistence
- READ generator/cpu_cache.py:14-113 `CPUPageCache`: pinned host arena as second tier with store / promote / fetch.
- READ generator/disk_cache.py: page files `pages/<hh>/<hash>.kv` (magic EXL3KVP1) and recurrent states `states/<hash>.rs` (magic EXL3RCS1); `DISK_CACHE_FORMAT_VERSION = 2`; write tmp + rename; crc32 in header; sqlite (WAL) index of pages/states (:538-547); reconcile on load; shared root budget across processes; strays older than 600 s cleaned.
- READ disk_cache.py:56-82 `model_identity`: blake2b of config.json + safetensors headers + seven 64 kB samples per weight file. :89-118 `cache_fingerprint` adds format version, page size, layout, layer types, K/V bits, recurrent sizes. A mismatched fingerprint does not serve the entry.
- READ TabbyAPI backends/exllamav3/model.py:182-214: disk cache kwargs require `sysmem_kv_cache > 0` (disk is below the CPU tier).

## D5 Execution model
- READ exllamav3_ext/graph.cuh / graph.cu: `Graph` captures with `cudaStreamBeginCapture` (thread-local mode), instantiates once, and records "param sites" (GP_* enum of patchable pointer arguments). graph.cu:196-254 `launch()` memcmp-compares new kernel params per node and calls `cudaGraphExecKernelNodeSetParams` only for nodes whose params changed, then `cudaGraphLaunch`. Triton cubins are inserted as driver-API nodes. `EXL3_GRAPHS` env toggles (graph.cu:21-32; off by default on ROCm).
- READ libtorch/mlp.cpp:185-232 per-module bsz=1 graph: first call runs uncaptured, next call captures, later calls replay with patched args; `graph_bszN` keyed by num_tokens up to MAX_BSZN (:91-100). Graphs are per module, not whole-step.
- READ model/model.py:225-260 `warmup()`: runs rows 1,2,4,8,16,32,48,64, one prefill chunk, batched and long-context families to populate graphs and the GEMM autotuner (which buckets m up to 64).

## D6 Hardware identification & kernel selection
- READ quant/exl3_kernel_map.cu:108-160 `select_gemm_shape`: switch on compute capability class (old/Ampere, Ada, Hopper/Blackwell) with hand-set thresholds on size_n / size_k / bits; :62-105 RDNA path scores shapes by occupancy and underfill.
- READ quant/exl3_gemm.cu:234-340 small-m paths: fp32 GEMV for m=1 (and m 2-4 with K 5-8 bits), int8 GEMV, QTIP-style GEMV, RDNA multirow for m 1-8.
- READ exl3_gemm.cu:57-115 autotune key = FNV hash of (half_k, m bucket [pow2 ≤16, else multiple of 16 ≤128], k, n, bits, c_fp32, device_autotune_id [name, major, minor, SM count, L2], cc, max SMs, cb). coop_autotune.cu:26-300 persists results to `~/.cache/exllamav3/autotune/coop_autotune_v1.bin` (or `EXLLAMAV3_TUNE_CACHE`), `COOP_AUTOTUNE_VERSION = 7`, records validated on load and rejected on mismatch.
- READ modules/attention_fn/dispatch.py:120-215 attention backend chosen from ordered candidate lists (`_fns_triton_fast`, `_fns_qc`, `_fns_per_query`); each candidate returns None if incompatible; a per-call-site hint caches the last winner; if none match it raises `ValueError("No matching attention function")` with a report. Comments say the dispatcher must not silently ignore cache or per-query terms. Loud, not silent.
- absent: Metal / Apple backend (searched: metal, mps, apple in exllamav3/ and exllamav3_ext/). CUDA and ROCm only.

## D7 Quantization
- READ EXL3 (QTIP trellis): quant/exl3_dq.cuh dq/dq2/dq4 extract 16-bit trellis states by funnel shifts from tiles of bits*256/32 words, then `decode_3inst`; quant/codebook.cuh maps state → fp16 with lop3 `(x & 0x8fff8fff) ^ 0x3b603b60` (3INST) or the "mul1" codebook (multiply by 0x83DCD12D, dp4a, hfma2). Dequant happens in registers inside the GEMM/GEMV inner loop; no dequantized weight copy exists. Hadamard rotations (suh/svh, A_had) applied around the GEMM. Fractional bitrates supported (half_k, mul1).
- READ KV cache quant: cache/quant.py:1-70 `CacheLayer_quant` k_bits/v_bits 2-8, groups of 32, fp16 scales. exllamav3_ext/cache/q_cache_kernels.cuh:12-130: H32 Hadamard rotation (H4 in-register × H8 via shfl_xor), absmax scale, midpoint grid, bit planes. dispatch.py quant-direct path writes quantized K/V and attends with online-dequant Triton kernels; `EXL3_QC_STAGING=2` restores dequantize-then-attend.
- READ TabbyAPI model.py:1121-1168 maps user strings Q4/Q6/Q8 to "4,4"/"6,6"/"8,8" K/V bits.

## D8 Speculative decoding / MTP
- READ Draft sources: separate draft model, MTP head, DFlash, n-gram, hybrid suffix draft; `dynamic_draft` with `draft_confidence`; `draft_max_rows` caps verify rows at bsz*(1+draft) (generator.py:848-871 region). Verification is a normal `iterate_gen` forward over the draft window.
- READ Recurrent rollback for gated-delta layers: modules/gated_delta_net.py:105-140 `GDNState` keeps two rows per slot with a parity bit; the speculative pass writes the scratch row; full accept flips parity (no copy); partial accept replays the accepted prefix. :48-80 `_rewind_layers` copies the conv ring back and rebuilds recurrent state by `batched_scan_replay` over staged inputs. TabbyAPI sets `max_history = max(draft_tokens, hybrid_draft_tokens)` (backends/exllamav3/model.py:1139-1146).
- READ Seeded sampler RNG is rewound/replayed on rejection so a seeded stream is consistent across spec and non-spec (generator.py:2179-2180).
- READ TabbyAPI validates draft config up front and raises ValueError for unknown draft_mode, ngram_match_min, draft_confidence out of range, hybrid token settings (model.py:461-501).

## D9 Multi-device / distributed
- READ model/model_tp.py: tensor parallel with backend "nccl" or "native" (custom all-reduce in exllamav3_ext/parallel, including a CPU all-reduce with AVX2/AVX-512 paths; names only), one child process per device, shared memory arena; raw tensor pickling across the boundary is refused with TypeError (:20-55); `DISPATCH_TIMEOUT = 60`.
- UNREAD CPU MoE offload (model/moe_cpu_host.py, block_sparse_mlp_cpu.py) beyond its existence and `set_moe_cpu_hot` keeping CPU workers spinning during the loop.
- absent: multi-node serving, disaggregated prefill/decode (searched: rdma, nixl, disagg, multi-node).

## D10 Determinism
- READ job.py:101-102 seed parameter documented as "determinism is not guaranteed".
- READ det_gemm.cuh deterministic int8 split GEMM used so hyperconnection outputs are identical across TP ranks (modules/hyperconnections.py:17-23, 510, 726). Purpose is rank consistency, not run-to-run replay.
- absent: batch-invariant kernels, replay log (searched: batch_invariant, replay, deterministic in generator/).

## D11 Failure behaviour & observability
- READ Latched generator failure (async_generator.py) vs contained per-request failure: TabbyAPI `_recover_from_generation_error` (model.py:2483-2519) recreates the generator only if it latched; otherwise the error is confined to the request. HealthManager records unhealthy events.
- READ Disk tier: crc32 + magic + fingerprint on every record; mismatches are dropped, not served. Autotune cache records validated on load.
- READ Metrics: TabbyAPI common/metrics.py:112-114, 314-324 histograms queue_time, first_token_time, e2e_latency; recurrent cache stash/eviction counters (cache/recurrent.py).
- READ Config surface: common/config_models.py has 123 `Field(` entries (pydantic, typed).

## D12 What is distinctive and worth taking
1. Patchable-parameter graphs. Capture once, record pointer-param sites, on launch diff params and patch only changed nodes (graph.cu:196-254, mlp.cpp:185-232). Why for us: this is the CUDA form of a persistent step program; on Metal the analogue is an ICB / reusable encoded command buffer whose argument buffer is patched per step. READ.
2. Double-row recurrent state with parity flip + scan replay for partial accept (gated_delta_net.py:48-140). Why: directly matches our 18 gated-delta layers; full accept is free, partial accept replays only accepted tokens instead of snapshot copy per draft token. READ.
3. Prefix reuse capped by recurrent checkpoint availability (pagetable.py:587-640) with checkpoint interval as a page multiple (generator.py:440-446). Why: our snapshot store must define the same rule — a KV hit is only usable up to the last recurrent snapshot. READ.
4. Tree-aware, leaf-first eviction over chained page hashes with tenant salt (pagetable.py:23-100, 445-520). Why: keeps chained-hash invariant (never orphan a child whose parent is evicted) and gives tenant isolation; we use SHA-256 chains, same structure. READ.
5. Persistent-cache fingerprint that includes sampled weight bytes and format version (disk_cache.py:56-118). Why: a snapshot store keyed only by config can serve state from a different checkpoint; fingerprint + crc + magic refuses it. READ.
6. Autotune results persisted keyed by device fingerprint and versioned (exl3_gemm.cu:57-115, coop_autotune.cu). Why: AtomaIntelligence can store measured kernel choices per (device id, shape bucket) with a version and reject stale records, labelling each value "measured" vs "rule". READ.
7. Attention dispatch by ordered candidates that return None, ending in a loud error with a report (dispatch.py:120-215). Why: same fail-loud shape as our resolver, with a per-call-site hint cache. READ.
8. Trellis dequant fused in register inside GEMV/GEMM (exl3_dq.cuh, codebook.cuh). Why: confirms "dequant out of hot loop" can mean "no separate dequant pass", but the decode cost is in the loop; for 4-bit on M1 a simpler affine scheme may be cheaper. READ (cost comparison UNREAD, no measurements).

## Metadata block (FRONTIER.md format)
- id: A-SERVE-exllamav3-tabbyapi
- aspect: single-node CUDA/ROCm inference engine with trellis quantization; OpenAI-compatible server layer
- title: ExLlamaV3 (engine) + TabbyAPI (server)
- authors: turboderp and contributors; theroyallab contributors
- venue: GitHub source
- date: 2026-12-13 (both pinned commits)
- links: https://github.com/turboderp-org/exllamav3, https://github.com/theroyallab/tabbyAPI
- evidence: code (pinned exllamav3 813d9d3f13379770e260b9178a465fcb75ddf6fc; tabbyapi 9c601088440e225979cc217473a767878beb024b)
- claims: synchronous iterate() step with chunked interleaved prefill; 256-token pages, blake2b chained hashes with tenant salt, tree-aware eviction; GPU/CPU-pinned/disk tiers with weight-sampled fingerprint; recurrent checkpoint LRU + parity double-row GDN state with scan replay; per-module CUDA graphs with patched params; EXL3 trellis in-register dequant; quantized KV with H32 rotation; persisted autotune keyed by device; loud attention dispatch; TP via NCCL or native all-reduce; no determinism guarantee
- value_to_us: high (hybrid recurrent handling and graph/param patching map directly to our design)
- disposition: adopt 2, 3, 4, 5, 6, 7; adapt 1 to Metal ICB/argument buffers; evaluate 8 against affine 4-bit on M1
- repro: none run (read-only audit)
- conflicts: none found between exllamav3 and TabbyAPI; TabbyAPI only configures and wraps
- read_by: Claude (cloud session, subagent), 2026-12-15
