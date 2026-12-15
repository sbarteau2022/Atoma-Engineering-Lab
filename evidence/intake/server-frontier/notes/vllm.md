# vLLM (v1 engine) — pinned ce21d7a1b7a13b650558eb072275adce1b81ae4f (2026-12-15), repo https://github.com/vllm-project/vllm
Scope read: v1/engine/core.py (init, step, batch queue, busy loop); v1/core/sched/{scheduler (schedule loop, preemption, mamba split), async_scheduler}; v1/core/{block_pool, kv_cache_coordinator, single_type_kv_cache_manager (Mamba), kv_cache_utils}; v1/worker/gpu/{model_runner execute_model, cudagraph_utils, async_utils, spec_decode, sample}; platforms/{__init__,interface,cuda}; v1/attention/{selector,backend}; config/{compilation,cache,scheduler,speculative}; model_executor/determinism; kernels/linear; v1/kv_offload. The old v1/worker/gpu_model_runner.py is gone; GPUWorker builds v1/worker/gpu/model_runner.py (READ vllm/v1/worker/gpu_worker.py:621-629). Paths below are under vllm/ unless noted.

## D1 Process/thread topology and the step loop
- Frontend (AsyncLLM, API server) talks to a separate EngineCore process over ZMQ ROUTER/DEALER with msgpack (READ vllm/v1/engine/core_client.py:705,1208; core.py:2296-2330). EngineCoreProc runs separate input and output socket IO threads feeding `input_queue`/`output_queue`; the busy loop is a single Python thread (READ core.py:1863-1874).
- Busy loop: `_process_input_queue` (blocks when idle), `_process_engine_step` -> `step_fn`, outputs pushed to the output queue, `post_step` (READ core.py:1889-1966). If nothing executed but requests remain, `time.sleep(0.001)` to yield GIL to KV transfer threads (READ core.py:1961-1964).
- `step()` = schedule -> `execute_model(non_block=True)` -> grammar bitmask computed while GPU runs -> wait -> `sample_tokens` -> `update_from_output` (READ core.py:699-729). Model execution and sampling are two separate executor calls so the grammar bitmask overlaps the forward.
- Async scheduling = batch queue of depth `pp_size + async_scheduling_depth - 1` (default depth 2) (READ vllm/config/vllm.py:682-688; config/scheduler.py:305). `step_with_batch_queue` schedules the next batch before the previous one's output is back; filling the queue has priority over collecting outputs (READ core.py:761-890). The AsyncScheduler adds output placeholders (`num_output_placeholders`, spec placeholders `-1`) so the scheduler can plan step N+1 without step N tokens (READ v1/core/sched/async_scheduler.py:18-57). Steps that need structured-output tokens from the previous step are deferred (`deferred_step`) (READ core.py:821-826,862-888).
- Workers: MultiprocExecutor broadcasts SchedulerOutput to worker processes through a shared-memory `MessageQueue` (`rpc_broadcast_mq`), responses through per-worker MQs (READ v1/executor/multiproc_executor.py:175-202,517-519).
- GPU->CPU output copy runs on a dedicated copy stream with an event; `get_output()` syncs only that event (READ v1/worker/gpu/async_utils.py:118-203).
- GC heap frozen after startup to cut GC pauses (READ core.py:286-290).

## D2 Scheduler
- No prefill/decode phases: each request has `num_computed_tokens` chasing `num_tokens_with_spec`; one rule covers chunked prefill, prefix hits, spec decode (READ scheduler.py:804-813).
- Token budget `max_num_scheduled_tokens`; RUNNING requests scheduled first, then WAITING (READ scheduler.py:828,876-877,1212). `long_prefill_token_threshold` caps a chunk, adaptive: lifted when only one request exists (READ scheduler.py:867-874,3504-3509).
- Hybrid models: `_mamba_block_aligned_split` clips prefill chunks to end on Mamba block boundaries so recurrent state can be checkpointed for prefix caching (READ scheduler.py:646-690,925-928).
- Preemption = recompute: frees blocks, sets `num_computed_tokens = 0`, prepends to waiting (READ scheduler.py:2056-2102). Victim is lowest priority (PRIORITY) or last running (FCFS) (READ scheduler.py:1009-1015). Policies: only `fcfs` and `priority` (READ v1/core/sched/request_queue.py:14-18; config/scheduler.py:201).
- Async-mode bookkeeping for preempted requests: in-flight tokens marked stale, drained per step (READ scheduler.py:2080-2094).
- Session/agent awareness: absent in scheduler (searched `session` in scheduler.py: none relevant); kv_offload ReqContext carries a session id (DOC v1/kv_offload/ARCHITECTURE.md:62-66).

## D3 KV memory
- Default block size 64 tokens (READ config/cache.py:201,514), backends may choose otherwise (`update_block_size_for_backend`, READ platforms/interface.py:797).
- BlockPool: all blocks preallocated, a doubly-linked free queue that also holds eviction candidates (ref_cnt==0 cached blocks), `cached_block_hash_to_block` dict, a null block 0 (READ v1/core/block_pool.py:107-177). Free: uncached blocks prepended (LIFO, locality), cached appended (LRU) (READ block_pool.py:833-875). Eviction happens lazily on allocation (READ block_pool.py:702-743).
- Prefix cache is a flat hash map, not a tree. Block hash = `hash_fn((parent_hash, tuple(token_ids), extra_keys))` chained from `NONE_HASH` (READ kv_cache_utils.py:746-775). Default algo `sha256` over pickle (READ config/cache.py:291; utils/hashing.py:26-41). NONE_HASH seed is a fixed string for crypto hashes and random for xxhash, so cross-instance sharing requires sha256 (READ kv_cache_utils.py:112-155).
- Hybrid allocator: one SingleTypeKVCacheManager per KV group type (Full, SlidingWindow, ChunkedLocal, Mamba, CrossAttention, sparse variants) (READ single_type_kv_cache_manager.py:48-3453 class list). HybridKVCacheCoordinator finds the longest hit by fixed-point iteration: each type may shrink the candidate length until stable; full attention is downward-closed so looked up once (READ kv_cache_coordinator.py:744-830). Every group's block size must be a multiple of `hash_block_size` (READ kv_cache_coordinator.py:652-664).
- MambaManager: with prefix caching, `req_to_blocks[i]` holds the state for token range `(i*B,(i+1)*B]`; per-request needs 2 blocks (prev+current) + spec blocks + checkpoint blocks (READ single_type_kv_cache_manager.py:2061-2130). The worker pre-copies recurrent state across block boundaries before forward (`preprocess_state`) (READ v1/worker/gpu/model_runner.py:2048-2058).
- ReplaySSM (opt-in): for Mamba2 and Gated DeltaNet (Qwen3.5), cache the last B SSM inputs and skip the per-step full-state store, writing the checkpoint only on flush; default B=16 (READ config/cache.py:343-363 docstrings; v1/worker/replayssm_utils.py). SSM state may be int8/fp8 with one fp32 scale per row (READ config/cache.py:337-344).

## D4 KV tiers and persistence
- Two-sided connector contract `KVConnectorBase_V1` (scheduler hooks + worker hooks); connectors: offloading, simple_cpu_offload, lmcache, mooncake, nixl, hf3fs, flexkv, multi (READ dir listing vllm/distributed/kv_transfer/kv_connector/v1/).
- Native offload: CPU primary tier, secondary tiers (fs, obj, p2p, kvcr) via the CPU tier, plus an FS direct path (GDS) without CPU staging (DOC v1/kv_offload/ARCHITECTURE.md:9-27).
- Survives restart: FS tier writes files named by block-hash hex under `<root>/<model>_<sha256(config fields)[:N]>/`, the namespace hashing model name, tokens_per_hash, tp/pp/pcp/dcp, dtype, kv_cache_groups, canonical_format (READ v1/kv_offload/file_mapper.py:24-75,132-160). A `parallel_agnostic` mode collapses layouts (READ file_mapper.py:47-49).
- Failure rule: a tier that is not ready returns MISS or skips the store (DOC ARCHITECTURE.md rule 5). KV load failures policy `recompute` exists (READ scheduler.py:206-207).

## D5 Execution model
- torch.compile ("VLLM_COMPILE") with piecewise splitting at attention ops plus CUDA graphs. Modes: NONE, PIECEWISE, FULL, FULL_DECODE_ONLY, FULL_AND_PIECEWISE (READ config/compilation.py:164-204).
- Model Runner V2 precomputes descriptor tables: decode graphs keyed by (uniform query len, LoRA count, ubatches) indexed by request count; token-keyed graphs for mixed batches; `dispatch` picks the smallest compatible graph else eager (READ v1/worker/gpu/cudagraph_utils.py:285-426,557-601). Spec-decode verify batches are "uniform decode" with q = 1+k (READ model_runner.py:2025).
- Persistent input buffers; host writes are staged (`StagedWriteTensor`, `UvaBackedTensor`) and applied once per step (`apply_staged_writes`) (READ model_runner.py:1965; gpu/sample/trace_replay.py:26-44).
- Drafter multi-step decode is captured as one FULL CUDA graph (`_fused_multi_step_decode`) when attention metadata can be updated on device (READ gpu/spec_decode/autoregressive/speculator.py:118-166,277-290).
- Warmup: capture at startup with memory profiling of graphs (READ cudagraph_utils.py:1045,1154).

## D6 Hardware identification and kernel selection
- Platform detection: built-in probes (tpu, cuda via NVML device count, rocm, xpu, cpu), plus out-of-tree plugins via entry-point group; an OOT plugin wins over built-ins; two activated of the same kind -> RuntimeError; none -> `UnspecifiedPlatform` (READ platforms/__init__.py:231-291). macOS is detected as the CPU platform (`sys.platform.startswith("darwin")`) (READ platforms/__init__.py:193). This plugin interface is how vllm-metal attaches.
- `Platform` is a large class-method interface (116 methods: attention backend class, compile backend, pass manager, KV cache config builder, graph wrapper class, capture grids, device communicator) (READ platforms/interface.py:139-1776). Unknown attributes fall through to `torch.<device_type>` and otherwise log a warning and return None (READ interface.py:1504-1523) — a silent-ish fallback.
- Attention: per-arch priority lists keyed by compute capability, MLA, head count, KV dtype (READ platforms/cuda.py:82-160). Each backend's `validate_configuration` returns named reasons (head_size, dtype, kv dtype, block size, CC, sliding window, batch invariance, ...) (READ v1/attention/backend.py:296-366). User-selected backend that fails -> ValueError with reasons; auto -> highest-priority valid, ValueError listing all reasons if none (READ platforms/cuda.py:462-517). Warns when `--block-size` excluded better backends (READ cuda.py:528-545). Selection cached with `@cache` (READ v1/attention/selector.py:208).
- Linear WNA16 kernels: per-platform priority table (CUDA: CutlassW4A8, Machete, Marlin, Conch, Humming, Triton) with `is_supported(cc)` and `can_implement(config)`; failure lists every reason and raises (READ model_executor/kernels/linear/__init__.py:583-609,1026-1100). Batch-invariant kernels sorted first when that mode is on (READ :1066-1070).
- CUDA graph capability: backends declare `AttentionCGSupport` (ALWAYS/UNIFORM_BATCH/UNIFORM_SINGLE_TOKEN_DECODE/NEVER) (READ v1/attention/backend.py:582-594); the configured mode is downgraded with a `logger.warning` (FULL -> FULL_AND_PIECEWISE / FULL_DECODE_ONLY / PIECEWISE / NONE), raising only when FULL mixed mode meets NEVER (READ config/compilation.py:1555-1640).

## D7 Quantization
- Methods: compressed_tensors (W4A16, W8A8, NVFP4, MXFP4/6/8...), fp8, awq, gptq, modelopt, quark, mxfp4, torchao, turboquant (READ dir layers/quantization/). Dequant is fused in GEMM kernels (Marlin/Machete) for WNA16; `DequantLinearMethod` dequantizes FP8 checkpoints to BF16 once after load (READ layers/quantization/dequant_linear.py:27-37).
- KV cache dtypes: fp8 e4m3/e5m2, per-token-head int4/int8/fp8, turboquant, octave, ultraquant (READ config/cache.py:44-78). A sliding-window recipe can use a different dtype than full attention (READ config/cache.py:517-537).

## D8 Speculative decoding / MTP
- Methods: ngram (CPU and GPU), draft_model, eagle, eagle3, ~30 MTP model types (incl. `qwen3_5_mtp`), dflash, dspark, suffix, single/double_forward (READ config/speculative.py:75-123). Rejection methods: standard, synthetic, block, fly (READ :124).
- Verify: target forward on q=1+k uniform batch, then `rejection_sample` kernel with per-request temperature and GPU seed tensor (READ gpu/spec_decode/rejection_sampler.py:268-340). Async scheduling keeps draft ids on the worker; scheduler uses placeholders (READ core.py:752-759; async_scheduler.py:37-50). Adaptive verification can trim per-request query lengths on device (READ model_runner.py:2034-2042).

## D9 Multi-device and distributed
- TP/PP/DP/EP, decode/prefill context parallel (DCP/PCP), PP microbatch caps (READ scheduler.py:835-836; model_runner.py:2141-2152). PP and async share the batch queue (READ core.py:225-243). DP engine core with its own busy loop running dummy batches to keep collectives aligned (READ core.py:2922). P/D disaggregation through NIXL/Mooncake connectors (READ connector dir listing).

## D10 Determinism and reproducibility
- `VLLM_BATCH_INVARIANT=1`: overrides aten mm/addmm/matmul/linear/bmm/softmax/log_softmax/mean/layer_norm via `torch.library` with Triton persistent kernels (READ model_executor/determinism/batch_invariant.py:1487-1561). Tuned configs fix `block_k` per (N,K) and vary only M-tile by M bucket, so the K-reduction order is independent of batch size (READ batch_invariant_configs.py:14-40). TP all-reduce replaced by all-gather + fixed rank-order fp32 sum kernel (READ batch_invariant.py:1298-1361). NCCL pinned to 1 channel, Tree, Simple proto; TF32 off; cuBLASLt; inductor batch_invariant (READ batch_invariant.py:1584-1637). Attention backends declare `supports_batch_invariance` and are filtered (READ backend.py:358-359).
- Sampling RNG is counter-based: per-request int64 seed (random if unset) plus position, Murmur3/Philox in Triton; spec steps mix the step into high bits (READ gpu/sample/gumbel.py:67-146; sample/states.py:79-83). This makes a sample a pure function of (seed, pos, logits).
- Trace replay: `SamplingParams.trace_decode_token_ids` forces sampled tokens while computing real logprobs; step index derived on GPU from `total_len - prompt_len`, no CPU sync (READ gpu/sample/trace_replay.py:11-60). Applied also to spec verify (READ rejection_sampler.py:333-336).

## D11 Failure behaviour and observability
- Loud: explicit attention backend invalid -> ValueError with reasons (cuda.py:478-488); no kernel for WNA16 -> ValueError with all reasons (kernels/linear/__init__.py:1097-1100); NaN logits -> RuntimeError naming requests (READ v1/worker/utils.py:47-56).
- Silent-ish: CUDA graph mode downgrades with warnings (compilation.py:1360-1430,1576-1640); Platform `__getattr__` returns None with warning_once (interface.py:1504-1523); zentorch import failure falls back to CpuPlatform with warning (platforms/__init__.py:210-228).
- Metrics: Prometheus loggers, iteration details, cudagraph stats, KV cache residency metrics, step timing events (READ v1/metrics/ listing; async_utils.py:30-70). Watchdog fed each step (READ core.py:1950). Config surface: 332 `VLLM_*` env vars (grep count of vllm/envs.py) and ~488 arg registrations in engine/arg_utils.py (grep count; approximate).

## D12 What is distinctive and worth taking
1. Split execute/sample calls with a depth-2 batch queue and scheduler placeholders: CPU plans step N+1 while GPU runs N; structured-output steps deferred only when needed. core.py:761-890, async_scheduler.py. For us: ticketed engine shell can issue ticket N+1 before N's tokens are known. READ.
2. Hybrid fixed-point prefix-hit across heterogeneous groups (full attention downward-closed, Mamba only at checkpoint boundaries) plus scheduler chunk clipping to Mamba block edges. kv_cache_coordinator.py:744-830, scheduler.py:646. Directly matches our 18 GDN + 6 attention layout and snapshot store. READ.
3. ReplaySSM: keep a ring of last B SSM inputs instead of storing full state every step; flush checkpoint at block edges. config/cache.py:343-363. Fewer bytes per token for GDN layers. READ (docstring + utils; kernels not read).
4. Graph dispatch tables precomputed per (q-len, reqs) with an explicit eager descriptor fallback. cudagraph_utils.py:285-601. Template for our persistent step programs keyed by shape bucket. READ.
5. Named-reason validation for every backend/kernel (`validate_configuration`, `is_supported`/`can_implement`) and refusal when the user forced one. backend.py:296-366, cuda.py:462-517. Matches our "refuse with a named hole"; their auto path still silently picks a lower priority. READ.
6. Batch invariance by fixing K-split per shape and fixed-order all-reduce; counter-based RNG keyed (seed,pos); trace replay. batch_invariant.py, gumbel.py, trace_replay.py. Basis for our determinism/replay oracle. READ.
7. Disk KV namespace = sha256 of the layout-determining config fields; block files named by chained hash. file_mapper.py:24-160. Gives restart-survival with safe invalidation. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-vllm
- aspect: inference server engine (scheduler, paged KV, hybrid state, graphs, platform plugins)
- title: vLLM v1 engine and Model Runner V2
- authors: vLLM project contributors
- venue: open-source repository
- date: 2026-12-15 (pinned commit)
- links: https://github.com/vllm-project/vllm
- evidence: code (pinned ce21d7a1b7a13b650558eb072275adce1b81ae4f)
- claims: async scheduling overlaps CPU scheduling with GPU execution; hybrid KV coordinator supports Mamba/GDN prefix caching; batch-invariant mode yields batch-size-independent outputs (READ mechanisms; no numbers measured)
- value_to_us: high for D1/D3/D10 patterns; platform plugin interface is the attach point for Metal backends
- disposition: adopt patterns 1,2,4,5,6,7; evaluate 3 for GDN layers
- repro: n/a (no builds run)
- conflicts: default block size 64 vs our 16-token pages; vLLM hash is pickle+sha256 of (parent, tokens, extra) not raw bytes
- read_by: Claude (cloud session, subagent), 2026-12-15
