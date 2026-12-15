# exo — pinned a60b95698ca81737d367443674dd5563cbc9559b (2026-11-06), repo https://github.com/exo-explore/exo
Scope read: src/exo/utils/info_gatherer/{info_gatherer,system_info,macmon}.py (full), src/exo/master/{placement,placement_utils}.py (placement fully, utils partly), src/exo/shared/types/{profiling,backends}.py, shared/models/model_cards.py (ModelCard), worker/runner/runner.py (full), worker/runner/llm_inference/batch_generator.py (BatchGenerator), worker/engines/mlx/{cache,constants,utils_mlx}.py, generator/{batch_generate,generate}.py (submit, prefill, pipeline prefill), sharding/pipeline.py (first/last layers), patches/opt_batch_gen.py (docstrings + step), worker/disaggregated/protocol.py, rust/networking/src/{discovery,swarm}.rs (headers). About 3.5k lines read. Python on top of mlx / mlx-lm; Rust (zenoh) for membership and transport.

## D1 Process/thread topology and the step loop
- Each node runs one process with master (if elected), worker, API and an InfoGatherer; master is elected among nodes (READ src/exo/main.py:84, 210, 332-393) and keeps an indexed event log that every node applies (READ src/exo/master/main.py:60, 653).
- Each model instance shard is a separate runner subprocess (AsyncProcess) supervised by the worker; shutdown waits 3 s, SIGTERM, 5 s, SIGKILL (READ src/exo/worker/runner/supervisor.py:87, 334).
- Inside the runner a task-reader thread pushes tasks onto a queue.Queue; the main thread runs a state machine Idle→Connecting→Connected→Loading→Loaded→WarmingUp→Ready→Running (READ src/exo/worker/runner/runner.py:162-177, 233-311). Out-of-order tasks raise ValueError (READ runner.py:308-311).
- Step loop: `while self.active_tasks: results = self.generator.step()`; after each step at most ONE new work item is pulled with get_nowait (READ runner.py:345-388). Owner of the step is the runner's Python thread.
- Multi-rank agreement: each step without a queue does `mx_all_gather_tasks` so every rank enqueues the same tasks in task-id order, "preventing TP collective deadlocks"; cancellations agreed the same way, cancel-all via an `all_sum` on a CPU stream (READ batch_generator.py:438-461, utils_mlx.py:855-862, 889).
- Only rank 0 emits text chunks (READ batch_generator.py:530-535).

## D2 Scheduler
- No token-budget scheduler. Admission: while queue and active < EXO_MAX_CONCURRENT_REQUESTS (default 8) (READ batch_generator.py:473; shared/constants.py:114).
- Prefill is done synchronously inside `submit` for one request at a time (prefix lookup, then `prefill()` with step 4096) before the request is inserted into mlx-lm's BatchGenerator for decode with only its last 2 tokens (READ generator/batch_generate.py:127-338, esp. 245-254, 312-318). So a long prefill stalls all decodes (no chunked-prefill interleave).
- Decode batching is mlx-lm's BatchGenerator (`prefill_step_size=4096`) (READ batch_generate.py:109-113). No preemption, priority or session awareness found (absent; searched: preempt, priority, session in worker/).
- Context-length refusal before any collective (READ batch_generate.py:163-166; worker/runner/context_length.py).

## D3 KV memory
- No paging. KV is mlx-lm's contiguous KVCache/RotatingKVCache/ArraysCache per request (READ cache.py:10-16).
- Prefix cache `KVPrefixCache`: Python lists of (prompt tokens, deep-copied whole cache, SSM snapshots, media regions); lookup is a linear scan computing longest common prefix against every entry (READ cache.py:187-198, 305-318). No hash or radix.
- Eviction: LRU by access counter, when memory fraction exceeds a RAM-tiered threshold (0.70 under 32 GB up to 0.85 at 128 GB), more than 64 entries, or bytes over RAM/10 (READ cache.py:35-59, 217-219). The comment documents why: ~300 entries made a node generate at a third of starting speed (READ cache.py:50-53).
- Hybrid/recurrent: during prefill a full snapshot of every non-trimmable entry (ArraysCache, RotatingKVCache, non-trimmable CacheList, DeepseekV4Cache) is copied at each progress callback, i.e. each 4096-token chunk (READ generate.py:311-318; cache.py:132-155). On a prefix hit for a hybrid model the cache is restored to the nearest snapshot at or before the match; no usable snapshot means a fresh cache, full re-prefill (READ cache.py:326-337, 158-168).
- Prefill trims 2 tokens after a 1-token generate; for SSM layers it restores `snapshots[-2]` instead of trimming (READ generate.py:379-391).
- Media-aware prefix match: the match is truncated at the first image region whose content hash differs (READ cache.py:358-380).
- Prefix saved only if hit length ≥ max(1000, system prompt tokens) (READ batch_generate.py:278-291).

## D4 KV tiers and persistence
- No CPU/SSD tier, no persistence across restart (absent; searched: ssd, disk, offload, safetensors in engines/mlx/cache.py and generator/).
- Cross-node KV transfer exists for disaggregated prefill (env ENABLE_DISAGGREGATION, default false) (READ shared/constants.py:112). Wire format: msgpack Header{request_id, model_id, num_layers, dtype, start_pos} then stream of KVChunk{layer_idx, num_tokens, n_heads, head_dim, dtype, keys bytes, values bytes} and ArraysState{layer_idx, arrays} for recurrent state, Done, Error (READ worker/disaggregated/protocol.py:1-60). Used only when uncached tokens > 1000 and a prefill_endpoint is set; failure falls back to local prefill with a warning (READ batch_generate.py:64, 216-242).

## D5 Execution model
- Pure MLX lazy graphs rebuilt per step through mlx-lm; no mx.compile in the step path found (absent; searched: mx.compile in worker/engines/mlx/generator, runner/).
- Warmup runs a short generation and also calibrates `check_for_cancel_every` (READ batch_generator.py:421-427).
- Patched mlx-lm step (`apply_batch_gen_patch`) keeps log-probs as one [B,V] array, async-evals the step, and forces evaluation of lazily-updated cache metadata (left_padding, lengths, offset): without it each update chains onto the last and Qwen3.5 linear-attention runs hit Metal's resource limit and crash "within an hour" (READ engines/mlx/patches/opt_batch_gen.py:58-81, 84-170, 210-213).
- All GPU work forced onto one generation stream because with MLX_METAL_FAST_SYNCH two GPU streams waiting on each other deadlock in TP (READ utils_mlx.py:865-876; opt_batch_gen.py:201-207).
- Model load evaluates layers one by one for progress; wired limit set to Metal's max_recommended_working_set_size (warning if model > 0.9 of it) (READ utils_mlx.py:233-253, 818-840).

## D6 Hardware identification and kernel selection
- Probed at runtime: model and chip via `system_profiler` text parse (READ system_info.py:135-165); OS version/build; GPU working set via `mx.device_info()["max_recommended_working_set_size"]` (READ system_info.py:41-52); RAM/swap via psutil, or macmon JSON on macOS (GPU usage %, freq, temp, power) with psutil fallback if macmon is missing or its preflight fails (READ info_gatherer.py:410-444, 583-592; macmon.py:37); network interfaces and Thunderbolt topology via `networksetup`, `ifconfig`, `system_profiler` (READ info_gatherer.py:47-160, 491-515); RDMA via `rdma_ctl status` (READ info_gatherer.py:214-233); disk space of the models dir (READ info_gatherer.py:324-335).
- Backends: always MlxCpu; MlxMetal if darwin; MlxCuda and Vllm if pynvml reports ≥1 device (READ info_gatherer.py:358-384; shared/types/backends.py). No other capability bits (no GPU family, no bf16 flag, no flops).
- FLOPS and bandwidth are NOT probed: `# TODO: flops_fp16: float` (READ shared/types/profiling.py:73-80). Link speeds are not measured: interface priority is a fixed table (ring: thunderbolt > maybe_ethernet > ethernet > wifi; RDMA coordinator: ethernet first) with "TODO: Profile and get actual connection speeds" (READ master/placement_utils.py:339-378).
- Partition decision (READ master/placement.py:298-546): usable memory = min(ram_available, gpu_working_set) minus memory of runners still loading (only their unloaded layers) (READ placement.py:223-295); candidate cycles from topology with ≥ min_nodes; filter by sum of free memory ≥ model resident_size (weights only; KV not budgeted) (READ placement_utils.py:21-37; model_cards.py:207-209); tensor sharding further requires hidden_size and kv_heads divisible by node count and each node to hold resident/len(cycle) (READ placement.py:353-395); keep smallest cycles; require every node to share a backend with the instance type (MlxRing: Metal/CUDA/CPU; MlxJaccl: Metal only) (READ placement.py:73-76, 412-433); Jaccl requires RDMA cycle and rdma_ctl enabled on every node (READ placement.py:443-454); prefer cycles containing a leaf node; tie-break by download progress then total free memory (READ placement.py:456-478). Single node forces Pipeline+Ring (READ placement.py:480-487).
- Layer split: largest-remainder proportional to each node's available memory, min 1 layer per node, then verify each node's share fits (READ placement_utils.py:47-122). Compute speed plays no role.
- Unsupported cases refuse with a named message (e.g. "Not enough memory: X needs N GB, but connected nodes can use at most M GB", "No tensor sharding found ...", "Requested RDMA (MlxJaccl) but no RDMA-connected cycles available") (READ placement.py:152-198, 371-454). Per-model-family placement rules (tensor_parallel_divides, pipeline-unsupported ids, multi_node_pipeline_error) come from a spec registry keyed by config.json model_type (READ placement.py:352, 396-408; models/spec_registry.py:77).
- Kernel selection: none of its own; whatever mlx / mlx-lm do. Distributed backend chosen by instance type: `mx.distributed.init(backend="ring"|"jaccl", strict=True)` (READ utils_mlx.py:103-156).

## D7 Quantization
- Weights: whatever the checkpoint is (mlx affine); QUANTIZE_MODEL_MODE="affine" constant (READ engines/mlx/constants.py). Dequant inside mlx quantized matmul.
- KV quant: KV_BITS=None by default, passed to mlx-lm `maybe_quantize_kv_cache` in prefill (READ constants.py; generate.py:198-203, 366-367). ATTENTION_KV_BITS=4 constant exists; use not traced (UNREAD).

## D8 Speculative decoding / MTP
- Absent in the generation path (searched: draft, speculative, mtp in worker/engines/mlx/generator and runner/llm_inference).

## D9 Multi-device and distributed
- Pipeline parallel: first layer of rank r>0 does `mx.eval(x); recv_like; mx.eval` to keep distributed ops on CPU (no GPU watchdog), last layer evals, sends to r+1, and on decode does all_gather so every rank gets logits; `mx.depends(cache.keys, output)` ties send to cache (READ sharding/pipeline.py:61-173).
- Pipelined prefill: rank r does r leading dummy iterations, N real chunks, s-1-r trailing dummies so stages overlap; step size divided by min(4, world) (READ generate.py:165-280).
- Tensor parallel via `tensor_auto_parallel` all-to-sharded / sharded-to-all weight rewriting (READ auto_parallel.py:82-145, names only).
- Transport: Rust zenoh session; IPv6 multicast discovery group ff12::e0a1:de89 with "EXO" magic and nonce replies (READ rust/networking/src/discovery.rs:24-30); MLX ring over TCP or JACCL over Thunderbolt RDMA for tensors.
- Disaggregated prefill (see D4).

## D10 Determinism and reproducibility
- `mx.random.seed(seed)` with seed default 42, called at each submit; this is a process-global seed, so concurrent batched requests share one RNG stream (READ batch_generate.py:193-194). No batch-invariance work found (absent; searched: invariant, determin).
- Cross-rank determinism of task order is enforced by all_gather sorted by task id (READ batch_generator.py:438-444).

## D11 Failure behaviour and observability
- Placement refuses loudly with human messages (D6). Runner failures mapped to short user-facing codes (OUT_OF_MEMORY, GPU_TIMEOUT, DEVICE_DISCONNECTED, MODEL_STALLED) (READ worker/runner/failures.py:1-37).
- Silent-ish fallbacks: vision preprocessing failure → text-only with a warning (READ batch_generate.py:155-158); vision weight load failure disables vision (READ utils_mlx.py:286-290); remote prefill failure → local (READ batch_generate.py:239-242); macmon missing → psutil (READ info_gatherer.py:587-590).
- Config surface: env constants (EXO_MAX_CONCURRENT_REQUESTS, EXO_MEMORY_THRESHOLD, EXO_PREFIX_CACHE_MAX_ENTRIES/BYTES, ENABLE_DISAGGREGATION) plus hardcoded constants file with "TODO: Do we want so many constants?" (READ constants.py:1-2).

## D12 What is distinctive and worth taking
1. Memory-proportional layer allocation with largest-remainder rounding and a per-node fit check, capped by Metal's recommended working set (not raw RAM). Clean, labelled refusal strings. Code: placement_utils.py:47-122, placement.py:223-236. For us: the resolver's "usable memory" rule should be min(free RAM, recommendedMaxWorkingSetSize) minus pending loads, and must add KV (exo forgets KV). READ.
2. `memory_once_loaded`: count only not-yet-loaded layers of runners still loading, so concurrent placements do not double-book (placement.py:260-295). READ.
3. Snapshot-at-chunk-boundary for recurrent state, restore nearest snapshot ≤ match; no snapshot → full re-prefill (cache.py:132-168, 326-337; generate.py:311-318). Matches our snapshot-store design; their cadence is the 4096 prefill chunk. READ.
4. Lazy MLX cache metadata must be force-evaluated each step or Qwen3.5 GDN runs leak Metal buffers and crash in about an hour (opt_batch_gen.py:58-81). Direct warning for our 8 GB M1 Qwen3.5 box if we ever run an MLX baseline; for our engine, keep per-sequence offsets as host-side integers. READ.
5. Single generation stream to avoid cross-stream GPU spin deadlocks under fast-synch (utils_mlx.py:865-876). READ.
6. Rank agreement on task order via all_gather of task ids each step (batch_generator.py:438-461): a cheap determinism primitive for multi-rank replay. READ.
7. Negative lesson: hardware identification is RAM + chip string + backend presence only; FLOPS/bandwidth are a TODO (profiling.py:74). Our resolver should go further. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-exo
- aspect: distributed placement, hardware identification, MLX engine integration
- title: exo source audit (master placement, runner step loop, prefix cache with SSM snapshots)
- authors: exo-explore (exo labs)
- venue: GitHub source
- date: 2026-11-06 (pinned commit)
- links: https://github.com/exo-explore/exo
- evidence: code (pinned a60b95698ca81737d367443674dd5563cbc9559b)
- claims: memory-proportional pipeline sharding over topology cycles; Metal working-set cap; recurrent-state snapshots for prefix reuse; disaggregated prefill over msgpack KV stream
- value_to_us: medium-high for the resolver's memory rules and recurrent snapshot reuse; low for kernels (none of its own)
- disposition: take ideas 1-6; do not copy hardware probe (too thin)
- repro: not run (read-only audit)
- conflicts: README.md:26 (DOC) says the split "takes into account device resources and network latency/bandwidth between each link"; code uses free memory only and a fixed interface-type priority table (placement_utils.py:358-378 TODO, profiling.py:74 TODO)
- read_by: Claude (cloud session, subagent), 2026-12-15
