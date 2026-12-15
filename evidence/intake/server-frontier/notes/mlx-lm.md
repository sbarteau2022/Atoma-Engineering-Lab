# mlx-lm — pinned c99e51b51c2914022b053df4c9dab71de7cfe123 (2026-12-14), repo https://github.com/ml-explore/mlx-lm
Scope read: `mlx_lm/server_v2/engine/{core,generations,distributed,protocol,settings}.py` fully; `server_v2/chat/rendering.py` (checkpoints); `mlx_lm/generate.py` generate_step, speculative_generate_step, PromptProcessingBatch, GenerationBatch, BatchGenerator (~900 of 2258 lines); `mlx_lm/server.py` ResponseGenerator._generate and ModelProvider (~450 lines); `mlx_lm/models/cache.py` KVCache, BatchKVCache, ArraysCache, PromptTrie, LRUPromptCache, save/load (~700 lines); `kernels/gated_delta.py` dispatch; `layers/recurrent.py`, `layers/attention.py`; `utils.py` load/quantize paths; `models/qwen3_5/model.py` make_cache. Two servers exist: `server.py` (v1, threaded HTTP) and `server_v2` (new, asyncio + one engine thread). Both build on `BatchGenerator`.

## D1 Process/thread topology and the step loop
- server_v2: one process. The asyncio loop owns HTTP; one `ThreadPoolExecutor(1, "mlx-lm-engine")` thread owns every MLX call (READ `server_v2/engine/core.py:111`, docstring `:70-81`). The threads share only a `collections.deque` of commands (`_Submit | _Cancel | _Close`, `core.py:41-64`) and the event list a step returns. The step task awaits `run_in_executor(self._worker.advance)` per step (`core.py:284-298`), so the loop is free while the GPU works; when idle it awaits an `asyncio.Event` (`core.py:300-306`). Per-request `asyncio.Queue` receives each step's events in batch (`core.py:313-325`).
- Model state is evaluated on the loop thread before start because "the worker thread cannot evaluate, e.g. RoPE" (READ `core.py:124-125`): MLX streams are thread-local.
- Step order inside `_Worker._step` (READ `core.py:508-517`): remove dropped rows (and store their caches into the prompt store), prefill up to `prefill_step_size` tokens, then one decode token per row. When idle with no commands it calls `mx.synchronize(); mx.clear_cache()` (`core.py:402-406`).
- CPU/GPU overlap is by MLX lazy eval + `mx.async_eval`: in `GenerationBatch._step` the next token graph is built and `async_eval`'d before the current one is `.tolist()`'d (READ `generate.py:1460-1519`, `async_eval` at `:1510`, `mx.eval(inputs...)` at `:1515`). This is a one-step lookahead: host builds step N+1 graph while GPU computes step N. Same pattern in single-stream `generate_step` (`generate.py:477-495`). Prefill chunks also only `async_eval` so the decode step queues behind (`core.py:583-587`).
- server.py (v1): `ThreadingHTTPServer` + one generation `Thread` reading a `queue.Queue` (READ `server.py:17-21, 543-557`). Requests that cannot batch (draft model, kv-bits, seed, images) force a "drain" of the batch and are served sequentially (`server.py:768-773, 818-821, 934-939`).
- A dedicated thread-local stream `generation_stream = mx.new_thread_local_stream(...)` (READ `generate.py:245`); v2 uses the default stream of the worker thread (`generations.py:134`).

## D2 Scheduler
- v2 is FCFS: `_waiting` deque; one request prefills at a time (`_prefilling`, READ `core.py:363-365, 519-531`). Per step a prefill token budget (`prefill_step_size`, default 512, `settings.py`) is spent across consecutive requests in arrival order; the next starts only if a decode row is free (`core.py:527-529`). Chunks also end at prompt-cache checkpoints (`_chunk_end`, `core.py:814-823`). The last prompt token is always left for the decode batch (`core.py:555-556, 574-579`).
- Decode rows capped by `decode_concurrency` (default 32). No preemption, no priority, no fairness beyond FCFS. Cancel of a prefilling request keeps its partial cache in the prompt store (`core.py:500-501`).
- BatchGenerator (`generate.py:1617-1990`): decode first, then if the decode batch is not full, admits up to `prefill_batch_size` new sequences into a prompt batch, prefilling all of them together, padded (`generate.py:1888-1965`). Prompts in a prompt batch are right-padded and the cache `prepare(right_padding=...)`/`finalize()` fixes positions (`generate.py:1268-1314`). Decode batch rows are left-padded `BatchKVCache` (`models/cache.py:880-935`).
- Session/agent awareness: READ `server_v2/chat/rendering.py:239-309`. The renderer re-renders the chat with placeholder next turns (assistant+user, and for a tool result the "next agent step keeps the reasoning") and takes the common token prefix to compute where the NEXT request will diverge; those positions become `SYSTEM`/`USER` checkpoints in the request. This is explicit agent-loop awareness for prefix reuse.
- v1 `TimeBudget` (READ `server.py:345-383`) caps how long the gen thread loops before polling for new requests (0.5 s); in distributed mode it adapts iteration count via an `all_sum` of loop times every 10 loops so ranks agree.

## D3 KV memory
- No paging. `KVCache` is a contiguous per-layer tensor grown by `step = 256` tokens with `mx.concatenate` (READ `models/cache.py:339-370`). `BatchKVCache` is the same, batch-dim, left-padded, with per-row `offset`/`left_padding` arrays (`cache.py:880-935`). Joining a batch pads both caches to right-justify (`extend`, `cache.py:1001-1045`); `merge` copies every row into a new zeroed tensor (`cache.py:1057-1086`). docs: "The decode batch pads each request to the longest one... Paged attention, which does not pad, will be explored in the future" (DOC `SERVER_V2.md`).
- Recurrent state: `ArraysCache(size=2)` per gated-delta layer (conv state + recurrent state), `KVCache` for full-attention layers (READ `models/qwen3_5/model.py:307-308`). ArraysCache supports batch `filter/extend/extract/merge` and padding masks (`cache.py:596-723`). Gated-delta state is float32 (`layers/recurrent.py:180`).
- Prefix cache = `LRUPromptCache` over a token trie `PromptTrie` (dict-of-dicts per token, READ `cache.py:1508-1603`). Lookup returns exact, longest stored shorter prefix, or shortest stored longer entry; a longer entry is used only if the cache is trimmable, by deepcopy then `trim` (`cache.py:1658-1678`). Every hit is a `copy.deepcopy` of the whole cache (`cache.py:1662, 1670, 1677`); MLX arrays are immutable so this copies references until written, but the store entry is a whole-prompt snapshot, not shared blocks.
- Insert removes stored prefixes of a trimmable entry (they are redundant) (`cache.py:1704-1709`). Eviction: separate LRU deques per type `assistant`, `user`, `system`; `pop` evicts from the earliest type in that order whose LRU is at least as long as the next (`cache.py:1611-1641`) — system-prompt snapshots outlive assistant ones. Bounds: `max_size` entries and `max_bytes`.
- Hybrid handling (the key point for us): v2 probes if every layer is plain `KVCache` (`_all_trimmable`, `core.py:759-767`). If not (gated-delta or rotating), the prefill stores a deep-copied snapshot at every checkpoint position (`_store_checkpoint`, `core.py:596-601`; `_checkpoints_to_store`, `core.py:796-811`) and at the prompt end. If trimmable, only the SYSTEM checkpoint is stored because the final entry can be trimmed to serve user checkpoints. All ranks must agree on trimmability or startup fails (`core.py:770-777`).
- Finished/cancelled rows' caches are extracted from the batch and inserted with their full token list (`core.py:511-512`, `generations.py:186-198`) — conversations naturally re-hit.

## D4 KV tiers and persistence
- No CPU/SSD tier and no cross-node transfer in the engine (searched `offload|ssd|disk|swap` in server_v2 and cache.py: absent). Persistence exists only as a tool: `save_prompt_cache`/`load_prompt_cache` write cache `state` arrays plus class names and scalars to `.safetensors` (READ `cache.py:43-112`), used by `cache_prompt.py`. Format = safetensors + metadata of class names; restore via `globals()[c].from_state` (`cache.py:108`).

## D5 Execution model
- Lazy graph rebuilt each step in Python; no persistent step program. Per step the model `__call__` rebuilds the graph and `async_eval` dispatches it.
- `mx.compile` is used only on small elementwise pieces and samplers (READ `sample_utils.py:137,162,212,232,271`; `layers/common.py:26-58` shapeless; `layers/recurrent.py:26,31,55,193`). Samplers compile with `inputs/outputs=mx.random.state`. v2 caches one sampler per distinct parameter tuple with `lru_cache(256)`; a TODO notes "each new value compiles again, and its graph is never freed" (READ `core.py:854-877`). Batch samples in one call only when all rows share the same sampler object (`generate.py:1491-1500`), otherwise per-row slices.
- Custom kernels via `mx.fast.metal_kernel` (runtime-JIT Metal source strings): gated delta (`kernels/gated_delta.py:121,216,343`), ssm, bitlinear, sparse attention, expert routing (`kernels/`).
- Warmup: v2 `_probe_model` runs one forward of `KVCache.step` (256) zero tokens to learn vocab size and trimmability (READ `core.py:742-751`).
- Memory: `maybe_set_recommended_wired_limit` sets `mx.set_wired_limit(max_recommended_working_set_size)` (READ `utils.py:61-70`; used `generate.py:249-283`, `generate.py:1669`), so weights stay wired. `mx.clear_cache()` after each prefill chunk (`core.py:587`) and every 512 decode steps (`generate.py:1899`) / 256 single-stream (`generate.py:490`).

## D6 Hardware identification and kernel selection
- Hardware probing is minimal: `mx.device_info()["max_recommended_working_set_size"]` for wired limit and a >90% warning (READ `generate.py:260-274`). Kernel choice happens in model code by shape/dtype checks.
- Gated delta dispatch (READ `kernels/gated_delta.py:361-426`): packed kernel if `mask is None and g.ndim==3 and Dk==128 and Dv%8==0 and g,state float32` and env `MLX_GDN_PACKED!=0`; else vectorized/masked/plain simd_sum kernels. The packed kernel is "bitwise-identical by construction to an explicit-tree comparator kernel that the tests pin it against" (`gated_delta.py:16-21`; comparator `gated_delta_kernel_xtree` `:429-461`).
- Silent fallback: `gated_delta_update` drops to pure-ops `gated_delta_ops` when not on GPU, Metal unavailable, or `Dk % 32 != 0` (READ `layers/recurrent.py:182-190`). Same for SSM (`recurrent.py:333-337`). No log.
- Attention: `mx.fast.scaled_dot_product_attention`, or the quantized path when the cache has `bits` (READ `layers/attention.py:74-103`); quantized SDPA refuses sinks loudly (`:84-85`).

## D7 Quantization
- Weights: MLX `nn.quantize` with modes `affine`, `mxfp4`, `mxfp8`, `nvfp4`; converts AWQ/GPTQ, compressed-tensors, ModelOpt NVFP4 (refuses other algos loudly), fp8 ue8m0 32x32 -> mxfp8 kept packed (READ `utils.py:467-545`). Per-layer overrides via `config["quantization"][path]` (`utils.py:469-471`). Optional activation quantization only for nvfp4/mxfp8 (`utils.py:547-556`). Dequant happens inside `mx.quantized_matmul` kernels (see mlx.md).
- KV quant (v1 only): `--kv-bits` converts `KVCache` -> `QuantizedKVCache` once `offset >= quantized_kv_start` (READ `generate.py:316-321`); attention then runs two `mx.quantized_matmul` (QK^T, PV) with a full softmax in between (`layers/attention.py:28-71`) — not fused. kv-bits makes a request non-batchable (`server.py:768-773`); v2 does not support it (DOC SERVER_V2.md).

## D8 Speculative decoding / MTP
- Draft-model speculation, single stream only (READ `generate.py:496-676`). Refuses a non-trimmable target cache loudly (`generate.py:553-557`) — so hybrid gated-delta models cannot speculate here.
- Verify: target model is called once on `[y, draft...]` (num_draft+1 tokens) (`generate.py:577-580, 638-639`) — a matrix (qmm) pass, not a vector pass. Acceptance is exact token equality of target's sampled token vs draft token (`generate.py:644-656`), not rejection sampling. Rewind by `trim_prompt_cache` on both caches (`generate.py:608-610`).
- Drafts are not batched: a draft model disables batching in v1 (`server.py:476-479`); v2 does not support drafts.
- MTP: MTP weights are dropped at load (READ `models/qwen3_next/checkpoint.py:41`, same pattern in other checkpoint.py files). No MTP decoding.

## D9 Multi-device and distributed
- `sharded_load` supports tensor parallel (`model.shard(group)`) or pipeline (`model.model.pipeline(group)`) (READ `utils.py:701-801`). Pipeline stages pass hidden states with `mx.distributed.send`/`recv_like` (e.g. `models/deepseek_v3/model.py:50-57`).
- v2 distributed: rank 0 takes requests; every step it pickles its command list and broadcasts via two `all_sum`s (size then bytes) (READ `server_v2/engine/distributed.py:13-31`, called `core.py:456-461`). All ranks then run identical steps. Seeds synchronized via `all_sum` of random state (`distributed.py:52-58`). Cache sizes use `all_max` so stores evict identically (`core.py:612-613`).

## D10 Determinism and reproducibility
- Ranks sample identically because seeds are synced (`distributed.py:52-58`). Request `seed` with temperature>0 is unsupported in v2 (DOC SERVER_V2.md); in v1 a `seed` makes the request non-batchable (`server.py:771`). No batch invariance work: padded batches and per-row masks change reduction shapes (absent, searched `batch_invariant|deterministic` in mlx_lm: no hits in engine).
- The packed gated-delta kernel is pinned bitwise to an explicit reduction tree (`kernels/gated_delta.py:16-21`) — a determinism contract at kernel level.

## D11 Failure behaviour and observability
- Loud: invalid tokens/top_k/logit_bias -> `InvalidRequestError` (`core.py:692-715`); context overflow -> `ContextLengthExceededError` with numbers (`core.py:718-739`); unbatchable cache classes refuse at startup with names (`core.py:745-746`); rank trimmability mismatch refuses (`core.py:772-776`); spec decode on non-trimmable cache refuses.
- Engine state machine NEW/OK/CLOSED/FAILED (`core.py:32-38`); `/health` returns 503 with "stalled" when `seconds_since_step` exceeds `stall_timeout` 60 s (`core.py:204-208`, `settings.py`). A step exception fails the engine and every open request gets `UnavailableError` (`core.py:262-281`). Per-request token parse errors fail only that request (`core.py:642-648`).
- Silent: gated-delta/SSM ops fallback (D6). Metrics: `BatchGenerator.stats()` counters (prompt/decode time and tokens) (`generate.py:1685-1697`). No Prometheus.
- Config surface v2: EngineConfig 6 fields, GenerationParams ~17 fields, strict pydantic `extra="forbid"` (`settings.py`).

## D12 What is distinctive and worth taking
1. Template-derived prefix checkpoints for agent loops: re-render the chat with placeholder next turns to locate where the next request will diverge, then snapshot recurrent state exactly there (READ `server_v2/chat/rendering.py:239-309`, `core.py:796-823`). For our gated-delta snapshot store this gives snapshot positions without guessing; with 16-token pages we can snapshot at the divergence token, not the page edge.
2. Trimmable vs non-trimmable split: if all layers are plain KV, one final entry serves all shorter prefixes by trim; otherwise snapshot at each checkpoint (READ `core.py:759-811`, `cache.py:1704-1709`). A clean rule for our resolver: "prefix_reuse_mode = trim | snapshot", labelled by cache class.
3. Typed LRU eviction ordering system > user > assistant (READ `cache.py:1611-1641`). Cheap policy that keeps shared system prompts alive.
4. One engine thread owning all GPU work, commands in a deque, events batched per step, health = time since last step (READ `core.py:70-325`). Maps directly onto our ticketed engine shell with a Tokio front end.
5. One-step lookahead async_eval double-buffering of decode (READ `generate.py:1505-1519`) — cheap overlap of host graph build with GPU compute; our persistent program should keep this overlap.
6. Bitwise-pinned fast kernel against an explicit-tree reference kernel with an env kill switch (READ `kernels/gated_delta.py:16-21, 429-461`). Matches our CPU-oracle / determinism approach; but note the silent ops fallback, which we would make loud.
7. Distributed lockstep by broadcasting rank-0 command lists every step with collectives (READ `distributed.py:13-31`) — simple replay log: the per-step command list is a complete deterministic input.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-mlx-lm
- aspect: inference server (Apple MLX, Python)
- title: mlx-lm server/server_v2 and BatchGenerator
- authors: Apple ml-explore team and contributors
- venue: GitHub
- date: 2026-12-14
- links: https://github.com/ml-explore/mlx-lm
- evidence: code (pinned c99e51b51c2914022b053df4c9dab71de7cfe123)
- claims: continuous batching with padded contiguous KV; trie+typed-LRU prompt cache with whole-cache snapshots; template-derived checkpoints for hybrid/recurrent models; draft-model spec decode single-stream only, exact-match acceptance, refuses non-trimmable caches; TP/PP via mx.distributed with rank-0 command broadcast.
- value_to_us: high for agent-aware prefix snapshotting of gated-delta state and the engine-thread shell; low for KV memory layout (no paging).
- disposition: take D12 items 1-4, 7; do not take padded contiguous KV.
- repro: read-only; no runs.
- conflicts: README speaks of paged attention as future; code confirms none.
- read_by: Claude (cloud session, subagent), 2026-12-15
