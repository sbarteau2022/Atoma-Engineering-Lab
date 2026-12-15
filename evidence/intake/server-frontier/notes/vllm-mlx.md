# vllm-mlx — pinned 214eeb3e0ea5174eec28bc2abe82fa822e676a9e (2026-12-01), repo https://github.com/waybarrios/vllm-mlx
Scope read: `vllm_mlx/engine_core.py` engine loop (~250 of 946 lines); `vllm_mlx/scheduler.py` SchedulerConfig, `step`, chunked-prefill and MTP monkey patches, prompt-only and mid-prefill cache saves (~700 of 3896 lines); `memory_cache.py` config + `fetch` (~250 of 2146); `paged_cache.py` header + `compute_block_hash`; `prefix_cache.py` header + `reconstruct_cache`; `ssd_cache.py` header + serializer list; `engine/batched.py` `_compute_prefix_boundary`; `specprefill.py` header; `vllm_platform.py`/`pyproject.toml` entry points; README feature list. Not read: server.py (8.3k lines of HTTP/tool parsing), mllm_* (multimodal), engine/simple.py.

## D1 Process/thread topology and the step loop
- One process. asyncio event loop runs `EngineCore._engine_loop`; each `scheduler.step()` runs on a single-thread `ThreadPoolExecutor("engine-core")` via `run_in_executor`, because "MLX streams exist only in their creating thread, and BatchGenerator captures `generation_stream`" (READ `engine_core.py:221-244, 338-342`). Streams are bound per thread with `bind_generation_streams` (`mlx_streams.py:46-131`).
- On a detected stream/thread mismatch it silently switches the engine to "model-thread stepping", i.e. calling `scheduler.step()` directly on the event-loop thread for the rest of the process (READ `engine_core.py:343-364`), with a warning.
- Per step outputs are pushed to per-request collectors; stream interval batching of text deltas (`engine_core.py:370-412`). After finished requests, `mx.clear_cache()` on the worker (`:414-420`). Every 64 steps, if active memory > `memory_size * (gpu_memory_utilization + 0.05)`, a forced `clear_cache` (READ `engine_core.py:264-281, 317-330`); exceptions there are swallowed (`except Exception: pass`, `:277`).
- The generation engine itself is mlx-lm's `BatchGenerator` (READ `scheduler.py:23`), pinned to `mlx-lm>=0.31.3,<0.32.0` because "0.32 breaks cache/batch APIs" (READ `pyproject.toml:43`). CPU/GPU overlap is therefore mlx-lm's one-step `async_eval` lookahead (see mlx-lm.md).
- It also registers a vLLM platform plugin `vllm.platform_plugins: mlx` (READ `pyproject.toml:132-133`, `vllm_platform.py`), but the served path is its own engine, not vLLM's.

## D2 Scheduler
- `Scheduler.step` (READ `scheduler.py:3269-3406`): process pending aborts, `_schedule_waiting` admits while `len(running) < max_num_seqs` (`scheduler.py:2372`), then one `batch_generator.next()`; generation responses only.
- Config (READ `scheduler.py:64-124`): `max_num_seqs=256`, `max_num_batched_tokens=8192`, `prefill_batch_size=8`, `completion_batch_size=32`, `prefill_step_size=2048`, `chunked_prefill_tokens=0` (off), `mid_prefill_save_interval=8192`, MTP flags. `SchedulingPolicy.PRIORITY` is declared (`:56-61`) but never read by the scheduler (searched `.policy` in scheduler.py: no use; only model_registry uses an unrelated policy).
- Chunked prefill is added by monkey-patching a live `BatchGenerator` instance's `_next` with `_chunked_next`: a partial prefill advances at most `budget` tokens per step and the generation step runs between chunks (READ `scheduler.py:186-210, 359-420`). It imports private mlx-lm helpers with `getattr` fallbacks for version drift (`scheduler.py:210-240`).
- Agent awareness: `_compute_prefix_boundary` tokenizes the prompt twice, once with the last user message replaced by a dummy, and takes the LCP as the boundary where future user suffixes diverge (READ `engine/batched.py:1204-1230`). During chunked prefill the KV is always saved at that boundary and every `mid_prefill_save_interval` tokens, so a disconnected client's partial prefill is reusable (READ `scheduler.py:1655-1690`).
- Error recovery inside step: a `TypeError` matching cache corruption triggers deep reset and rescheduling of running requests with retry; any other exception aborts all running requests with `finish_reason="error"` instead of raising (READ `scheduler.py:3318-3359`).

## D3 KV memory
- Live decode KV is mlx-lm's contiguous `BatchKVCache` (no paged attention kernel; searched `paged_attention|block_table` in attention.py/engine: none on the decode path). The "paged KV cache" in the README (DOC) is a block-structured prefix store, not paged attention.
- Prefix cache, three implementations selectable by config (READ `scheduler.py:79-99`):
  - `MemoryAwarePrefixCache` (default `use_memory_aware_cache=True`): `OrderedDict` of full token-tuple keys to whole-cache snapshots, plus a sorted key list for O(log N) prefix and supersequence search via `bisect` (READ `memory_cache.py:1283-1400`). Budget = 20% of available RAM by default, `max_entries=1000`, `min_prefix_tokens=128` (`memory_cache.py:209-260`). Supersequence hits are trimmed, but skipped for non-trimmable (hybrid) caches (`:1374-1383`). Fetch returns the stored object without copy; callers must clone before replay (`:1290-1294`).
  - `PrefixCacheManager`: wraps mlx-lm's `LRUPromptCache` trie (READ `prefix_cache.py:1-10, 69`).
  - `BlockAwarePrefixCache` + `PagedCacheManager` (experimental, `use_paged_cache=False` default, block 64 tokens, 1000 blocks): vLLM-style block pool with doubly linked free list LRU, refcounts, COW and chained SHA-256 block hashes `sha256(parent || str(tuple(tokens)) || extra_keys)`, root seed `b"vllm-mlx-root"` (READ `paged_cache.py:1-20, 60-95, 994-1060`). Hit reconstruction concatenates per-block KV slices with `mx.concatenate` into a contiguous cache; recurrent `ArraysCache` layers restore from "the latest sequence boundary snapshot that was actually stored" (READ `prefix_cache.py:874-930`, `paged_cache.py:40-56`).
- Hybrid snapshots: the post-prefill cache is stored keyed by the prompt alone so sliding-window/recurrent models can reuse it without trimming; refreshes are throttled because "buffer count — not bytes — is what Metal runs out of" (READ `scheduler.py:2768-2795`).

## D4 KV tiers and persistence
- SSD tier behind `MemoryAwarePrefixCache`: evicted entries spill to disk; SQLite index keyed by SHA-256 of the token sequence; async writer thread; atomic temp-file + rename; per-layer serializers for `KVCache`, `ArraysCache`, `CacheList` (READ `ssd_cache.py:1-15, 150-170, 443-800`). Files are safetensors written via `safetensors.numpy` (`ssd_cache.py:561, 628, 699`), so arrays pass through numpy. Cold fetches reserve RAM budget before reading (`ssd_cache.py:4-6`). Promotion of pending SSD hits happens before scheduling to keep I/O out of fetch (`scheduler.py:3669`, comment at `:2365`).
- `save_cache_to_disk`/`load_cache_from_disk` for the memory cache (`memory_cache.py:1892, 1991`), and `--warm-prompts` preloading at startup (DOC README; `prompt_warmup.py`). No cross-node transfer.
- KV quantization applies to stored prefix entries only: quantize on store (`_QuantizedCacheWrapper`, `memory_cache.py:891`), dequantize whole cache on fetch (`memory_cache.py:1324-1328`).

## D5 Execution model
- Same as mlx-lm: lazy MLX graph per step, `async_eval` lookahead inside `BatchGenerator`. Additional `mx.eval(*tokens)` every adaptive interval "to collapse lazy concatenation chains" and `clear_cache`, with the interval shrinking as concurrency grows "to prevent Metal resource handle exhaustion" (READ `scheduler.py:3366-3385`).
- No compile of the model step (searched `mx.compile` in scheduler/engine_core: none). Warmup = optional prompt warm-up (`prompt_warmup.py`, not read).

## D6 Hardware identification and kernel selection
- `sysctl machdep.cpu.brand_string` for the chip name and unified memory size (READ `vllm_platform.py:22-50, 143-145`); `mx.device_info()["memory_size"]` for the pressure threshold (`engine_core.py:320-326`). No kernel selection of its own; kernels are mlx/mlx-lm's.

## D7 Quantization
- Weights: mlx-lm/mlx-vlm loaders (MLX quantized formats). `--moe-top-k` reduces active experts (DOC README, a quality-affecting knob). KV quantization only for prefix-cache storage (D4); live KV is not quantized.

## D8 Speculative decoding / MTP
- MTP via the model's built-in head (Qwen3.5 weights can be added by `scripts/add_mtp_weights_qwen35.py`, `patches/qwen3_5_mtp.py`), installed by monkey-patching `BatchGenerator._step` (READ `scheduler.py:788-1320`). One draft token per step (`mtp_num_draft_tokens=1`, `scheduler.py:118-121`).
- Verify: `[primary, draft]` (2 tokens) in one forward for the whole batch (READ `scheduler.py:1057-1064`). Acceptance is greedy argmax of the verify logits compared with the draft, and it is batch-wide: `all_accepted = pred_list == draft_list` (READ `scheduler.py:1095-1100`) — one rejecting row rejects the step for all rows.
- Hybrid rollback: before verify, non-trimmable layer states are copied; on reject, trim KV by 2, restore the recurrent snapshot, and re-run the primary token alone (READ `scheduler.py:1033-1056, 1121-1155`). The `_mtp_step` docstring still says "No snapshot/restore ... MambaCache layers accept minor pollution on reject" (`scheduler.py:917-928`), contradicting the code below it.
- `mtp_optimistic=True` skips the acceptance check entirely and always accepts the draft (READ `scheduler.py:1046-1048, 1068-1094`) — outputs then differ from the target model's.
- MTP is bypassed for prefill, missing active batch, or cache mismatch, with counted reasons (READ `scheduler.py:893-906`).
- SpecPrefill: a small draft model scores token importance; the target prefills only selected chunks with manual RoPE positions (READ `specprefill.py:1-30`). Lossy by design.

## D9 Multi-device and distributed
- Absent (searched `mx.distributed|tensor_parallel|pipeline_parallel` in vllm_mlx/: no hits).

## D10 Determinism and reproducibility
- No batch invariance; batch-wide MTP acceptance makes one request's tokens depend on its batch neighbours' acceptance (D8). Optimistic MTP and SpecPrefill change outputs. Seeds: not handled in the scheduler beyond mlx-lm samplers (searched `seed` in scheduler.py: only an unrelated comment).

## D11 Failure behaviour and observability
- Mostly silent recovery: step exceptions abort requests with `finish_reason="error"` rather than failing the engine (`scheduler.py:3343-3359`); memory-pressure and logging blocks swallow exceptions (`engine_core.py:277`, `scheduler.py:3402-3403`); stream mismatch switches threading model (`engine_core.py:343-364`); version-drift `getattr` fallbacks around mlx-lm internals (`scheduler.py:210-240`); invalid `max_kv_size` is ignored with a warning (`scheduler.py:135-143`).
- Loud: `prefill_step_size <= 0` raises (`scheduler.py:127-130`).
- Observability: Prometheus `/metrics` (READ `metrics.py:99-130`), periodic Metal memory log (`scheduler.py:3387-3401`), MTP stats and bypass counters (`scheduler.py:702-906`), SSD stats, built-in `bench-serve`. Config surface: 189 `add_argument` calls in `cli.py`.
- EXTERNAL numbers (README): Qwen3-0.6B-8bit 417.9 tok/s, Llama-3.2-3B-4bit 205.6 tok/s, Qwen3-30B-A3B-4bit 127.7 tok/s (DOC `README.md:109-113`; hardware not stated there).

## What it adds over mlx-lm (summary)
Server breadth (OpenAI/Anthropic/responses/rerank/embeddings, 19 tool parsers, multimodal, TTS/STT), memory-budgeted prefix cache with bisect lookup, experimental block-hash prefix store, SSD spill tier with SQLite index, mid-prefill saves at message boundaries, chunked prefill and MTP by monkey-patching `BatchGenerator`, SpecPrefill, Prometheus. It does not add paged attention, a new scheduler policy, or new kernels.

## D12 What is distinctive and worth taking
1. Message-boundary prefix via double tokenization with a dummy last user message (READ `engine/batched.py:1204-1230`) plus forced KV save at that boundary during chunked prefill (READ `scheduler.py:1655-1690`). Same idea as mlx-lm's checkpoints; confirms the pattern for agent loops.
2. SSD tier design: SQLite index, async writer, temp+rename, per-layer-type serializers including recurrent `ArraysCache` (READ `ssd_cache.py:1-15, 443-800`). A reasonable shape for our snapshot store's cold tier (we would write raw pages, not numpy round-trips).
3. "Buffer count, not bytes, is what Metal runs out of" (READ `scheduler.py:2786-2788`) and the adaptive clear-cache interval by concurrency (`scheduler.py:3366-3385`). Worth a resolver rule: cap live MTLBuffer count, not only bytes.
4. Hybrid MTP rollback = snapshot recurrent state, trim KV by 2, restore, rerun primary (READ `scheduler.py:1033-1155`). Correct but costs an extra forward on every reject; vllm-metal's staged re-scan (see vllm-metal.md) is cheaper. Take as a reference oracle path only.
5. Anti-patterns to avoid (READ): batch-wide all-or-nothing acceptance (`scheduler.py:1100`), optimistic accept (`:1068`), silent thread-model switch (`engine_core.py:343-364`), monkey-patching a pinned upstream's private API (`scheduler.py:186-240`, `pyproject.toml:43`), exception swallowing in the step loop. Each violates our fail-loud rule.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-vllm-mlx
- aspect: inference server on MLX (Python), built on mlx-lm BatchGenerator
- title: vllm-mlx
- authors: vllm-mlx contributors (waybarrios)
- venue: GitHub
- date: 2026-12-01
- links: https://github.com/waybarrios/vllm-mlx
- evidence: code (pinned 214eeb3e0ea5174eec28bc2abe82fa822e676a9e)
- claims: continuous batching via patched mlx-lm BatchGenerator; memory-aware whole-snapshot prefix cache with bisect lookup; experimental SHA-256 chained block prefix store reconstructed by concatenation; SSD spill tier (SQLite + safetensors); MTP with batch-wide greedy acceptance and recurrent snapshot rollback; no paged attention kernels; no distributed.
- value_to_us: medium for SSD tier and boundary-save ideas; low for engine core; useful catalogue of anti-patterns.
- disposition: take D12 items 1-3; reject items in 5.
- repro: read-only; no runs.
- conflicts: README "Paged KV cache: memory-efficient with prefix sharing" vs code (prefix store only, default off; decode KV is contiguous). `_mtp_step` docstring says no snapshot/restore; code does snapshot/restore.
- read_by: Claude (cloud session, subagent), 2026-12-15
