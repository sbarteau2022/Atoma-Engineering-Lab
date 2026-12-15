# llama.cpp — pinned 08c00f2becc85024ef5cb4d705e402bf9a65b0a0 (2026-12-15), repo https://github.com/ggml-org/llama.cpp

Scope read: tools/server/{server-context.cpp (update_slots, pre_decode, decode, checkpoints, slot save/load, cache_reuse, ctx shift; ~1500 of 7336 lines), server-queue.cpp (whole loop/yield), server-slot-sched.{h,cpp} (prompt cache, slot selection)}; src/{llama-context.cpp (process_ubatch, graph_compute, rs_replay setup), llama-graph.{h,cpp} (graph reuse), llama-kv-cache.cpp (find_slot, n_kv padding), llama-memory-recurrent.{h,cpp} (rollback/replay), llama-memory-hybrid.cpp, llama-moe-cache.h}; ggml/src/{ggml-backend-reg.cpp, ggml-backend.cpp (sched split passes 1-5), ggml-cpu/arch/x86/cpu-feats.cpp, ggml-backend-meta.cpp (headers)}; ggml-metal/{ggml-metal-context.m (graph_compute), ggml-metal-device.m (probes, pipeline cache), ggml-metal-ops.cpp (mul_mat dispatch), ggml-metal-common.cpp, ggml-metal-fusion.h, ggml-metal-tuning.{h,cpp}, kernels/mul_mv.metal, mul_mm.metal, gated_delta_net.metal}; common/speculative.cpp (draft entry), common/common.h (enums/defaults); ggml-rpc/ggml-rpc.cpp (protocol, graph cache).

## D1 Process/thread topology and the step loop
- One process. HTTP handled by a thread pool sized `max(n_parallel+4, hw_concurrency-1)` by default (READ tools/server/server-http.cpp:236-239). Handlers post `server_task`s into `server_queue` (READ server-queue.cpp:39-66).
- One main loop thread owns the model: `start_loop` alternates `process_new_tasks(false)` then `callback_update_slots()`, and sleeps on a condvar when no tasks (READ server-queue.cpp:283-366). An idle-sleep state calls registered callbacks (used to unload/sleep) (READ server-queue.cpp:330-352).
- Overlap: during `llama_process(...DECODE)` the main thread calls `queue_tasks.yield_to_queue(...)`, which lets a second worker thread process non-compute tasks (metrics, cancels) while all ggml compute stays on the main thread (READ server-context.cpp:4691-4697; server-queue.cpp:227-281, comment at :240). Tasks the worker declines are re-queued in order (READ server-queue.cpp:258-262).
- Step: `update_slots` = posts a NEXT_RESPONSE task to keep the loop alive, `pre_decode()` builds one shared batch, then decodes it in `n_batch` chunks with `post_decode` per chunk (READ server-context.cpp:3563-3692). Any exception aborts all slots (READ :3605-3611, :3679-3689).
- Host/GPU overlap inside a step: `llama_synchronize` only when the chunk has outputs (READ server-context.cpp:4694-4696). Metal commits command buffers per 256-node chunk so the GPU runs chunk i while chunk i+1 encodes (READ ggml-metal-context.m:566-609).

## D2 Scheduler
- Slots = fixed `n_parallel` sequences. Per step: (1) context shift if needed, (2) every generating slot adds its sampled token plus draft tokens, (3) if `cont_batching` or empty batch, pending prompts are appended in slot-index order until `n_batch` (READ server-context.cpp:3784-3860, 3989-4030, 4466). No priority, no fairness beyond slot order; chunked prefill is implicit (a prompt fills whatever is left of `n_batch` this step).
- Batch compatibility: only slots with same task type, same embedding-input shape and identical LoRA set can share a step (READ server-context.cpp:559-576, :4015). Mismatched slots simply wait.
- KV-full handling: decode returns 1 → try `try_clear_idle_slots()` else halve `n_batch` and retry; at `n_batch==1` the error "Context size has been exceeded" releases all slots and clears their prompts (READ server-context.cpp:4703-4748). No preemption/swap of a running sequence.
- Slot selection (`server_slot_sched::select`): if task names a slot, use it (defer if busy); else pick slot with LCP-similarity > `slot_prompt_similarity`, else LRU idle; decide whether to save slot state to the prompt cache and load a better match (READ server-slot-sched.h:116-141; server-slot-sched.cpp:343-420).
- Session/agent awareness: during prefill the loop breaks the batch at user-message starts (chat-template spans) so a context checkpoint lands exactly at the last user turn or every `checkpoint_min_step` (default 8192) tokens (READ server-context.cpp:4393-4405, 4501-4510; common/common.h:667-670). Parent/child tasks share a prompt (n>1 completions) (READ server-context.cpp:2677).

## D3 KV memory
- No pages. `llama_kv_cache` is a per-layer tensor `[n_embd_k_gqa, kv_size, n_stream]`; cells are token-granular with (pos, seq-set) metadata (READ src/llama-kv-cache.cpp:233-234). `n_stream = 1` if unified else one stream per seq (READ :85, :135-155).
- `find_slot`: linear ring search from a per-stream `head`, restarting at 0 if many free cells precede head; contiguous mode tests whole ubatch fits, otherwise per-token; a cell is reusable if empty or SWA-masked for all its sequences (READ llama-kv-cache.cpp:1035-1120).
- Attention width `n_kv` is padded to 256 cells (`GGML_PAD(used_max_p1, 256)`) so graph shapes stay constant across many steps (READ llama-kv-cache.cpp:1316-1326).
- Prefix cache: not a radix/hash tree. Two layers: (a) live slot KV reused by longest-common-prefix against the new prompt; (b) `server_prompt_cache`, a list of serialized per-seq states (`llama_state_seq_get_data`) in host RAM, LRU by insertion, bounded by `cache_ram_mib` (default 8192) and a token limit; lookup is a linear LCP scan that skips entries where the new prompt keeps <25% of the cached one (READ server-slot-sched.cpp:84-145, 167-213, 277-302; common.h:670). Restore = `llama_state_seq_set_data_ext` copy back into the slot (READ server-slot-sched.cpp:221-275).
- cache_reuse (`n_cache_reuse`): after the LCP, scans for later chunks ≥ n tokens matching, and moves them with `seq_rm`+`seq_add` (RoPE re-shift via K shift) rather than recompute; disabled if memory can't shift or multimodal (READ server-context.cpp:4148-4205, 1453-1471).
- Context shift: when a generating slot hits n_ctx, drop `n_discard` (default half of non-kept) tokens after `n_keep` and shift the rest (READ server-context.cpp:3792-3848).
- Recurrent/hybrid: `llama_memory_hybrid` = a KV cache for attention layers + `llama_memory_recurrent` for SSM/delta layers, chosen per layer by filter callbacks (READ src/llama-memory-hybrid.cpp:19-74). Recurrent state = `r` (conv) and `s` (SSM/delta) rows per cell (READ llama-memory-recurrent.cpp:113-118).
- Recurrent rollback (key for gated-delta): `n_rs_seq` snapshots per seq allow `seq_rm` to move back up to `rs_max` tokens (READ llama-memory-recurrent.h "n_rs_seq", llama-memory-recurrent.cpp:234-257). For Qwen3.5/Qwen3.5-MoE and KDA archs `rs_replay` is chosen instead: keep ONE state plus the pending k, v, gate, beta (`spk/spv/spgb`) and conv columns of the last ubatch; rollback just shortens `rs_pend` and the next gated-delta op replays the kept tokens before the new ones (READ src/llama-context.cpp:198-205; llama-memory-recurrent.cpp:107-130, 249-252, 726-730; kernels/gated_delta_net.metal:6, :81, :197). The whole ubatch tail must stay together for snapshots to be valid (READ llama-memory-recurrent.cpp:495-497).
- Context checkpoints: for memory that cannot be partially removed (recurrent, SWA, RS-bounded), the server stores `common_prompt_checkpoint`s of the partial state (`LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`) per slot, thinned to one per `checkpoint_min_step` span, max `n_ctx_checkpoints` (default 32) (READ server-context.cpp:2727-2802; include/llama.h:933-934). Reuse picks the newest checkpoint whose pos range suits the new prompt (READ server-slot-sched.cpp:13-58). Code admits a known pos_min bug for SWA (READ server-context.cpp:2785-2788 "[TAG_CHECKPOINTS_FIX_POS_MIN]").

## D4 KV tiers and persistence
- Slot save/restore to disk: `llama_state_seq_save_file` writes the slot's tokens + state; then checkpoints and draft state are appended to the same file (READ server-context.cpp:3255-3275). Restore validates tokens, size vs n_ctx, and drops draft data that doesn't match the draft context (READ :3311-3345, 2922-3015). Survives restart only if the same model/context config; there is no content hash of model in the format (UNREAD: format header fields beyond tokens).
- Host-RAM prompt cache (D3) is the only other tier. No SSD tier, no cross-node KV transfer (absent; searched server for "offload", "ssd", "transfer").
- Option to keep state data on device buffers for faster save/load (DOC/READ include/llama.h:936).

## D5 Execution model
- Lazy graph per ubatch, but reused: `process_ubatch` keeps the previous `llm_graph_result` (two: with/without outputs) and reuses it when `allow_reuse` (same ubatch shape, n_seqs, seq ids, n_outputs, samplers) and every input's `can_reuse` (e.g. KQ mask dims = padded n_kv) hold, and the scheduler's allocation is intact; then only `set_inputs` + compute run (READ src/llama-context.cpp:2026-2092, 3188-3189; llama-graph.h:938-980; llama-graph.cpp:53-95). Counted as "graphs reused" in perf output (READ llama-context.cpp:5407). Disable with `LLAMA_GRAPH_REUSE_DISABLE` (READ :423-424).
- On rebuild: `ggml_backend_sched_reset`, `model.build_graph`, `ggml_backend_sched_alloc_graph` (split + allocate) (READ llama-context.cpp:2046-2079).
- Warmup/reserve: pp and tg graphs reserved at init; node and split counts logged (READ llama-context.cpp:1011-1124).
- Metal: every step re-encodes compute encoders; no indirect command buffers (absent; searched ggml-metal for "IndirectCommandBuffer|MTLIndirect"). Pipelines are compiled once per (kernel, function-constant variant) name and cached in a locked dictionary (READ ggml-metal-device.m:729-826). Graph optimizer packs fusable groups; fusion table is the single source for both optimizer and encoder (READ ggml-metal-fusion.h header comment; fusions incl. NORM_MUL_ADD, GDN_CACHE "write snapshots into the recurrent cache", MUL_MAT_ADD). Memory-range tracking enables concurrent dispatch with barriers only on overlap (READ ggml-metal-ops.cpp:42-52, ggml-metal-common.cpp:171-178).
- RPC: client caches graph UIDs per device and sends `GRAPH_RECOMPUTE {device, uid}` instead of re-serializing a known graph (READ ggml-rpc.cpp:1361-1373, 260-263) — a remote persistent step program.

## D6 Hardware identification and kernel selection
- Backend discovery: static builds register compiled backends in priority order GPU…BLAS, RPC, CPU last (READ ggml-backend-reg.cpp:124-179). Dynamic builds load `libggml-<name>-*.so` variants and pick the highest `ggml_backend_score()`; score 0 = "not supported on this system" (READ :227-268, 487-545). x86 CPU score = bitmask of compiled ISA features, 0 if any is missing at runtime (READ ggml-cpu/arch/x86/cpu-feats.cpp:263-300; "FIXME: this does not check for OS support" :265).
- Op→backend assignment (`ggml_backend_sched_split_graph`): pass 1 places ops on the backend holding their weights, inputs on last backend (CPU); with `op_offload`, a weight on host may still run on a higher-priority backend if `supports_op && offload_op` (READ ggml-backend.cpp:1387-1446). Pass 2 expands GPU assignments to neighbours, pass 3 upgrades to higher-prio backends with compatible buffers, pass 4 assigns leftovers to the first backend that supports them, pass 5 builds splits and copies (READ :1556-1780).
- Fallback is silent: an op a GPU backend does not support lands on CPU in pass 4 with no log unless `GGML_SCHED_DEBUG` is set (READ ggml-backend.cpp:1769-1773, 2548-2549, 1917-1918). Only indirect signal is the INFO "graph splits" count at reserve (READ llama-context.cpp:1120). Loud only if no backend supports it (GGML_ASSERT :1773) or a pre-allocated tensor sits in an incapable buffer (GGML_ABORT :1405-1408).
- Metal probing: GPU family via `supportsFamily` loop (Apple7 = M1), simdgroup reduction/MM (Apple7+), bf16, unified memory; tensor API (Metal 4) detected by compiling a dummy kernel at init and disabled with a WARN if compile fails (READ ggml-metal-device.m:1168-1180, 1183-1280, 1345-1371). Residency sets on by default (`GGML_METAL_NO_RESIDENCY`) (READ :1282-1284).
- Metal mul_mat dispatch: FWHT special case → few-row MMA kernels (src1 rows between a per-type minimum "measured on an M3 Ultra" (2..6) and 16) → `mul_mv_ext` for 2..8 rows of selected quant types → `mul_mm` (simdgroup MM) when ne11>8 → plain mul_mv (READ ggml-metal-ops.cpp:2826-2959; ggml-metal-common.cpp:35-42, 123-165). The thresholds are hard-coded constants, not autotuned.
- Offline-tuned table: flash-attention vector kernel config (Q rows per K/V load, NE) chosen from a generated table keyed by (Apple GPU family, dtype, dk, dv, KV-length bucket, query-rows bucket); untuned family or short KV (<1024) → baseline (READ ggml-metal-tuning.h:10-74; ggml-metal-tuning.cpp:70-90, 1140-1172). Row for Apple7 (M1) exists.

## D7 Quantization
- Weights: GGUF block formats (Q4_0..Q8_0, K-quants, IQ*, MXFP4, NVFP4, F8_E4M3, TQ2_0) (READ ggml-metal-common.cpp:71-101).
- Dequant location: inside the matmul kernels. Mat-vec does in-register partial dequant with the scale folded out (`d * (sumy*-8 + acc)` for q4_0) (READ kernels/mul_mv.metal:84-99). mul_mm dequantizes a tile into threadgroup memory then uses simdgroup_multiply_accumulate (READ kernels/mul_mm.metal:14-18, 141, 199-218). No pre-dequantized weight copies.
- KV cache quant: `type_k`/`type_v` per cache (READ llama-kv-cache.cpp:233-234); Metal has FA kernels per KV type (q4_0, q4_1, q5_0, q5_1, q8_0, f8_e4m3) (READ kernels/ directory listing fa_*.metal, fa_vec_*.metal). Recurrent state types `type_r/type_s` separate (READ llama-memory-recurrent.h ctor).

## D8 Speculative decoding / MTP
- Types: draft model, EAGLE3, MTP, DFlash variants, n-gram (simple, map-k, map-k4v, mod, 3-level cache) (READ common/common.h:182-195). Implementations are chained: for each seq the first impl that produces a draft wins (READ common/speculative.cpp:3606-3660).
- Drafting is batched across slots: the server marks all drafting slots, then one `common_speculative_draft` call drafts for all (READ server-context.cpp:3860-3938).
- Verify: draft tokens are appended to the same shared batch as other slots' decode tokens (`handle_last_sampled_token`) and verified in one decode (READ server-context.cpp:631-684, 3989-3992). Accept: greedy match, or proper rejection sampling when temp>0 using stored draft distributions (READ :596-598, 4944-4957). Synthetic acceptance mode exists for benchmarking (READ :97-135).
- Rollback after rejection: KV via `seq_rm`; recurrent via `n_rs_seq`/`rs_replay` when draft ≤ n_rs_seq, otherwise a full partial-state checkpoint before verify (READ server-context.cpp:3961-3983). Draft context is restored from checkpoint and re-evaluated, flagged TODO (READ :3948, 4754-4756).
- Verify kernels on Metal: multi-row target batches hit the few-row MMA / mul_mv_ext kernels (D6), i.e. matrix kernels for 2-16 rows.

## D9 Multi-device and distributed
- Split modes: none, layer, row, tensor (READ include/llama.h:203-206). Tensor mode uses a "meta" backend that holds per-device tensor slices and an optional backend-provided allreduce (`ggml_backend_comm_init`) (READ ggml-backend-meta.cpp:51-60, 407-421, 2003-2062).
- Pipeline across devices via scheduler splits with `n_copies` (≤4) input copies and events (READ ggml-backend.cpp:1187-1243).
- RPC backend: remote device over TCP (Apple transport file exists), commands incl. SET_TENSOR_HASH (skip upload if server has a cached file of that hash, threshold 10 MiB), GRAPH_COMPUTE/RECOMPUTE, COMM_ALLREDUCE, SUPPORTS_OP_BATCH (READ ggml-rpc.cpp:60-85, 122-127, 2110-2176). No disaggregated prefill/decode (absent; searched server for "disagg").
- MoE expert cache: keeps hot experts from host memory in a device buffer, misses either uploaded or computed on CPU (`cpu_share`) (READ src/llama-moe-cache.h class comment).

## D10 Determinism and reproducibility
- Per-request sampler `seed` (READ tools/server/server-task.cpp:44; include/llama.h:37, 1514).
- No batch-invariant kernels or mode (absent; searched "batch.invariant|deterministic" across src, common, server, ggml-metal: only local fixes e.g. src/models/deepseek41.cpp:837 sorting top-k for determinism). Results depend on batch composition and n_kv padding.
- Replay: slot files + checkpoints give state replay; synthetic spec acceptance replays stored decisions across checkpoint restore (READ server-context.cpp:97-99).

## D11 Failure behaviour and observability
- Loud: KV-full at n_batch=1 errors and clears slots; compute error aborts all; `n_empty_consecutive>3` aborts process; Metal backend enters sticky error state after a failed command buffer (READ server-context.cpp:4666-4748; ggml-metal-context.m:475-478).
- Silent or warn-only: cache_reuse / ctx_shift disabled with a WARN when unsupported (READ server-context.cpp:1448-1471); unsupported ops silently go to CPU (D6); n_rs_seq clamped to 0 at DEBUG level when arch lacks rollback (READ llama-context.cpp:193-196); prompt cache shrinks its limit to 40% after allocation failure (READ server-slot-sched.cpp:143-145).
- Metrics: Prometheus `/metrics` with `llamacpp:` prefix incl. per-position spec acceptance counters (READ server.cpp:200; server-task.cpp:1735-1750). Per-slot timings and acceptance printed (READ server-context.cpp:750-839).
- Config surface: 371 `add_opt(common_arg` entries in common/arg.cpp (READ count), plus many env vars (GGML_METAL_*, GGML_SCHED_DEBUG, LLAMA_GRAPH_REUSE_DISABLE).

## D12 What is distinctive and worth taking
1. Replay-based recurrent rollback for gated-delta (`rs_replay`): store one state + the last ubatch's k/v/gate/beta and conv columns; rollback = shrink the pending count, the next GDN kernel replays kept tokens first. Avoids N snapshots per seq for spec decode on Qwen3.5. src/llama-context.cpp:198-205, src/llama-memory-recurrent.cpp:107-130, 234-257, 720-730, kernels/gated_delta_net.metal. Directly matches our 18 gated-delta layers and snapshot store. READ.
2. Graph reuse keyed by explicit shape predicates + n_kv padded to 256: a cheap version of "persistent step program" — the graph object is reused while every input reports `can_reuse`. llama-graph.h:938-980, llama-kv-cache.cpp:1316-1326, llama-context.cpp:2041. Our engine can make the same predicates the key of a precompiled step program. READ.
3. Offline tuning tables keyed by GPU family with bucketed shape keys and a baseline fallback (FA vec Q/NE). ggml-metal-tuning.{h,cpp}. Template for AtomaIntelligence rules ("value + rule that produced it"); M1 (Apple7) rows exist. READ.
4. Capability probe by compile: Metal 4 tensor API / bf16 detected by compiling a dummy kernel at init, disabled with a WARN on failure. ggml-metal-device.m:1183-1280. Hardware-agnostic identification that tests the real toolchain rather than trusting an OS version. READ.
5. Few-row MMA kernels for 2-16 row matmuls with per-type crossover minima, plus fused MUL_MAT+ADD residual store — the spec-decode verify shape. ggml-metal-common.cpp:52-165, ggml-metal-fusion.h. READ.
6. Checkpoints at chat-turn boundaries with thinning (keep newest per min-step span, oldest, current task). server-context.cpp:2727-2802, 4501-4510. Agent workloads re-send the same history; this decides where recurrent snapshots are worth taking. READ.
7. Counter-example to avoid: silent CPU fallback in the scheduler (pass 4) — our resolver should refuse with a named hole instead. ggml-backend.cpp:1769-1773. READ.
8. RPC graph UID cache + tensor-hash upload skip: remote recompute by id. ggml-rpc.cpp:1361-1373, 122-127. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-llamacpp
- aspect: inference server / engine (CPU+Metal+multi-backend)
- title: llama.cpp server, llama context, ggml scheduler, ggml-metal
- authors: ggml-org contributors
- venue: GitHub source
- date: 2026-12-15 (pinned commit)
- links: https://github.com/ggml-org/llama.cpp
- evidence: code (pinned 08c00f2becc85024ef5cb4d705e402bf9a65b0a0)
- claims: token-granular ring KV with n_kv padded to 256; LCP + host-RAM serialized prompt cache; graph reuse by shape predicates; silent CPU fallback; replay-based gated-delta rollback; GPU-family-keyed tuned FA table; few-row MMA verify kernels; chat-turn checkpoints
- value_to_us: high (items 1-6 map directly onto our gated-delta snapshot store, step programs, resolver tables, verify kernels)
- disposition: adopt ideas 1,2,3,4,5,6; reject silent fallback (7)
- repro: none run (read-only audit)
- conflicts: no paged KV / no hash prefix tree, unlike our 16-token SHA-256 pages; prompt cache is LRU list with linear LCP scan
- read_by: Claude (cloud session, subagent), 2026-12-15
