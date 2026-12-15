# Rapid-MLX — pinned 51322ad78270e410cd55e812eaacd25937e74375 (2026-12-15), repo https://github.com/raullenchai/Rapid-MLX

Scope read: rapid_mlx/compiled_decode.py (full), compiled_precision.py (header), chip_tier.py (full), optimizations.py (hardware table, bandwidth probe), lattice/{__init__,profiles,capabilities,defaults}.py, memory_cache.py (index, trim denylist, persistence, quantize sections), hybrid_state_checkpoints.py (header and constants), scheduler.py (SchedulerConfig 394-812, _mtp_step 2026), engine_core.py (executor and step loop), _seeded_sampler.py, _sampler_fast_path.py, batchgen_fastpath.py, gdn_prefill.py (header), kernels/ (file list and fallback contracts), spec_decode/{capability.py, mtp/draft_k_controller_v2.py, mtp/reproducible_depth.py, mtp/continuous_batch.py} (headers), speculative/suffix_decoding.py (header), _mlx_compat.py, kv_quant_gate.py, api/tool_grammar.py (header), README.md. Not read: engine/batched.py internals, most of scheduler.py body, the ~30 tool_parsers, dflash/ddtree/tensorfold internals, model files beyond grep. Lineage: fork of vllm-mlx; engine_core/scheduler shape matches oMLX.

## D1 Topology and step loop
- One process, asyncio API over a single MLX executor thread; all model work goes through run_in_executor on that executor (READ rapid_mlx/engine_core.py:413, 583, 862-1151). Engine loop wakes at least every step_interval 5.0 s when idle (READ engine_core.py:167).
- The decode step is built on mlx-lm BatchGenerator with a local unpadded-admission fast path for mlx-lm 0.31.3 that carries a written proof that padding is unnecessary (READ rapid_mlx/batchgen_fastpath.py:1-8).
- For one qualified model, width-1 decode is replaced by a whole-step compiled replay (D5).

## D2 Scheduler
- SchedulerConfig defaults: max_num_seqs 256 (READ scheduler.py:398), prefill_step_size 2048 (402), prefill_batch_size 8, completion_batch_size 32, prefix_cache_index "radix", cache_memory_percent 0.20 of available RAM (421), kv_cache_dtype "bf16" (432), spec_decode "none" (485); mtp_continuous_batching requires spec_decode='mtp' and raises otherwise (811-812).
- MTP step path is batch-size-1 gated; if MTP has emitted tokens and then would fall through to the non-MTP path, a terminal RuntimeError latch fires rather than mixing paths (READ scheduler.py:2026 onward, _mtp_step).
- Body of admission/preemption policy: UNREAD.

## D3 KV memory
- Live KV is mlx-lm per-layer caches (contiguous growable), not paged; a paged cache with block 64 exists as an experimental option, default off (READ SchedulerConfig fields in scheduler.py:394-812).
- ShapeStableKVCache: fixed-capacity slab bucketed at (1023, 1024, 2048, 4096, 8192, 16384), _MAX_CONTEXT 16384, raises past qualified context rather than growing (READ compiled_decode.py:40-73).
- KV dtype options: bf16, int8/int4 QuantizedKVCache, TurboQuant v4 (K fp16, V 3-4 bit Lloyd-Max) and k8v4 (K 8-bit after Walsh-Hadamard, V 4-bit) (READ scheduler.py config comments; DOC README.md:575). Quantized KV is admitted only after a differential gate scores quantized output against the same model's bf16 baseline (READ rapid_mlx/kv_quant_gate.py header), and the gate is chip-tier dependent (READ chip_tier.py:26-31).
- Fused TurboQuant Metal kernel vendored from arozanov/turboquant-mlx; compile failure returns None and the caller falls back (READ rapid_mlx/kernels/turboquant_fused*).

## D4 KV tiers and persistence
- MemoryAwarePrefixCache: LRU by bytes, radix fast path plus sorted index answering exact prefix, supersequence and longest-common-prefix lookups (READ memory_cache.py:2478-2500).
- Trim-liar denylist: cache classes whose trim() does not actually trim (ChunkedKVCache, ConcatenateKVCache) are excluded from prefix reuse (READ memory_cache.py:1906-1990).
- Disk persistence on shutdown: tokens.bin v3 format, fsync, safetensors completeness checks before load (READ memory_cache.py:210-940; DOC README.md:142).
- Optional periodic disk checkpoint (kv_disk_checkpoint_interval) is synchronous; config comment states ~0.6 s at 16k tokens and up to 45% decode loss (EXTERNAL scheduler.py config comment).
- Recurrent (GDN) state: hybrid_state_checkpoints stores references (not copies) of recurrent state at prefill-chunk boundaries, default max 4 per entry at stride 2048, thinned by dropping the checkpoint that leaves the smallest gap; on a hit it snaps to the newest checkpoint at or below the matched prefix (READ hybrid_state_checkpoints.py:1-22, 35-38).

## D5 Execution model
- CompiledDecodeStep (READ compiled_decode.py:283-457): the cache arrays are explicit inputs and outputs of mx.compile, never captured in a closure (5, 347-358); variant signature is token shape/dtype plus KV capacities (332-337), up to 8 variants (42, 287). Per-slot snapshot/commit/rollback objects (_KVSlot/_ArraysSlot, 237-281). Any failure poisons the step and raises CompiledDecodePoisonedError; the request is aborted without retrying its token (360-370). Batch 1, width 1 only (375); refuses during speculative rollback (377); pending outputs drained via confirm_oldest/drain_pending (419-440); receipt() exposes counters (447-457). On by default, disabled by RAPID_MLX_COMPILED_DECODE=0 (460, 496).
- Qualification is fail-closed with named reasons: only Qwen3.6-35B on mlx-lm ==0.31.3 with exact geometry (hidden 2048, 40 layers, 256 experts, top-8, full_attention_interval 4) and with 40 fused routers, 30 fused GDN decode modules and 10 gate-precision attention modules installed (READ compiled_decode.py:493-~570).
- compiled_precision: a custom precise sigmoid primitive kept opaque to mx.compile because the MLX compiler fuses a fast exp that does not reproduce eager bytes (READ compiled_precision.py:2-12).
- Custom kernels (READ kernels/): one_row_qmv, qwen4_fused_gdn_decode, qwen4_gdn_verify (writes only rollback-boundary states; unsupported shapes go to the MLX reference path), affine8_attention (long-context, returns None for stock fallback), moe_grouped_gemm, lane_matmul, qsa_*, patches/*.metal affine4 gate-up/down for qwen35. gdn_prefill.py: blocked-sequential GDN prefill adapted from oMLX, state in registers, simd_shuffle_down, fp32; header states the stock kernel re-reads k/q ~32x, ~13 GB per 16k layer call (EXTERNAL gdn_prefill.py header).
- dense_decode_fusion.py: model-local functional decode fusions, RAPID_MLX_DENSE_DECODE_FUSION=0 disables (READ header).
- Sampling: fused top-p + temperature in sorted space; header claims mlx-lm chain ~4.3 ms/token (EXTERNAL _sampler_fast_path.py:1-28).

## D6 Hardware identification and kernel selection
- chip_tier.py: pure classifier from brand string to ChipTier(raw, is_apple_silicon, generation, variant, is_m3_or_newer); never raises (READ chip_tier.py:61-159); probe via sysctl with 2 s timeout (162-184).
- optimizations.py HARDWARE_PROFILES: bandwidth and GPU-core table per chip (M1 68.25 GB/s, 8 cores ... ) (READ optimizations.py:46-67); unknown chip silently gets 200 GB/s (128-141); optional measured bandwidth probe (146-175).
- Rapid Lattice ("small, measured policy layer; execution sites retain correctness probes", READ lattice/__init__.py:2): HardwareProfile(architecture, gpu_generation, tier, gpu_cores, memory_size) (READ lattice/profiles.py:51-57); ModelProfile derived from config: family, geometry, bits, group_size, attention kinds including gated_delta_net, quant mode (60-139); LatticeContext adds mlx/macOS versions, mode, width, batch, has_mtp_head, flattened_rows (142-153). GPU generation parsed from MLX architecture string applegpu_gNN, else mapped from chip tier {M1:13 ... M5:17}; comment: never extrapolate an ISA for an unknown future chip (173-184).
- lattice/capabilities.py: "numerical/ISA requirements; environment overrides cannot bypass them". requirement_reason returns named strings; QSA kernels qualified only for applegpu_g14s and applegpu_g15d with MLX 0.32.2; lane tensor-unit kernels need generation >= 17; MTP knobs require an MTP head (READ capabilities.py:1-50).
- lattice/defaults.py: strict data-only profiles; a cell must carry id, knobs and provenance with evidence, and an invalid document or cell never selects a value (READ defaults.py:1-80); data in lattice/profiles/builtin.json.
- _mlx_compat.py: M5 single-stream GPU shim that probes new_thread_local_stream once and caches the result (READ header).

## D7 Quantization
- Weights: MLX affine 4/8-bit; ModelProfile records bits/group_size/quant mode; QWEN35_AFFINE4 geometry constant (READ lattice/__init__.py:26). Custom affine4 gate-up/down Metal patches for qwen35 (READ kernels/patches). mxfp4 MoE guardrail module exists (READ file name rapid_mlx/_mxfp4_moe_guardrail.py; body UNREAD).
- KV: see D3. Dequant-free attention over affine8 KV in affine8_attention (READ kernels header).

## D8 Speculative decoding and MTP
- spec_decode/capability.py: registry flags are recommendations; runtime preflight owns compatibility (READ header).
- MTP draft depth controller default max k = 3 (READ spec_decode/mtp/draft_k_controller_v2.py:82).
- reproducible_depth.py: verify width changes greedy argmax because kernels differ by width; greedy requests therefore use a deterministic per-request depth schedule derived from the host profile, with no wall-time or cross-request acceptance feedback (READ reproducible_depth.py:2-23).
- continuous_batch.py: MTP lanes are transactional; batch membership changes only between transactions; fail closed (READ header).
- Other drafters: SuffixDecoding with dict suffix index (READ speculative/suffix_decoding.py header), DFlash, DDTree, tensorfold, native MTP (file names READ; internals UNREAD).

## D9 Multi-device
- Model-level tensor sharding hooks only: shard() methods and mx.distributed.all_sum on a sharding_group in hy_v3, deepseek_v4, qwen3_next_forward (READ models/hy_v3.py:380-410, models/deepseek_v4.py:609, qwen3_next_forward.py:96). No engine-level caller of mx.distributed.init found outside model files (searched: "mx.distributed.init", "sharding_group =", "mlx.launch", "--hostfile" under rapid_mlx/). Effectively single-device serving.

## D10 Determinism
- Per-request PRNG key split from a request seed instead of the global mx.random.state; header records that seed was previously silently dropped (READ _seeded_sampler.py:1-28).
- Compiled decode explicitly targets byte-equality with eager (compiled_precision sigmoid, D5).
- Greedy MTP depth schedule fixed per request and host profile (D8). Unpadded admission justified by proof (D1).

## D11 Failure and observability
- Fail-closed pattern throughout: qualification reason strings, poisoned compiled step aborts request, Lattice cells without provenance ignored, Metal kernels return None to signal fallback (D5, D6).
- MTP terminal latch (D2). CompiledDecodeStep.receipt() counters; spec-decode cost metric rapid_mlx_spec_decode_k_cost_ms (READ scheduler.py:671).
- Tool calling: llguidance grammar constrains tool name to the declared set and arguments to the JSON Schema (READ api/tool_grammar.py header); Qwen3.5 <tool_call> sentinels are single special tokens 248058/248059 (READ same file); ~30 tool_parsers plus auto_tool_parser (file list READ).

## D12 Distinctive and worth taking
1. Idea: whole decode step compiled with cache tensors as explicit inputs/outputs, shape-stable KV buckets, variant cap, poison-on-failure. Where: compiled_decode.py:40-73, 283-457. Why: maps to our persistent step program; explicit state in/out is what makes replay and rollback tractable. Label READ.
2. Idea: fail-closed qualification returning named reason strings (exact library version, geometry, count of fused modules installed). Where: compiled_decode.py:493-~570; lattice/capabilities.py:1-50. Why: same shape as our fail-loud resolver; counting installed fused modules catches silent partial patching. Label READ.
3. Idea: Lattice: (hardware profile, model profile, context) -> knob values from data cells that must carry provenance evidence; ISA requirements not overridable by env. Where: lattice/profiles.py:51-184, defaults.py:1-80. Why: closest existing design to AtomaIntelligence labelled values. Label READ.
4. Idea: hardware key = MLX architecture string applegpu_gNN with suffix, fallback chip tier, no extrapolation for unknown chips. Where: lattice/profiles.py:173-184. Why: hardware-agnostic key that distinguishes M1 (g13) behaviour without brand parsing. Label READ.
5. Idea: precision-opaque primitive to stop the compiler fusing a non-bit-exact exp. Where: compiled_precision.py:2-12. Why: our CPU oracle and replay need compiled == eager bytes. Label READ.
6. Idea: deterministic per-request MTP depth schedule because verify width flips argmax. Where: spec_decode/mtp/reproducible_depth.py:2-23. Why: cheaper than row-exact kernels (oMLX) when determinism is required; acceptance-adaptive depth breaks replay. Label READ.
7. Idea: recurrent-state checkpoints as references at chunk boundaries, max 4, thinned by smallest gap, snap-down on hit. Where: hybrid_state_checkpoints.py:1-38. Why: direct fit for 18 GDN layers of Qwen3.5-0.8B and our snapshot store. Label READ.
8. Idea: differential KV-quant gate vs own bf16 baseline, chip-tier gated. Where: kv_quant_gate.py, chip_tier.py:26-31. Why: bytes/token reduction with a measured admission rule. Label READ.

## Metadata
- id: rapid-mlx
- aspect: Apple Silicon MLX inference server (single node), compiled decode, policy lattice, MTP
- title: Rapid-MLX
- authors: raullenchai and contributors (repo)
- venue: GitHub
- date: 2026-12-15 (pinned commit)
- links: https://github.com/raullenchai/Rapid-MLX
- evidence: code (pinned 51322ad78270e410cd55e812eaacd25937e74375)
- claims: "Up to 4x faster than Apple's MLX" and decode tables vs oMLX/LM Studio (EXTERNAL README.md:45-65); ~4.3 ms/token sampler chain (EXTERNAL _sampler_fast_path.py); ~13 GB per 16k GDN prefill layer call in stock kernel (EXTERNAL gdn_prefill.py); synchronous disk checkpoint up to 45% decode loss (EXTERNAL scheduler.py comment). None verified here.
- value_to_us: high for compiled step design, Lattice resolver, determinism practices, GDN checkpoints; low for multi-device.
- disposition: take items 1-8 as design references; do not copy kernels without qualification on M1 (QSA kernels are not qualified for g13).
- repro: none run (brief forbids builds).
- conflicts: README positions it as faster than oMLX (EXTERNAL README.md:45-65) while gdn_prefill.py states the prefill kernel was adapted from oMLX; compiled decode is qualified for one 35B model only, so README speedups cannot come from it on other models.
- read_by: Claude (cloud session, subagent), 2026-12-15
