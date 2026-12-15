# Modular MAX — pinned 8d17e033b5870ec6576bbc3ef15152f601c6a96f (2026-12-15), repo https://github.com/modular/modular

Scope read: max/python/max/serve (scheduler, batch_constructor, model_worker, worker_interface, telemetry listing), max/python/max/pipelines (lib/pipeline_variants/overlap_text_generation.py, lib/graph_capture.py, lib/config, kv_cache/{config,paged_kv_cache,checkpoint,connectors}, speculative/{config,adaptive_width,gated_delta_rollback}), rust_kv (kv-core hash/pool/prefix_hit, kv-tier-connector disk_tier), max/python/max/engine (api.py, _precompiled_mefs.py), max/python/max/nn (_graph_ops row_invariant_matmul, parallelism.py, ep/), Target/ (HAL README, CUDA and Metal Device.cpp), MLRT/lib/Driver/DeviceContext/AcceleratorArch.cpp, Mojo/stdlib/std/sys/info.mojo, Mojo/stdlib/std/_gpu/host/info.mojo, max/mojo/max/_plugin (README, metal/targets.mojo), max/kernels/src/linalg/matmul/gpu/__init__.mojo and gpu/apple/. Not read: the MLIR graph compiler internals, Mojo codegen backend, attention kernels beyond MLA verify, dKV/NIXL transport bodies.

## D1 Process topology and step loop
- API server (FastAPI) and model worker are separate processes; the worker is started with multiprocessing "spawn" (max/python/max/serve/pipelines/model_worker.py:803 start_model_worker, :841 spawn context). Transport is ZMQ queues (serve/worker_interface/zmq_interface.py, _zmq_queue.py). READ
- Worker startup primes pinned host memory, builds the model through a factory that records compile stats, then runs graph-capture warmup; if device graph capture is on and the pipeline has no warmup hook it raises ValueError (model_worker.py:380-480). READ
- Step loop: TokenGenerationScheduler.run_iteration (serve/scheduler/text_generation_scheduler.py:330) → batch_constructor.construct_batch → _schedule (:435) → pipeline.execute. READ
- Overlap: OverlapTextGenerationPipeline (pipelines/lib/pipeline_variants/overlap_text_generation.py:1990). Module docstring (lines 1-~40) describes the CPU/GPU timeline: batch N+1 is launched before N's tokens reach the host; outputs of N are scattered on device into FUTURE_TOKEN placeholder slots of N+1 by a RealizeFutureTokenProcessor. Supports num_steps=1 only and refuses CPU-device models. READ

## D2 Scheduler and batching
- TextBatchConstructor (serve/scheduler/batch_constructor/text_batch_constructor.py:387-582 docstring) keeps CE (prefill) and TG (decode) queues per data-parallel replica. enable_in_flight_batching defaults False, in which case CE batches take priority over TG. READ
- Budgets: target_tokens_per_batch_ce and max_batch_total_tokens; logic in token_budget.py (675 lines). Chunked prefill uses chunked_prefill_min_chunk_size and a KV chunk_alignment_tokens so chunk ends land on page boundaries (text_batch_constructor.py:734-756). READ
- When KV free space falls below TG_PRIORITY_KV_PERCENTAGE the constructor switches to decode priority. Preemption evicts the most recently enqueued TG request, with a recorded PreemptionReason (:314). New requests go to the least-loaded replica. LoRA requests have protection rules. BatchSchedulingStrategy enum at :331. READ

## D3 KV memory
- Default page size 128 tokens (pipelines/kv_cache/config.py:313-314). READ
- Block hashing is in Rust (rust_kv/kv-core/src/hash.rs:1-90): selectable Ahash64 or Sha256; Sha256 chain is sha256(sha256(tokens) || prev); root = seed XOR sha256(salt). The file states the hashes are an external persisted contract (other components store them). READ
- "Jenga" block pool (kv-core/src/pool/block_pool.rs, pool/mod.rs): several caches with different page sizes tile the same byte arena; the split between them follows live demand; a reserved null block; the pool has a single-threaded owner. READ
- Prefix hits are computed jointly across layer groups by leaf shape: LeafShape {Full, SlidingWindow, Recurrent, Scratch} (kv-core/src/prefix_hit.rs:182-196). longest_joint_prefix_hit iterates groups and takes the minimum usable length (:142-164); longest_recurrent_hit returns the deepest resident boundary, because recurrent state exists only at boundaries (:173-178). READ
- Recurrent state (pipelines/kv_cache/paged_kv_cache/recurrent_coordinator.py): state lives in the last slot row[-1] of the request's chain. At a page boundary the coordinator publishes the block the state was computed in and copies state forward into a successor block, instead of taking a separate snapshot. READ
- Checkpointer with EventKind END_OF_PROMPT and RELEASE (kv_cache/checkpoint/_types.py:23-27) and AtEventHeuristic (checkpoint/_heuristic/_at_event.py) decide when to persist recurrent checkpoints. READ

## D4 KV tiers and persistence
- rust_kv/kv-tier-connector provides host and disk tiers. disk_tier.rs: one slot file per leaf, a priority thread pool ordering reads > hole punches > writes, optional O_DIRECT, an in-memory LRU index that starts cold. It does not warm-start: blocks are never reloaded from a directory a previous process left (disk_tier.rs:1036-1043). It refuses filesystems without hole punching. READ
- Remote tiers: dKV connector (pipelines/kv_cache/connectors/dkv/connector.py) and a NIXL backend (_nixl_backend.py); tier_connector.py, null_connector.py, _offload_dir.py. Bodies UNREAD.

## D5 Execution model
- Models are MAX graphs compiled through MLIR into MEF artifacts. engine/_precompiled_mefs.py MefStore: compile once and reuse by name plus type digest; the docstring (:31) says a compile-key mismatch "falls back to compiling silently", so artifacts are named after their contents to remove that failure mode. InferenceSession precompiled_mefs/export_mefs (engine/api.py:700-775). READ
- device_graph_capture (pipeline_runtime_config.py:404) is auto-enabled only for cuda/hip together with the overlap scheduler (pipelines/lib/config/config.py:425-470). ServeGraphCaptureRunner (pipelines/lib/graph_capture.py:264): probes cache lengths, captures one graph per attention dispatch key, replays by bucketing cache length (a CPU-side lookup); a verify width that was not captured raises RuntimeError. READ
- experimental_device_graph_synthesis: the compiled model records its kernels into a device graph and replays it; mutually exclusive with capture; only the Gemma 4 language graph (config.py:434-440; DOC max/docs/site/releases/v26.6.md:611).
- shape_dispatch.py traces one graph that dispatches to static-shape variants (shape bucketing). READ (header only)

## D6 Hardware identification and kernel selection (key dimension)
- HAL: Target/README.md documents driver plugins implementing an ABI-safe C API (`M_driver_*`, headers SDK/include/HAL/*.h). Plugins for CPU, CUDA, HIP and Metal live in Target/lib; a conformance suite (Target:DriverPluginTests) runs against every plugin; all hardware-agnostic logic sits above the HAL. DOC + READ
- Probe: MLRT/lib/Driver/DeviceContext/AcceleratorArch.cpp dlopens each plugin and queries device 0 for M_DRIVER_DEVICE_PROPERTY_ARCH, producing a "<vendor>:<arch>" string. READ
- CUDA plugin: arch = sm_<major><minor>, with the "a" (arch-specific) suffix for cc >= 90 (Target/lib/CUDA/Device.cpp:96-112). READ
- Metal plugin: compute capability is derived from a substring match on the device name, M1..M6; an unrecognized non-empty name returns an error "Unknown device name"; an empty name returns 3 (Target/lib/Metal/Device.cpp:132-154). "-metal4" is appended if the device reports GPUFamilyMetal4 and the SDK supports MSL 4.0 (:178). A HOST_UNIFIED property reports unified memory (:190). READ
- Compile-time selection in Mojo: the accelerator arch is a comptime parameter `_accelerator_arch()` (Mojo/stdlib/std/sys/info.mojo:998); predicates is_apple_m1..m6 (:594-639), is_apple_gpu / is_nvidia_gpu / is_amd_gpu (:1082-1124). READ
- Mojo/stdlib/std/_gpu/host/info.mojo: TargetAcceleratorCollection maps arch string → GPUInfo (warp size, shared memory, etc.); no match is a comptime assert with an unsupported-arch message (~:85-100). Fail-loud at compile time. READ
- Target plugins (max/mojo/max/_plugin/README.md): four extension points (PluginHooks, MaxPluginHooks, codegen backend plugin, driver plugin). A target carries its plugin in opaque_plugin; a triple-only target gets the builtin DefaultPlugin with a WARNING. DOC
- Metal target table (max/mojo/max/_plugin/metal/targets.mojo): MetalTargets M1..M6 plus metal4 variants; "metal:4" normalized to "apple-m4"; AppleMetalFamily warp 32, 32 KB threadgroup memory; triple air64-apple-macosx with features +metal3_2,+air2_7_0. READ
- Kernel dispatch example, GPU matmul (max/kernels/src/linalg/matmul/gpu/__init__.mojo:1225-1330): an `apple_supported` comptime gate; then runtime `ctx.compute_capability() >= 5` selects an M5 small-batch GEMV (m == 1) or an M5 simdgroup-tiled matmul (m > 1, n >= 64, k >= 16). M1–M4 use the 8x8 simdgroup_matrix GEMM (requires k % 16 == 0). fp32 on M5 is lossy and gated by env MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL. After Apple: optional vendor BLAS, Blackwell tcgen05 → matmul_dispatch_sm100, H100 → sm90 path. READ
- Apple kernels dir linalg/matmul/gpu/apple/ (fp4_dequant, fp4_gemv, matmul_8x8, int8_matmul, …); 25 kernel files reference is_apple_gpu. READ (grep count)
- Python graph builders also branch on runtime arch via max.driver.accelerator_architecture_name (driver/driver.py:37-41; nn/_graph_ops/__init__.py:18892 sm_10, :18900 sm_12, :23608 gfx950). READ
- Net: two layers of selection — comptime specialization by arch (kernel is compiled per target) plus runtime branches on compute capability and shapes inside the kernel entry. No cost-model autotuner found on this path (searched: autotune, tactic in linalg/matmul/gpu).

## D7 Quantization
- QuantizationEncoding incl. GGUF Q4_K etc. (max/python/max/graph/quantization.py:62); kernels/src/quantization (qmatmul, qmatmul_k, per_channel_grouped_4bit). READ (file list)
- Apple FP4 (linalg/matmul/gpu/apple/FP4_DESIGN.md): M5 MMA has no FP4, so W4A16 dequantizes to bf16 in registers per B fragment or into threadgroup memory per K-strip, bit-identical to materialize-then-dense; the stated benefit is residency, not throughput. DOC
- KV cache dtypes bfloat16, float8_e4m3fn, float4_e2m1fn (pipelines/kv_cache/config.py:370-390). READ

## D8 Speculative decoding / MTP
- SpeculativeMethod Literal: eagle, mtp, dflash, dflash2, dspark, dfly, dspine (pipelines/speculative/config.py:79-81). READ
- AdaptiveVerifyWidth (speculative/adaptive_width.py:1-5, class :94): chooses verify width from measured tokens/s per power-of-two batch bucket. READ
- gated_delta_rollback.py (792 lines): verify reads the live recurrent pool without writing; per-token state updates go into a ring (a Scratch leaf); fold_state_pools applies the accepted prefix of records in one launch per device. The conv window is replayed from verify's input copy. Width 0 means no rollback; mixed prefill rows commit themselves. READ

## D9 Multi-device
- ParallelismMode TP_TP, TP_EP, DP_EP (max/python/max/nn/parallelism.py:21-50): TP_TP allreduce after attention and MoE; TP_EP reduce-scatter to sequence-parallel [S/P,H] before EP dispatch, allgather after; DP_EP no residual-path collective. READ
- EP dispatch/combine (nn/ep/exchange.py:172 distributed_dispatch, :230 distributed_combine). data_parallel_degree and decode_context_parallel_degree in model_config.py:764-775. READ
- Disaggregated KV via dKV and NIXL connectors (D4). UNREAD bodies.

## D10 Determinism
- `deterministic` defaults True (pipelines/lib/config/model_config.py:752-762): sparse-attention indexer top-k and fused top-k/top-p sampler use their deterministic forms. READ
- row_invariant_matmul (nn/_graph_ops/__init__.py:17315-17340): a one-row launch on SM100 runs the multi-row kernel so each row's result is bit-identical regardless of row count; this makes decode match multi-row spec verify. MLA has row_invariant_verify (kernels/src/nn/attention/gpu/mla.mojo:368, :499). READ

## D11 Failure modes and observability
- Fail-loud points: comptime unsupported-arch assert (D6); Metal "Unknown device name" (D6); uncaptured verify width RuntimeError (D5); graph-capture without warmup ValueError (D1); disk tier refuses filesystems without hole punch (D4). READ
- Silent paths: MEF compile-key mismatch recompiles silently (acknowledged in _precompiled_mefs.py:31); triple-only target falls back to DefaultPlugin with a warning (DOC). READ/DOC
- Telemetry: serve/telemetry (_metrics_catalog.py, _cpp_metrics_bridge.py, _tracing.py, _kernel_capture.py); OpenTelemetry/Prometheus referenced in telemetry/common.py; /health route (api_server.py:552). READ (file level)
- Config surface: Field( counts model_config.py 28, config.py 13, profiling_config.py 5 (plus pipeline_runtime_config, kv_cache config not counted). READ

## D12 Distinctive and worth taking
1. Idea: per-leaf-shape joint prefix hit. Where: rust_kv/kv-core/src/prefix_hit.rs:142-196. Why: our hybrid model (18 gated-delta + 6 attention) can only reuse a prefix up to the deepest boundary where recurrent state exists; computing min over groups with Recurrent = deepest resident boundary is exactly our snapshot-store lookup rule. READ
2. Idea: publish-and-move recurrent state at page boundaries instead of separate snapshots. Where: recurrent_coordinator.py. Why: removes a copy per boundary vs our snapshot store; compare with our 16-token pages (boundary frequency matters). READ
3. Idea: gated-delta spec rollback by ring of per-token updates + one fold launch. Where: pipelines/speculative/gated_delta_rollback.py. Why: verify never mutates the live pool, so rejection is free; fits our recurrent-state contract and CPU oracle (fold can be checked token-by-token). READ
4. Idea: arch string from HAL plugin → comptime target table with assert on unknown arch. Where: AcceleratorArch.cpp, _gpu/host/info.mojo. Why: same shape as AtomaIntelligence's fail-loud resolver; MAX resolves at compile time per target, we resolve at load time — both refuse unknown hardware. READ
5. Idea: Metal M-generation by device-name substring, with a distinct M5 path and M1–M4 8x8 simdgroup GEMM requiring k % 16 == 0. Where: Target/lib/Metal/Device.cpp:132-154; matmul/gpu/__init__.mojo:1225-1330. Why: direct prior art for our M1 rules; name matching is brittle (unknown → error) and our resolver should label it as such. READ
6. Idea: row-invariant matmul so decode equals verify bit-for-bit. Where: nn/_graph_ops/__init__.py:17315-17340. Why: lets a CPU oracle or spec verify compare exactly; cost is running the multi-row kernel for m=1. READ
7. Idea: SHA-256 chained block hash with salted root as a persisted contract, Ahash64 as alternative. Where: kv-core/src/hash.rs. Why: matches our SHA-256 chain; salt-in-root gives tenant/model separation. READ
8. Idea: artifact names derived from contents to prevent silent recompile. Where: engine/_precompiled_mefs.py. Why: applies to our compiled Metal pipeline cache keys. READ

## Metadata
- id: modular-max
- aspect: serving engine, hardware portability (D6)
- title: Modular MAX serving + Mojo kernels + HAL
- authors: Modular Inc.
- venue: open-source repository
- date: 2026-12-15 (commit date)
- links: https://github.com/modular/modular
- evidence: code (pinned 8d17e033b5870ec6576bbc3ef15152f601c6a96f)
- claims: HAL plugin probe yields "<vendor>:<arch>"; kernels specialized at compile time per arch with loud failure on unknown; runtime branches inside kernels by compute capability; joint prefix hit across Full/SlidingWindow/Recurrent/Scratch leaves; GDN spec rollback via ring + fold; row-invariant matmul for decode/verify equality.
- value_to_us: high for D3 (hybrid prefix hit, recurrent publish-and-move), D6 (resolver shape, M1 GEMM constraints), D8 (GDN rollback), D10 (row invariance).
- disposition: adopt ideas 1, 3, 4, 6; evaluate 2, 5; note 7, 8.
- repro: none run (read-only).
- conflicts: TRT-LLM V2 treats SHA-256 digest as identity; LMDeploy requires exact token compare; MAX uses chained SHA-256 or Ahash64 as a persisted contract (token re-verify UNREAD).
- read_by: Claude (cloud session, subagent), 2026-12-15
