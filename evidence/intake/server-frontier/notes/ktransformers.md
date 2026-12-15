# KTransformers — pinned 7090f7c1be008ad34a1ca8c4d6685f8c03b6f7f8 (2026-12-15), repo https://github.com/kvcache-ai/ktransformers

Scope read: two generations of code in one repo.
(a) Current: kt-kernel/ (CPU MoE kernel library used as an expert backend inside a kvcache-ai fork of SGLang, per DOC kt-kernel/README.md:279-294): python/experts.py (method table), python/experts_base.py (buffers, submit/sync, deferred experts, GPU expert masks; ~500 of 1001 lines), python/_cpu_detect.py (variant detection/loading), cpu_backend/{cpuinfer.h, task_queue.{h,cpp}, worker_pool.h}, operators/moe-tp.hpp (NUMA TP), operators/amx/{moe.hpp, moe_base.hpp}, operators/amx/la/{amx_kernels.hpp (dispatch parts), amx_buffers.hpp (BufferA)}, fp8_layerwise_transport.hpp.
(b) Archive (archive/, the older standalone server): ktransformers/optimize/optimize.py (whole) + optimize_rules/Qwen3Next-serve.yaml, operators/linear.py (op map, mode switching), csrc/balance_serve/sched/{scheduler.h, scheduler.cpp (batch formation, FCFS strategies)}, csrc/balance_serve/kvc2/src/{kvc2.h, hasher.hpp, prefix.cpp (prefix tree, binary search), async_store.cpp, cache_entry.cpp (eviction)}, server/balance_serve/{sched_rpc.py, inference/model_runner.py (graph sizes)}.
Not read: SGLang-side integration (lives in the SGLang fork, not this repo), SFT code, CUDA marlin/gguf kernels beyond names, ARM/SYCL operators.

## D1 Process/thread topology and the step loop
- Current path: the step loop belongs to SGLang (UNREAD here). kt-kernel is called per MoE layer: `submit_forward` (D2H copy routing ids/weights/hidden into pinned CPU buffers, enqueue CPU task) then `sync_forward` (wait, H2D copy of CPU output) (READ kt-kernel/python/experts_base.py:792-940).
- CPU work is ordered on the GPU stream: `CPUInfer::submit_with_cuda_stream` uses `cudaLaunchHostFunc` to enqueue the CPU MoE task as a host callback on the CUDA stream, and `sync_with_cuda_stream` enqueues the wait the same way (READ kt-kernel/cpu_backend/cpuinfer.h:84-120). This is what lets the CPU expert step live inside a captured CUDA graph; host synchronize is skipped while capturing (READ experts_base.py:127-160).
- CPU side: one TaskQueue thread (lock-free MPSC linked list + condvar, `sync(allow_n_pending)` waits until ≤N tasks pending, first exception rethrown at sync) dispatching into a `WorkerPool` of per-NUMA `InNumaPool`s with work stealing (READ cpu_backend/task_queue.cpp:17-80; worker_pool.h:84-190). Threads/memory are bound to NUMA nodes via libnuma/hwloc (READ worker_pool.h:31-72).
- Pinned buffers are double-buffered by layer parity (`buffer_depth = 2`, slot = layer_idx % 2) and cached per batch size; capture batch sizes get permanent buffers so captured host callbacks keep valid pointers (READ experts_base.py:216-293).
- Archive server: separate scheduler (C++ event loop thread) reached over ZMQ ROUTER/DEALER RPC from the Python inference process; KV tensors shared by CUDA IPC handles (`mp.reductions.reduce_tensor`) (READ archive/ktransformers/server/balance_serve/sched_rpc.py:40-110; archive/csrc/balance_serve/sched/scheduler.cpp:690-722).

## D2 Scheduler
- Current: SGLang's (UNREAD).
- Archive balance_serve: event-driven `QueryMaintainer` with pluggable strategies "FCFS-single-prefill" and "FCFS" (max 2 concurrent prefills) (READ archive/csrc/balance_serve/sched/scheduler.cpp:826-962). Batch = ≤2 prefill mini-batches (one query each, flashinfer limit) + ≤2 decode mini-batches of up to `max_batch_size-1` (READ :427-475; scheduler.h `BatchQueryTodo` comment "tasks count must be <=2, because of flash infer attention").
- Chunked prefill: chunk = `recommended_chunk_prefill_token_count`, doubled when only one prefill and decode batch not near full (READ scheduler.cpp:441-446).
- Per-query SLO fields `SLO_TTFT_ms`, `SLO_TBT_ms` and `user_id` are accepted and stored (READ scheduler.h `QueryAdd`; scheduler.cpp:146-147, 183) but no strategy reads them (absent; searched scheduler.cpp for "SLO": only storage/ctor lines).
- Admission: a query goes Received → Preparing (async `lookup_to_gpu_async` into kvc2) → Ready → Prefill → Decode (READ scheduler.cpp:745-760). No preemption found (searched "preempt": absent).
- CUDA graphs captured for a fixed list of token counts {1,2,3,max_batch,64,256,512,chunk, multiples of 1024} (READ archive/.../inference/model_runner.py:58-68).

## D3 KV memory
- Archive kvc2: paged, `num_token_per_page = 256` default (READ kvc2.h `KVC2Config`; scheduler.h `page_size = 256`). GPU cache tensor `(layer_count, num blocks, page size, kheadnum, head_dim)` per GPU (READ scheduler.h `InferenceContext`).
- Prefix index: hash map from XXH64(token prefix up to a page boundary) → (prefix node, block idx); lookup is a binary search over page counts, relying on "prefix of length L present ⇒ all shorter present" (READ kvc2/src/prefix.cpp:575-606, 641-647; hasher.hpp). Per-layer/per-K-or-V hashes are seeded with XXH64(model_name, quant_type, key|value) plus layer id (READ prefix.cpp:77-90, 385-395, 455-466). So cache identity includes model name and quant type.
- Eviction: LRU `usage_list` of block entries; an entry is evictable only when `ref_count == 0 && !dirty` (READ cache_entry.cpp:13, 151-200). `evict_count` per pass (default 20) (READ kvc2.h).
- `recompute_ratio = 0.2` exists in config but its use is commented out (READ kvc2.h; prefix.cpp:1536).
- Recurrent/hybrid state: archive has a Qwen3Next rule mapping `Qwen3NextGatedDeltaNet` to `KQwen3NextGatedDeltaNet` and a `KVC2Qwen3Cache` type (READ optimize_rules/Qwen3Next-serve.yaml:50-56; model_runner.py type hint). How recurrent state is stored/prefix-cached: UNREAD.

## D4 KV tiers and persistence
- Archive kvc2 is three-tier GPU / CPU memory pool / disk (DOC README.md "June 30, 2025 ... 3-layer (GPU-CPU-Disk) prefix cache"; READ kvc2.h `memory_pool_size`, `load_from_disk`, `save_to_disk`, `lookup` "load it from disk to memory pool if needed", `lookup_to_gpu_async`).
- Disk format: per (model, quant, K/V, layer) `ArrayStore` files of fixed-size elements aligned to device block size, opened `O_DIRECT`, accessed with pread/pwrite through photon with libaio or io_uring; warns when alignment write amplification >1.1 (READ async_store.cpp:30, 40-95, 140-188). Allocator metadata saved as JSON; `save()` called from the scheduler destructor, so the cache survives restart (READ prefix.cpp:187-275; scheduler.cpp:716-719).
- Current kt-kernel: no KV tier of its own; layerwise expert weight transport for long prefills via a shared-memory producer/consumer per TP rank (READ fp8_layerwise_transport.hpp:34-70; DOC kt-kernel/README.md:565-572 "> threshold: Uses layerwise GPU prefill").

## D5 Execution model
- GPU side is PyTorch + CUDA graphs (archive model_runner; current via SGLang). CPU side has no graph: each MoE layer call builds a `forward_task` (function pointer + args struct) and enqueues it (READ experts_base.py:830-878).
- Decode vs prefill in the AMX MoE: `qlen > 1` → `forward_prefill`, else `forward_decode` (READ operators/amx/moe_base.hpp:187-192). Within GEMMs: `mat_mul` when `qlen > 4*expert_num/num_experts_per_tok`, else `vec_mul` (READ operators/amx/moe.hpp:238-262). Small batches (<10 tokens) run the scatter step inline instead of on the pool (READ moe_base.hpp:308-316).
- Decode buffers are carved from preallocated pools per step (no malloc in the hot path) (READ moe_base.hpp:463-520).
- Weight preparation off the hot loop: either load pre-quantized/pre-packed weights (memcpy into tile layout `BufferB`) or "online quant from bf16" at load (`from_mat` per expert, parallel), optionally saved for reuse (READ operators/amx/moe.hpp:263-300, 340-395).

## D6 Hardware identification and kernel selection
- Kernel library variant: Python detects CPU features from /proc/cpuinfo or cpufeature into a ladder amx > avx512_bf16 > avx512_vbmi > avx512_vnni > avx512_base > avx2; env override `KT_KERNEL_CPU_VARIANT` (READ python/_cpu_detect.py:25-31, 53-128).
- Loading: tries `_kt_kernel_ext_<variant>.so`, then silently walks the fallback chain to lower variants (messages only with `KT_KERNEL_DEBUG=1`) (READ _cpu_detect.py:192-270). Loud guard: if the loaded variant needs a newer ISA than detected → RuntimeError (READ :34-51).
- AMX vs AVX inside a kernel is a compile-time constant `AMX_AVAILABLE` from compiler macros, i.e. chosen per built variant, not probed at runtime (READ operators/amx/la/amx_kernels.hpp:24-32, 2483-2500). Backend name exposed as "AMX" or "AVX512-BF16" (READ operators/amx/bf16-moe.hpp:61).
- Method → backend class table: AMXINT4/AMXINT8 → AMXMoEWrapper; RAWINT4/FP8/BF16/FP8_PERCHANNEL/GPTQ_INT4/SYCL_GPTQ_INT4/MXFP4/NVFP4/MXFP8 → NativeMoEWrapper; LLAMAFILE (GGUF) → LlamafileMoEWrapper; MOE_INT4/8 → GeneralMoEWrapper; unknown method → ValueError listing valid ones (READ python/experts.py:33-73, 200-215, 347-368). Mode-specific option misuse is refused loudly (swiglu_limit on a non-supporting method raises with a diagnostic) (READ experts.py:370-392).
- Archive injection rules (the YAML system): a list of `{match: {class, name-regex}, replace: {class, kwargs}, recursive}` rules; for each module the FIRST matching rule wins (`break`), kwargs merge if the module already has an entry; modules matched by no rule get class "default" with `generate_device = prefill_device = default_device` (READ archive/ktransformers/optimize/optimize.py:63-107). `inject` then constructs replacement modules on the meta device and loads weights (READ :25-52, 117-150). Rules carry per-phase placement and kernels: `generate_op`/`prefill_op`, `generate_device`/`prefill_device` (READ Qwen3Next-serve.yaml:9-49: experts prefill on cuda with KExpertsTorch, generate on cpu with KExpertsCPU).
- Phase switch: `KTransformersLinear.load(mode)` unloads the other phase's op and loads this phase's (READ archive/ktransformers/operators/linear.py:906-980); unknown op names fail an assert at construction (READ :923, :929).

## D7 Quantization
- CPU experts: INT4/INT8 (AMX/AVX512), RAWINT4, FP8 block and per-channel, BF16, MXFP4, NVFP4, MXFP8, GPTQ-INT4, GGUF via llamafile (READ experts.py:33-50).
- Where dequant happens (AMX INT8/INT4): activations are quantized per row to int8 on the fly (`BufferA::from_mat`: abs-max/127 scale) (READ amx_buffers.hpp:47-62); weights stay int8/int4 in tile layout; int4 nibbles are unpacked in registers (0x0F/0xF0 masks) and multiplied with `_tile_dpbssd` (AMX) or AVX512 VNNI; per-row/col scales applied once after the last K block (`apply_scale`) (READ amx_kernels.hpp:65-67, 1609-1618, 2490-2503). No pre-dequantized weight copy.
- GPU side: Marlin / FP8 / GGUF dequant CUDA kernels (READ names: kt-kernel/cuda/gptq_marlin/gptq_marlin.cu, cuda/custom_gguf/dequant.cu; internals UNREAD).
- KV cache quantization: absent in kvc2 (searched kvc2 for "quant": only `QuantType` used as model weight id in the hash).

## D8 Speculative decoding / MTP
- Absent in kt-kernel and archive balance_serve (searched "speculative|draft|mtp" in kt-kernel/python, operators, archive/csrc/balance_serve). Current deployments rely on SGLang (UNREAD).

## D9 Multi-device and distributed
- NUMA as tensor parallelism on CPU: each MoE layer is split into `tp_count` parts, one per NUMA node; `do_numa_job` runs every part on its node, then `merge_results` sums partial outputs (READ operators/moe-tp.hpp:20-60, 202-220; amx/moe_base.hpp:768-780). `numa_nodes` must match `threadpool_count` (READ experts_base.py:334-341).
- Hot/cold expert split CPU↔GPU: `generate_gpu_experts_masks` picks the global top-N experts by activation frequency across all layers for the GPU; the rest run on CPU (READ experts_base.py:162-213). `physical_to_logical_map` remaps experts at load (READ amx/moe.hpp:265-271). Doc says layerwise prefill collects routing stats and redistributes GPU experts (DOC kt-kernel/README.md:571).
- Multi-GPU via rule files (archive "multi-gpu" YAMLs) placing layers on devices (READ file list optimize_rules/*multi-gpu*.yaml; content UNREAD).

## D10 Determinism and reproducibility
- No batch-invariance or seed handling in kt-kernel (absent; searched "seed|deterministic": only comments).
- `max_deferred_experts_per_token` changes numerics by design: the lowest-scoring experts (beyond `protected_k`) of layer L are computed asynchronously and their output is written into the next slot and merged into layer L+1's output (`incremental` merge), so their contribution enters the residual stream one layer late (READ experts_base.py:501-529, 576-598, 862-878; moe-tp.hpp:260-266; amx/moe_base.hpp:768-780). Default 0 (off) (READ experts_base.py:425, 454-455).
- Code comments record a past nondeterminism bug from host-callback ordering on Ascend and the switch to synchronous submit (READ experts_base.py:645-656, 824-829).

## D11 Failure behaviour and observability
- Loud: unknown method, swiglu misuse, ISA newer than host, `qlen` exceeding C++ buffer sizes (`_check_qlen_fits_cpp_buffers`), forward before load ("Not Loaded"), pre-quantized load errors (READ experts.py:204-215, 381-392; _cpu_detect.py:45-50; experts_base.py:531-550; moe-tp.hpp:203-205; amx/moe.hpp:340-342).
- Silent: variant fallback chain (debug-only prints); archive rules leave unmatched modules on `default_device`; Ascend degraded callback worker silently degrades to sync (READ _cpu_detect.py:251-265; optimize.py:99-104; experts_base.py:73-83).
- Metrics: kvc2 and scheduler expose Prometheus-style metrics on configured ports (READ scheduler.h `sched_metrics_port`, `kvc2_metrics_port`; prefix.cpp:595-596 histograms of matched length). Compile-time `FORWARD_TIME_REPORT` prints per-layer bandwidth/GFLOPS (READ moe-tp.hpp:221-248).
- Config surface: kt-* SGLang flags (~6-8 core: method, weight path, cpuinfer, threadpool count, num GPU experts, deferred experts, gpu prefill threshold) (DOC kt-kernel/README.md:47-52, 528); archive scheduler `Settings` ~30 fields (READ scheduler.h).

## D12 What is distinctive and worth taking
1. Declarative module→kernel rules with per-phase device and op (`prefill_op/generate_op`, `prefill_device/generate_device`), first-match-wins, regex + class match. archive/ktransformers/optimize/optimize.py:63-107; optimize_rules/Qwen3Next-serve.yaml. Direct prior art for AtomaIntelligence; we should keep the idea but (a) record which rule produced each value and (b) refuse instead of the silent `default` for unmatched modules. READ.
2. CPU work enqueued as a host callback on the GPU stream (`cudaLaunchHostFunc`), so CPU expert compute participates in stream order and graph capture, with fixed pinned buffers per captured batch size. cpuinfer.h:84-120; experts_base.py:216-293. For our heterogeneous future (CUDA) and as a pattern for Metal `addCompletedHandler`/shared events. READ.
3. Phase-aware GEMM choice by a closed-form threshold: `mat_mul` iff `qlen > 4*E/k` (tokens per expert > 4), else `vec_mul`; prefill/decode split at qlen>1. amx/moe.hpp:238-262; moe_base.hpp:187-192. A resolver rule with an explicit formula, not a magic batch size. READ.
4. Activation-quantized W4A8/W8A8 on CPU with scales applied once per output tile; weights pre-packed into tile layout at load (or saved after online quant) — dequant out of the hot loop. amx_buffers.hpp:47-62; amx_kernels.hpp:2490-2503; amx/moe.hpp:263-395. READ.
5. Prefix cache keyed by chained XXH64 hashes seeded with (model, quant, K/V, layer) and a binary search over page counts. kvc2/src/prefix.cpp:77-90, 575-606. Our SHA-256 chain could use the same monotone binary search; seeding with model+quant identity prevents cross-model reuse. READ.
6. O_DIRECT, block-aligned, per-layer array files for disk KV with io_uring/libaio and persisted allocator metadata — survives restart. kvc2/src/async_store.cpp:40-95, 140-188. READ.
7. Hot-expert placement from activation frequency across all layers (global top-N, not per layer). experts_base.py:162-213. READ.
8. Caution: "deferred experts" trade exactness for overlap (output merged one layer late). experts_base.py:501-529, 862-878. Not compatible with a CPU reference oracle unless labelled as a non-exact mode. READ.

## Metadata block (FRONTIER.md format)
- id: A-SERVE-ktransformers
- aspect: heterogeneous CPU/GPU MoE inference; injection rules; tiered prefix KV
- title: KTransformers kt-kernel + archived balance_serve/kvc2
- authors: KVCache.AI (Tsinghua MADSys) contributors
- venue: GitHub source (+ papers/ in repo, not read)
- date: 2026-12-15 (pinned commit)
- links: https://github.com/kvcache-ai/ktransformers
- evidence: code (pinned 7090f7c1be008ad34a1ca8c4d6685f8c03b6f7f8)
- claims: YAML first-match module→(op, device) rules per phase; CPU MoE via host callbacks on CUDA stream; NUMA-as-TP with merge; AMX/AVX512 W4A8/W8A8 with tile-packed weights; global hot-expert GPU placement; deferred experts (inexact); kvc2 256-token pages, XXH64 chained prefix hashes + binary search, GPU/CPU/disk tiers with O_DIRECT; FCFS scheduler with unused SLO fields
- value_to_us: medium-high (rules system and hash/tier design; MoE-specific parts lower for dense Qwen3.5-0.8B)
- disposition: adopt 1 (with provenance + refuse), 3, 5, 6; note 2 for CUDA phase; reject 8 for exact mode
- repro: none run (read-only audit)
- conflicts: archive vs current split — balance_serve/kvc2 is archived; current serving is via SGLang fork (not in this repo)
- read_by: Claude (cloud session, subagent), 2026-12-15
