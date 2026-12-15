# IR-A-SRVF-01 Frontier inference servers: source-level audit, the Atoma engine held against it, novel openings

Asked by the owner, 2026-12-15: "do a deep-research run and reverse engineering audit of the best engineered
servers so we can understand how we can make the C++/metal server ... audit these and then hold the atoma server
against the audit and find novel implementations and lets finish the engineering that we have already decided on
... maybe we consider being hardware agnostic, and the atomaintelligence extends not just to kernel routing and
optimization while in motion, but to identifiying that hardware and activating the proper engineering in the server
to run at highthroughput."

This record is the "frontier server audit" that ONE_MIND §4.5 listed as missing (Q3, server half). It feeds
aspects A-SCHED, A-ATTN, A-KERN, A-PREFIX, A-SPEC, A-DET, A-ADAPT and A-MLX, and the new aspect A-SERVE
(FRONTIER.md A-SERVE, LIT-A-SERVE-01 to 20).

NOTHING HERE IS CARRIED. No file of any audited server was copied into `crates/` or `native/`. No server was built
or run: every statement about behaviour is READ in the source at the pin, DOC (the repo's own docs), or EXTERNAL (a
number the repo states). Comparisons with Atoma cite this repo at main `eb2ecf0`. R15 (independent review) is owed.

Labels  READ = seen in source at the pin, with path:line.  DOC = repo docs only.  EXTERNAL = others' number.
        INFERRED = my reading of READ facts.  "Not found" always means: not found in these 20 servers at these pins,
        by the searches recorded in the notes. It is never a claim about the whole field.

## 0. Method

- 22 repositories cloned shallow at their HEAD on 2026-12-15 (pins in `PINS.txt`; mlx-lm was listed twice by the
  owner and is one entry; mlx.distributed is read inside `mlx`; TabbyAPI with ExLlamaV3; llm-d with its inference
  scheduler; SGLang's MLX backend inside `sglang`; Mooncake added because Dynamo, LMCache and SGLang depend on it).
- Six readers worked in parallel on server families, each against one brief (`METHOD.md`): twelve dimensions D1-D12
  per server, every claim labelled, path:line at the pin. Their notes are `notes/<server>.md` (about 330 KB).
- Checked before use: every `file:line` reference in the notes was resolved against the
  pinned trees by script. 1,330 of 1,336 resolve to an existing file with at least that many lines; the 6 that do not
  are line ranges a few lines past the end of the file (vllm `file_mapper.py`, sglang `mamba_hook.py`, exllamav3
  `attention_fn/dispatch.py`, MAX `parallelism.py`). The claims every decision below rests on were re-read by hand:
  MLX factored qmv (`mlx/backend/metal/kernels/quantized.h:76-85, 225-234`), oMLX row-exact qmv and the M1 verify MMA
  gate (`omlx/patches/row_exact_qmv.py:1-22`, `m1_verify_mma.py:340-352`), vllm-metal block-keyed recurrent slabs
  (`attention/state/align.py:1-24`), MLX architecture generation parse (`device.cpp:742, 1109-1110`), Dynamo router
  cost (`lib/router/scheduler/src/selector/reference.rs`), TRT-LLM `steady_spec_prepare.py` and `_router_index.py`.

## 1. Roster and pins

| # | Server | Repo @ pin (12) | Kind | Notes file |
|---|---|---|---|---|
| S1 | mlx-lm | ml-explore/mlx-lm @ c99e51b51c29 | Apple, reference single-node server | notes/mlx-lm.md |
| S2 | MLX core + mlx.distributed | ml-explore/mlx @ 533858608d37 | Apple array framework, Metal backend, ring/MPI/JACCL | notes/mlx.md |
| S3 | vllm-metal | vllm-project/vllm-metal @ 1340078cc53f | vLLM v1 platform plugin on MLX + custom Metal | notes/vllm-metal.md |
| S4 | vllm-mlx | waybarrios/vllm-mlx @ 214eeb3e0ea5 | continuous batching over mlx-lm | notes/vllm-mlx.md |
| S5 | rapid-mlx | raullenchai/Rapid-MLX @ 51322ad78270 | Apple, compiled decode step, Lattice tuner | notes/rapid-mlx.md |
| S6 | oMLX | jundot/omlx @ 21d750ab8ff4 | Apple, SSD prefix tier, verify kernels | notes/omlx.md |
| S7 | exo | exo-explore/exo @ a60b95698ca8 | multi-device Apple cluster | notes/exo.md |
| S8 | Parallax | GradientHQ/parallax @ 162354a03234 | heterogeneous pipeline across nodes | notes/parallax.md |
| S9 | vLLM | vllm-project/vllm @ ce21d7a1b7a1 | CUDA reference engine (v1, Model Runner V2) | notes/vllm.md |
| S10 | SGLang (+ MLX backend) | sgl-project/sglang @ 7aa3c2d61724 | CUDA engine, overlap scheduler, HiCache | notes/sglang.md |
| S11 | TensorRT-LLM | NVIDIA/TensorRT-LLM @ bdae57e7c09f | C++ batch manager + PyTorch executor | notes/tensorrt-llm.md |
| S12 | LMDeploy | InternLM/lmdeploy @ f6f2bd09a0fc | TurboMind C++ engine + PyTorch engine | notes/lmdeploy.md |
| S13 | Modular MAX | modular/modular @ 8d17e033b587 | MLIR/Mojo graph compiler, HAL, NVIDIA/AMD/Apple | notes/modular-max.md |
| S14 | Dynamo | ai-dynamo/dynamo @ 340f6d59f051 | Rust router/planner above engines | notes/dynamo.md |
| S15 | llm-d (+ scheduler) | llm-d/llm-d @ 3ad35e52af26, llm-d-inference-scheduler @ 8e6ab2ff87b8 | Go endpoint picker | notes/llm-d.md |
| S16 | LMCache | LMCache/LMCache @ ec126cea6a00 | KV cache server beside engines | notes/lmcache.md |
| S17 | Mooncake | kvcache-ai/Mooncake @ 5bd74bcbf1d1 | transfer engine + distributed KV store | notes/mooncake.md |
| S18 | llama.cpp | ggml-org/llama.cpp @ 08c00f2becc8 | ggml, Metal/CUDA/CPU, server slots | notes/llama.cpp.md |
| S19 | KTransformers | kvcache-ai/ktransformers @ 7090f7c1be00 | CPU/GPU heterogeneous MoE | notes/ktransformers.md |
| S20 | ExLlamaV3 + TabbyAPI | turboderp-org/exllamav3 @ 813d9d3f1337, theroyallab/tabbyAPI @ 9c6010884402 | EXL3 trellis quant, CUDA/ROCm | notes/exllamav3-tabbyapi.md |

## 2. The frontier read together (one dimension at a time)

### 2.1 The step loop and host overhead (D1, D5)

1. **Everyone that serves at scale overlaps the CPU's planning of step N+1 with the device running step N.** vLLM
   keeps a depth-2 batch queue and schedules with placeholder tokens (`v1/engine/core.py:761-890`,
   `async_scheduler.py`). SGLang goes further: a device-resident FutureMap gathers step N+1's input ids by request
   slot, so the CPU never touches token values (`managers/overlap_utils.py:129-345`). TensorRT-LLM (`py_executor.py`
   overlap loop) and MAX (`overlap_text_generation.py`) do the same. On Apple: mlx-lm double-buffers with
   `async_eval` (`generate.py:1505-1519`), SGLang's MLX backend keeps two lazy graphs in flight
   (`hardware_backend/mlx/scheduler_mixin.py:100-270`), vllm-metal feeds the lazily sampled token to the next step as
   a device input (`decode_pipeline.py:1-30`). READ.
2. **Host work per step is attacked by replay, not by a faster Python.** TRT-LLM records one full input-preparation
   pass for a steady decode batch and replays later steps by writing a few integers into a pinned ring that one kernel
   scatters into every device input (`_torch/pyexecutor/steady_spec_prepare.py:1-18`). vLLM stages host writes and
   applies them once (`StagedWriteTensor`). ExLlamaV3 captures CUDA graphs per module, records the pointer-parameter
   sites, and on each launch patches only the nodes whose parameters changed (`exllamav3_ext/graph.cu:196-254`). READ.
3. **No Apple server holds a persistent step program.** MLX has no command-buffer capture, no indirect command
   buffers, no binary archive (searched `IndirectCommandBuffer|MTL4|BinaryArchive`, notes/mlx.md D5); `mx.compile`
   caches a traced tape but still instantiates and dispatches a fresh graph per call (`mlx/compile/compile.cpp:298-374`).
   llama.cpp reuses its graph object under shape predicates with n_kv padded to 256 (`src/llama-context.cpp:2026-2092`)
   but re-encodes every Metal command buffer each step. rapid-mlx compiles the whole decode step with cache tensors as
   explicit inputs and outputs (`compiled_decode.py:283-457`), qualified for one model only. Every other Apple server
   rebuilds a lazy graph per step. READ (INFERRED for "no Apple server": the seven Apple codebases read).
4. Graph dispatch tables are keyed by a structured shape key, and a shape outside the table is either eager (vLLM
   `cudagraph_utils.py:285-601`, SGLang `can_run_graph`) or a refusal (MAX: an uncaptured verify width raises,
   `pipelines/lib/graph_capture.py:264`). READ.

### 2.2 K/V memory and hybrid recurrent state (D3, D4)

1. **Block size**: vLLM 16 (64 for hashing on the disk tier), SGLang 1-token pages, TRT-LLM configurable, LMCache
   256-token chunks, ExLlamaV3 256, llama.cpp cells. vllm-metal splits two sizes: large hybrid-aligned scheduler blocks
   (for example 144) and 16-token kernel blocks through a zero-copy reshape (`platform.py:1324-1388`). READ.
2. **Prefix identity**: chained hashes everywhere. SHA-256 chains in vLLM, oMLX (salted with the model name and a
   numerics revision, `paged_ssd_cache.py:295-450`), TRT-LLM V2, MAX (`rust_kv/kv-core/src/hash.rs`); blake2b in
   ExLlamaV3, xxh3/xxh64 in Dynamo and KTransformers, blake3 in LMCache. **Conflict, recorded**: TRT-LLM V2 takes the
   SHA-256 digest alone as identity and documents the security invariant (`kv_cache_manager_v2/blockRadixTree.h:65-81`);
   LMDeploy treats a hash as an index and compares tokens exactly on every hit (`prefix_trie.h:22-32`). READ.
3. **Hybrid models (our Qwen3.5: 18 gated-delta + 6 full attention) converge on one rule.** A prefix hit is usable
   only up to the deepest boundary where every recurrent group holds a state checkpoint: vLLM's coordinator by
   fixed-point iteration (`v1/core/kv_cache_coordinator.py:744-830`), MAX's joint hit with Recurrent = deepest resident
   boundary (`rust_kv/kv-core/src/prefix_hit.rs:142-196`), Dynamo's index (`kv_cache_groups.rs:4-18`), Parallax
   (`cache_manager.py:760-790`), ExLlamaV3 (`pagetable.py:587-640`). READ.
4. **Where the recurrent checkpoints come from** — four designs:
   (a) *state slab per scheduler block, copied forward before each step, old slabs immutable* — vllm-metal
   (`attention/state/align.py:1-24`), MAX publish-and-move (`recurrent_coordinator.py`);
   (b) *prefill chunks cut at snapshot points* — TRT-LLM `kFORCE_CHUNK` (`batch_manager/microBatchScheduler.cpp:265-312`),
   vLLM chunk clipping to Mamba block edges (`scheduler.py:646`);
   (c) *sparse checkpoints at a stride, thinned* — rapid-mlx (max 4 at stride 2048, `hybrid_state_checkpoints.py`),
   exo (one per 4096 chunk), LMDeploy (interval 4096, KV and state share one slab), llama.cpp (at chat-turn boundaries
   with thinning, `server-context.cpp:2727-2802`);
   (d) *at the agent's next divergence point* — mlx-lm re-renders the chat with placeholder next turns to find where
   the next request will diverge and snapshots exactly there (`server_v2/chat/rendering.py:239-309`). READ.
5. **Checkpoint bytes**: SGLang stores cached gated-delta states as int8 per (head, k-channel) and dequantizes once on
   a hit, and evicts by rebuild cost (`mamba_checkpoint_pool.py`, `evict_policy.py:85-120`); oMLX offers bf16, int8
   row-wise and randomized-Hadamard int8/int16 codecs (`boundary_snapshot_store.py:55-70`); vLLM ReplaySSM keeps a
   ring of the last 16 SSM inputs instead of full states (`config/cache.py:343-363`). READ.
6. **Persistence across restart**: vLLM disk tier namespaced by sha256 of the layout fields
   (`kv_offload/file_mapper.py:24-160`); SGLang L3 key over a versioned msgpack namespace with dtype and byte layout
   (`hicache_key_scheme.py`); ExLlamaV3 fingerprint includes sampled weight bytes, format version, layout and K/V bits,
   records carry magic + crc32 (`disk_cache.py:56-118`); Mooncake records carry seq + CRC-32C, 4 KiB-aligned values,
   and refuse older metadata formats (`storage_backend.h:285-292, 1734-1770`); LMCache writes headerless raw bytes
   with tmp-then-rename. Dynamo has **removed** its KVBM tier manager and refuses its config with a migration message
   (`components/src/dynamo/vllm/args.py:743-763`). READ.

### 2.3 Hardware identification and kernel selection (D6): the owner's "hardware-agnostic" question

| Server | Hardware key | How a kernel or path is chosen | Unsupported case |
|---|---|---|---|
| MLX | arch string `applegpu_gNNx` parsed to (generation, class) (`device.cpp:727-767`) | hand tables per class: command-buffer size, qmv/qmm row limits (`quantized.cpp:89-147`); NAX int8 matmul needs gen ≥ 17 and macOS ≥ 26.2 (`device.cpp:1109-1110`) | SDPA availability returns (bool, reason) but falls back silently unless `force_fused` |
| oMLX, rapid-mlx | `applegpu_gNN` generation integer | per-generation facts (g13: no native bf16, so fp16; M1 verify MMA only on g13); rapid-mlx Lattice: (hardware, model, context) profiles → knob cells that must carry provenance; env cannot override ISA requirements (`lattice/profiles.py:51-184`) | rapid-mlx refuses unknown chips; oMLX falls back softly |
| vllm-metal | device + measured kernel geometries | admission table built from measured geometries, not model names; typed `PagedFallbackReason` per dispatch (`metal/ops_internal.h:40-94`) | recorded fallback |
| llama.cpp | ggml backend registry, GPU family (Apple7 = M1) | offline tuning tables per family with bucketed shape keys (`ggml-metal-tuning.*`); **probe by compile**: Metal 4 tensor API and bf16 detected by compiling a dummy kernel at init (`ggml-metal-device.m:1183-1280`); few-row MMA kernels for 2-16 rows (`ggml-metal-common.cpp:52-165`) | **silent CPU fallback** for any op a backend cannot run (`ggml-backend.cpp:1769-1773`) |
| MAX | HAL driver plugin reports `<vendor>:<arch>` (`MLRT/.../AcceleratorArch.cpp`): `sm_90a`, `gfx942`, Metal M1..M6 by device-name match (`Target/lib/Metal/Device.cpp:132-154`) | compile-time table arch → target info; kernels specialised per target at compile time, plus runtime branches on compute capability and shape (`linalg/matmul/gpu/__init__.mojo:1225-1330`; M1-M4 8x8 simdgroup GEMM needs k % 16 == 0) | comptime assert on unknown arch; "Unknown device name" error |
| TRT-LLM | compute capability | `route()` over (checkpoint config, engine args, compute capability) returns one implementation or `NoTarget(why)`; `require` mode forbids fallback (`_torch/modeling_v2/_router_index.py`); op catalog entries carry `reference`, `is_valid`, certified `CELLS` and `ARCHS`, CI drives every cell against the reference (`catalog/_op.py:1-35`) | refusal; but attention backend falls back with a warning (`_torch/attention/backends/utils.py:60`) |
| LMDeploy | SM arch | GEMM kernels filtered by arch, then an analytic cost model with a persisted dispatch cache (`turbomind/kernels/gemm/gemm.cu:127-252`) | `TM_CHECK` refusal naming the full request (`delta_rule.cu:78-88`) |
| vLLM | `current_platform` (CUDA, ROCm, TPU, XPU, CPU; macOS is CPU) + out-of-tree platform plugins, which override built-ins (`platforms/__init__.py:193`) | each attention backend `validate_configuration` returns reasons; priority list per platform (`attention/backends/...`, `platforms/cuda.py:462-517`) | refuses when the user forced a backend; auto path silently takes the next; CUDA-graph mode downgraded with a warning |
| SGLang | platform probe (returns CPU on any exception) | MonoSpec: per-model, per-ISA kernel plugin declaring widths, accepted features, requirements, numerics bound (bitwise or tolerance), a graph-capturable forward keyed by ShapeKey; server refuses at startup listing every reason (`kernels/plugin_kernels/amd/spec.py`); `declare_resolution(source, field=value)` provenance for every derived config value (`arg_groups/overrides.py:112-197`) | fused-op dispatch silently uses the native reference |
| ExLlamaV3 | compute capability + device fingerprint | attention: ordered candidate list, each returns None or a function, none → `ValueError("No matching attention function")` with a report (`attention_fn/dispatch.py`); GEMM autotune persisted under a device fingerprint, versioned, stale records rejected (`exl3_gemm.cu:57-115`) | loud |
| KTransformers | none (rules name devices) | YAML rules, first match maps a module to an operator and device, separate prefill and decode ops (`optimize/optimize.py:63-107`); closed-form GEMM switch `qlen > 4·E/k` (`amx/moe.hpp:238-262`) | unmatched modules take the default silently |
| exo | RAM + Metal working set + chip string | layers split by free memory, largest remainder; FLOPS profiling is a TODO (`profiling.py:74`) | loud, named refusals |
| Parallax | chip-name tables of TFLOPS and bandwidth | roofline prior replaced by a measured EWMA per-layer latency once running (`node.py:354-386`); water-filling layer split capped by memory | **silent defaults**: unknown NVIDIA = 50 TFLOPS, 600 GB/s; every Apple chip = 100 GB/s |
| Mooncake | sysfs PCIe distance + NUMA → topology matrix with preferred/available sets (`topology.cpp:518-735`) | NIC per transfer from the matrix | no RDMA device → TCP installed without a log line (`transfer_engine_impl.cpp:607-614`) |

READ for every row. Reading: the field has converged on (1) an **architecture string** as the hardware key
(`applegpu_g13s`, `sm_90a`, `gfx942`), (2) **per-arch tables or compile-time specialisation** for kernel choice, and
(3) a **contract per kernel** (requirements, numerics bound, reference, certified cells) in the two newest designs
(SGLang MonoSpec, TRT-LLM catalog). Only Parallax measures and then replaces its prior; only ExLlamaV3 and LMDeploy
persist a measured choice keyed by device. Silent fallback is common (llama.cpp, SGLang, MLX, Parallax, Mooncake,
LMCache's builtin-hash fallback `token_hasher.py:145-160`).

### 2.4 Quantised weights and where dequantisation happens (D7)

- **MLX decode already keeps dequantisation out of the inner product.** The affine `qmv` pre-divides `x` by the bit
  position powers, masks the packed weights without shifting, accumulates `x·q`, and returns
  `scale * accum + sum(x) * bias` per group (`mlx/backend/metal/kernels/quantized.h:76-85, 225-234`). This is form (a)
  of ONE_MIND §3.4.5 and answers measurement K-E2 by reading: yes, it factors. Prefill `qmm` dequantises tiles into
  threadgroup memory. READ.
- TurboMind and KTransformers repack weights at load into the kernel's tile layout so the hot loop reads pre-swizzled
  tiles (`convert_v3.cu:34-140`; `amx/moe.hpp:263-395`); ExLlamaV3 decodes its trellis codes in registers inside the
  GEMM (`exl3_dq.cuh`). READ.

### 2.5 Speculative decoding and the gated-delta problem (D8)

1. **Verify width changes greedy argmax**, because stock quantised matmul switches kernels with the row count. Two
   answers: oMLX runs verify rows through the one-row decode traversal so row r of the M-row call equals the one-row
   call bit for bit (`omlx/patches/row_exact_qmv.py:1-22`); MAX runs the multi-row kernel for one row so decode equals
   verify (`nn/_graph_ops/__init__.py:17315-17340`, `deterministic` defaults True). rapid-mlx instead fixes a
   deterministic MTP depth schedule per request (`spec_decode/mtp/reproducible_depth.py`). READ.
2. **Rejected drafts on gated-delta layers**: five designs that avoid copying state per draft token. MAX: verify never
   writes the live state; per-token updates go into a ring and the accepted ones are folded in one launch
   (`speculative/gated_delta_rollback.py`). ExLlamaV3: two state rows per slot with a parity bit; full accept flips the
   parity, partial accept replays the scan over the accepted tokens (`gated_delta_net.py:48-140`). llama.cpp
   `rs_replay`: one state plus the last ubatch's k/v/gate/beta, rollback replays the kept tokens first
   (`src/llama-memory-recurrent.cpp:107-130, 234-257`). vllm-metal: park the span-final state, re-scan only the
   accepted prefix, cap drafts at state-block boundaries (`attention/impls/gdn_spec.py:1-15`). oMLX: defer the state
   commit and fuse it into the next launch (`patches/qwen35_gdn_verify_fused.py:5-25`). TRT-LLM: a verify kernel over
   a 16-token history (`kernels/gdnVerifyKernels.h`). READ.
3. **Matrix units in verify on the M1**: oMLX has a simdgroup 8×8 verify matmul with weights as operand A and no
   threadgroup staging, enabled only on `applegpu_g13` (`patches/m1_verify_mma.py:33-45, 340-352`); llama.cpp has
   few-row MMA kernels with per-type crossover minima. READ.
4. Anti-patterns (vllm-mlx): batch-wide all-or-nothing acceptance (`scheduler.py:1100`) and an "optimistic" mode that
   accepts drafts unchecked (`:1068`). READ.

### 2.6 Determinism and replay (D10)

vLLM has the most complete batch-invariant mode: K-reduction split fixed per shape, all-reduce replaced by all-gather
plus a fixed rank-order sum, pinned NCCL settings (`model_executor/determinism/batch_invariant.py`), counter-based sampling
keyed by (seed, position), and a trace-replay mode that forces recorded tokens while computing real logprobs
(`v1/worker/gpu/sample/trace_replay.py`). SGLang: `multinomial_with_seed`, `batch_invariant_ops`, and the **KV
canary**: each slot carries a chained digest of (token, position, previous slot) stamped on write and checked on read,
with a deterministic token oracle and fault injection (`srt/kv_canary/`). MLX's JACCL mesh fixes the reduction order.
ExLlamaV3 documents "determinism is not guaranteed". **No server keeps a hash-chained step receipt or a replay
comparator that re-executes and checks bytes.** READ (absence: searched receipt|replay|digest in the step paths).

### 2.7 Failure behaviour (D11)

Loud designs to copy: TRT-LLM route-or-`NoTarget`, MAX comptime assert, ExLlamaV3 attention dispatch, LMDeploy
`TM_CHECK` naming the request, rapid-mlx fail-closed qualification with named reasons and a count of installed fused
modules, Dynamo's removal of KVBM with a migration error. Silent designs to avoid: llama.cpp CPU fallback, SGLang
fused-op fallback and CPU-on-exception platform probe, MLX SDPA fallback, Parallax default hardware numbers, Mooncake
TCP install, LMCache builtin hash, vllm-mlx exception swallowing and silent thread-model switch. READ.

## 3. The Atoma engine held against the audit

Atoma at main `eb2ecf0`: `native/rt` (C ABI v3, ticketed shell, page pool, snapshot store, plan validator, CPU
oracle, MLX executor sources intaken but not the throughput path), `crates/om-sched` (policy and replay),
`crates/om-intel` (AtomaIntelligence resolver), `crates/om-discover`, the identity record and receipts of §3.4.5.

| Dimension | Frontier best (who) | Atoma today | Verdict |
|---|---|---|---|
| Fail loud | TRT-LLM `NoTarget`, MAX assert, ExLlamaV3 dispatch | one message shape, no silent fallback, sticky fault latch, holes named (`H-KERNEL-01` etc.), §3.4.3 rules 1-5 | **ahead of most; level with the best** |
| Provenance of every engine value | SGLang `declare_resolution`, rapid-mlx Lattice cells | every value carries rule id + evidence label (§3.4.4) | **level**; ours is pure and replayable (G-AI-1), theirs are logs |
| Replay and receipts | vLLM trace replay, SGLang KV canary | SHA-256 step receipt over ABI version, weights digest, plan, page/snapshot generations, output tokens (`rt_abi.h` `rt_step_result`); replay comparator designed (P2-37) | **ahead** (no audited server chains receipts) |
| Prefix identity | SHA-256 chains (vLLM, oMLX, MAX, TRT-LLM V2) | SHA-256 chain, domain-separated, length-prefixed `extra` (`om-sched/src/pages.rs:60-78`), digest-only like TRT-LLM V2 | **level**; salt with the numerics profile per §3.4.5 identity record (oMLX does it, below) |
| Hybrid prefix rule | min over groups, recurrent = deepest checkpoint (vLLM, MAX, Dynamo) | align-mode chunking on boundaries and "hit without snapshot is not used" (`om-sched/src/machine/source_tests.rs:345, 411`) | **level on the rule** |
| Recurrent restore points | block-keyed state slabs copied forward (vllm-metal, MAX); divergence-point snapshots (mlx-lm) | 2 snapshots per running sequence (AI-P3); "a recurrent model has no restore points yet" (§3.4.4 note 4) | **behind**: the gap that most limits agent workloads on Qwen3.5 |
| CPU/device overlap | device-resident token relay (SGLang FutureMap), depth-2 queue (vLLM) | ABI supports many tickets; `max_in_flight = 1` (AI-P4) until PR-SCHED-1 | **behind, by decision**; the ABI already has what the frontier needed to add |
| Persistent step program | TRT-LLM steady replay, ExLlamaV3 patched graphs (CUDA only) | designed (§3.4.5 K-R4, K-R5); MLX executor rebuilds a lazy graph per step | **absent; and absent on Apple everywhere** — the main novel opening (§4 N1) |
| Row-invariant verify | oMLX row-exact qmv, MAX row-invariant matmul | K-R2 designed; K-9 exact integer 1 + L block designed | **behind on build, ahead on design** (integer-exact is across thread counts and machines; theirs is per-kernel float traversal) |
| GDN rollback | ring + fold (MAX), parity rows (ExLlamaV3), replay (llama.cpp) | snapshot in / snapshot out per step; drafts not implemented by the oracle | **behind** |
| Dequant out of hot loop | MLX qmv (factored), TurboMind repack | form (a) designed (§3.4.5), K-9 | MLX already does form (a); K-E2 is answered by reading (§2.4) |
| Hardware key | arch string `applegpu_gNN` / `sm_XX` / `gfx…` | `SubstrateClass = (os, cpu arch)` (`om-intel/src/registry.rs`); accelerator record has name, working set, max buffer, unified memory, read by no rule | **behind**: the key cannot tell an M1 from an M5 or two NVIDIA generations |
| Unified-memory hygiene | vllm-metal residency set + wired limit + commit probe; MLX residency chunks; vllm-mlx buffer-count cap | AI-M0 designed, not built | **behind** |
| Calibration | Parallax prior → measured EWMA; ExLlamaV3/LMDeploy persisted dispatch cache by device fingerprint | `H-CALIB-01` | **absent** |
| Disk tier, persistence | vLLM, SGLang L3, ExLlamaV3, Mooncake records with version + CRC | inherited SSD tier not taken in (Phase 3); persistence designed bitwise | **behind on build**; the record format below is ready to copy |
| Multi-device | JACCL (TB5 RDMA), exo/Parallax placement, Dynamo/llm-d routing | none (single M1) | out of scope on this hardware; keep the router cost shape (Dynamo) for later |

## 4. Novel openings: what Atoma can do that none of the 20 does (at these pins)

Each is a candidate, not a claim. Each becomes a preregistration before anything is said about it.

- **N1. A persistent step program on Metal.** No Apple server encodes a step once and replays it: all rebuild a lazy
  graph or re-encode command buffers (§2.1.3). The CUDA servers show the shape (ExLlamaV3 patched graph nodes,
  TRT-LLM steady replay through a pinned ring). The Metal form: per (model, band), one encoded program (indirect
  command buffer, or Metal 4 argument tables) over resident weights, page pool and scratch, whose per-step inputs are
  written into one argument buffer (positions, block table slice, slot ids). This is K-11 arm (a) and §3.4.5 K-R4/K-R5;
  the audit says it is unclaimed on Apple. Measure: encodes per step (target 0), host time per step, tok/s against
  mlx-lm on the M1.
- **N2. Exact integer verify that is bit-identical across thread counts and machines.** oMLX and MAX reach decode =
  verify bit identity by sharing a float traversal inside one kernel on one machine. K-9's integer accumulation makes
  the 1 + L block equal to L one-row calls on any hardware. No audited server claims cross-hardware bit identity.
- **N3. The activation itself in the receipt.** SGLang logs resolutions and rapid-mlx stores provenance, but no server
  hashes the resolved configuration (kernel choice per layer, bands, pool sizes) into a replayable step receipt (our
  G-AI-5). Together with N2 this makes "the same machine class gives the same bytes" checkable.
- **N4. One ticketed contract for K/V pages, recurrent checkpoints and draft rollback, with digests checked on read.**
  The parts exist apart (vllm-metal slabs, MAX ring fold, SGLang canary). Joining them under the ABI's generation
  refs and the receipt chain, where a restored snapshot's digest is verified before use, is not in any one server.
- **N5. Hardware identification as a measured, refusing, cross-vendor record.** MAX has the cleanest key
  (`<vendor>:<arch>`) but resolves at compile time and never measures; Parallax measures but defaults silently;
  llama.cpp probes by compile but falls back silently. Combining the three — arch key, probe by compile, measured
  bandwidth and step cost replacing a labelled roofline prior, persisted under a device fingerprint, unknown hardware
  refused by name — at load time, in one pure resolver, is not in any one server. This is the owner's
  hardware-agnostic AtomaIntelligence (§5).

## 5. Hardware-agnostic AtomaIntelligence: the design the audit supports

The owner's proposal, read against the frontier: AtomaIntelligence identifies the hardware and turns on the
engineering that runs it at high throughput, not only kernel routing during the run. The audit shows how to do this
without guessing and without a silent fallback. Proposed (design; nothing built here):

1. **Certification key = (backend, arch id), not (os, cpu arch).** Arch id is the platform's own string: Metal
   `MTLDevice.architecture.name` (`applegpu_g13s` on the M1 family, what MLX, oMLX and rapid-mlx key on), CUDA
   `sm_<major><minor>[a]`, ROCm `gfxNNNN`, CPU ISA feature set (NEON, SVE, AVX-512, AMX). A machine whose arch id has
   no receipt is refused by name, as today for a substrate class.
2. **Device record v2** (additive to `rt_accel`): arch id string, GPU family bits (Apple7..9, Metal3, Metal4), native
   bf16, simdgroup-matrix / Metal 4 tensor support **by probe-by-compile** (llama.cpp's method: compile a dummy kernel
   at init; a failure is recorded, never assumed), unified memory, working set, max buffer, and a measured stream
   bandwidth (K-E1).
3. **Every engineering feature is a registry entry with a contract** (SGLang MonoSpec + TRT-LLM catalog shape):
   requirements (arch ids, families, element types, shapes), numerics class (bitwise-to-oracle, row-invariant, or
   tolerance with its bound), the reference it is checked against (our CPU oracle), the certified cells, and an
   `is_valid → (bool, reason)` that the resolver turns into a refusal. Features covered: kernel variants per
   operation and band, overlap depth, step-program mode (lazy / compiled / encoded), residency policy, K/V element
   type, draft width, recurrent checkpoint stride.
4. **Stage 2 calibration** (`H-CALIB-01`): each value first carries the label `roofline-prior` computed from the
   device record and the model's bytes (Parallax's prior), replaced by `measured` once the attach-time measurement
   runs, persisted under (device fingerprint, engine version, kernel set) and refused when stale (ExLlamaV3's autotune
   cache rule). The measured value goes into the receipt (N3), so an adaptive run still replays.
5. **Order of building**: the record and the key are hardware-agnostic now (cheap and additive); kernels are built
   for the M1 first, as ONE_MIND §3.4 item 7 already orders ("CUDA arrives as a second backend behind the same C ABI and
   the same gates, after Metal is wrung out"). No CUDA kernel is planned before hardware to certify it exists.

## 6. Packets this audit implies (fix-and-test form; written into ONE_MIND §8.4.9)

| Id | What | Bears on |
|---|---|---|
| SV-1 | Device record v2 and the (backend, arch id) certification key; probe-by-compile for Metal 4 tensor and bf16; refuse unknown arch ids | §5.1-5.2, `rt_accel`, `om-intel` registry |
| SV-2 | Recurrent checkpoint slabs keyed by page id with copy-forward (vllm-metal/MAX), prefix hit = min over groups, checkpoint stride as a resolver rule; replaces "two snapshots per sequence" for prefix reuse | AI-P3, §3.4.4 note 4 |
| SV-3 | Gated-delta verify that never writes live state: ring of per-token updates folded on accept; oracle-checked token by token | K-9 block, PR-SPEC-1 |
| SV-4 | Overlap depth 2 with a device-resident token relay (plan carries slot ids, not token values) — written as a preregistration under PR-SCHED-1, not built before it | AI-P4, S2 |
| SV-5 | Encoded step program on Metal (N1): one program per (model, band), per-step argument buffer only | K-11 (a), K-R4/K-R5 |
| SV-6 | Unified-memory rules: residency set for weights and pages, wired limit, commit probe before serving, live-buffer-count cap | AI-M0 |
| SV-7 | Page and snapshot digests checked on read in deterministic mode (SGLang canary shape) | receipts, N4 |
| SV-8 | Calibration store: roofline prior → measured, persisted by device fingerprint and version, stale refused | `H-CALIB-01` |
| SV-9 | Persisted page/snapshot record: magic, format version, identity digest (weights, tokenizer, numerics profile), CRC-32C, 4 KiB-aligned payload; older formats refused (Mooncake, ExLlamaV3) | Phase 3 tier, §3.4.5 identity |

## 7. Conflicts, gaps and limits of this pass

- Conflict: digest-only identity (TRT-LLM V2, Atoma) against token compare on every hit (LMDeploy). Ruling by the
  math, not preference: SHA-256 with domain separation has a pairwise collision probability of about 2⁻¹²⁸; a token
  compare protects against a hash defect, not a collision. Atoma keeps digest identity and SV-7 checks digests of
  content on read in deterministic mode, which also catches indexing bugs (the canary's purpose).
- Not read: MAX's MLIR compiler internals and remote KV connectors (UNREAD in notes/modular-max.md); TRT-LLM's
  C++ kernels beyond dispatch; vLLM ReplaySSM kernels; SGLang canary kernels. Line numbers marked `~` in
  notes/tensorrt-llm.md are approximate.
- Nothing was measured. Every number in the notes is EXTERNAL. PR-INF-1 (§7.1) is where any speed comparison is made.
- Shallow clones: history and blame not read; behaviour can differ from released wheels at older versions.
- R15 review owed.
