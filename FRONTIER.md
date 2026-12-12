# FRONTIER.md

Frontier literature document for the One Mind system (ONE_MIND.md §4.7). One file, grouped by aspect id (§4.0.1). It holds the stage I5 deepdive output defined in ONE_MIND.md §4.0 and §4.7: summaries of other people's work, each with a metadata block, and nothing else. Every claim below is **EXTERNAL**: reported by others, never a result of this system, never cited in ONE_MIND.md §9. Decisions drawn from it are made in ONE_MIND.md §4.6 and §6, not here.

One section per aspect, kept in §4.0.1 order. Each aspect section is written by its own deepdive session. Sections are independent; a session edits only its own section, and a section may be revised only by a later deepdive of the same aspect.

---

## A-KERN — Kernel engineering per backend

Scope (ONE_MIND.md §4.0.1): Metal Shading Language including the Metal 4 tensor APIs, CUDA, quantized matmul (int4, FP8, MX formats), fusion, occupancy. Source components this bears on: engine `native/rt` (Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`) and its Metal 4.1 int4+E8M0 work.

### A-KERN.0 Search record (intake stage I5)

| Field | Value |
|---|---|
| Read by | Claude (cloud session), 2026-12-12 |
| Date window | First posted 2025-01 to 2026-12, plus current vendor documentation |
| Sources searched | arXiv (via web search), Apple developer documentation and WWDC26, GitHub (ml-explore/mlx, vllm-project), vllm.ai blog, llama.cpp changelogs |
| Query terms | Metal 4 MTLTensor MPPTensorOps matmul2d; LLM inference Apple Silicon Metal kernels quantized matmul; low-bit quantized matmul int4 FP8 MXFP4 microscaling; NVFP4 Blackwell; LLM-driven GPU kernel generation; fused MoE kernel, operator fusion; decode memory-bandwidth roofline; FlashAttention-4, quantized-KV attention kernels; vllm-metal paged attention; llama.cpp and MLX Metal kernel changes |
| How each source was read | The session's network policy blocks arxiv.org, so every page was read through a fetch service. For long pages that service returns the first ~40k characters verbatim and a machine summary of the rest. A number that comes only from such a summary is marked **†** and must be checked against the PDF before it is used in any decision or cited anywhere. |
| Not reproduced | Nothing in this section has been reproduced by us. `repro` says so in every block. |
| Overlap with other aspects | Attention kernels proper belong to A-ATTN, determinism to A-DET, MLX and llama.cpp internals to A-MLX. They appear here only where the kernel-engineering content (tile shape, matrix hardware, dequantization placement, fusion) is the point. |

### A-KERN.1 What the source repo already established (INHERITED, for comparison only)

These are the engine's own findings at `e2ef7dc524`. They are listed so each summary's `value_to_us` can be read against them. They are not results of the unified system.

| Id | Inherited finding | Where |
|---|---|---|
| S-1 | Single-stream decode is at about 71% of an 8.5 ms/token bandwidth roofline (about 1.7 GB of active weights per token at 200 GB/s); at most about 28% is left for any single-stream kernel or dispatch work. | `docs/RT_COMPLETION_PLAN.md` B-1 |
| S-2 | Metal 4.1 int4+E8M0 two-stage Split-KV (MTLTensor + `matmul2d`): parity 10/10, throughput hypothesis **falsified**. Slower than exact bf16 SDPA at 8k and 32k context (889 µs vs 428 µs at 32k), wins by 5% only at 128k. Effective K/V bandwidth 20–33 GB/s against 117–157 GB/s for the bf16 kernel: about 1/7.8 of its own roofline. Named causes: half-empty 16-row tiles at GQA group 8, and a serial D loop. | `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-3 | Row-sharing kernels that keep every row bitwise equal to the M=1 result (`paged_sdpa_rows`, `qmv_rows`): correctness PASS, cost FAIL. M=8 costs 7.08× M=1 for attention and 4.42× MLX's M-row call on the lm_head matmul. The binding limit is per-row SIMD instruction issue forced by reproducing the M=1 reduction order, not K/V or weight bandwidth. Matrix hardware cannot be used because it reorders the sum. | `evidence/rt-m1/ROW_SHARING.md` |
| S-4 | The M=1 port of MLX `qmv_fast` is 1.23× slower than MLX's own (868 µs vs 709 µs on lm_head 248320×2048); M=1 lm_head is bandwidth-bound at about 330 GB/s. | same |
| S-5 | Engine benchmarks exist for int4+E8M0 `matmul2d`, MoE gate+up → in-register SwiGLU → down fusion, and a chunkwise gated-delta scan on Metal 4.1 (`rt_metal4_tensorops.mm`); none is wired into the engine. | `native/rt/rt_metal4_tensorops.h` |
| S-6 | Test machine for S-2 to S-4 was an Apple M5 Pro (`applegpu_g17s`), macOS 27, MLX 0.32.5 vendored. | evidence headers |

### A-KERN.2 State of the frontier in one table

Required by I5: the current best published method and the best shipping implementation, as far as this search found.

| Question | Answer from the sources below | LIT ids |
|---|---|---|
| Best published method, Apple GPU, M>1 (prefill, batched rows) | Metal 4 cooperative-tensor kernels on `mpp::tensor_ops::matmul2d`, with dequantization and activation done in registers, on M5-class GPUs that have matrix hardware. | 01, 02, 05, 14, 15 |
| Best published method, Apple GPU, M=1 decode | Hand-written SIMD GEMV with in-loop dequantization. The matrix path is reported not to raise the decode ceiling, which is set by memory bandwidth. | 04, 05, 06 |
| Best shipping implementation, Apple GPU | MLX `quantized_matmul` kernels (`qmv_fast`, and the newer matrix-unit variants for multi-row calls) and BaseRT; llama.cpp Metal is the usual baseline and trails both in the papers read. | 04, 05, 06, 14 |
| Best published method, NVIDIA, low-bit weights | Native FP4 block-scaled GEMM on Blackwell (NVFP4/MXFP4), with accuracy recovered by the quantizer, not the kernel. | 17, 18 |
| Best published method, NVIDIA, attention | FlashAttention-4 (pipelined, Blackwell); for low-bit K/V, tensor-core kernels that dequantize in registers or fold the affine terms out of the inner loop. | 20, 21, 22, 23 |
| Kernel search by LLM agents | Works for small operators and for fusion of tail operations; does not beat vendor GEMM; tolerance-based correctness checks are a known hole. No published Metal results. | 07–11 |

### A-KERN.3 Summaries

#### Apple GPU: Metal 4 tensors and the matrix path

```text
id            LIT-A-KERN-01
aspect        A-KERN (also A-ATTN)
title         Optimize custom machine learning operations with Metal tensors
authors       Apple (WWDC26 session 330; presenter names unknown)
venue         WWDC 2026, session 330 (video, transcript and code samples)
date          2026 (exact session date unknown); page read from a copy retrieved 2026-12-10
links         https://developer.apple.com/videos/play/wwdc2026/330/
evidence      technical report (vendor documentation)
claims        TensorOps is "a Metal Shading Language API which accelerates tensor operations on the GPU,
              including matrix multiplication and convolution", using Neural Accelerators in M5 and A19
              GPUs and falling back to available hardware on older Apple GPUs. 4- and 8-bit integer
              tensors arrived in macOS/iOS 26; macOS/iOS 27 add 4- and 8-bit float, 2-bit integer and
              multi-plane tensors with a scales plane. Named types: MTLTensorDataTypeMetalFloat8E4M3,
              MTLTensorDataTypeMetalFloat8UE8M0 (scale plane), MSL metal_fp8_e4m3_format and
              metal_fp8_ue8m0_format. Block scaling is declared as
              tensor_blockwise<tensor_plane_scales, device metal_fp8_ue8m0_format, 32, 1> (one scale per
              32 elements). API shown: matmul2d_descriptor, matmul2d<desc, execution_simdgroups<4>>,
              op.run, get_destination_cooperative_tensor, get_left_input_cooperative_tensor,
              is_compatible_as_left_input, reduce_rows, map_iterator, simdgroup_barrier.
              Guidance is qualitative: tile and stay in cache; dequantize in cooperative tensors
              (registers), not threadgroup memory; reuse a cooperative tensor as the next matmul input;
              build FlashAttention with a simdgroup-owned row mapping. No performance numbers.
              Inference is described as "typically memory bandwidth bound".
value_to_us   Engine native/rt Metal 4.1 kernels, stages I2 and I4. This is the authoritative statement
              of the API the engine's int4+E8M0 Split-KV kernel (S-2) is built on, and it confirms the
              E8M0 block-of-32 scale plane the engine chose is the vendor's intended format. The
              cooperative-tensor reuse pattern (output of QK^T feeding PV without a threadgroup round
              trip) is the vendor's FlashAttention recipe; S-2 names a serial D loop, which this recipe
              avoids. The is_compatible_as_left_input check and the extra alignment rules are audit
              items for I2.
disposition   adopt (as the API reference for the Metal matrix path); no numbers to compare against
repro         Sample code shown in the session; not run by us.
conflicts     LIT-A-KERN-03 reports block-scaled and 2-bit types absent on M4 Max under a macOS 27.0 beta.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-02
aspect        A-KERN
title         Metal Performance Primitives (MPP) Programming Guide
authors       Apple
venue         Apple developer documentation, Version 1
date          2026-03-16; copy retrieved 2026-12-01 (13 pages, read in full)
links         https://developer.apple.com/download/files/Metal-Performance-Primitives-Programming-Guide.pdf
evidence      technical report (vendor documentation)
claims        "Metal 4 introduces the tensor resource and the Metal Performance Primitives (MPP)
              framework for authoring machine learning kernels that leverage GPU neural accelerators in
              the Apple M5 chip." Tuning starting points for M5 GEMM: a 2 x 2 tile of simdgroups per
              threadgroup for 16-bit float operands; simdgroup tile SM == SN == 32; K-block BK == 128;
              "Smaller data types may require larger tile sizes"; linearize the tile grid in Morton
              order; use static extents when tile-aligned to avoid bounds checks; "Threadgroup memory
              staging isn't necessary for the most optimized GEMM kernels." Shows
              matmul2d_descriptor::mode::multiply_accumulate and an addmm-style postfix fusion.
              No measured numbers; the appendix derives a roofline from arithmetic intensity only.
              Accumulator width, reduction order and fast-math behaviour are not stated.
value_to_us   Engine rt_metal4_tensorops.mm, stages I2 and I7. Gives the vendor's occupancy numbers to
              audit S-2 against: S-2 reports 16-row tiles half empty at GQA group 8, against a
              recommended 32 x 32 simdgroup tile in a 2 x 2 threadgroup tile, with larger tiles advised
              for small data types. That is a concrete reason the int4 kernel sat at 1/7.8 of roofline.
              The silence on accumulator width and reduction order matters for the bitwise gates
              (see LIT-A-KERN-03, and A-DET).
disposition   adopt (tile and K-block starting points for any matmul2d kernel we keep)
repro         Not run by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-03
aspect        A-KERN (also A-DET)
title         RIGEL: Reverse-Engineering the Metal 4.1 Tensor Compute Path on the Apple M4 Max GPU
authors       Ramchand Kumaresan (Murai Labs)
venue         arXiv:2606.12765 (version unknown)
date          June 2026 (exact day unknown)
links         https://arxiv.org/abs/2606.12765 ; code stated as MIT-licensed with a `make reproduce`
              target, URL not found in the text read
evidence      preprint
claims        One Mac Studio M4 Max (40 GPU cores, 64 GB), macOS 27.0 beta, Xcode 27. Every result is
              checked against a float64 reference computed from the same quantized bytes; 300
              repetitions per cell, median and bootstrapped 95% CI; a win must beat the strongest of
              four baselines by 1.10x. Findings: fp8 (E4M3) matmul2d runs at 0.871x / 0.927x / 0.941x of
              fp16 at 512 / 1024 / 2048, "emulated, not accelerated". Tiled fp16 matmul2d reaches
              14.8 TFLOP/s at 2048^3, about 46% of a ~32 TFLOP/s scalar-ALU roofline. MPP is 2.9-5.5x
              faster than naive tiled GEMM and 1.05-1.21x faster than legacy simdgroup_matrix. On M4
              matmul2d runs on the shader cores with "no dedicated matrix datapath" (indirect evidence).
              Accumulation is at least fp32 (a K=128 sum returns 455.9375 exactly). Epilogue fusion
              (bias + GELU in a cooperative tensor) gains 12.9% at 1024^3 and 6.5% at 2048^3. Fused
              FlashAttention built on the tensor path is slower than the decomposed path: scalar fused
              about 9x slower, matrix-unit and split-K variants 3.6-5x slower, at S <= 8192. A
              host-bound tensor_inline needs 128-byte inner-stride alignment. A Metal 4.1 binary
              "refuses to load on macOS 26.5". Block-scaled tensor_blockwise (MXFP4) and int2 were
              absent on the tested build. Small sizes are bimodal with GPU clock state.
value_to_us   Engine Metal 4.1 work, stages I2, I4 and I6. Independent evidence for S-2: on hardware
              without matrix units a tensor-path attention kernel loses to the plain kernel by a wide
              margin, and low-bit formats are emulated. It bounds what the matrix path can do on the
              T-M1 tier (ONE_MIND.md §3.8): nothing, so T-M1 needs the SIMD path. The measurement
              method (float64 reference from the same quantized bytes, 1.10x win bar, CI per cell,
              clock-state bimodality) is directly reusable as a kernel gate. The fp32 accumulator
              finding is the only published statement found on matmul2d accumulation precision.
disposition   baseline (method and M4 numbers) and idea only (gate design); single author, single
              machine, beta OS
repro         Code said to be public, URL not located. Not reproduced by us.
conflicts     LIT-A-KERN-01 (vendor says block-scaled and 2-bit types ship in macOS 27; this paper found
              them absent on a beta). LIT-A-KERN-05 reports large matmul2d gains, but on M5; the two
              are consistent if the matrix datapath exists only from M5.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Apple GPU: full engines and kernel ports

```text
id            LIT-A-KERN-04
aspect        A-KERN (also A-MLX, A-ADAPT)
title         BaseRT: Best-in-Class LLM Inference on Apple Silicon via Native Metal
authors       Prabod Rathnayaka, Fabian Waschkowski, Lukas Wesemann (Base Compute)
venue         arXiv:2607.00501v1
date          2026-07-01 (v1 read)
links         https://arxiv.org/abs/2607.00501 ; https://github.com/basecompute/baseRT (commit unknown)
evidence      preprint
claims        C++ runtime that calls Metal directly, no MLX, PyTorch or CoreML. Per-architecture
              behaviour is a data descriptor, so the decode loop has no architecture branches. Zero
              allocation after load: scratch, logits and a max-context KV cache are preallocated.
              Hand-written shaders for matmul, attention, norm, RoPE, embedding, activation, sampling.
              Separate GEMV (M=1) and GEMM (M>1) kernels per quantization format (2 to 16 bit), with
              dequantization in the inner loop. Prefill uses simdgroup_matrix tiled GEMM and tiled
              online-softmax FlashAttention; a per-chip config sets threadgroup sizes and fusion.
              M4 Pro (16 GPU cores, 24 GB, 273 GB/s), baselines llama.cpp b9630 and MLX v0.31.2:
              decode up to 1.56x llama.cpp and 1.35x MLX (Qwen3-0.6B Q4: 464.5 vs 297.4 vs 343.6
              tok/s). The lead shrinks with model size: Llama-3.2-3B 117.3 / 102.4 / 112.1;
              Qwen3-30B-A3B 84.1 / 80.7 / 83.1; Gemma-4-26B-A4B 62.2 / 58.0 / 69.3 (MLX ahead, 0.90x).
              Prefill trails llama.cpp by 1-10% on small dense models and leads by up to 1.81x on MoE.
              No formal roofline; says the gap narrows as decode becomes memory-bandwidth-bound.
              Stated limits†: single device, no continuous batching or multi-request decode,
              Metal only.
value_to_us   Engine native/rt and `discover.rs`, stages I3 and I6. It is the closest published design
              to Pillar A's commitments: resident buffers owned by the engine, no allocation in the
              decode loop, model agnosticism by descriptor (ONE_MIND.md §3.4 items 2 and "removing lazy
              MLX"). Its numbers support S-1: the gain from owning the kernels is large on small models
              (dispatch-bound) and near zero on 3B+ models (bandwidth-bound). It has no batching, no
              persistence and no exactness gate, which is where the engine's design differs.
disposition   baseline (add to the §7.1 roster as the native-Metal single-stream engine)
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-05
aspect        A-KERN (also A-ATTN)
title         BaseRT: Advancing Best-in-Class LLM Inference with Apple M5 Neural Accelerators
authors       Fabian Waschkowski, Prabod Rathnayaka, Lukas Wesemann (Base Compute)
venue         arXiv:2607.19438 (version unknown)
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.19438 ; https://github.com/basecompute/baseRT (v0.1.6)
evidence      preprint
claims        Adds Metal 4 cooperative-tensor kernels on MPP matmul2d for M5: dense GEMM at 4 and 8
              bit (same packed layout as the SIMD GEMM), MoE expert GEMM, a fused MoE gate/up
              projection with SiLU applied on the accumulators, and prefill FlashAttention routing
              QK^T and PV through matmul2d with exact online softmax. Each threadgroup owns an output
              tile; operands are read straight from device memory, with no threadgroup staging.
              The tensor path is used only for prefill GEMM, MoE GEMM and prefill attention. Decode
              keeps SIMD GEMV and SIMD decode attention; pre-M5 chips bypass the tensor path.
              M5 Pro 48 GB, llama.cpp b9960, mlx-lm 0.31.3 (MLX 0.32.0), 15 model configurations, five
              runs per point: prefill up to 6.4x llama.cpp and 3.9x MLX (Gemma-4-E2B Q8 pp2048:
              16,264 vs 2,547 tok/s); decode 1.02-1.75x llama.cpp and up to 1.33x MLX, trailing MLX
              at 0.98x on two models. States that the tensor path does not raise the decode ceiling
              and that memory bandwidth, not matmul throughput, binds decode.
value_to_us   Engine Metal 4.1 work, stage I6. The most direct external check on S-2. The published
              best practice puts the matrix path where M is large (prefill, MoE) and keeps M=1 decode
              attention on SIMD; the engine tried the matrix path on decode Split-KV and falsified it.
              The two results agree. It also shows the engine's MoE gate+up → SwiGLU-in-register →
              down benchmark (S-5) is the same fusion the frontier ships, so that part of the source
              is at the frontier. Prefill is where matmul2d pays, and prefill is not yet a measured
              arm in the engine's Metal 4.1 evidence.
disposition   baseline, and challenger arm for prefill GEMM and prefill attention on T-MAC
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-03 (no matrix-path gain on M4); consistent if the datapath is M5-only.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-06
aspect        A-KERN (also A-SPEC, A-PREFIX, A-MLX)
title         Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon
authors       Kyrylo Yemets, Andrii Yaroshevych, Victor Muryn, Ostap Khomenko, Pavlo Kryven,
              Maksym Kmet, Maksym Shamrai, Mariya Hirna (MacPaw AI&Research; Lviv Polytechnic National
              University; Institute of Mathematics of NAS of Ukraine)
venue         arXiv:2610.31479v1
date          October 2026 (exact day unknown); copy retrieved 2026-11-21
links         https://arxiv.org/abs/2610.31479 ; code URL not found
evidence      preprint
claims        Controlled single-request, batch-one study of four optimization families on Apple
              Silicon, mostly on MLX, with RTX 4090 controls. Kernel part: a Marlin-style W4A16 GEMM
              ported to Metal, dequantizing in registers. MSL has no lop3, so the unpack is replaced by
              exact power-of-two prescaling of activations. Metal shaders are monomorphic, so the
              kernel ships as variants over three dtypes and six shape buckets; making the row count
              a template parameter is "worth 10 %". For M >= 2 a block is dequantized once and reused
              across rows. Results: M=1 is 0.95x-1.00x of MLX qmv (0.993x end to end);
              t(8)/t(1) is 4.1-4.5 against MLX's 4.9-5.1, giving 1.09x-1.20x. MLX qmv reaches
              "440 GB s^-1, about 80% of DRAM peak" (device not stated in the text read).
              Abstract: transferable CUDA-derived components give "up to 1.20x decode throughput";
              "all evaluated speculative decoding methods reduce throughput on Apple" at batch one
              (losses of 25.2%-69.8% on M2 Pro and 8.9%-61.7% on M3 Ultra across six methods, Qwen3-4B
              4-bit); KV-cache pruning reaches up to 1.75x on Apple and can lose on desktop NVIDIA.
              Also†: split-KV decode attention 1.20x on M4 Pro at 16k and about 1.0x on M2; an MoE
              gather kernel 1.05x-1.23x over mx.gather_qmm; an exploratory megakernel 1.8x slower
              (174 vs 96 us); a dependent matvec chain on M4 Pro reaches about 77 GB/s against 114 GB/s
              independent; dispatch costs about 3.04 us per op on MLX; Metal lacks cooperative launch
              and grid barriers.
value_to_us   Engine `rt_qmv_rows.cpp` and `rt_paged_sdpa.cpp`, stages I2 and I6; also PR-SPEC-1.
              It is an independent replication of S-3 and S-4 by another group: an M=1 port of a
              quantized matvec does not beat MLX qmv, and multi-row reuse of dequantized weights gives
              t(8)/t(1) near 4, not near 1. Their 4.1-4.5 is close to the engine's 4.42x on lm_head,
              reached without the engine's bitwise-row-equality constraint, which suggests the
              constraint is not what costs most. The megakernel result argues against fusing a whole
              layer into one shader. The speculative-decoding losses at batch one are a warning for
              PR-SPEC-1 and are passed to A-SPEC.
disposition   baseline (kernel numbers) and idea only (monomorphic variant buckets; prescaling trick)
repro         Code URL not found. Not reproduced by us.
conflicts     LIT-A-KERN-05 reports 1.02-1.33x decode over MLX from a fully native engine; this paper
              reports about 1.0x for a ported kernel inside MLX. Different scope (engine vs kernel).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Kernel search by LLM agents

```text
id            LIT-A-KERN-07
aspect        A-KERN (also C-HAR)
title         Kernel Forge: An Agent Harness for LLM-based Generation and Optimization of CUDA Kernels
authors       Joshua Brodsky, Savini Kashmira, Jason Mars, Dhravid Kumar, Jayanaka Danatanarayana,
              Krisztian Flautner, Lingjia Tang (University of Michigan)
venue         arXiv:2607.24762 (version unknown)
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.24762 ; described as open source, URL not found in the text read
evidence      preprint
claims        Records the operators an unmodified PyTorch model runs, groups them into workload
              variants, has an agent write CUDA candidates, compiles with nvcc, checks each against
              captured PyTorch eager outputs at a tolerance, and keeps valid ones in a persistent
              Monte Carlo tree search. Export is guarded: a generated kernel is dispatched only if valid
              and faster than eager. On a DGX Spark (GB10): 14 kernels beat eager, for example softmax
              2.83x (Gemma 4 E2B) and group_norm 1.70x. The operators that dominate runtime do not:
              linear is 90.13% of the Gemma region at 0.246x and falls back; grouped matmul is 93.62%
              of the Qwen region at 0.616x. 13 of 24 open-source operators beat eager against 1 of 9
              vendor-backed ones. "Validation is a workload-specific filter rather than a proof of
              correctness for all possible inputs."
value_to_us   Process for stage I7 packets, not a kernel. It says where agent-written kernels help
              (small tail operators) and where they do not (GEMM, where the bytes are). That matches
              S-1: the remaining single-stream headroom is not in the operators an agent can win.
              The guarded-export rule is the same shape as our parity floor (I8).
disposition   idea only
repro         Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-08
aspect        A-KERN (also C-HAR, A-ATTN)
title         Harness Engineering for LLM-Driven GPU Kernel Generation
authors       Yue Shui, Chenyu Ma, Hangfei Xu, Shengzhao Wen, Yanpeng Wang (Baidu)
venue         arXiv:2607.17979 (version unknown); tied to the MLSys 2026 FlashInfer AI Kernel
              Generation Contest
date          July 2026 (exact day unknown)
links         https://arxiv.org/abs/2607.17979 ; github.com/syhya/mlsys26-flashinfer-contest (not opened)
evidence      preprint
claims        Human-written skills, an evaluation harness and a profile-backed controller drive coding
              agents to produce CUDA, Triton and CuTe kernels on an NVIDIA B200. Promotion needs the
              whole workload distribution to improve with no correctness regression. Speedups over the
              supplied FlashInfer baselines: MoE FP8 1.62x, sparse-attention indexer 18.05x, sparse
              attention 29.68x, gated-delta-net decode 1.12x, gated-delta-net prefill 13.70x. A fully
              autonomous agent arm was slower than the baseline on two of five (0.27x on MoE FP8,
              0.83x on GDN decode). The authors say the loop "evaluates an Agent-Assisted engineering
              workflow, not an isolated LLM". A top-k numerical fault was missed by low-trial
              validation and found later†.
value_to_us   Stage I7 process, and the engine's chunkwise gated-delta scan (S-5). The 13.70x on GDN
              prefill against 1.12x on GDN decode repeats the pattern in LIT-A-KERN-05: large wins
              where rows are many, small wins at decode. The missed top-k fault is direct support for
              bitwise gates over tolerance gates and for more than a few trials per check.
disposition   idea only
repro         Repos listed as reproducibility artifacts; not opened, not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-09
aspect        A-KERN
title         KernelFoundry: Hardware-Aware Evolutionary GPU Kernel Optimization
authors       Nina Wiedemann, Quentin Leboutet, Michael Paulitsch, Diana Wofk, Benjamin Ummenhofer (Intel)
venue         arXiv:2603.12440v1
date          2026-03-12 (v1 read)
links         https://arxiv.org/abs/2603.12440 ; code URL not found
evidence      preprint
claims        MAP-Elites quality-diversity search over three behavioural dimensions (memory access,
              algorithmic structure, parallelism), with LLM mutation, meta-evolved prompts and
              templated kernels for tile and block parameter sweeps. Backends SYCL, CUDA, Triton.
              "an average speedup of 2.3x on KernelBench for SYCL" over PyTorch eager. Cites prior
              work that "spurious speedups of up to 50x can arise from incorrect kernels that pass
              test cases". No Metal target.
value_to_us   None for the kernels. Useful only as a warning for gate design: a benchmark with an
              absolute tolerance lets wrong kernels pass†.
disposition   idea only
repro         Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-10
aspect        A-KERN
title         KForge: LLM-Driven Cross-Platform Kernel Generation for AI Accelerators
authors       Taras Sereda, Burak Bartan, Ankita Nayak, Tom St. John, Natalie Serrino, Zain Asgar
              (Gimlet Labs)
venue         arXiv:2606.02963v1
date          2026-06-01 (v1 read)
links         https://arxiv.org/abs/2606.02963 ; code URL not found
evidence      preprint
claims        Two agents: one generates and refines a kernel, one reads profiler output (Nsight Systems
              or Xcode Instruments) and gives one recommendation per round. Lists six programming
              models including Metal for Apple silicon. NVIDIA B200, gpt-oss-20b against TensorRT-LLM
              v1.3.0rc9: +2.12% end-to-end throughput (2601.55 to 2656.61 tok/s) from three fused
              kernels (Add+RMSNorm 1.13x, MoE finalize 1.43x, Bias+RoPE+KV update 0.99x). Intel Arc
              B580, Triton: 5.13x geometric mean over the faster of eager and torch.compile on 37
              GEMM-plus-tail workloads, mainly from fusion and mixed precision. "A kernel that is
              faster in isolation may not improve full-model runtime." No Metal results in the text
              read.
value_to_us   Fusion candidates for I6: Add+RMSNorm and Bias+RoPE+KV-update are tail fusions the
              engine does not list. The honest end-to-end number (2.12% against a tuned engine) sets
              the expectation for what tail fusion buys once GEMM and attention are already good.
disposition   idea only
repro         Not reproduced by us.
conflicts     The paper's guardrails ban precision changes, yet the B580 gain is attributed mainly to
              mixed precision; not reconciled in the text read.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-11
aspect        A-KERN
title         Towards Automated Kernel Generation in the Era of LLMs
authors       Yang Yu, Peiyu Zang, Chi Hsu Tsai, Haiming Wu, Yixin Shen, Jialing Zhang, Haoyu Wang,
              Zhiyou Xiao, Jingze Shi, Yuyu Luo, Wentao Zhang, Chunlei Men, Guang Liu, Yonghua Lin
venue         arXiv:2601.15727v2
date          January 2026 (exact day unknown); v2 read
links         https://arxiv.org/abs/2601.15727 ;
              https://github.com/flagosai/awesome-LLM-driven-kernel-generation (reading list)
evidence      preprint (survey)
claims        Survey. Taxonomy: fine-tuned and RL-trained kernel models; agents (iterative refinement,
              evolutionary search, external memory, profiler integration, multi-agent); datasets;
              benchmarks (KernelBench, TritonBench, MultiKernelBench, BackendBench, FlashInfer-Bench).
              Open problems named: scarcity of optimized kernels and optimization trajectories,
              long-horizon agent failure, compile and evaluation latency, benchmarks limited to fixed
              shapes and the NVIDIA ecosystem.
value_to_us   Index only. Confirms that published kernel-generation evidence is almost all NVIDIA and
              fixed-shape; nothing published covers Metal kernels with bitwise gates.
disposition   idea only
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Fusion and unusual-width GEMM

```text
id            LIT-A-KERN-12
aspect        A-KERN
title         Cross-Platform Fused MoE Dispatch in Triton: Portable Expert Routing Without CUDA
authors       Subhadip Mitra
venue         arXiv:2605.23911v1
date          2026-05-26 (date printed on the paper; v1 read)
links         https://arxiv.org/abs/2605.23911 ; https://github.com/bassrehab/triton-kernels
evidence      preprint
claims        Five Triton launches for an MoE layer: router (softmax or sigmoid plus top-k), permute,
              a fused gate+up GEMM that shares the A-tile loads and applies SiLU in registers before
              one write, a block-scheduled grouped down-projection, and unpermute. NVIDIA A100:
              89-131% of Megablocks throughput at batch <= 512 tokens (Mixtral-8x7B at 32 tokens:
              2.13 ms vs 2.78 ms; at 2048 tokens 16.48 ms vs 9.08 ms). The fused gate+up kernel is
              16-27% faster than unfused and is estimated to remove about 35% of global memory traffic
              (analytic). Fused expert FFN reaches 867 GB/s, 42.5% of A100 bandwidth. Loses under
              skewed routing (0.70x on Qwen2-MoE at Zipf 2.0). AMD MI300X: correctness only.
value_to_us   Engine MoE postfix benchmark (S-5), stage I6. The gate+up fusion with the activation in
              registers is the same design as the engine's and as LIT-A-KERN-05, so the source is at
              the frontier here. The skew result names a risk the engine's benchmark does not cover:
              fixed row tiles under unbalanced expert load.
disposition   idea only (design agreement; numbers are single author and internally inconsistent)
repro         Code public. Not reproduced by us.
conflicts     Internal: Table 4 and Table 2 give different times for the same configuration; the
              abstract's DeepSeek-V3 comparison is not backed by a Megablocks measurement.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-13
aspect        A-KERN
title         FlexQ: Efficient Post-training INT6 Quantization for LLM Serving via Algorithm-System
              Co-Design
authors       Hao Zhang, Aining Jia, Weifeng Bu, Yushu Cai, Kai Sheng, Hao Chen, Xin He
venue         arXiv:2508.04405v2
date          August 2025 (exact day unknown); v2 read
links         https://arxiv.org/abs/2508.04405 ; https://github.com/FlyFoxPlayer/FlexQ
evidence      preprint
claims        Calibration-free INT6 (W6A6, W6A8 on some layers), group size 128. No GPU has an INT6
              matrix instruction, so the kernel splits integers into bit planes, multiplies them with
              binary tensor-core operations and combines by shift and reduce; per-group dequantization
              is folded into the GEMM and activation quantization into the preceding kernel.
              Perplexity rise of no more than 0.1 on WikiText2 against FP16; "average 1.39x speedup
              over ABQ-LLM on LLaMA-2-70B linear layers"; 1.33x end to end over SmoothQuant. Kernel
              hardware (RTX 3090 Ti) and the 1.78-1.82x over cuBLAS W8A8 are from the summarized
              part†.
value_to_us   Low. It shows the general rule this section keeps meeting: a bit width with no native
              matrix instruction pays an emulation cost, and the win must come from folding the
              dequantization away. Apple GPUs have no binary matrix unit, so the method does not port.
disposition   reject (hardware-specific; no Apple equivalent)
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Apple GPU: multi-row quantized matmul and low-bit formats

```text
id            LIT-A-KERN-14
aspect        A-KERN (also A-DET, A-MLX)
title         [Metal] Tile fp quantized_matmul for 6-16 rows (ml-explore/mlx pull request 4712)
authors       dhiltgen (author); zcbenz (maintainer); utsav1033 (reviewer comment)
venue         GitHub pull request, ml-explore/mlx
date          opened 2026-10-16; state read from a copy of 2026-10-21: open, labelled
              "await verification", head 542c7bf
links         https://github.com/ml-explore/mlx/pull/4712 ; related merged PR 4682
              ("[Metal] Add staged affine_qmm_t_nax kernels with split-k")
evidence      code only
claims        Adds two kernels for quantized matmul at 6 to 16 rows (speculative and batched decode):
              qmv_mma, "using 8x8 simdgroup matrices", for M1 to M4; and qmv_nax, which reads each
              block of weights once, unpacks it and multiplies the rows "on the matrix units". Before
              this, MLX either re-read all weights once per row or used a split-K GEMM padded to
              32-row tiles. Author's end-to-end numbers on M5 Max (mlx_lm.benchmark, 512 prompt, 128
              generated): Qwen3.8-27B nvfp4 batch 1 unchanged (33.6 tok/s); batch 8 113.1 to 187.9
              (1.66x); batch 16 149.5 to 298.4 (2.00x); mxfp4 batch 16 2.10x; mxfp8 batch 16 1.72x.
              A reviewer on M4 measured the op at 1.5-3.3x for 6 to 16 rows. Reduction order and
              bitwise equality with the single-row kernel are not stated; the reviewer reports the
              "same error as main against fp32 reference". Disclosed as co-developed with a coding
              agent.
value_to_us   Engine `rt_qmv_rows.cpp`, stages I6 and I8, and gate design for batch invariance. This
              is the shipping frontier for exactly the regime S-3 measured (M = 8 rows). S-3 kept each
              row bitwise equal to M=1 and paid 4.42x for 8 rows; this PR uses matrix hardware, which
              S-3 notes reorders the sum, and gets about 2x end to end at batch 16. So the frontier
              buys batched throughput by giving up equality with the M=1 kernel. Whether a row's bits
              under the matrix path depend on M or on tile position is not stated anywhere we found;
              that is a measurement, not a literature question. The 32-row padding it replaces is the
              same occupancy problem as S-2.
disposition   baseline (pin the MLX commit that contains or excludes it in §7.1) and challenger arm
              (matrix-unit rows) against the engine's bitwise row kernel
repro         Code public in the PR. Not reproduced by us.
conflicts     LIT-A-KERN-26 avoids matrix hardware on NVIDIA because its accumulation order is
              unspecified; LIT-A-KERN-15 gets bit-identical output from matrix units by going integer.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-15
aspect        A-KERN (also A-DET)
title         Integer-Exact Microscaling: Running MXFP4 Language Models on INT8 Matrix Units
authors       Shinyoung Kang, Junhyung Ahn, Yujun Kim, Jungho Park
venue         arXiv:2611.00486v1
date          2026-10-31 (v1 read)
links         https://arxiv.org/abs/2611.00486 ; https://github.com/shinyoungkang1/mxfp4-int8-m5†
evidence      preprint
claims        Target is the Apple M5 matrix units through Metal 4 matmul2d. Measured operand rates on
              M5: INT8 x INT8 reaches 109-127 TOPS, 1.79-1.98x the FP16 rate; FP16 x INT8 and
              FP16 x INT4 run at 0.68-0.96x of FP16. Weights are MXFP4 (E2M1 elements, blocks of 32,
              E8M0 scales); activations are per-token symmetric INT8 (W4A8). A "spread-constrained"
              variant raises any block exponent that is more than 3 below the row maximum, so a row
              becomes one INT8 vector times one power-of-two scale and a layer becomes one INT8 GEMM
              with one rescale per output; 97.9-99.97% of weight rows already satisfy the condition.
              INT32 accumulation cannot overflow for K up to about 176k. Dense prefill unpacks a
              layer's weights once per call and runs a plain INT8 matmul2d; unpacking inside the
              K-loop ran at 0.39-0.55x of FP16. Scales, residuals and SwiGLU are applied in registers.
              Prefill against MLX: 1.34-1.74x dense, 1.10-1.57x on two MoE models; linear layers
              1.37-1.90x. The system "produces outputs bit-identical to the quantized reference";
              decode logits are bit-identical to the prefill kernels run one token at a time.
              Accuracy (WikiText-2, Qwen3-1.7B): BF16 9.40, NVFP4 W4A8 10.51, spread-constrained
              MXFP4 10.99, integer-exact variant 10.40. Limits stated: NVFP4 is the most accurate
              4-bit format on every model tested; the integer-exact files are no longer MXFP4;
              one M5 Max†.
value_to_us   Engine Metal 4.1 int4+E8M0 work, stages I4 and I6; gates G-INF and the determinism
              gates. Three points bear on us. First, it gives a published cause for S-2: on M5 a
              float operand against a 4-bit integer operand is slower than plain FP16, and unpacking
              inside the K-loop is about half FP16 speed; the engine's Split-KV multiplies a bf16
              query against int4 K/V. Second, integer sums do not depend on
              order, so an all-integer matmul gives matrix-unit speed and bitwise reproducibility
              together, which S-3 found impossible for float (the matrix unit reorders the sum).
              Third, the engine's format (int4 values, E8M0 scale per block of 32) is already the
              MXFP4-like layout this method needs. The cost is INT8 activations, which is lossy
              against bf16 activations and therefore an opt-in path behind a preregistered tolerance
              (ONE_MIND.md §3.4 item 3).
disposition   challenger arm (integer-exact matmul2d for prefill and batched rows on T-MAC)
repro         Code said to be public†. Not reproduced by us.
conflicts     LIT-A-KERN-17 and this paper agree that NVFP4 beats MXFP4 on accuracy.
              LIT-A-KERN-03 found no low-bit acceleration at all on M4; consistent if M5-only.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-16
aspect        A-KERN (also A-PREFIX)
title         When Quantization Is Free: An int4 KV Cache That Outruns fp16 on Apple Silicon
authors       Mohamed Amine Bergach
venue         arXiv:2605.05699v1
date          2026-05-07 (v1 read)
links         https://arxiv.org/abs/2605.05699 ; github.com/aminems/AppleSiliconFFT†
evidence      preprint
claims        One fused Metal kernel applies a sign-randomized Fourier rotation, per-channel scaling,
              per-group abs-max and int4 nibble packing in a single dispatch, using SIMD shuffles in
              place of threadgroup memory. Apple M1 (8-core GPU, 16 GB), PyTorch-MPS: end-to-end
              ms/token against an fp16 cache improves by 0.7% to 8.2% (Gemma-3 1B, prefix 256: 71.2
              to 65.4 ms; Qwen2.5-1.5B, prefix 1024: 137.1 to 134.9 ms) with about 3x less cache
              memory in full-attention layers. Quality is uneven: 4-bit Qwen2.5-1.5B has a perplexity
              change of +638.6 in the deployed setting (+7975 per-token before per-channel scaling);
              Gemma about +3.6. States the advantage is specific to unified memory. Does not fuse
              dequantization into an attention kernel in the text read.
value_to_us   T-M1 tier (the only machine available is an M1) and the engine's optional rotated
              low-bit KV tier in its completion plan. It is the one paper found that measures int4 KV
              on an M1. The speed effect is small and the quality loss on one model is large, so it
              does not support enabling int4 KV by default. The fused rotate-quantize-pack write
              kernel is a usable pattern.
disposition   idea only
repro         Code said to be public†. Not reproduced by us.
conflicts     Internal: the abstract's "-3 to -8%" excludes its own -0.9% row; the abstract's
              perplexity change of 0.000 is for a different setting from the 4-bit Qwen result.
              LIT-A-KERN-24 reports that plain INT4 KV scores zero on a reasoning model without
              rotation; consistent.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### NVIDIA: microscaling formats and what quantization buys

```text
id            LIT-A-KERN-17
aspect        A-KERN
title         Bridging the Gap Between Promise and Performance for Microscaling FP4 Quantization
authors       Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Shubhra Pandit, Alexandre Marques,
              Mark Kurtz, Saleh Ashkboos, Torsten Hoefler, Roberto L. Castro, Eldar Kurtić,
              Dan Alistarh
venue         arXiv:2509.23202v3 (venue not stated on the page read)
date          September 2025 (exact day unknown); v3 read
links         https://arxiv.org/abs/2509.23202 ; FP-Quant and QuTLASS repositories named, URLs not in
              the text read
evidence      preprint
claims        MXFP4 is blocks of 32 with E2M1 elements and E8M0 scales; NVFP4 is blocks of 16 with
              E2M1 elements and E4M3 scales. MR-GPTQ adapts GPTQ to FP4 grids with block-wise Hadamard
              rotations. QuTLASS kernels on Blackwell fuse the online rotation, quantization and scale
              computation as an epilogue; the scale factors must be rearranged for the tcgen05 matrix
              instruction. Abstract: up to 3.6x layer-wise and 2.2x end to end on B200, 6x and 4x on
              RTX 5090, against FP16. Llama-3.1-8B W4A4 average recovery: NVFP4 with MR-GPTQ 96.08%,
              MXFP4 round-to-nearest 87.83%, MXFP4 with MR-GPTQ 93.31%. Section heading: "No Lossless
              Format". Kernels are not optimized for small batch†.
value_to_us   Stage I4 and I6 for the weight format on T-CUDA, and the engine's int4+E8M0 choice.
              A power-of-two block scale (E8M0, the engine's choice) is the less accurate of the two
              standard 4-bit formats; closing the gap needs a rotation-aware quantizer, not a kernel.
              The epilogue-fusion pattern (rotate, quantize, compute scales in the producing kernel)
              matches Apple's cooperative-tensor guidance in LIT-A-KERN-01.
disposition   baseline (format and accuracy reference for any 4-bit arm)
repro         Code said to be public. Not reproduced by us.
conflicts     A machine summary of the paper says the layer-wise baseline is ideal low-bit matmul
              throughput, not FP16, against the abstract; unresolved†.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-18
aspect        A-KERN
title         Twice as Fast, Until It Isn't: Quantized Serving of Mid-Size Open LLMs
authors       Smit Kadvani, Kriti Faujdar, Spurthi Tallam
venue         arXiv:2611.04380 (version unknown); "Manuscript submitted to ACM"
date          November 2026 (sources checked by the authors on 2026-10-05)
links         https://arxiv.org/abs/2611.04380 ; no code
evidence      preprint (literature audit, no new measurements)
claims        Collects public vLLM and SGLang timings for 9B-20B models and explains them with a
              memory-bound against compute-bound rule. Examples: Qwen2.5-14B on one A100, batch 1:
              BF16 46.30 tok/s, GPTQ-Int4 98.02 (2.12x), falling to 1.64x at a 30,720-token prompt.
              Gemma 3 12B on H100: INT4 is 1.37x at batch 1 and 1.02x at batch 256. Gives a
              seven-item reporting checklist. No FP4-against-BF16 timing was found by the authors.
value_to_us   Benchmark design for PR-INF-1 (ONE_MIND.md §7.1). A quantized-kernel speedup measured at
              batch 1 does not carry to high batch, where the work is compute-bound. Any low-bit arm
              must be reported at batch 1 and at the batch sizes the scheduler actually runs.
disposition   idea only
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-19
aspect        A-KERN (also A-ATTN)
title         Diagonal-Tiled Mixed-Precision Attention for Efficient Low-Bit MXFP Inference
authors       Yifu Ding, Xinhao Zhang, Jinyang Guo
venue         arXiv:2604.03950 (version unknown)
date          April 2026 (exact day unknown)
links         https://arxiv.org/abs/2604.03950 ; https://github.com/yifu-ding/MP-Sparse-Attn
evidence      preprint
claims        FlashAttention-style tiling where the diagonal window of recent tokens and a sink window
              use MXFP8 and all earlier tiles use MXFP4, in one fused Triton kernel on an NVIDIA B200.
              With a 128-token diagonal and 128-token sink, 2.30% of values are high precision.
              Attention time 7.110 ms against 12.491 ms for all-MXFP4 in the paper's table (sequence
              length not stated). Fusing the quantization pipeline into the kernel cuts it from
              7262 us to 98 us at 2k. Attention-score cosine similarity: MXFP4 0.714, NVFP4 0.982,
              mixed 0.988. LongBench averages do not fall, but single tasks do (passage retrieval
              80.00 to 37.00 on a 3B model).
value_to_us   Idea for a lossy attention tier only. The cosine figures say plain MXFP4 attention is
              poor (0.714) and the block-of-16 format is much better (0.982), which bears on the
              engine's E8M0 block-of-32 K/V format.
disposition   idea only
repro         Code public. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### NVIDIA: attention kernels, full precision and low-bit K/V

```text
id            LIT-A-KERN-20
aspect        A-KERN, A-ATTN (also A-DET)
title         FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware
              Scaling
authors       Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao
venue         arXiv:2603.05451v1
date          2026-03-05 (v1 read)
links         https://arxiv.org/abs/2603.05451 ;
              https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
evidence      preprint
claims        Written in CuTe-DSL for Blackwell. 128 x 128 matrix tiles with accumulators in tensor
              memory, specialized warpgroups (two for softmax, one for output correction, one driving
              the matrix units and loads). The exponential is split between the hardware unit and a
              software degree-3 polynomial on FMA units; softmax rescaling runs only when the running
              maximum grows past a threshold, with a final correction. On B200 with BF16, "up to 1.3x
              speedup over cuDNN 9.13 and 2.7x over Triton", up to 1613 TFLOPs/s at 71% utilization.
              Per-tile roofline: matrix multiply 1024 cycles, shared memory 768, exponential 1024.
              The polynomial exponential matches the hardware one to within 1 BF16 ULP on 99% of
              inputs. Compile time falls from 55 s to 2.5 s against FlashAttention-3†. Newer cuDNN
              is said to give similar performance†.
value_to_us   T-CUDA backend (ONE_MIND.md §3.4 item 7), stages I5 and I6 for attention. It is the
              reference attention kernel on Blackwell and the baseline any CUDA attention arm must
              meet. Two details matter for our gates: the exponential is not the same function on all
              entries, and rescaling is conditional, so its output is not bitwise comparable to a
              reference that uses one exp and rescales every step. The per-tile cycle budget is a
              model for the "bound first" rule the engine already follows.
disposition   baseline (T-CUDA attention)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-25 finds FlashAttention-3 slower than default SDPA at a batch-1 decode shape
              on H100; different shape and generation.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-21
aspect        A-KERN, A-ATTN (also A-PREFIX)
title         FOSCAR: Accelerating Decode Attention over 2- and 4-Bit KV Caches through Affine Folding
authors       Donglin Zhuang, Pragaash Ponnusamy, Xiaoxia Wu, Shuaiwen Leon Song, Zhongzhu Zhou
venue         arXiv:2611.09722v1
date          2026-11-06 (v1 read)
links         https://arxiv.org/abs/2611.09722 ; https://github.com/FutureMLS-Lab/FOSCAR
evidence      preprint
claims        K/V are stored as 2- or 4-bit integers q with a per-group scale s and offset z
              (x = s*q + z). Instead of dequantizing each element, the scale and offset are folded
              into the other operand or the output: token-wise K scales each group's partial QK result
              and adds the offset times the query sum; channel-wise K scales the query first;
              token-wise V scales the attention weights before PV; channel-wise V scales the partial
              PV result. Matrix operands are built from the packed integers by bit manipulation, and
              no reconstructed K or V tile is materialized. The abstract says folding preserves "the
              dequantized attention output in exact arithmetic". Fraction of peak memory bandwidth
              reached at batch 128, 32K context: BF16 FlashInfer above 90% on H100 and B200;
              BitDecoding 70.0% (4-bit) on H100 and 36.1% on B200; FOSCAR 91.3% (INT4) on H100 and
              68.6% on B200. Geometric-mean kernel speedup over BF16 FlashInfer: INT4 2.83x on H100,
              2.30x on B200; over TensorRT-LLM NVFP4 on B200: INT4 1.00x. Serving throughput up to
              341% above a 16-bit baseline.
value_to_us   Engine Metal 4.1 Split-KV (S-2), stage I6. This is the published answer to the exact
              failure in S-2: a low-bit K/V kernel that reads 4x fewer bytes but reaches a fraction of
              the bandwidth of the plain kernel because per-element dequantization dominates
              instruction issue. BitDecoding at 36% of peak on B200 is the same shape as the engine's
              20-33 GB/s against 117-157 GB/s. Folding removes the per-element work. Our reading, not
              the paper's: the engine's scales are powers of two (E8M0) with no offset, so folding a
              scale into a partial sum is a multiplication by a power of two, which is exact in
              floating point short of overflow and underflow. That would make folding compatible
              with the engine's parity gate; it needs to be shown, not assumed.
disposition   challenger arm (affine or scale folding for the int4+E8M0 Split-KV kernel)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-22 (same task, per-element dequantization in registers; FOSCAR measures it at
              a much lower bandwidth fraction on newer hardware).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-22
aspect        A-KERN, A-ATTN
title         BitDecoding: Unlocking Tensor Cores for Long-Context LLMs Decoding with Low-Bit KV Cache
authors       Dayou Du, Shijie Cao, Jianyi Cheng, Ting Cao, Mao Yang
venue         arXiv:2503.18773 (version unknown)
date          March 2025 (exact day unknown)
links         https://arxiv.org/abs/2503.18773 ; https://github.com/DD-DuDa/BitDecoding
evidence      preprint
claims        Low-bit K/V packed into INT16 containers, the most recent tokens kept in FP16 in a
              residual cache and quantized when it fills. Dequantization runs in registers on the
              ordinary cores (bit operations into the matrix-instruction layout, then a fused
              multiply-add for scale and zero point), pipelined against the matrix multiply of the
              previous slice. For GQA the query tile is enlarged and warps are added along N to
              spread the dequantization work. Against FP16 FlashDecoding-v2: up to 7.5x on RTX 4090,
              4.8x on A100, 8.9x on H100; LLaMA-3.1-8B at 128K about 3x lower single-batch latency.
              At 32K: INT4 is 2.98x throughput at -0.2% LongBench accuracy, INT2 4.25x at -2.7%.
value_to_us   Engine Split-KV (S-2), stage I5 history. This is the design the engine's kernel most
              resembles: dequantize in registers per element, residual window in full precision,
              two-stage split. Its GQA fix (enlarge the query tile to fill the matrix tile) is the
              occupancy fix the engine's plan already names for half-empty tiles at GQA group 8.
              LIT-A-KERN-21 supersedes it on newer hardware.
disposition   baseline (prior method; superseded by LIT-A-KERN-21)
repro         Code public. Not reproduced by us.
conflicts     LIT-A-KERN-21 on achieved bandwidth.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-23
aspect        A-KERN, A-ATTN
title         MpFA: Hardware-Efficient Train-Free QK4V8 FlashAttention Kernels on Blackwell GPUs
authors       Chencheng Deng, Jianbin Fang, Dezun Dong
venue         arXiv:2609.33135v1 (page header names EuroSys 2027 as the conference; acceptance not
              confirmed)
date          2026-09-27 (v1 read)
links         https://arxiv.org/abs/2609.33135 ; no code link found
evidence      preprint
claims        Computes QK^T in NVFP4 and PV in FP8, with K stored in NVFP4 and V in FP8 and consumed
              without dequantization, at 1/2.56 of BF16 bytes per token. On Blackwell the block-scaled
              matrix instruction needs operands in shared memory and scale factors in tensor memory;
              the kernel co-locates scales with double-buffered accumulators. A rank-one compensation
              moves a key-dependent correction into one extra BF16 matrix multiply and recovers 62.5%
              of the accuracy loss for about 2.0% kernel overhead. On B200: prefill 1.31-1.33x over
              BF16 FlashAttention-4 at 16K-128K; decode kernel 2.08x over split-KV BF16
              FlashAttention-4 at 8K-128K; end to end 2.81x over the BF16 backend and 1.06x over FP8
              FlashInfer. In its motivation study†, NVFP4 for both products is slower than BF16
              (0.87x); the mixed choice is 1.38x.
value_to_us   Stage I6 for low-bit K/V on T-CUDA. Two transferable points: the precision of the QK
              product and of the PV product should be chosen separately, and using the lowest
              precision for both can be slower than full precision. The second repeats S-2 on
              different hardware.
disposition   idea only (Blackwell-specific instruction constraints)
repro         No code found. Not reproduced by us.
conflicts     none found
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-24
aspect        A-KERN (also A-PREFIX)
title         SAW-INT4: System-AWare 4-Bit KV-Cache Quantization for Real-World LLM Serving
authors       Jinda Jia, Jisen Li, Zhongzhu Zhou, Jung Hwan Heo, Jue Wang, Tri Dao,
              Shuaiwen Leon Song, Ben Athiwaratkun, Chenfeng Xu, Tianyi Zhang, Xiaoxia Wu
venue         arXiv:2604.19157 (version unknown)
date          April 2026 (exact day unknown)
links         https://arxiv.org/abs/2604.19157 ; https://github.com/togethercomputer/saw-int4
evidence      preprint
claims        Token-wise asymmetric INT4 K/V in a paged layout, with a block-diagonal Hadamard rotation
              of the head dimension (chunks of 16, 64 or 128) applied before quantization. The decode
              kernel rotates the query on the fly, so no extra pass over the cache is needed; a fused
              kernel does the rotation and the paged KV write together. Accuracy on
              Qwen3-4B-Thinking (five reasoning and coding tasks, 32k): BF16 75.64, plain INT4 0.00,
              rotation with 128-wide blocks 73.11, keys only 73.78. Serving on 2x H100, 32 concurrent
              requests: BF16 1030.5 tok/s per GPU, plain INT4 1217.5, rotated INT4 1242.2. Fused
              rotation costs nothing measurable in kernel time (529,918 ns against 533,146 ns).
              "applying rotation only to the key cache is sufficient in practice."
value_to_us   The engine's optional rotated low-bit KV tier and A-PREFIX. Plain INT4 K/V can destroy a
              reasoning model outright, and a cheap rotation fused into the write kernel fixes most of
              it at no kernel cost. Any int4 K/V arm of ours needs a quality gate on a reasoning
              workload, not only perplexity.
disposition   challenger arm (rotation fused into the KV write, if an int4 K/V tier is opened)
repro         Code public. Not reproduced by us.
conflicts     Internal: one table row label does not match the configuration whose score it carries.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Rooflines, launch overhead and determinism

```text
id            LIT-A-KERN-25
aspect        A-KERN (also A-SCHED)
title         Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM
              Decode
authors       Josef Chen
venue         arXiv:2605.30571v1
date          2026-05-28 (v1 read)
links         https://arxiv.org/abs/2605.30571 ; no public code URL
evidence      preprint
claims        Measurement study of batch-1 bf16 decode for three 7-8B models on H100, A100, L40S and
              L4. Defines a floor t = (weights + KV bytes) / peak bandwidth. Fraction of the floor
              reached at 2048 context on Qwen-2.5-7B: H100 0.270, A100 0.311, L40S 0.723, L4 0.810
              (H100: 14.83 ms observed against a 3.93 ms floor). CUDA Graphs give 1.259x on H100 and
              1.028x on L4. The author counts about 281 kernel launches per step and attributes the
              gap to launch overhead, adding that the pattern "is consistent with a launch-tax
              mechanism but does not prove it". At a batch-1 decode shape on H100, default SDPA
              (36.05 us per layer) beats FlashInfer (48.20 us) and FlashAttention-3 (79.25 us). On L4,
              step time by 4-bit stack: bnb-nf4 59.36 ms, AWQ+Marlin 45.24 ms, GPTQ+ExLlamaV2
              17.36 ms, against 62.32 ms for bf16.
value_to_us   Design of the T-CUDA backend and gate G-INF-4 (zero JIT, resident buffers). On a fast
              GPU single-stream decode is limited by the number of launches, not by bandwidth, so a
              CUDA backend behind the engine's C ABI should count launches per step as a first-class
              budget. It is the NVIDIA counterpart of S-1 (71% of roofline on Apple, where dispatch
              is cheaper; LIT-A-KERN-06 gives about 3 us per op on MLX against about 10 us on CUDA†).
disposition   idea only (single author; internally inconsistent in places) and baseline method for
              the floor ratio
repro         Not reproduced by us.
conflicts     Internal: a figure and its caption give different percentages for the same quantity.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-26
aspect        A-DET, A-KERN
title         Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
authors       Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, Hyesoon Kim
venue         arXiv:2609.25624v1
date          2026-09-22 (v1 read)
links         https://arxiv.org/abs/2609.25624 ; code URL not found
evidence      preprint
claims        Linear layers rebuilt as Triton kernels that load BF16 weights and upcast to FP32 in
              registers, with every dot product done by IEEE-754 FMA on the ordinary cores. Matrix
              hardware is avoided because its internal accumulation is unspecified. Kernel
              configurations are compile-time constants chosen from the problem shape alone, with no
              autotuning: the same autotuner picks the same configuration for only 3 of 9 shapes
              across A100, L40S and H100. Split-K is deterministic: K is cut into segments whose count
              depends on K only, each summed in order, then the partials summed in ascending order.
              The reduction tree is "a pure function of the problem shape", and a row runs the same
              sequence "at any batch size from 1 to 64". Linear-layer outputs are "bitwise identical
              across NVIDIA Ampere, Ada, and Hopper GPUs"; end to end 1.17 to 3.1x faster than the
              prior deterministic method. Cost†: prefill reaches about 0.85x of cuBLAS. Attention and
              normalization remain vendor kernels and still cause rare flips†.
value_to_us   Written up fully by A-DET; listed here because it fixes kernel-engineering rules. It is
              the NVIDIA equivalent of the engine's rule in S-3 (the split count comes from N, never
              from M) and it reaches the same conclusion about matrix hardware. It shows the price is
              modest on NVIDIA (about 15% on prefill) where the engine measured a much larger price
              on Apple for multi-row matmul. Together with LIT-A-KERN-15 it frames the choice:
              float on ordinary cores with a fixed order, or integer on matrix units.
disposition   adopt (rule: kernel configuration is a pure function of shape; no autotuning on the
              exact path)
repro         Not reproduced by us.
conflicts     LIT-A-KERN-14 (matrix units for multi-row quantized matmul, order unstated).
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

#### Shipping implementations

```text
id            LIT-A-KERN-27
aspect        A-MLX, A-KERN (also A-SCHED, A-SPEC)
title         Announcing vllm-metal: Concurrent Serving on Apple Silicon
authors       Ranran Haoran Zhang, Lik Xun Yuan, Chao Ju Chen, Eric Curtin, Michael Goin
venue         vLLM project blog; vllm-metal v0.28.0
date          2026-09-22; copy retrieved 2026-12-12
links         https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0
evidence      technical report (project blog)
claims        Model layers, weight loading and linear, MoE and MLP kernels are MLX's, unchanged. vLLM
              supplies the scheduler, paged KV block management, chunked prefill and sampling. The
              custom Metal code is a paged variable-length attention kernel, a port of vLLM's unified
              Triton kernel: queries packed as [total_q, H, D], a binary search over cumulative
              sequence lengths per threadgroup, K/V read through per-request block tables. Custom
              Metal paths also exist for multi-token prediction and for M5 matrix-unit prefill.
              Eight requests of about 6,000 prompt tokens in total on Qwen3.6-35B-A3B 4-bit: 3.64 to
              3.87 s wall time against 5.29 to 5.33 s for llama.cpp and 4.52 to 10.99 s for mlx_lm.
              Batched multi-token prediction on Gemma 4 E4B: output rate +20% at concurrency 1, +0%
              at 8, +9% at 16. Most other results are charts without numbers.
value_to_us   Baseline for PR-INF-1 (the engine already preregistered it) and stage I2 for
              `rt_paged_attention.metal`, whose header says it mirrors this varlen approach. It
              confirms the engine's unit of comparison: vllm-metal owns only the attention kernel and
              leaves every matmul to MLX, so a kernel-level win over it must come from matmul or
              from fewer launches, not from attention layout alone.
disposition   baseline
repro         Not reproduced by us (the engine has its own preregistered baseline run design).
conflicts     LIT-A-KERN-28 reports beating vllm-metal on single-stream throughput; its own table
              contradicts that on one model.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-28
aspect        A-MLX (also A-SCHED, A-PREFIX)
title         Native LLM and MLLM Inference at Scale on Apple Silicon
authors       Wayner Barrios
venue         arXiv:2601.19139v1
date          2026-01-27 (v1 read)
links         https://arxiv.org/abs/2601.19139 ; https://github.com/waybarrios/vllm-mlx
evidence      preprint
claims        A continuous-batching server around mlx-lm with prefix caching keyed by SHA-256 over
              prompt tokens. M4 Max, 4-bit: Qwen3-0.6B 525.5 tok/s against vllm-metal 365.8, mlx-lm
              356.2, llama.cpp 281.5; Qwen3-8B 93.3 / 87.1 / 79.9 / 76.9. Sixteen concurrent requests
              on Qwen3-0.6B: 441 to 1,642 tok/s (3.7x in the body; the abstract says 4.3x). No
              kernel-level content.
value_to_us   None for kernels. Candidate baseline for A-SCHED and A-MLX. Its lead is largest on the
              smallest model and gone at 30B, the same shape as LIT-A-KERN-04.
disposition   baseline candidate (for A-MLX to decide); several internal inconsistencies
repro         Code public. Not reproduced by us.
conflicts     Internal: abstract and body disagree on the batching speedup; one table row contradicts
              the text's claim of always beating vllm-metal.
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

```text
id            LIT-A-KERN-29
aspect        A-MLX, A-KERN
title         llama.cpp release notes, builds b12994 to b13171
authors       ggml-org/llama.cpp contributors
venue         release notes, read through a third-party aggregator
date          2026-12-04 to 2026-12-11; copy retrieved 2026-12-11
links         https://whatsnew.fyi/product/llama-cpp (aggregator of github.com/ggml-org/llama.cpp tags)
evidence      code only (secondary source)
claims        In one week: native F8_E4M3 Metal kernels for matmul, expert matmul, row gather and
              flash attention (b13030†); optimized F8_E4M3 dequantization on Metal (b13082); Metal
              flash attention reading K/V through row tables (b13081); a Metal direct matmul path for
              F16/BF16 (b13048: 1633 to 1526 us at 4096 x 512 x 14336); CUDA few-row quantized matmul
              kernels for F8_E4M3 (b13007†) and NVFP4 (v1.1.1†); CUDA fusions of RMS_NORM+MUL+ROPE and
              of gated-delta-net chains (b13088, b13098, b13115); a Metal fallback to the unfused path
              for two of four decode reductions (b13083).
value_to_us   Baseline hygiene for §7.1. The llama.cpp Metal and CUDA kernels change weekly and are
              moving the same way as MLX: few-row quantized matmul kernels, FP8 and FP4 native paths,
              tail fusions. Any comparison must pin a build tag, and a result against a build more
              than a few weeks old says little.
disposition   baseline (pin the build tag in every receipt)
repro         n/a
conflicts     none
read_by       Claude (cloud session, via fetch service), 2026-12-12
```

### A-KERN.4 What the summaries say when read together

These are observations across the sources, offered as input to stage I6. They are not decisions; those are made in ONE_MIND.md.

1. **Single-stream decode has little kernel headroom on any platform.** The engines that own every kernel beat MLX by 1.3x on a 0.6B model and by nothing at 26-35B (LIT 04, 05, 28). A ported quantized matvec lands at 0.95-1.00x of MLX (LIT 06). The engine's own S-1 and S-4 say the same.
2. **The matrix path pays where rows are many.** Prefill up to 6.4x over llama.cpp and 3.9x over MLX on M5 (LIT 05); batched decode at 6 to 16 rows about 2x (LIT 14); gated-delta prefill 13.7x against decode 1.12x (LIT 08). The published engines keep M=1 decode attention on SIMD.
3. **Low-bit is not faster by default.** fp8 is emulated on M4 (LIT 03); float against 4-bit integer operands is slower than FP16 on M5 (LIT 15); NVFP4 for both attention products is slower than BF16 on Blackwell (LIT 23); per-element dequantization reaches 36% of peak bandwidth on B200 (LIT 21). The engine's falsified Split-KV result (S-2) is the Apple instance of a result several groups have now published.
4. **The published fixes for point 3** are: fold scales out of the inner loop (LIT 21), make both operands integer (LIT 15), fill the matrix tile by enlarging the query tile under GQA (LIT 22, and the tile sizes in LIT 02), and choose precision per product (LIT 23).
5. **Exactness and matrix hardware.** Float matrix units have unspecified accumulation order on NVIDIA (LIT 26) and reorder the sum on Apple (S-3). Two published ways out exist: float on ordinary cores with a shape-only reduction tree (LIT 26, about 15% cost on NVIDIA prefill), or integer operands on matrix units, where order cannot matter (LIT 15). No source states whether an Apple `matmul2d` row's bits depend on the row count or tile position.
6. **Formats.** A power-of-two block scale over 32 elements is the least accurate standard 4-bit layout (LIT 15, 17, 19); blocks of 16 with an FP8 scale are better. Plain INT4 K/V can zero a reasoning model; a rotation fused into the write kernel recovers it (LIT 24). On an M1, int4 K/V buys a few percent and can cost a great deal of quality (LIT 16).
7. **Fusion.** Activation-in-register fusion of MoE gate and up projections is standard (LIT 05, 12) and matches the engine's benchmark. Tail fusions buy a few percent end to end on a tuned engine (LIT 10). A whole-layer megakernel on Metal was 1.8x slower† (LIT 06).
8. **Launch count is a budget.** On H100 batch-1 decode reaches 27% of its bandwidth floor, and graph capture recovers 1.26x (LIT 25).
9. **Agent-written kernels** win on small operators and lose on GEMM (LIT 07), need a human-built harness to be reliable (LIT 08), and have a documented record of passing tolerance tests while wrong (LIT 08, 09). No published Metal results exist (LIT 10, 11).

### A-KERN.5 Gaps, and sources found but not read

| Item | Status |
|---|---|
| AgentCompile: An LLM-Guided Compiler for Direct CUDA Inference (arXiv:2606.07665) | Found, **not read** (fetch service rate limit). No claim from it is used. |
| Fuse-All MoE Inference Kernel with Load Balancing on TPUs (arXiv:2611.17857); Ragged Paged Attention for TPU (arXiv:2604.15464) | Found, not read. TPU-specific; out of our backends. |
| FairyFuse (arXiv:2604.20913); Pushing the Envelope of LLM Inference with Ultra-Low-Bit Quantized Models (arXiv:2508.06753) | Found, not read. CPU ternary kernels; outside the Metal and CUDA scope. |
| TriAxialKV (arXiv:2605.17170); SealKV (arXiv:2612.02036); arXiv:2612.04377 | Found, not read. KV quantization; belong to A-PREFIX. |
| Vendor and blog posts on NVFP4 throughput on Blackwell | Found, not read. No primary measurement of FP4 against BF16 GEMM throughput was located; LIT-A-KERN-18 reports the same gap. |
| Metal Shading Language Specification 4.1 (Apple, 2026-06-04) | Found, not read. Needed for the exact alignment rules and type names referred to in LIT-A-KERN-01. |
| Row-count and tile-position dependence of `matmul2d` output bits on Apple GPUs | **Not in the literature found.** A measurement we would have to make. |
| Peak achievable memory bandwidth for GPU kernels on M5-class chips | Not stated by any source read; LIT-A-KERN-06 gives 440 GB/s for MLX without naming the device. |
| Numbers marked † | Come from a machine summary of the tail of a page. Each must be checked against the PDF before use. |
