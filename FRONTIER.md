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

---

## A-PREFIX — Prefix and KV reuse

### A-PREFIX.0 Search record (stage I5)

```text
window        2025-01 to 2026-12-12 for new work; 2023-11 to 2024-12 only for the baselines that 2025-2026 papers measure against
sources       arXiv (abstract page + HTML full text), vLLM design docs
queries       prefix caching agentic eviction; non-prefix / position-independent KV reuse; KV-cache-aware routing;
              KV offload SSD tiered persistent; KV compression for storage; cross-model KV sharing;
              prefix caching hybrid / state-space models; KV cache timing side channel; structured context KV reuse agents
read          44 sources fetched and summarized below (43 papers, 1 design doc)
read depth    Abstract page read in full for every entry. HTML body read through a fetch tool that returns the first
              ~40k characters verbatim and a machine summary of the rest. Numbers that come only from that machine
              summary are marked † and must be re-checked against the PDF before they are relied on in a
              preregistration. LIT-A-PREFIX-02 was read from the abstract only (HTML fetch failed).
not read      Primary docs or source of: SGLang HiCache, llama.cpp slot save/restore, mlx-lm prompt cache, NVIDIA Dynamo
              KV router, llm-d scheduler, Mooncake store, provider prompt-caching docs. These are shipping systems, not
              papers; they are named below only as other papers describe them. This is an open gap for stage I5.
read_by       Claude cloud session (model id not recorded in the repo by session rule), 2026-12-12
```

### A-PREFIX.1 What the literature says, in one page (EXTERNAL)

1. **Exact prefix reuse is the only reuse the field treats as lossless.** Production systems match prefixes because it changes no output (LIT-05). Every non-prefix, cross-context or cross-model method read here is approximate and measures a quality gap (LIT-13 to LIT-21). An independent benchmark finds trained and untrained repairs both lose quality on multi-hop QA (LIT-18), and a 2026 attack shows context-free chunk reuse lets one tenant poison another's cache (LIT-19).
2. **On agent workloads the win has moved from "have a prefix cache" to "what to evict and when".** 2025-2026 policies add structure that LRU lacks: workflow step distance (LIT-03), per-workload reuse probability and block offset (LIT-05), tool-call time-to-live (LIT-06), the pending queue (LIT-04), return-time models and cross-instance duplicates (LIT-02), and head-first eviction that keeps the conversation tail (LIT-01). These disagree with each other on which end of a history to evict (see conflicts in LIT-01 and LIT-05).
3. **Value = reuse likelihood × recompute cost ÷ size is already published in several forms** (LIT-22 FLOP efficiency, LIT-26 `t + τ·C/M`, LIT-05 `ReuseProb`, LIT-06 TTL utility). A typed-structure policy has to beat these, not only LRU.
4. **Hybrid and recurrent models break plain prefix caching**, because recurrent state exists only at the positions where it was checkpointed. Five 2025-2026 papers address this (LIT-22 to LIT-26). One claims bit-exact checkpoints without cutting the prefill (LIT-23).
5. **Persistence is an I/O path problem.** SSD-backed KV loses to DRAM unless the path is GPU-direct and the layout matches the engine's blocks (LIT-27, LIT-28, LIT-29). None of the storage papers states bit-identity of restored KV. The only on-device (unified memory) disk work is lossy (LIT-31).
6. **Compression for storage is lossy everywhere it is large** (LIT-34 about 20×, LIT-35 3-4×). Hidden-state storage halves size and restores by recompute (LIT-33).
7. **Shared prefix caches leak through time-to-first-token** (LIT-39). Defences are salt-scoped hashing (LIT-43), owner-flagged selective isolation (LIT-41) and metered latency padding (LIT-40).

**Current best published method (I5 requirement).** There is no single one and no common benchmark; papers use different traces, engines and hardware and their ratios must not be compared across papers (LIT-38 says the same). By sub-problem, the strongest claims read are: eviction on agent traces LIT-01 (Penelope) and LIT-04 (PEEK); agent scheduling with pinned KV LIT-06 (Continuum); hybrid-model exact caching LIT-23 (FrontierReplay); SSD tier LIT-28 (FlatCake), which reports beating LIT-27 (Tutti); non-prefix reuse LIT-13 (EPIC) and LIT-14 (C²KV), both approximate.

**Best shipping implementation (I5 requirement).** The stock baselines that nearly every paper measures against are SGLang's radix cache with LRU and its hierarchical GPU-CPU cache (LIT-44), and vLLM automatic prefix caching with hashed blocks (LIT-43), with LMCache as the offload layer (LIT-30). That is evidence of adoption, not a measurement by us. The shipping systems listed under "not read" still need a primary-source pass.

---

### A-PREFIX.2 Exact prefix caching, eviction and scheduling for agent workloads

```text
id            LIT-A-PREFIX-01
aspect        A-PREFIX, B-DAG
title         Rethinking KV Cache Eviction for Agentic LLM Serving
authors       Jiakun Fan, Han Meng, Yuxuan Xia, Hao Mark Chen, Dong Li, Dimitrios S. Nikolopoulos
venue         arXiv 2611.00391v1
date          2026-11-03 (v1, read)
links         https://arxiv.org/abs/2611.00391 ; code: none found
evidence      preprint
claims        System "Penelope" on SGLang (~2.5K lines Python, no new kernels). LRU picks the victim history, then eviction
              starts at the EARLIEST eligible position after the shared prefix ("head-first") and keeps the later-position KV.
              Evicted radix nodes keep tokens and links, marked missing, so the retained tail still matches; a "phantom
              request" recomputes the missing head in the same batch. Block-level release instead of whole nodes. Exclusive
              GPU and CPU tiers under one eviction order. Vs SGLang: mean TTFT down up to 60% and job completion time up to
              37% GPU-only; up to 76% and 60% with GPU+CPU tier. Table 2 (Qwen3-8B, 4 sessions): TTFT 10.4 to 4.5 s, JCT 81
              to 50 min. Hit rate 83.6% vs 66.5%†. Outputs bit-identical to the reference in tested configurations†.
              Hardware H100 80GB, A100-80GB, 1-8 GPUs. Models Qwen3-8B, Qwen3-32B, Qwen3-235B-A22B FP8. Workloads: Claude Code
              traces (24 sessions, 4,688 requests, median per-turn context 80K) and FreeInference (48 sessions, 4,089 requests).
value_to_us   Bears on `pages.rs`, `policy.rs`, `ctx_trie.rs` and PR-MEM-1. It is direct evidence that the conversation TAIL is
              the high-value part on coding-agent traces and that a prefix with a hole can be refilled exactly. ONE_MIND §3.5
              commits to leaf-first eviction; this paper reports the opposite order winning. Gains are small at low
              concurrency, which matches our own session-crossover finding.
disposition   challenger arm: head-first eviction with exact hole refill, against our leaf-first control
repro         code not public; weights public; not reproduced by us
conflicts     LIT-A-PREFIX-05 (evicts by offset, keeps prefix HEAD blocks); LIT-A-PREFIX-44 (leaf-first LRU)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-02
aspect        A-PREFIX, A-SCHED
title         Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving
authors       Chaofan Ling, Xuebing Yu, Yingquan Wang, Entong Li, Shihao Zhang, Lina Lu, Rongzhao Zhang, Shiliang Fan, Cong Pan,
              Xianggen Cheng, Li Zeng
venue         arXiv 2612.16206v1 (14 pages, 5 figures, 4 tables)
date          2026-12-10 (v1; ABSTRACT ONLY read, HTML fetch failed)
links         https://arxiv.org/abs/2612.16206 ; code: unknown
evidence      preprint
claims        CoRE treats each KV block as one globally shared logical object reachable by all instances and reclaims
              duplicate copies first. APP evicts first the suffixes that context rewriting has made unusable, measures
              revisit gaps in interleaved requests rather than wall time, and switches online among three return-time models.
              Mean TTFT down up to 38% with a host tier and 52% without; APP alone up to 34%; in simulation APP raises
              contiguous-prefix hit rate 6.4 points over LRU. Four agentic coding workloads on vLLM with Mooncake.
              Hardware, models, exactness: unknown.
value_to_us   "Suffix made unusable by context rewriting" is a typed fact a context DAG knows for free (a compaction or edit
              node invalidates its descendants). Bears on `policy.rs` and on which signals R1 in PR-MEM-1 may use.
disposition   idea only until the full text is read
repro         unknown
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs only)
```

```text
id            LIT-A-PREFIX-03
aspect        A-PREFIX, B-DAG, C-HAR
title         KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows
authors       Zaifeng Pan, Ajjkumar Patel, Zhengding Hu, Yipeng Shen, Yue Guan, Wan-Lu Li, Lianhui Qin, Yida Wang, Yufei Ding
venue         arXiv 2507.07400v1
date          2025-07-10 (v1, read)
links         https://arxiv.org/abs/2507.07400 ; code: none found
evidence      preprint
claims        An Agent Step Graph gives each agent a steps-to-execution value; cache nodes for fixed prompts inherit it as
              eviction priority (shared node takes the minimum of its children); varying suffixes are evicted first.
              CPU-resident KV for next-step agents is prefetched in background threads; nodes have four states (GPU, CPU
              backup, loading, offloading). Built on SGLang v0.4.4. Output unchanged: "guaranteed to preserve the semantic
              correctness of the output". Up to 1.83× single-workflow and 2.19× many-concurrent-workflow speedup over SGLang
              with hierarchical radix cache. Llama-3.1-8B on A10G 24GB; Qwen2.5-32B on H100.
value_to_us   The closest published relative of "the graph is the eviction policy". The graph here is the workflow, declared
              by the harness, not the typed context. Bears on PR-MEM-1 arms and on the om-harness to engine hint contract.
disposition   baseline for PR-MEM-1 (workflow-aware arm), if a reimplementation is feasible
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (which keeps suffixes that KVFlow evicts first)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-04
aspect        A-PREFIX, A-SCHED
title         PEEK: Predictive Queue-Informed KV Cache Management for LLM Serving
authors       Bing Xie, Zhipeng Wang, Masahiro Tanaka, Zhen Zheng
venue         arXiv 2607.02525v2
date          2026-05-10 (v1); 2026-09-12 (v2, read)
links         https://arxiv.org/abs/2607.02525 ; https://github.com/xiexbing/peek (paper also says "Code will be released")
evidence      preprint
claims        An incremental radix tree over the PENDING QUEUE (O(D) insert/remove) lets admission and eviction see imminent
              reuse. Eviction score is the max over ancestors of pending_count × depth, lowest first. Admission orders by
              longest-prefix hit with a fairness lane (α = 0.7); falls back to FCFS when the queue has no shared prefixes.
              Up to 3.0×/2.6× cache hit, 7.9×/7.1× TTFT, 6.7×/5.5× end-to-end, 3.6×/4.5× throughput over the strongest stock
              SGLang/vLLM configuration, at 2× to 16× KV oversubscription. Up to 4×H100. Qwen2.5-32B, Llama-3.1-70B,
              Mistral-Small-24B, Gemma-2-27B†. LooGLE, RepoBench-Python, Mooncake trace, LMSYS arena†.
value_to_us   The pending queue is a zero-cost, exact signal of near-term reuse. Bears on `scheduler.rs` and `policy.rs`
              together: eviction must be able to read the queue. Authors note the gain vanishes in singleton traffic.
disposition   adopt as a signal (queue-informed eviction term); baseline for PR-MEM-1
repro         code URL given; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-05
aspect        A-PREFIX
title         KVCache Cache in the Wild: Characterizing and Optimizing KVCache Cache at a Large Cloud Provider
authors       Jiahao Wang, Jinbo Han, Xingda Wei, Sijie Shen, Dingyan Zhang, Chenguang Fang, Rong Chen, Wenyuan Yu, Haibo Chen
venue         arXiv 2506.02634v5
date          2025-06-03 (v1); 2026-02-14 (v5, read)
links         https://arxiv.org/abs/2506.02634 ; trace sample https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon ;
              reference eviction https://github.com/vllm-project/vllm/pull/22236
evidence      preprint with public trace sample
claims        Characterizes one provider's production traces (to-consumer Trace A, to-business API Trace B). Ideal hit rates
              62% (A) and 54% (B). 10% of blocks give 77% of reuses. Single-turn requests give 97% of hits in Trace B. P99
              block lifespan in to-B is 97 seconds. Policy: evict by the tuple (ReuseProb_workload(t, life), −Offset), lowest
              first, which favours keeping prefix HEAD blocks; per-workload queues make victim choice O(workloads). Up to
              3.9% more cache hits and up to 41.4% better mean response time vs LRU, FIFO, LFU, S3-FIFO. 8×A800-80GB†.
              States that production treats hits as prefix matches because that preserves inference with no accuracy loss†.
value_to_us   The best public evidence on real reuse distributions, and a real public trace. Reuse is skewed and short-lived
              for API traffic. Bears on G-MEM-4 (headroom precondition) and the PR-MEM-1 workload definition.
disposition   baseline (workload-aware eviction arm) and DATA (public trace as a second workload)
repro         trace sample and vLLM PR public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (head-first eviction on coding-agent traces vs keep-the-head here; workloads differ)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-06
aspect        A-PREFIX, A-SCHED, C-HAR
title         Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live
authors       Hanchen Li, Runyuan He, Qiuyang Mang, Qizheng Zhang, Huanzhi Mao, Xiaokun Chen, Hangrui Zhou, Huanchen Zhang,
              Alvin Cheung, Joseph Gonzalez, Ion Stoica (v7 list; v2 omits Huanchen Zhang)
venue         arXiv 2511.02230v7 (an ICLR 2026 virtual-site page exists for this title; acceptance not verified by us)
date          2025-11-04 (v1); 2026-09-08 (v7 abstract read; body read at v2, 2025-12-20)
links         https://arxiv.org/abs/2511.02230 ; https://github.com/Hanchenli/vllm-continuum (preview)
evidence      preprint
claims        When a request ends in a tool call, its KV is PINNED in GPU memory for a time-to-live
              τ* = argmax_τ P(τ, f)·Benefit − Cost, Cost = memory share × τ, Benefit = cache-miss cost + out-of-order cost,
              using per-tool return-time history (cold start: fixed default until 100 samples). Requests carry a program id;
              scheduling is program-level FCFS with pinned programs prioritized. v7 abstract: average job completion time
              improved by over 8× while improving throughput. v2: delay reduced 1.12× to 3.66×, throughput 1.10× to 3.22×.
              Llama-3.1-8B/70B on A100, H100, B200†; v7 adds Gemma-3 12B and GLM-4.5 355B. SWE-Bench (10.9 turns, tool time
              mean 925 ms, sd 3,550 ms) and BFCL V4 web search (6.3 turns). Baselines vLLM, Autellix, InferCept.
value_to_us   A tool-call edge with a learned return-time distribution is exactly a typed edge with a reuse probability.
              Bears on `policy.rs`, `scheduler.rs` and the active-inference policy (a belief about return time that is
              written back from outcomes).
disposition   baseline for PR-MEM-1 and PR-REG-2 (TTL pinning arm)
repro         code preview public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs v7 + HTML v2)
```

```text
id            LIT-A-PREFIX-07
aspect        A-PREFIX, C-HAR
title         Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks
authors       Elias Lumer, Faheem Nizar, Akshaya Jangiti, Kevin Frank, Anmol Gulati, Mandar Phadate, Vamse Kumar Subbiah
venue         arXiv 2601.06007v2
date          2026-01-09 (v1); 2026-01-31 (v2 body read)
links         https://arxiv.org/abs/2601.06007 ; code: none
evidence      preprint (provider APIs only, no self-hosted engine)
claims        Over 500 agent sessions with 10,000-token system prompts on DeepResearch Bench. Prompt caching cuts API cost
              41-80% and improves time to first token 13-31% (the body also says 6% to 31%). Four layouts tested with cache
              breakers: none, full context, system prompt only, exclude tool results. Best layout differs by provider:
              "exclude tool results" for GPT-5.2 (79.6% cost), "system prompt only" for Claude Sonnet 4.5 (78.5%).
              Hits need exact prefix matches; minimum cacheable length 1,024 tokens (OpenAI, Anthropic), 4,096 (Google).
value_to_us   Harness-side evidence that WHERE dynamic content sits decides cache value, and that caching volatile tool
              results can cost more than it saves. Bears on om-harness prompt layout and on typed spans (tool result is a
              type with low reuse).
disposition   idea only (layout rule for the harness)
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (tail and tool results are the valuable part when the engine can keep them)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-08
aspect        A-PREFIX, A-SCHED, C-HAR
title         Efficient LLM Serving for Agentic Workflows: A Data Systems Perspective
authors       Noppanat Wadlom, Junyi Shen, Yao Lu
venue         arXiv 2603.16104v1
date          2026-03-17 (v1, read)
links         https://arxiv.org/abs/2603.16104 ; https://github.com/mlsys-io/helium_demo
evidence      preprint
claims        "Helium": a workflow DSL is parsed into a DAG, optimized like a query plan (operator pruning, common-subgraph
              elimination), with a global prompt-output cache for deterministic operators and a templated radix tree over
              the plan that drives cost-based cache-aware scheduling and proactive pinning of static-prefix KV in vLLM†.
              "Optimized executions produce the same results as naive ones." Up to 1.56× over agent serving systems; 1.34× vs
              KVFlow on a 19-agent trading workflow†. Two H100 NVL†. Qwen3-8B/14B/32B, Llama-3.1-8B, vLLM v0.16.0†.
value_to_us   A DAG-as-plan view of the workflow with a radix tree templated from it. Batch workflows only. Bears on B-DAG
              and on how om-harness could hand a plan to the engine.
disposition   idea only
repro         demo code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-09
aspect        A-PREFIX, C-HAR
title         Cache Engineering for Agents
authors       Tianyu Fu, Ruoxi Wang, Zihan Min, Zhongqi Ren, Zhihao Li, Tengxuan Liu, Shengxu Mu, Hanling Zhang, Yu Wang
venue         arXiv 2610.28577v1
date          2026-10-21 (v1, read)
links         https://arxiv.org/abs/2610.28577 ; https://github.com/thu-nics/AKV
evidence      preprint
claims        Gives the AGENT cache operations: `drop(P)` removes selected KV from attention and `repos` rotates retained
              keys' RoPE positions, neither needing a re-prefill. An extended radix tree holds Drop and Reposition nodes and
              matches on operation history as well as tokens, reusing cached state "if and only if they are equivalent to
              the required states". Dropped cache is evicted before completed-request cache. Average benchmark score +1.7
              points, cost −27.7%, up to 1.2× output throughput and 1.5× P95 latency speedup; a further 7.1% cost cut over
              expert-designed context engineering. Eight A800-80GB†. MiniMax-M2.7, GPT-OSS-120B, MiroThinker-1.7-Mini.
              BrowseComp-Plus, xbench-DS, GAIA-Text, SWE-bench Verified. Linear-attention models are future work.
value_to_us   A radix tree whose nodes are typed operations, not only tokens, is the nearest published thing to a typed
              context IR over KV. Dropping changes outputs by design, so it is context editing, not exact reuse. Bears on
              `ctx_trie.rs`, B-DAG, and the model boundary (an agent-visible cache API).
disposition   challenger arm candidate (typed operation nodes; drop without re-prefill), behind an opt-in tolerance
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-07 (text-level context engineering breaks the cache; this avoids the break)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-10
aspect        A-PREFIX, B-DAG
title         ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents
authors       Yichu Fang, Sitong Wei, Haozhe Hu, Xiaoyu Shen
venue         arXiv 2608.19662v1
date          2026-08-20 (v1, read)
links         https://arxiv.org/abs/2608.19662 ; https://github.com/EIT-NLP/ReCache
evidence      preprint
claims        Each tool or skill schema is cached as an independent KV block. "Resource-wise attention" blocks attention
              between resources and resets positions to resource-local indices, so blocks compose in any order. The model
              is FULLY FINE-TUNED to this layout (frozen models left as future work). Structural pruning exposes resource KV
              to chosen layers and head groups only. Resource-wise attention matches dense tool-invocation F1 (82.3% vs
              82.4%) with 3.655× TTFT speedup (26.319 ms to 7.200 ms); full framework cuts allocated KV memory 92.43% and
              speeds attention 1.423×. Out of distribution it loses: 60.8 vs 66.3. Qwen3-4B and Qwen3-1.7B only. No
              comparison against prefix caching, CacheBlend or EPIC.
value_to_us   Shows tool schemas are a natural typed reuse unit, at the price of retraining the model, which our
              no-retraining constraint (PR-MEM-4) rules out.
disposition   reject for the engine (needs fine-tuning); idea only for typed tool-schema nodes
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-11
aspect        A-PREFIX, B-DAG, B-RET
title         Persistent Context Graphs for Efficient Memory Compaction in LLM Agents
authors       Jingbo Yang, Kwei-Herng Lai, Xiaowen Wang, Zhaoxuan Tan, Pei Zhou, Mengting Wan, Yaar Harari,
              Evgeniy Gabrilovich, Shiyu Chang
venue         arXiv 2609.40118v1
date          2026-09-30 (v1, read)
links         https://arxiv.org/abs/2609.40118 ; https://github.com/UCSB-NLP-Chang/ReCAP
evidence      preprint
claims        "ReCAP" keeps history blocks as graph nodes with attention-derived importance scores and dependency edges
              (attention above a threshold). At compaction it selects a subset by stored importance plus identifier overlap
              and one-hop expansion; nothing is deleted permanently. The graph holds scalars and links, not KV†. Estimated
              latency for compaction and cold restoration down about 95%; history per call roughly halved on SWE-Together;
              +19.8 and +41.2 accuracy points over full history on Lost-in-Conversation code tasks. One H100.
value_to_us   Edges learned from attention are a candidate utility signal for a context DAG. It is a context selector, not a
              KV store, so it belongs mainly to B-DAG. Listed here because selection decides which KV survives.
disposition   idea only (attention-derived edges as a utility signal); primary home is B-DAG
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-12
aspect        A-PREFIX, C-HAR
title         Workload-Aware Caching for Multi-Agent Systems
authors       Anas Mohamed, Kaizan Haque, Azal Ahmad Khan, Chetan Sharma, Shuwen Ge, Ali Anwar
venue         arXiv 2607.20495v1
date          2026-06-14 (v1, read)
links         https://arxiv.org/abs/2607.20495 ; code: none found
evidence      preprint
claims        Caches RESULTS of task-DAG nodes (not KV), exact-match keyed. Keep score = dependency count + 2 × recompute
              time + 0.01 × agent frequency, fixed weights†. Latency down up to 64.7% vs uncached and 31.1% on average vs
              the next best finite-capacity policy (LRU, LFU, FIFO, ARC). One A100, Qwen2.5 via Ollama.
value_to_us   A dependency-count term in an eviction score, measured against ARC. Result caching is a harness concern.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.3 Non-prefix, cross-context and cross-model KV reuse (all approximate)

```text
id            LIT-A-PREFIX-13
aspect        A-PREFIX
title         EPIC: Efficient Position-Independent Caching for Serving Large Language Models
authors       Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan,
              Tao Xie
venue         arXiv 2410.15332v3 (an ICML 2025 poster page exists for this title; not verified by us)
date          2024-10-20 (v1); 2025-05-27 (v3, read)
links         https://arxiv.org/abs/2410.15332 ; https://github.com/DerekHJH/epic
evidence      preprint
claims        Compile: each immutable chunk is prefilled alone from position zero and stored. Link: chunks are concatenated
              and only the first k tokens of each non-first chunk are recomputed (k = 2; a k = 0 variant uses dummy tokens)†,
              on the argument that initial "attention sink" tokens carry the position error. Up to 8× TTFT and 7× throughput
              over existing systems "with negligible or no accuracy loss"; up to 3× TTFT over CacheBlend with losses within
              7%. One A100-80GB†. Mistral 7B, Llama 3.1 8B, Yi Coder 9B†.
value_to_us   The reference point for cheap non-prefix reuse. It is approximate, so it sits outside our bitwise gate.
disposition   baseline for any opt-in lossy reuse experiment; not a candidate for the exact path
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (independent benchmark: this repair recovers under half the quality gap on multi-hop QA);
              LIT-A-PREFIX-19 (security)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-14
aspect        A-PREFIX
title         C²KV: Compressed and Composable KV Cache Reuse for Efficient LLM Inference
authors       Chuheng Du, Junyi Chen, Hanlin Tang, Kan Liu, Tao Lan, Lin Qu, Chaoyue Niu, Shengzhong Liu, Guihai Chen, Fan Wu
venue         arXiv 2607.17715v1; comments say accepted by ACM SIGKDD 2026
date          2026-07-20 (v1, read)
links         https://arxiv.org/abs/2607.17715 ; https://github.com/s7a9/C2KV
evidence      peer reviewed (per arXiv comments; proceedings not checked)
claims        A trained sidecar extractor on a FROZEN base model encodes each document into a compressed, position-agnostic
              KV of learnable summary tokens (one per k source tokens)†. Up to 17× inference speedup on long contexts.
              MuSiQue F1 on Llama3.1-8B†: full context 0.3198; C²KV 4× 0.3587, 8× 0.3225, 16× 0.2746; naive reuse 0.1970;
              EPIC 0.2498; CacheBlend 0.2720.
value_to_us   Shows composable reuse can be bought with a trained adapter and no change to base weights. Lossy, and it adds a
              learned component inside the model boundary.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (trained adapters lose quality in 12 of 18 cross-checkpoint tests)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-15
aspect        A-PREFIX, A-ATTN
title         HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving
authors       Yifei Liu, Juntong Wu, Yang Liu, Junhao Hu, Minghao Li, Xiaoxu Chen, Weihang Chen (v3 order)
venue         arXiv 2607.01299v3
date          2026-07-02 (v1); 2026-11-05 (v3 abstract; body read at v2)
links         https://arxiv.org/abs/2607.01299 ; code: none found
evidence      preprint
claims        For linear-attention layers each segment caches a segment transition operator and a zero-start end state, and a
              composition law combines them with the prefix state in constant time per segment. For full-attention layers the
              first 8 tokens of each interior segment are recomputed and keys are RoPE re-rotated. Composition is
              "layer-exact" given the same input hidden state; end to end it is "near-exact" (8.92% relative L2 on one
              model†). TTFT down 3.25× on average and QPS up 1.66× over prefix cache, with a 1.71-point quality gap from full
              recompute. 8×H20†. Ring-linear and Qwen3.5 hybrid models†.
value_to_us   The transition-operator algebra for linear-attention state is the useful part: it is the mathematics of
              composing recurrent state across segments, relevant to our gated-delta and Mamba2 seats.
disposition   idea only (state composition law); the end-to-end method is approximate
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-23 (which insists on bit-exact hybrid caching)
read_by       Claude cloud session, 2026-12-12 (abs v3 + HTML v2)
```

```text
id            LIT-A-PREFIX-16
aspect        A-PREFIX
title         KVCOMM: Online Cross-context KV-cache Communication for Efficient LLM-based Multi-agent Systems
authors       Hancheng Ye, Zhengqi Gao, Mingyuan Ma, Qinsi Wang, Yuzhe Fu, Ming-Yu Chung, Yueqian Lin, Zhijian Liu,
              Jianyi Zhang, Danyang Zhuo, Yiran Chen
venue         arXiv 2510.12872v2
date          2025-10-14 (v1); 2025-11-01 (v2, read)
links         https://arxiv.org/abs/2510.12872 ; https://github.com/FastMAS/KVCOMM
evidence      preprint
claims        Keeps an anchor pool of KV offsets measured when the same segment appeared under different prefixes, and
              estimates the offset for a new prefix by interpolating anchors after RoPE de-rotation; falls back to dense
              prefill and stores a new anchor when nothing matches. Calls reuse "an approximate translation problem". Over
              70% reuse rate; up to 7.8× speedup, TTFT about 430 ms to about 55 ms. Single H100. Table 1 as read: HumanEval
              Pass@1 at 2 agents 86.3 original vs 81.4 KVCOMM, so "without quality degradation" does not hold in every cell.
value_to_us   Measured evidence that the same segment's KV under different prefixes differs by a structured offset.
              Approximate, homogeneous agents only.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18, LIT-A-PREFIX-19
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-17
aspect        A-PREFIX
title         DroidSpeak: KV Cache Sharing for Cross-LLM Communication and Multi-LLM Serving
authors       Yuhan Liu, Yuyang Huang, Jiayi Yao, Shaoting Feng, Zhuohan Gu, Kuntai Du, Hanchen Li, Yihua Cheng, Junchen Jiang,
              Shan Lu, Madan Musuvathi, Esha Choukse
venue         arXiv 2411.02820v4
date          2024-11-05 (v1); 2025-07-14 (v4, read)
links         https://arxiv.org/abs/2411.02820 ; code: anonymized in the paper
evidence      preprint
claims        A receiver model reuses the KV of a sender with the SAME architecture but different fine-tuned weights,
              recomputing a contiguous group of "critical" layers (about 11% of layers on average) found by offline
              profiling. Reusing the whole KV "leads to a huge loss in accuracy". Up to 4× throughput and about 3.1× faster
              prefill, "negligible quality loss". Two Azure VMs with 8×A100-80GB. No sharing across different base models.
value_to_us   Confirms the ONE_MIND §3.5 rule that K/V tensors are never shared across models: even fine-tunes of one base
              need per-pair profiling and recompute, and different base models are out of reach.
disposition   reject for the engine; supports the existing rule
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (a cache from a different pretraining run lowers every method)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-18
aspect        A-PREFIX
title         KVShareArena: KV-Cache Reuse Across Contexts and Model Checkpoints
authors       Xi Shi, Mengxin Zheng, Qian Lou
venue         arXiv 2609.10266v2
date          2026-09-09 (v1); 2026-09-27 (v2, read)
links         https://arxiv.org/abs/2609.10266 ; https://github.com/xishi404/KVShare-Arena
evidence      preprint (benchmark)
claims        An independent benchmark of non-prefix reuse repairs: 2,150 questions from three QA datasets, five dense and
              mixture-of-experts models (4B-30B), 33 model-dataset settings. Scored as performance-gap-recovered (PGR).
              Table 3, multi-hop QA: position alignment only 0.209, CacheBlend (15% recompute) 0.436, EPIC LegoLink k=2
              0.463. A trained repair adapter loses quality in 12 of 18 producer-receiver pair tests. Calls prefix caching
              lossless†. H100.
value_to_us   The strongest single piece of evidence for "only DAG paths authorize byte reuse": with the best cheap repairs,
              more than half of the quality gap remains on multi-hop tasks. Also a ready-made harness if a lossy arm is ever
              preregistered.
disposition   adopt as the evaluation harness for any opt-in lossy reuse arm
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-13, -14, -16, -20 (their "negligible loss" claims)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-19
aspect        A-PREFIX
title         HijackKV: New Threat in Position-Independent KV Cache Reuse
authors       Yichi Zhang, Zhiqi Wang, Huan Zhang, Yuchen Yang
venue         arXiv 2607.19957v2
date          2026-07-22 (v1); 2026-07-31 (v2, read)
links         https://arxiv.org/abs/2607.19957 ; https://github.com/YichiCS/KV-Cache-Hijack
evidence      preprint (attack)
claims        Position-independent reuse matches chunks by token content, not by what preceded them. An attacker optimizes a
              prefix so that the cached KV of a following, common, benign chunk carries the attacker's goal; a victim whose
              prompt contains that benign chunk hits the poisoned cache with no attacker text in their input. 94% average
              success in a single attempt; still effective at 10% hit rate and 50% recomputation. Evaluation models and
              hardware not read.
value_to_us   A correctness and security argument, not only a quality one, for keying reuse on the full ancestor chain (our
              SHA-256 chain hash does this). Any future content-addressed span reuse must answer this attack.
disposition   adopt as a threat-model requirement for G-gates on any non-prefix reuse
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-13, -14, -16, -20 (their reuse assumption)
read_by       Claude cloud session, 2026-12-12 (abs + HTML, evaluation section not read)
```

```text
id            LIT-A-PREFIX-20
aspect        A-PREFIX
title         CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion
authors       Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, Junchen Jiang
venue         arXiv 2405.16444v3; EuroSys 2025 (per the HTML header)
date          2024-05-26 (v1); 2025-04-03 (v3, read)
links         https://arxiv.org/abs/2405.16444 ; https://github.com/LMCache/LMCache
evidence      peer reviewed
claims        Reuses per-chunk KV at any position and recomputes, per layer, the tokens with the highest KV deviation (about
              15%)†, pipelined with loading the next layer's KV. TTFT down 2.2-3.3× and throughput up 2.8-5× vs full
              recompute at "the same generation quality". 2×A40†. Mistral-7B, Yi-34B, Llama-70B†.
value_to_us   The 2024 baseline every non-prefix paper measures against.
disposition   baseline only, for opt-in lossy experiments
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-18 (PGR 0.436 on multi-hop QA)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-21
aspect        A-PREFIX, B-DAG
title         Prompt Cache: Modular Attention Reuse for Low-Latency Inference
authors       In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, Lin Zhong
venue         arXiv 2311.04934v2; MLSys 2024 (per arXiv comments)
date          2023-11-07 (v1); 2024-04-25 (v2, read)
links         https://arxiv.org/abs/2311.04934 ; https://github.com/yale-sys/prompt-cache
evidence      peer reviewed
claims        A schema in a Prompt Markup Language declares reusable modules with fixed position ranges; each module's
              attention states are precomputed alone and concatenated at use. The stated approximation is "to limit the
              attention window to each prompt module". Abstract: latency reductions from 8× (GPU) to 60× (CPU); the
              introduction gives different ranges. Some accuracy cells drop†.
value_to_us   The original "typed schema over the prompt authorizes reuse" paper, and the closest prior art to a typed span
              IR. Its reuse is approximate because modules never attend to each other; SemDAG's claim has to be stated
              against it.
disposition   baseline and prior art to cite in the SemDAG rewrite
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-37 (Preble calls this sharing "a lossy process")
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.4 Prefix caching for hybrid and recurrent models

```text
id            LIT-A-PREFIX-22
aspect        A-PREFIX, A-ADAPT
title         Marconi: Prefix Caching for the Era of Hybrid LLMs
authors       Rui Pan, Zhuang Wang, Zhen Jia, Can Karakus, Luca Zancato, Tri Dao, Yida Wang, Ravi Netravali
venue         arXiv 2411.19379v3; MLSys 2025 (per the HTML header)
date          2024-11-28 (v1); 2025-04-10 (v3, read)
links         https://arxiv.org/abs/2411.19379 ; https://github.com/ruipeterpan/marconi
evidence      peer reviewed
claims        Recurrent (SSM) state can only be reused at the exact position it was saved, so naive checkpointing wastes
              memory. Admission: a speculative radix-tree insertion before prefill finds branch points that are purely input,
              and state is checkpointed only there and at the last decoded token. Eviction utility
              S(n) = recency(n) + α · flop_efficiency(n) (compute saved per byte), α tuned by replaying bootstrap requests.
              Up to 34.4× higher token hit rate and 71.1% (617 ms) lower P95 TTFT vs extended vLLM and SGLang baselines.
              8×A100-40GB, a 7B hybrid model, LMSys, ShareGPT, SWE-Bench†. Reuse is exact†.
value_to_us   Our design commits to gated-delta and Mamba2 seats and to persisting recurrent state. This is the baseline
              policy for where to checkpoint, and its utility term is a published form of P(reuse) × C(recompute) / size.
disposition   baseline (hybrid-model caching arm); utility form to compare R1 against
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-23, -25, -26 (each reports beating it)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-23
aspect        A-PREFIX, A-DET, A-ADAPT
title         FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models
authors       Zekun Wang, Yizhuo Wang
venue         arXiv 2611.26020v1
date          2026-11-20 (v1, read)
links         https://arxiv.org/abs/2611.26020 ; code: none found
evidence      preprint
claims        Splitting a prefill at checkpoint positions costs throughput, so the prefill runs uncut, a per-token input log
              is kept, and a state-only replay kernel writes recurrent checkpoints at structural boundaries afterwards.
              Replayed states match an uninterrupted prefill "identical bit for bit". Attention KV in 16-token pages with
              chained hashes and a radix index. Checkpoints are 49-67 MiB each, so only a few hundred fit; retention tiers
              (dead, superseded, speculative, proven, running) and dead slots are lent to the KV pool. 6-37× cheaper per
              token than recompute; median TTFT down 16-89%; up to 1.73× capacity at 80% SLO; up to 4.26× goodput; up to
              1.54× goodput over an approximate method. One A800 80GB, vLLM 0.30.0, 32 GiB cache. Qwen3.5-9B, Falcon-H1-7B
              and 4B/27B/34B. ShareGPT, SWE-agent, LongBench, GSM8K tree search. Baselines vLLM, Marconi, SPC, fixed-1024.
value_to_us   The only hybrid-model paper read that states bitwise exactness, which is our gate (§3.4 commitment 3 and 6). Its
              page size, chained hashes and radix index match our `pages.rs` design closely.
disposition   challenger arm for recurrent-state checkpointing once a recurrent seat exists; adopt the bitwise criterion
repro         code not public; not reproduced by us. One table/abstract mismatch was flagged by the reading tool, unverified.
conflicts     LIT-A-PREFIX-15, LIT-A-PREFIX-25 (approximate methods); LIT-A-PREFIX-22
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-24
aspect        A-PREFIX
title         Sparse Prefix Caching for Hybrid and Recurrent LLM Serving
authors       Mikhail Shirokikh, Sergey Nikolenko
venue         arXiv 2605.05219v1
date          2026-04-17 (v1, read)
links         https://arxiv.org/abs/2605.05219 ; code: none found
evidence      preprint
claims        Stores exact recurrent states at a sparse set of positions and recomputes the suffix from the deepest one.
              Placement of M checkpoints over N blocks is solved exactly by an O(NM) dynamic program over an exponentially
              weighted histogram of observed overlap depths. "It preserves exact outputs." No speedup numbers in the text
              (figures only). Tested on an RTX 2080 Super with one layer group of Qwen-3.5-0.8B; single runs, no error bars.
              Authors state append-only chat gains nothing.
value_to_us   A clean, exact formulation of checkpoint placement as an optimization over a reuse-depth distribution. Small
              scale evidence.
disposition   idea only (placement DP)
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML, complete)
```

```text
id            LIT-A-PREFIX-25
aspect        A-PREFIX, A-KERN
title         PrefixChain: Compact Prefix Caching for Hybrid LLMs
authors       Genglin Wang, Wangsong Yin, Liekang Zeng, Yeerzhati Abudunuer, Haoxuan Xu, Zhenyu Yan, Guoliang Xing
venue         arXiv 2611.40264v1
date          2026-12-01 (v1, read)
links         https://arxiv.org/abs/2611.40264 ; code: none found
evidence      preprint
claims        Recurrent checkpoints are stored like video frames: one full anchor state then up to 15 delta states, each a
              low-rank residual against its decoded predecessor, quantized to INT4 and entropy coded†. Checkpoints shrink
              31.3× to 55.7× "with negligible quality loss"; mean TTFT down up to 5.03× over SGLang, vLLM and Marconi; up to
              12.1× more recovery positions than Marconi. A800 80 GiB; Qwen3.5-9B, Qwen3.8-27B, Kimi-Linear, Kimi K3†.
value_to_us   Delta coding between neighbouring recurrent states is a strong storage idea. As published it is lossy.
disposition   idea only; a lossless delta variant would be our own question
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-23 (exactness)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-26
aspect        A-PREFIX
title         HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads
authors       Zaifeng Pan, Lucas Wang, Xinwei Qiang, Yanbo Zhou, Chang Chen, Zhengding Hu, Yue Guan, Yufei Ding
venue         arXiv 2610.41508v1
date          2026-11-02 (v1, read)
links         https://arxiv.org/abs/2610.41508 ; code: none found
evidence      preprint
claims        KV stays in GPU and CPU memory; historical recurrent checkpoints go to SSD, because a hit reads all matching KV
              but only ONE checkpoint. Checkpoint interval chosen to minimize memory cost plus recompute cost. Eviction score
              H = t + τ · C / M (timestamp plus recompute cost over size); a hit refreshes all earlier checkpoints on the
              matched path; a KV match without its recurrent state does not count as reuse. Up to 5.73× and 5.44× p99 TTFT
              speedup over vLLM-Marconi and SGLang-HiCache; recovers 87.0% and 84.9% of reusable tokens vs unlimited cache†.
              One H100. Qwen3.5-9B. Weka trace (3,784 requests, 125 sessions) and a TraceLab Codex subset (4,791, 68).
value_to_us   Tier assignment by access pattern (KV hot, checkpoints cold) fits our SSD tier, and the score is a published
              cost-aware recency form. Also names agent traces (Weka, TraceLab) other papers reuse.
disposition   baseline (cost-aware recency arm); idea for tier assignment by state type
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-22
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.5 Persistence, offload tiers and storage layout

```text
id            LIT-A-PREFIX-27
aspect        A-PREFIX, A-KERN
title         Tutti: Making SSD-Backed KV Cache Practical for Long-Context LLM Serving
authors       Shi Qiu, Yifan Hu, Xintao Wang, Wenhao Zhu, Jianqin Yan, Hao Chen, Kaiqiang Xu, Kai Chen, Yiming Zhang
              (abstract-page order; the HTML lists a different order)
venue         arXiv 2605.03375v1
date          2026-05-05 (v1, read)
links         https://arxiv.org/abs/2605.03375 ; code: none found
evidence      preprint
claims        A GPU-centric I/O path: pre-allocated NVMe files hold one key and one value object per layer per engine block,
              striped across SSDs; a GPU-resident io_uring-style queue issues peer-to-peer reads straight into GPU memory,
              cutting CPU work from O(layers × blocks) to O(layers); a slack-aware scheduler favours reads during prefill and
              defers writes. TTFT down 78.3% under strict SLO and 2× achievable request rate vs GDS-enabled LMCache; serving
              cost down 27%. Up to 25.9 GB/s retrieval†. Two H100, 4× 7.68 TB NVMe. Llama3-8B, GLM-4-9B-Chat-1M†.
              Bit-identity of restored KV: not stated.
value_to_us   Shows the SSD tier is limited by the CPU-mediated path and the layout, not the device. Our SSD tier restores in
              104 ms (INHERITED); on Apple unified memory there is no GPU-direct storage, so the transferable parts are the
              layer-major layout aligned to engine blocks and read-over-write priority.
disposition   idea only (layout and I/O scheduling); CUDA-tier candidate later
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-28 (reports lower TTFT than Tutti on agent traces); LIT-A-PREFIX-30
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-28
aspect        A-PREFIX
title         A Flat KV Cache Storage Architecture for LLM Serving
authors       Xin Huang, Teng Ma, Zhuoran Li, Yibo Zhao, Zhaoshi Li, Qianchao Zhu, Wei Yang, Chenxi Wang, Tao Xie, Youwei Zhuo
venue         arXiv 2610.38355v2
date          2026-10-29 (v1); 2026-11-19 (v2, read)
links         https://arxiv.org/abs/2610.38355 ; code: none found
evidence      preprint
claims        "FlatCake": DRAM and SSD are PEER media in one 64-bit address space, and a block never migrates after
              placement. Shared prompts and small writes go to DRAM; long agent sessions and large writes go to SSD. Each SSD
              session has a pre-allocated file; turns append layer-major segments; reads coalesce ranges. Reclaim is whole
              session extents with zero writeback. Mean TTFT near the latency knee 1.40×-2.42× better than the fastest
              baseline; 91.6% cache hit rate under load vs 71.1% for all three baselines; up to 2.16× token throughput.
              Baselines Mooncake (host-staged and GDS) and Tutti. Workloads: Claude Code, Qwen Bailian Coder and Mooncake
              conversation traces. 4 of 8 B200, 3 TB DRAM, 8× NVMe RAID 0†. Bit-identity: not stated.
value_to_us   "Place once by type, never migrate, append per session, reclaim by session" is a typed placement policy and
              maps onto DAG node types (shared spans vs session tails). Bears on the SSD tier and on `policy.rs`.
disposition   challenger arm candidate for the persistence tier (flat, typed placement vs demote-on-pressure)
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-27; LIT-A-PREFIX-29 (which promotes and duplicates across tiers)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-29
aspect        A-PREFIX
title         SARIA: Persistence-Aware KV Caching with Coordinated DRAM–SSD Reload for LLM Agents
authors       Hui Li, Qihui Zhou, Xiao Yan, Shumeng Zhang, Zijie Dai, Zequn Gong, Mingcong Song, Guoping Long, Hongjie Si,
              James Cheng
venue         arXiv 2610.31169v1
date          2026-10-23 (v1, read)
links         https://arxiv.org/abs/2610.31169 ; code: none found
evidence      preprint
claims        New blocks land in DRAM; a block is admitted to SSD only when its DRAM-eviction count or reuse count crosses a
              threshold, so short-lived KV never wears the SSD. SSD hits reload GPU-direct and a share is lazily promoted to
              DRAM. One radix tree of 512-token blocks (1,024 for hybrid models)†. SSD writes down 57.1-58.9% vs writing
              everything; mean TTFT down 42.3-79.7% vs DRAM-only. RTX PRO 6000 Blackwell 96 GB, 2× NVMe†. Qwen3-8B,
              Qwen3.5-9B†. TraceLab (350 sessions) and WEKA (170 sessions) agent traces†.
value_to_us   Admission control for persistence: write only what has shown reuse. On a laptop SSD, write volume is a real
              cost. Bears on the SSD tier admission rule.
disposition   baseline (reuse-gated SSD admission) for the persistence tier
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-28
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-30
aspect        A-PREFIX
title         LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference
authors       Yuhan Liu, Yihua Cheng, Jiayi Yao, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang,
              Kuntai Du, Junchen Jiang (abstract-page order)
venue         arXiv 2510.09665v2
date          2025-10-08 (v1); 2025-12-05 (v2, read)
links         https://arxiv.org/abs/2510.09665 ; https://github.com/LMCache/LMCache
evidence      technical report with open-source implementation
claims        A KV layer beside the engine: 256-token chunks gathered from paged GPU memory, layer-wise pipelined transfer,
              tiers across CPU memory, local disk, remote disk, Redis and object stores, async prefetch while requests
              queue, and a controller exposing lookup, move and pin. Up to 15× throughput on multi-round QA. Single node
              (8×H100): 1.9-8.1× smaller TTFT, 2.3-14× throughput vs vLLM†. Eviction policy and on-disk layout not described.
value_to_us   The de facto open offload layer and the baseline the 2026 storage papers beat. Its controller verbs (lookup,
              move, pin) are a reasonable minimum for our store API.
disposition   baseline (T-CUDA tier); API reference
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-27, -28 (both report large gains over it)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-31
aspect        A-PREFIX, A-MLX
title         KVSwap: Disk-aware KV Cache Offloading for Long-Context On-device Inference
authors       Huawei Zhang, Chunwei Xia, Zheng Wang
venue         arXiv 2511.11907v2
date          2025-11-14 (v1); 2025-12-11 (v2, read)
links         https://arxiv.org/abs/2511.11907 ; code: none found
evidence      preprint
claims        On a unified-memory edge device the full KV is written to disk during prefill; a low-rank compressed copy of
              the keys stays in memory to predict which groups of KV entries the next layer will need, and those are
              preloaded while the current layer computes. Lossy: on LLaMA3-8B, relative loss vs full KV is −2.6 (RULER) and
              −0.6 (LongBench) on NVMe. Up to 1.8× (NVMe) and 4.1× (eMMC) throughput at 32K context under the same memory
              budget, and 11.0× less KV memory than an idealized vLLM. Jetson Orin AGX 64 GB.
value_to_us   The only paper read on disk KV for a unified-memory device, which is our T-M1 situation (8 GB). It trades
              exactness for memory, so it is outside the default gate, but overlapping I/O with layer compute is reusable.
disposition   idea only (I/O overlap with compute); opt-in lossy arm at most
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-32
aspect        A-PREFIX
title         Adaptive Multi-Objective Tiered Storage Configuration for KV Cache in LLM Service
authors       Xianzhe Zheng, Zhengheng Wang, Ruiyan Ma, Rui Wang, Xiyu Wang, Rui Chen, Peng Zhang, Sicheng Pan, Zhangheng Huang,
              Chenxin Wu, Yi Zhang, Bo Cai, Kan Liu, Teng Ma, Yin Du, Dong Deng, Sai Wu, Guoyun Zhu, Wei Zhang, Feifei Li
venue         arXiv 2603.08739v1
date          2026-02-25 (v1, read)
links         https://arxiv.org/abs/2603.08739 ; code: none found
evidence      preprint (simulation on production traces)
claims        "Kareto" searches DRAM and disk sizes for a Pareto front and assigns a time-to-live per SUBTREE of the prefix
              tree by return on investment under a budget. Up to 9.3% throughput, or 58.3% lower latency, or 20.2% lower
              cost vs a fixed 1024 GB DRAM configuration. Simulator; Qwen3-480B via SGLang; chatbot, API and agent traces.
value_to_us   TTL per subtree is a structural policy over the prefix tree. Evidence is simulated.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-33
aspect        A-PREFIX
title         Fast State Restoration in LLM Serving with HCache
authors       Shiwei Gao, Youmin Chen, Jiwu Shu
venue         arXiv 2410.05004v1; EuroSys 2025 (per arXiv comments)
date          2024-10-07 (v1, read)
links         https://arxiv.org/abs/2410.05004 ; code: none found
evidence      peer reviewed
claims        Store each layer's input hidden state instead of K and V ("half the size of the KV cache") and rebuild K and V
              with one projection per layer, overlapping I/O for one layer with compute for the previous†. TTFT up to 1.93×
              lower than KV offload with 1.92-2.40× less storage, and up to 5.73× lower than token recompute. 4×A100-40G†.
value_to_us   A third point between "store KV" and "recompute": half the bytes, and restoration is a deterministic projection,
              so in principle it can be gated bitwise against the reference path. Bears on the SSD tier format.
disposition   challenger arm candidate for the SSD format (hidden-state store vs KV store), exactness to be gated
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-34
aspect        A-PREFIX, A-KERN
title         KV Cache Transform Coding for Compact Storage in LLM Inference
authors       Konrad Staniszewski, Adrian Łańcucki
venue         arXiv 2511.01815v2 (reported elsewhere as ICLR 2026; not verified by us)
date          2025-11-03 (v1); 2026-03-11 (v2, read)
links         https://arxiv.org/abs/2511.01815 ; code: none found
evidence      preprint
claims        "kvtc": a per-model PCA basis from a one-off calibration (about 10 minutes on an H100 for a 12B model†),
              dynamic-programming bit allocation, quantization, then DEFLATE on GPU. Compression is "only for storage or
              transfer"†; a recent window and sink tokens stay uncompressed†. Up to 20× compression "while maintaining
              reasoning and long-context accuracy", 40× or more in specific cases. Lossy.
value_to_us   The strongest storage codec read. Lossy, so opt-in behind a preregistered tolerance (§3.4 commitment 3).
disposition   idea only for now; candidate lossy arm for the cold tier
repro         code not found; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-35
aspect        A-PREFIX
title         KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction
authors       Jang-Hyun Kim, Jinuk Kim, Sangwoo Kwon, Jae W. Lee, Sangdoo Yun, Hyun Oh Song
venue         arXiv 2505.23416v2; NeurIPS 2025 Oral (per arXiv comments)
date          2025-05-29 (v1); 2025-09-30 (v2, read)
links         https://arxiv.org/abs/2505.23416 ; https://github.com/snu-mllab/KVzip
evidence      peer reviewed
claims        Scores each KV pair by the attention it receives when the model is asked to repeat the context, then evicts the
              low scorers once, so the compressed cache serves any later query. KV size down 3-4× and decoding latency about
              2×, on contexts up to 170K tokens, where query-aware baselines degrade under multiple queries. One A100 80GB.
              Qwen2.5-7B-1M, LLaMA3.1-8B, Gemma3-12B. No theoretical guarantee on information loss.
value_to_us   A query-agnostic importance signal for a cached span: usable as a utility score even if no KV is dropped. Lossy
              as an eviction method.
disposition   idea only
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-36
aspect        A-PREFIX
title         Where Should the KV Cache Live? Placement Policies Across GPU, CPU, and SSD for Long-Lived Sessions
authors       Srikanta Datta Tumkur, Jay Iyer, Mehar Simhadri, Sai Pavan Kumar, Sai Kapil Kumar, Ramesh Nampelly
venue         arXiv 2609.16215v1
date          2026-09-14 (v1, read)
links         https://arxiv.org/abs/2609.16215 ; code: none found
evidence      preprint (simulation only, synthetic workloads)
claims        A discrete-event simulator over three tiers. Tiering supports 73.02× more concurrent sessions per GPU; recency
              produces 2.30× less migration traffic than reuse frequency for chat. States that a single session collapses
              all eviction policies to identical results.
value_to_us   None as evidence (synthetic generators, assumed prices). Its single-session remark agrees with our inherited
              session-crossover finding.
disposition   reject as evidence
repro         code not public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.6 Cache-aware routing and cross-node KV

```text
id            LIT-A-PREFIX-37
aspect        A-PREFIX, A-SCHED
title         Preble: Efficient Distributed Prompt Scheduling for LLM Serving
authors       Vikranth Srivatsa, Zijian He, Reyna Abhyankar, Dongming Li, Yiying Zhang
venue         arXiv 2407.00023v2
date          2024-05-08 (v1, per the abstract page); 2024-10-03 (v2, read)
links         https://arxiv.org/abs/2407.00023 ; https://github.com/WukLab/preble
evidence      preprint
claims        A global scheduler keeps radix trees of prefixes per GPU. Rule "E2": exploit the GPU with the longest cached
              prefix when matched tokens exceed remaining tokens, otherwise explore the GPU with the lowest cost
              (load + eviction + new prefill). Per-GPU queues ordered by cached-token share. 1.5× to 14.5× better average
              latency and 2× to 10× better p99 than SGLang and vLLM behind round-robin. Runs on top of vLLM or SGLang.
value_to_us   The reference cache-aware routing rule. Our first tiers are single node, so this matters for T-CUDA multi-GPU
              and for any multi-process Ares deployment.
disposition   baseline (routing), deferred to the multi-node phase
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-38
aspect        A-PREFIX, A-SCHED
title         From Inference Engine to Inference Control Plane: Connecting vLLM, llm-d, and the Evolution of Efficient
              Distributed LLM Serving
authors       Twinkll Sisodia
venue         arXiv 2609.23130v1
date          2026-09-19 (v1, read)
links         https://arxiv.org/abs/2609.23130 ; code: none
evidence      preprint (synthesis; "The contribution is synthesis rather than a new benchmark")
claims        Collects project-reported numbers and says they are "not a common benchmark and must not be averaged": llm-d
              prefix-aware routing about 3× output throughput and 2× faster TTFT vs round-robin (Llama 3.1 70B, four AMD
              MI300X); vLLM with Mooncake on 12 GB200s raising cache hit from 1.7% to 92.2% with 3.8× throughput. Proposes a
              transfer-vs-recompute rule: move a cached prefix from node i to j only when
              T_transfer + T_queue(j) < min(T_queue(i), T_recompute(j)). The tool flagged an internal inconsistency in its
              PagedAttention figure.
value_to_us   A map of the shipping distributed stack and a compact transfer-or-recompute inequality. Secondary source.
disposition   idea only; pointer list for the primary-source pass on llm-d, Dynamo and Mooncake
repro         not applicable
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-42
aspect        A-PREFIX
title         An Internet for the KV Cache: Rethinking Classical Infrastructure Boundaries in the LLM Inference Age
authors       Siddhant Ray, Nick Feamster, Junchen Jiang
venue         arXiv 2608.01526v1
date          2026-08-02 (v1, read)
links         https://arxiv.org/abs/2608.01526 ; code: none
evidence      preprint (vision paper with an analytic cost model, no experiments)
claims        Store-vs-recompute is a cost ratio over storage price, transfer price, reuse count and prefill cost, and the
              answer flips with the reuse horizon. Example: a 1 GB KV over 10 Gbps takes about 0.8 s and about $0.09, vs
              about 15 s and $0.47 to recompute on an 8×B200 cluster. Notes a model generation change that cut KV for
              100,000 tokens from 9 GB to 1 GB.
value_to_us   The cost model is a clean statement of C(recompute) vs C(store + load), which is the second factor of our
              block value. No evidence beyond arithmetic.
disposition   idea only
repro         not applicable
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

### A-PREFIX.7 Security of shared KV caches

```text
id            LIT-A-PREFIX-39
aspect        A-PREFIX
title         The Early Bird Catches the Leak: Unveiling Timing Side Channels in LLM Serving Systems
authors       Linke Song, Zixuan Pang, Wenhao Wang, Zihao Wang, XiaoFeng Wang, Hongbo Chen, Wei Song, Yier Jin, Dan Meng, Rui Hou
venue         arXiv 2409.20002v5
date          2024-09-30 (v1); 2025-10-21 (v5, read)
links         https://arxiv.org/abs/2409.20002 ; https://github.com/Maxppddcsz/llm-sidechannel
evidence      preprint
claims        Time to first token reveals whether a request hit a prefix cache shared across users, which allows token-by-token
              recovery of another user's system prompt. Hit/miss detection accuracy 99% (false positive rate 0.003); 112.72
              queries per recovered token; 89.0% average recovery accuracy. Tested on SGLang and vLLM locally; a black-box
              survey of 11 providers found 7 with KV sharing†. Mitigation: share only in blocks of at least k tokens;
              recovery falls from 91.5% (k=1) to 49.0% (k=4) in an oracle simulation.
value_to_us   Any multi-user deployment of our engine needs a sharing boundary in the cache key. Local single-user use is not
              exposed.
disposition   adopt as a threat-model requirement (owner or tenant scope in the chain hash)
repro         code public; not reproduced by us
conflicts     none identified
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-40
aspect        A-PREFIX
title         Mirage: Provable Defense Against LLM KV Cache Timing Side Channels with Topology-Aware Isolation
authors       Xiaobei Yan, Tianwei Zhang
venue         arXiv 2611.10756v1
date          2026-11-10 (v1, read)
links         https://arxiv.org/abs/2611.10756 ; code: none found
evidence      preprint
claims        Keeps cross-tenant sharing but meters it: a "Privacy Odometer" counts novel continuation branches probed under
              each prefix, and above a threshold the gateway pads streamed output to a constant target latency while the GPU
              keeps the cache benefit. Attack success driven to near the random-guessing floor on a 500-sample corpus across
              three models; up to 1.6× higher throughput than isolation-style defences. Built on SGLang. Hardware not found.
value_to_us   Uses the radix tree's branch topology as the security signal. Relevant only if cross-tenant sharing is wanted.
disposition   idea only
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-41 (selective isolation instead of padding)
read_by       Claude cloud session, 2026-12-12 (abs + HTML)
```

```text
id            LIT-A-PREFIX-41
aspect        A-PREFIX
title         CacheSolidarity: Preventing Prefix Caching Side Channels in Multi-tenant LLM Serving Systems
authors       Panagiotis Georgios Pennas, Konstantinos Papaioannou, Marco Guarnieri, Thaleia Dimitra Doudali
venue         arXiv 2603.10726v3; DOI 10.1145/3801927.3858638 on the abstract page (venue name not read)
date          2026-03-12 (v1); 2026-10-30 (v3 abstract; body read at v1)
links         https://arxiv.org/abs/2603.10726 ; code: "will be open-sourced"
evidence      preprint with DOI
claims        Each cached entry carries an owner id and an attack flag. A non-owner hit on another user's entry flags it, and
              flagged prefixes are recomputed for non-owners; isolation activates only when hit and miss latency
              distributions are separable†. Up to 70% higher cache reuse and 30% lower latency than full per-user isolation.
              vLLM 0.8.5 on one A100 40 GB†; 0.007 ms per request and 32 bytes per entry overhead†.
value_to_us   Owner id per cached block is cheap metadata that a typed DAG node already has room for.
disposition   idea only (owner id on nodes); baseline if multi-tenant sharing is ever preregistered
repro         code not public; not reproduced by us
conflicts     LIT-A-PREFIX-40
read_by       Claude cloud session, 2026-12-12 (abs v3 + HTML v1)
```

### A-PREFIX.8 Shipping baselines (as documented)

```text
id            LIT-A-PREFIX-43
aspect        A-PREFIX
title         vLLM design documentation: Automatic Prefix Caching
authors       vLLM project
venue         project documentation, "latest developer preview" page (no version number shown; text refers to v0.11 and V1)
date          page footer 2026-06-23†; read 2026-12-12
links         https://docs.vllm.ai/en/latest/design/prefix_caching/
evidence      code only (documentation of a shipping implementation)
claims        Only FULL blocks are cached. A block's hash covers the parent block's hash, the block's token ids, and extra
              keys: LoRA ids, multimodal input hashes, and a cache salt "to isolate caches in multi-tenant environments". The
              default hash is SHA-256 as of v0.11 (over a pickle serialization; a CBOR variant exists). Blocks live in a
              preallocated pool with a doubly linked free queue and a hash-to-block map; eviction is LRU from the head of the
              free queue, and a request's blocks are freed in reverse so its last block is evicted first†.
value_to_us   The same construction as our exact-prefix paged KV with SHA-256 chain hashes (INHERITED), which places the
              source design at the shipping baseline rather than ahead of it. The extra-key list is a checklist for what must
              enter our chain hash (adapter id, modality hashes, tenant scope). Pickle inside the hash path is something our
              model boundary forbids.
disposition   baseline (shipping exact-prefix cache); adopt the extra-key checklist
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-01 (tail-first block eviction here vs head-first there)
read_by       Claude cloud session, 2026-12-12 (docs page)
```

```text
id            LIT-A-PREFIX-44
aspect        A-PREFIX, A-SCHED
title         SGLang: Efficient Execution of Structured Language Model Programs
authors       Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis,
              Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng
venue         arXiv 2312.07104v2
date          2023-12-12 (v1); 2024-06-06 (v2, read; RadixAttention sections only)
links         https://arxiv.org/abs/2312.07104 ; https://github.com/sgl-project/sglang
evidence      preprint with shipping implementation
claims        RadixAttention: a radix tree maps token sequences to KV tensors; it "evicts the least recently used leaf first";
              nodes carry reference counts; cache and running requests share one memory pool. Cache-aware scheduling orders
              the queue by matched prefix length and is proved offline-optimal in DFS order when the cache holds the longest
              request; the paper notes it "can lead to starvation". Throughput up to 6.4× and latency up to 3.7× lower,
              attributed to KV reuse, parallelism and constrained decoding together. Cache hit rates 50%-99%†.
value_to_us   The leaf-first LRU radix cache is our H0 control in PR-MEM-1 and the baseline in most 2025-2026 papers.
disposition   baseline (H0)
repro         code public; not reproduced by us
conflicts     LIT-A-PREFIX-01
read_by       Claude cloud session, 2026-12-12 (abs + HTML, partial)
```

### A-PREFIX.9 Gaps this pass leaves open

- No primary-source read of llama.cpp slot persistence, mlx-lm prompt caches, SGLang HiCache, NVIDIA Dynamo, llm-d or Mooncake. The Apple Silicon engines are the PR-INF-1 roster, so this is the first follow-up.
- No paper read measures prefix caching on Apple unified memory, and none of the storage papers states bitwise equality of restored KV. Both are places where we would have to produce the evidence ourselves.
- Agent traces named by several papers (Claude Code traces, TraceLab, WEKA, the Alibaba Bailian sample, Mooncake) were not downloaded or inspected. Only the Alibaba sample and Mooncake are stated to be public in what was read.
- Every † number needs a PDF check before it is quoted in a preregistration.
