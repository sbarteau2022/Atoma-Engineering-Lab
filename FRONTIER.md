# FRONTIER.md

Frontier literature document for the One Mind system (ONE_MIND.md §4.7). One file, grouped by aspect id (§4.0.1). It holds summaries of other people's work and nothing else. Every claim below is **EXTERNAL**: reported by others, never a result of this system, never cited in ONE_MIND.md §9. Decisions drawn from it are made in ONE_MIND.md §4.6 and §6, not here.

Each aspect section is written by its own deepdive session. Sections are independent; a session edits only its own section.

---

## A-ATTN — Attention kernels for prefill and decode

Scope (ONE_MIND.md §4.0.1): paged attention, flash-style tiling, split-KV decode, sliding and hybrid attention, linear and gated-delta recurrences. By instruction for this deepdive the scope also takes in sparse attention at decode time and KV quantization as the attention kernel sees it. Source components this bears on: engine `native/rt` attention and S1 paged decode (Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`).

### A-ATTN.0 Search record (intake stage I5)

| Field | Value |
|---|---|
| Read by | Claude (cloud session), 2026-12-12 |
| Date window | First posted 2025-01 to 2026-12. Three older works are kept because current papers still measure against them: Gated Delta Networks (2024-12), vAttention memory management (2024-05, ASPLOS 2025), and the vendor formats behind them. |
| Sources searched | arXiv (through web search), conference listings (MLSys, ICLR, NeurIPS, ACL, ASPLOS, SIGMOD), vllm.ai and lmsys.org blogs, NVIDIA developer and research blogs, TensorRT-LLM documentation, Hugging Face blog, PyPI, one company engineering blog |
| Query terms | FlashInfer attention engine; FlashAttention-4; paged attention decode kernel block table split-K flash decoding; vllm-metal paged varlen Metal kernel; MLX scaled_dot_product_attention sdpa_vector; KV cache quantization low-bit keys values decode kernel; NVFP4 KV cache; TurboQuant; sparse attention decoding training-free top-k page selection; verified sparse attention; Native Sparse Attention; DeepSeek sparse attention lightning indexer; Gated Delta Networks; Kimi Linear; Qwen3-Next gated DeltaNet serving kernel; linear attention inference serving chunked prefill; Log-Linear Attention; RWKV-7; Jet-Nemotron; Gemma 3 local global sliding window |
| How each source was read | The session's network policy blocks arxiv.org, so every page was read through a fetch service. For long pages that service returns roughly the first 40k characters verbatim and a machine summary of the rest. Each block's `read_by` line says how much was read verbatim. Numbers that came only from such a summary were left out, or are marked as coming from a summary, and must be checked against the PDF before they are used in any decision. |
| Dates | Where a page did not show its submission date, `date` says so and gives only what the arXiv id implies. Those are to be confirmed, not assumed. |
| Not reproduced | Nothing in this section has been reproduced by us. `repro` says so in every block. |
| Overlap with other aspects | Tile shape, matrix hardware and number formats belong to A-KERN (which also records FlashAttention-4 and low-bit K/V kernels from the kernel side). Storage tiers, offload and prefix sharing belong to A-PREFIX. Speculative verification belongs to A-SPEC. Batch invariance belongs to A-DET. A source appears here when its content changes what the attention kernel reads, computes or exposes. |

### A-ATTN.1 What the source repo already established (INHERITED, for comparison only)

These are the engine's own findings at `e2ef7dc524`. They are listed so each summary's `value_to_us` can be read against them. They are not results of the unified system.

| Id | Inherited finding | Where |
|---|---|---|
| S-1 | S1 paged decode: MLX's own vector decode kernels (`sdpa_vector`, and the 2-pass split-K pair) ported as custom Metal kernels with one change, the address of key token i goes through a block table over pages of 16 tokens. Output is bitwise equal to `mx::fast::scaled_dot_product_attention` (U-BIT 276/276, E-ID on 12 prompts). It is the engine default. | `docs/RT_S1_PAGED_DECODE_DESIGN.md` |
| S-2 | Before S1, the engine gathered and concatenated pages every step. That copy cost 2.20x, 2.69x and 2.27x resident SDPA at 8k, 32k and 128k. Removing it gave 1.42x at 8k and 3.00x at 32k per decode step (H-S1b PASS). | same; `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-3 | The S1 kernel itself is still slower than resident SDPA: ratio 2.22 at 32k (1057 µs against 476 µs). The hypothesis that it would be within 1.10x was falsified. A proposed follow-up (hoisted 32-bit addressing, table prefetch, precompiled kernels) targets 1.10x, which needs about 128 GB/s effective against the 141 GB/s resident SDPA reaches. | `evidence/rt-s1-opt/DESIGN.md` |
| S-4 | Decode attention is bound by memory bandwidth: 67.1 MB of K and V are read per step per layer at 32k (Hkv 2, D 256, bf16). | same |
| S-5 | Metal 4.1 int4+E8M0 two-stage Split-KV: parity 10/10, speed hypothesis falsified. Slower than bf16 SDPA at 8k and 32k, 5% faster at 128k. It reads 3.8x fewer bytes at about a fifth of the bandwidth. No quantize-on-write kernel exists. Kept as a gated ablation. | `evidence/rt-m4-splitkv-throughput/RESULT-20261129T212719Z.md` |
| S-6 | S1 covers 1 to 8 query rows where MLX uses its vector kernels. An opt-in extension (S1V) covers 5 to 16 rows for speculative verify, with identical greedy tokens but not bitwise equality. Prefill chunks, sliding windows, masks and multi-sequence varlen are out of scope and use the gather path. | `docs/RT_S1_PAGED_DECODE_DESIGN.md` §3, §7 |
| S-7 | Discovery recognises four block kinds: full attention, sliding attention, gated delta (`linear_attention`) and Mamba2, and sizes their state. Sparse-indexer attention and other recurrent families are not recognised. | `src/rt/discover.rs` |
| S-8 | Test machine for S-2 to S-5 was an Apple M5 Pro (`applegpu_g17s`), MLX 0.32.5 vendored. | evidence headers |

### A-ATTN.2 State of the frontier in one table

Required by I5: the current best published method and the best shipping implementation, as far as this search found.

| Question | Answer from the sources below | LIT ids |
|---|---|---|
| Best shipping implementation, CUDA | FlashInfer: block-sparse KV format, JIT-specialised kernels, a per-step load-balanced plan. Every 2026 decode-kernel paper measures against it. | 01 |
| Best shipping implementation, Apple Silicon | vllm-metal's paged varlen Metal kernel for batched serving. For single-sequence decode, MLX's own `sdpa_vector` kernels, which the engine's S1 already reproduces bitwise over pages. | 10, 11 |
| Best published method, exact paged decode | No published kernel beats a tuned contiguous kernel in isolation by paging better. Gains come from three places: scheduling mixed-length batches, reading shared prefix pages once per step for all sequences that share them, and removing the block table by remapping memory. | 05, 06, 07 |
| Best published method that reduces bytes read and stays exact | Lossless exponent coding of BF16 K/V with in-register decode, 1.02x to 1.25x on an M4 with 26% less KV memory. The only compressed-KV decode found whose stored values are bit-identical. | 08 |
| Best published method, low-bit K/V | Disputed. One group reports 2.81x decode throughput at 4 bits by reading trellis codes directly; two others, one with native FP8xFP4 hardware, report that 4-bit K/V is slower per step and wins only on capacity. On Apple GPUs both independent int4 builds lose to resident full precision on speed. | 09, 12, 13, 14, 15 |
| Best published method, sparse decode without training | Page-level selection by estimated attention mass, with a kernel that falls back to dense at full coverage: 2.2x to 2.5x at 128k with no measured loss on RULER at 99% coverage, and up to 2.7x with a loss of up to two points at 98%. Verification of the mass actually covered is a separate, cheap addition. | 21, 23 |
| Best published method, gated-delta decode | Keep a short paged buffer of recent keys and values beside the state and fold it in batches; commit only accepted drafts under speculation. | 33, 34 |
| Best shipping implementation, gated-delta on Apple Silicon | Hand-written Metal kernels in Prysm's Alloy: register-resident serial decode, chunked prefill. | 35 |
| Shape of served models | Hybrids are now the norm at the small end: 5 of 6 layers sliding (Gemma 3), 3 of 4 layers gated delta (Kimi Linear, Qwen3-Next and Qwen3.5 families). Very large models add a trained sparse indexer. | 28, 32, 36 |

### A-ATTN.3 Summaries

#### Paged, flash-style and split-KV kernels (exact attention)

```text
id            LIT-A-ATTN-01
aspect        A-ATTN, A-SCHED, A-PREFIX
title         FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving
authors       Zihao Ye, Lequn Chen, Ruihang Lai, Wuwei Lin, Yineng Zhang, Stephanie Wang, Tianqi Chen, Baris Kasikci, Vinod Grover, Arvind Krishnamurthy, Luis Ceze
venue         arXiv 2501.01005v2; Proceedings of the 8th MLSys Conference, 2025
date          2025-01-02 first posted; v2 of 2025-04-21 read
links         https://arxiv.org/abs/2501.01005 ; https://github.com/flashinfer-ai/flashinfer (commit unknown)
evidence      peer reviewed
claims        KV cache held in a block-sparse format with adjustable block size, so paged, contiguous and shared-prefix layouts are one data structure (a shared prefix gets its own matrix with a larger block). Attention is a JIT-compiled template (FlashAttention-2/3 style tiles) specialised per variant. A load-balanced scheduler, planned on the CPU once per step and reused across layers, splits work by KV length and stays compatible with CUDA Graphs. Abstract: "29-69% inter-token-latency reduction compared to compiler backends", "28-30% latency reduction for long-context inference", "13-17% speedup for LLM serving with parallel generation". Measured on A100 and H100 with Llama 3.1 8B and 70B.
value_to_us   The reference shipping kernel library on CUDA and the baseline every 2026 decode-kernel paper measures against (05, 06, 21). Two ideas transfer to our Metal path. First, block size as a parameter of the format rather than of the kernel, where our S1 kernel templates on page tokens P. Second, a per-step plan computed on the CPU and reused by every layer, which is what our control plane in Rust is for. It also closes the varlen gap named in the S1 design: one grid over sequences of different N is a scheduling problem, not a kernel problem.
disposition   baseline (T-CUDA attention kernel); adopt the plan-once-per-step structure as a design input for I3
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-05 reports up to 1.40x over FlashInfer 0.2.5 on mixed-length batches and parity or loss at batch 1; LIT-A-ATTN-07 reports up to 1.23x over FlashInfer paged
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first part of the v2 HTML; benchmark context from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-02
aspect        A-ATTN, A-KERN
title         FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling
authors       Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao
venue         arXiv 2603.05451v1; listed as an MLSys 2026 oral on mlsys.org
date          2026-03-05 (v1 read)
links         https://arxiv.org/abs/2603.05451 ; https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute
evidence      peer reviewed (per the MLSys 2026 listing; the arXiv version was read)
claims        Blackwell tensor cores doubled matmul throughput while exponential units and memory did not, so softmax becomes the bottleneck. Remedy: warp-specialised pipelines that overlap matmul, softmax and memory traffic on two ping-pong query tiles, score tiles kept in tensor memory, part of each row's exponentials computed by a polynomial on FMA units, and the online-softmax rescale skipped unless the running max moves. Written in CuTe-DSL. Abstract: "up to 1.3x speedup over cuDNN 9.13 and 2.7x over Triton on B200 GPUs with BF16, reaching up to 1613 TFLOPs/s (71% utilization)"; compile times "20-30x faster" than C++ templates.
value_to_us   Prefill and training kernel, not decode. Two points carry. The general lesson is that the bottleneck in attention moves when one hardware unit scales and the others do not; on Apple GPUs the scarce unit for decode is memory bandwidth, and for prefill we have not measured which it is. The polynomial exponential is not bitwise equal to the hardware exponential, so it cannot enter our exact path; MLX's `fast::exp` already fixes our arithmetic.
disposition   baseline (T-CUDA prefill); idea only for Metal
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first part of the HTML; kernel internals from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-03
aspect        A-ATTN, A-KERN
title         Hardware-Aware FP4 FlashAttention-4
authors       Robert Hu
venue         arXiv 2609.04105v1; labelled "Graphcore Research Technical Report"
date          2026-09-03 (v1 read)
links         https://arxiv.org/abs/2609.04105 ; code github.com/MrHuff/fp4-fa4 (URL from an automated summary of the appendix, unverified)
evidence      technical report
claims        Whole attention forward in 4-bit floating point on Blackwell: Q and K in NVFP4 (16-element scale blocks), P and V in MXFP4 (32-element blocks with E8M0 scale), probabilities mapped straight to E2M1 codes. "Up to 2.13x the bfloat16 (BF16) forward throughput on an NVIDIA GB200". Fidelity is poor by the paper's own table: mean cosine to BF16 0.944 (fast) and 0.952 (accurate), relative L2 about 0.33. In training, "every tested MXFP4 probability/value training trajectory diverges".
value_to_us   The engine's M4 path stores K/V as int4 with an E8M0 scale, the same scale family as MXFP4. This report is evidence that with native FP4 matmul hardware the format doubles throughput, and that MXFP4 on P and V is fragile. Apple GPUs have no FP4 matmul unit, so the throughput half does not transfer; the fragility half does.
disposition   idea only; reject for Metal (no hardware support, large error)
repro         not reproduced by us
conflicts     LIT-A-ATTN-15 also finds MXFP4 worse than NVFP4 (77.8% vs 81.9% MMLU on Llama 3.3 70B)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: PDF body verbatim in part; downstream numbers from an automated summary are left out.
```

```text
id            LIT-A-ATTN-04
aspect        A-ATTN
title         Ragged Paged Attention: A High-Performance and Flexible LLM Inference Kernel for TPU
authors       Jevin Jiang, Ying Chen, Blake Hechtman, Fenghui Zhang, Yarong Mu
venue         arXiv 2604.15464v1
date          2026-04-16 (v1 read)
links         https://arxiv.org/abs/2604.15464 ; https://github.com/vllm-project/tpu-inference/blob/main/tpu_inference/kernels/ragged_paged_attention/v3/kernel.py
evidence      preprint (Google; the kernel ships in vLLM's TPU backend)
claims        One kernel family for ragged batches over paged KV, with separate specialisations dispatched for decode, prefill and mixed batches. The KV-cache write is fused into the attention pipeline. K and V are interleaved in one tensor and query heads sharing a KV head are grouped. "Up to 86% memory bandwidth utilization (MBU) in decode and 73% model FLOPs utilization (MFU) in prefill" for Llama 3 8B on TPU7x. No speedup against another kernel is reported in the part read.
value_to_us   Gives the right yardstick for decode: memory bandwidth utilisation. Our own receipts are already in that form (INHERITED: resident SDPA reaches about 141 GB/s on the test GPU, S1 paged decode reaches about 45% of that at 32k, single-stream decode about 71% of roofline). 86% is a published number to aim the S1-opt gate at. Interleaving K and V in one page and fusing the write are both applicable to our page layout, which today stores K and V as two planes of one page.
disposition   idea only (metric and layout); baseline number for decode bandwidth utilisation
repro         code public; not reproduced by us (TPU only)
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first part of the HTML verbatim; layout details from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-05
aspect        A-ATTN, A-SCHED
title         PersistentKV: Page-Aware Decode Scheduling for Long-Context LLM Serving on Commodity GPUs
authors       Muhammad Ahmed
venue         arXiv 2606.26666 (id from the URL; version unknown)
date          first posted unknown (id implies June 2026); read 2026-12-12
links         https://arxiv.org/abs/2606.26666 ; code: not found
evidence      preprint, single author
claims        Block-table GQA decode read straight from pages laid out as [physical_page, H_kv, page_size, d], with no repacking. One thread block per (request, KV head, sequence split) serves all query heads of that KV head and emits a partial online-softmax state; a merge kernel combines them. A compact work queue emits one task per non-empty split so a mixed-length batch is two launches per step instead of sixteen. A calibrated roofline policy chooses per step between this kernel and FlashInfer. RTX 3060, page size 16, FP16, against FlashInfer 0.2.5: 1.403x on a bucketed batch-1 trace, 1.04x to 1.08x at batch 8, parity at batch 4. In isolation at batch 1 FlashInfer is faster (0.4404 ms vs 0.4597 ms at 32K). Outputs match FlashInfer within FP16 tolerance, not bitwise. The paper says it does not show "universally faster" results.
value_to_us   The same problem, page size and structure as the engine's S1 kernel: split the key range, partial softmax state per split, then reduce, over pages of 16 tokens addressed by a block table. Its honest negative is the useful part: on a commodity GPU a paged split-K kernel does not beat a tuned contiguous one in isolation, and the gain comes from scheduling mixed lengths. That is the same shape as our S1 receipts (large step gain from removing the gather copy, kernel itself still 2.2x off resident SDPA).
disposition   idea only (work-queue for varlen; per-step kernel selection by a calibrated cost model)
repro         code not found; synthetic traces; not reproduced by us
conflicts     LIT-A-ATTN-01 (reports gains over FlashInfer only for mixed-length batches)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: PDF verbatim.
```

```text
id            LIT-A-ATTN-06
aspect        A-ATTN, A-PREFIX, B-DAG
title         CoDec: Prefix-Shared Decoding Kernel for LLMs (earlier arXiv title: Flashforge)
authors       Zhibin Wang, Rui Ning, Chao Fang, Zhonghui Zhang, Xi Lin, Shaobo Ma, Mo Zhou, Xue Li, Zhongfeng Wang, Chengying Huan, Rong Gu, Kun Yang, Guihai Chen, Sheng Zhong, Chen Tian
venue         arXiv 2505.17694v2; Proc. ACM Manag. Data 4(3) (SIGMOD), Article 151, June 2026, DOI 10.1145/3802028
date          first posted May 2025 (per the id); v2 of 2026-03-28 read
links         https://arxiv.org/abs/2505.17694 ; https://github.com/wzbxpy/codec (commit unknown)
evidence      peer reviewed
claims        The KV cache is a forest of prefix-tree nodes in the usual paged layout. In a decode step, all queries that share a node are gathered so that node's K/V is read from memory once and reused for every query, instead of once per request. A partial-attention kernel runs per node and a parallel tree reduction merges each query's partials by their max and sum statistics. Abstract: "average 1.9x speedup and 120.9x memory access reduction compared to the state-of-the-art FlashDecoding kernel" and "3.8x end-to-end time per output token compared to the vLLM". A100 40 GB.
value_to_us   The clearest published case that the structure of shared context should reach into the decode kernel, not stop at the cache. ONE_MIND 3.5 makes a typed DAG the authority for byte reuse; this paper shows the matching kernel: iterate over DAG nodes, read each shared node once per step for every sequence that descends from it, then reduce per query. Decode is bandwidth bound, so reads saved are time saved. This is the natural kernel for a context-relational DAG and it is exact in formulation (partial softmax merge).
disposition   challenger arm candidate: node-major decode over shared pages against per-sequence S1, for batches with shared prefixes. Belongs jointly to A-PREFIX and B-DAG.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v2 PDF, first part verbatim; hardware table from an automated summary. The search result listed this id under a different title ("Ultra-Efficient Prefix-Aware Attention for LLM Decoding"); the title above is the one on the page.
```

```text
id            LIT-A-ATTN-07
aspect        A-ATTN, A-PREFIX
title         vAttention: Dynamic Memory Management for Serving LLMs without PagedAttention
authors       Ramya Prabhu, Ajay Nayak, Jayashree Mohan, Ramchandran Ramjee, Ashish Panwar
venue         arXiv 2405.04437v3; ASPLOS '25
date          first posted May 2024 (per the id); v3 read
links         https://arxiv.org/abs/2405.04437 ; https://github.com/microsoft/vattention (URL from an automated summary, unverified)
evidence      peer reviewed
claims        Keep each request's KV virtually contiguous and let the operating system page it: reserve a large virtual buffer per layer, map physical page groups on demand before each step. Unmodified contiguous kernels then run with no block table. "Up to 1.23x" throughput against paged FlashAttention-2 and FlashInfer kernels and "up to 1.99x" decode throughput against vLLM.
value_to_us   The counter-position to our design: the cost S1 pays is address indirection in the inner loop, and this removes the indirection instead of optimising it. On Apple Silicon the GPU shares unified memory and Metal buffers can wrap page-aligned virtual memory without a copy, so a virtually contiguous K/V with engine-owned mapping is plausible. It would let the engine call the resident SDPA kernel (the B0 arm, about 141 GB/s) directly. It conflicts with one thing we need: DAG-authorised sharing of pages between sequences, which a block table expresses and a private contiguous range does not, unless the same physical pages are mapped into several ranges.
disposition   challenger arm candidate for S1: virtually contiguous K/V by page remapping against paged addressing, same bitwise gate. Feasibility on Metal is OPEN and must be checked in A-KERN first.
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-01 and 05 (keep the block table and optimise scheduling)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v3 HTML, first part verbatim. Not the same work as LIT-A-ATTN-22, which shares the name.
```

#### Attention kernels on Apple Silicon

```text
id            LIT-A-ATTN-08
aspect        A-ATTN, A-KERN, A-PREFIX
title         GAAC: Lossless KV Compression for Bandwidth-Efficient LLM Inference on Personal Devices
authors       Yipin Guo, Arun M George, Siddharth Joshi (University of Notre Dame)
venue         arXiv 2610.38210 (id from the URL; version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.38210 ; https://github.com/Intelligent-Microsystems-Lab/GAAC (commit unknown)
evidence      preprint
claims        Lossless codec for BF16 K/V. Exponents are stored as short offsets from calibrated per-channel base windows; elements are grouped by 8 in the order attention reads them, each group carries a 2-bit mode tag (3-bit offsets, 4-bit offsets, or raw exponents); sign and mantissa are stored unchanged. Decoding is integer addition. A fused decode kernel rebuilds BF16 tiles in registers and never materialises the decompressed cache. Blocks are compressed once when full and live in one of two fixed-size storage classes tracked by a block table. The codec preserves "KV values bit-for-bit". Compression 1.405x on Qwen3 models (KV memory down about 26%). Decode attention at batch 1, 64K, against FlashAttention-2 on BF16 KV on an NVIDIA DGX Spark: 1.19x to 1.27x, because KV loading time falls from 1117.8 to 823.5 microseconds while compute rises from 241.5 to 290.7. On an Apple M4 (10-core GPU, 16 GB) a Metal kernel against a BF16 kernel of the same structure: 1.02x to 1.25x over ten configurations, 1.10x at 64K for one sequence. End-to-end decode step 1.04x to 1.15x. Calibration offline on WikiText-2; keys drift out of the calibrated window at long context unless calibrated at that length.
value_to_us   The only compressed-KV decode path found that is compatible with ONE_MIND 3.4 item 3 (exactness gated bitwise): the stored values are identical, so a kernel that keeps the arithmetic order of S1 would produce identical outputs. It attacks the limit our receipts measured, bytes per step over the memory bus, and it reports a Metal result on the smallest class of Mac. Its block model is our page model: compress a page once when it fills, keep raw and compressed storage classes behind the block table. Their per-step gain on Metal is modest (2% to 25%) and comes with 26% less KV memory, which on the 8 GB tier is worth as much as the speed.
disposition   challenger arm, first in line for A-ATTN: lossless exponent-coded pages in the S1 decode kernel against plain bf16 pages, gated bitwise on outputs and on per-layer attention time. The source paper does not claim bitwise-equal attention outputs against its baseline, so that is ours to establish.
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-12 ("4-bit KV buys capacity, not kernel speed") is about lossy formats on a discrete GPU; no direct conflict
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full HTML.
```

```text
id            LIT-A-ATTN-09
aspect        A-ATTN, A-KERN
title         Open-TQ-Metal: Fused Compressed-Domain Attention for Long-Context LLM Inference on Apple Silicon
authors       Sai Vegasena (Ensue)
venue         arXiv 2604.16957 (version unknown); PDF dated "Preprint. April 21, 2026"
date          2026-04-21 per the PDF; read 2026-12-12
links         https://arxiv.org/abs/2604.16957 ; code: stated open but no URL in the paper
evidence      preprint, single author
claims        Fused int4 decode attention in Metal compute shaders: per-group asymmetric int4 KV (group 32, scale and zero point per group), unpacked in registers with online softmax in one pass, Split-K over chunks of 512 with partial and reduce as separate MLX primitives. Against dequantize-then-attend on an M1 Max 64 GB, Llama 3.1 70B: 1.6 ms vs 4.6 ms at 1K and 9.9 ms vs 480.6 ms at 128K ("48x"). KV at 128K: 40.0 GB FP16 vs 12.5 GB. End to end at 128K: 6.0 tok/s against 7.3 tok/s for mlx-lm with FP16 KV, so the int4 path is slower than the full-precision engine where both fit; it reaches 236K context where mlx-lm stops at 73K. On Gemma 4 31B, int4 KV fails beyond about 950 tokens of context from compounding error. Long-context quality benchmarks were not run.
value_to_us   An independent build of the engine's M4 experiment (int4 K/V, 2-stage Split-KV, Metal) with the same outcome once the baseline is honest. Its 48x is against a baseline that writes a dequantized matrix; against resident FP16 attention it loses 18% end to end. The engine's preregistered run used the stronger baseline (resident bf16 SDPA) and falsified the speed hypothesis at 8k and 32k. The two results agree: int4 KV on Apple GPUs is a capacity feature. The Gemma 4 failure is a warning that int4 KV is model dependent.
disposition   baseline for capacity claims; reject as evidence of a decode speedup
repro         no code URL; not reproduced by us
conflicts     its headline speedup conflicts with the engine's INHERITED receipt and with LIT-A-ATTN-12 unless the weaker baseline is noted
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full PDF.
```

```text
id            LIT-A-ATTN-10
aspect        A-ATTN, A-MLX, A-SCHED
title         Announcing vllm-metal: Concurrent Serving on Apple Silicon
authors       Ranran Haoran Zhang, Lik Xun Yuan, Chao Ju Chen, Eric Curtin, Michael Goin (vLLM Team)
venue         vLLM project blog; release v0.28.0
date          2026-09-22; read 2026-12-12
links         https://vllm.ai/blog/2026-09-22-vllm-metal-v0-28-0 ; https://github.com/vllm-project/vllm-metal (commit unknown)
evidence      technical report (project blog) with public code
claims        mlx_lm's weights and token-wise layers are reused; attention is replaced by "a paged varlen Metal kernel". All scheduled query tokens are packed into one [total_q, H, D] tensor with `cu_seqlens` marking request boundaries, so prefill chunks and decode rows run in one forward pass over fixed-size pages addressed by block tables. The kernel is a port of vLLM's unified Triton kernel (arXiv 2511.11581, not read here) with a per-threadgroup binary search over `cu_seqlens`. On M5 a separate attention kernel handles compatible prefill batches. Qwen3.6-35B-A3B 4-bit, eight requests: 3.87 s against 4.52 s for mlx_lm on equal prompts, and 3.64 s against 10.99 s on unequal prompts where mlx_lm pads. Exactness is not stated.
value_to_us   The best shipping implementation of paged attention on Metal and already the engine's preregistered baseline (`VLLM_METAL_BASELINE_PREREGISTRATION.md`). It ships the varlen case that the S1 design scoped out. It gives up what S1 kept: there is no claim of bitwise equality with MLX SDPA, and one kernel serves prefill and decode rather than a split-K decode specialisation. So the comparison we owe is two-sided: their varlen batch throughput against ours, and our exactness gate applied to their kernel.
disposition   baseline (best shipping implementation on Apple Silicon for this aspect)
repro         code public; engine has a preregistered baseline run (INHERITED); not reproduced in the unified repo
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full post; chart values that exist only as images are not recorded.
```

```text
id            LIT-A-ATTN-11
aspect        A-MLX, A-ATTN
title         SiliconBench: Speed, Memory, and Fidelity for LLM Serving on Unified-Memory Desktops
authors       Ranran Haoran Zhang, Aysa Xuemo Fan, David Munhá Correia, Alex Cheema, Rui Zhang
venue         arXiv 2609.19169v1
date          2026-09-12 (v1 read)
links         https://arxiv.org/abs/2609.19169 ; https://github.com/WindChimeRan/SiliconBench (commit unknown)
evidence      preprint
claims        Benchmark of nine Apple Silicon serving engines, classified by prompt batching, KV layout, prefill and decode mixing, and memory policy (for example vllm-metal: packed tokens, paged KV, same pass, explicit cap; mlx_lm: padded batch, contiguous KV per batch, separate passes, unbounded). On an M5 Pro 64 GB with Qwen3-0.6B, vllm-metal scales chat throughput 3.65x from concurrency 1 to 16 and is the only stack above 2x on both splits. A padded batch of 30K, 5K and 10-token prompts in mlx_lm computes 90,000 positions for 35,010 real tokens and runs 2.5x slower on a 32 GB M1 Pro. Authors list as limits: one machine, small models, no run-to-run variance.
value_to_us   Supplies an external, public workload and a taxonomy in which to place our engine. It attributes the scaling difference between engines to KV layout and batching, not kernel arithmetic, which supports spending effort on varlen paged decode before more kernel micro-tuning. Mostly an A-MLX and A-SCHED source; recorded here for the KV layout column.
disposition   baseline (benchmark harness candidate for PR-INF-1; roster decision belongs to section 7 of ONE_MIND)
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 65k characters verbatim; appendix numbers not used.
```

```text
id            LIT-A-ATTN-37
aspect        A-ATTN, A-KERN
title         mlx-mfa (Metal Flash Attention for MLX), version 2.5.0
authors       PyPI maintainer "marcogva" (name on the page not verified)
venue         PyPI package page
date          release date unverified (the page read is internally inconsistent about versions); read 2026-12-12
links         https://pypi.org/project/mlx-mfa/2.5.0/
evidence      code only
claims        A tiled Metal kernel offered as a drop-in for `mx.fast.scaled_dot_product_attention`: Q held in registers, K and V streamed tile by tile, causal and window tiles skipped; split-KV decode, paged-KV reads through a block table, varlen. On M1 Max, float16, against MLX SDPA: causal 1.56x to 2.15x at head dimension 64 and 128 for N of 4096 to 16384; 0.93x at head dimension 256, which is routed to an older kernel because of a register-spill ceiling. Sliding window 512: 4.1x to 13.3x. Paged decode against gather-then-attend: 1.47x to 1.60x.
value_to_us   Two data points for our kernels. Head dimension 256 (the engine's main model) is where a register-resident tile design runs out of registers on Apple GPUs; the engine's M4 receipt saw the same family of problem. And skipping tiles outside the window gives large factors for sliding-window layers, which the engine discovers but S1 does not cover.
disposition   idea only (tile skipping for sliding layers). Unreviewed package with inconsistent metadata; not a baseline.
repro         package public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 92k characters verbatim.
```

#### KV quantization as seen by the attention kernel

Scope note. Storage tiers, offload and prefix reuse of compressed KV belong to A-PREFIX. This group covers what the decode kernel must do when K/V are not bf16: the number format, whether scores are computed on codes or after dequantization, and what it costs.

```text
id            LIT-A-ATTN-12
aspect        A-ATTN, A-KERN
title         UltraQuant: 4-bit KV Caching for Context-Heavy Agents
authors       Inesh Chakrabarti, David Limpus, Aditi Ghai Rana, Bowen Bao, Spandan Tiwari, Thiago Crepaldi, Ashish Sirasao (AMD; first two also UCLA and Purdue)
venue         arXiv 2606.20474 (version unknown; unversioned URL read)
date          first posted unknown (id implies June 2026); read 2026-12-12
links         https://arxiv.org/abs/2606.20474 ; code: none ("We plan to release the UltraQuant kernel as a follow-up contribution")
evidence      preprint
claims        MXFP4-style KV: FP4 E2M1 codes, one UE8M0 power-of-two scale per 32-channel group (4.25 bits/element, about 5 effective with padding). Keys Walsh-Hadamard rotated, values not. Query rotated and cast to FP8 E4M3; QK and PV run on the codes, "keys and values are never materialized in BF16". On AMD MI355X, TP=2: qualified-request throughput 2.71x (MiniMax-M2.5) and 4.38x (Qwen3-235B) over BF16. Kernel table (MiniMax-M2.5, 32K, batch 8): decode attention FP8 1071, UltraQuant 1268 (1.18x slower), their tuned TurboQuant 2624 (2.45x slower); HBM bytes per step about 23 MB (FP8) vs about 12 MB. Median TPOT 1.40x BF16. SWE-bench Lite resolved (100 tasks): MiniMax 62 BF16 / 62 FP8 / 59 UltraQuant; Qwen3-235B 28 / 21 / 24. First and last two attention layers keep BF16 KV. Authors' own words: "4-bit KV buys capacity, not kernel speed".
value_to_us   Bears on the engine's Metal 4.1 int4+E8M0 Split-KV path (INHERITED: parity 10/10, slower than bf16 at 8k and 32k, 5% faster at 128k). The format is nearly the same as ours (4-bit codes plus an E8M0 group scale). An independent team with hardware FP8xFP4 matmul also lands behind the higher-precision kernel on time while halving bytes. Supports keeping int4 KV as a capacity feature with its own gate, not a decode-speed feature. The Hadamard rotation on keys only and the fixed global scale constant are the two details to test if we reopen it.
disposition   baseline for any lossy 4-bit KV arm; idea only for the rotation. Not adopted: lossy, needs a preregistered tolerance (ONE_MIND 3.4 item 3).
repro         code not public; weights are public models; not reproduced by us
conflicts     LIT-A-ATTN-13 and LIT-A-ATTN-14 report decode speedups from low-bit KV; UltraQuant reports a slowdown per step and a capacity gain only
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 55k characters verbatim; GPQA and RULER row labels came from an automated summary of the tail and are left out here.
```

```text
id            LIT-A-ATTN-13
aspect        A-ATTN, A-KERN
title         SealKV: Accurate Low-Bit KV Compression for Faster LLM Inference
authors       Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin (last name rendered "Balßn" on the page read; spelling unverified)
venue         arXiv 2612.02036v1
date          2026-12-01 (v1 read)
links         https://arxiv.org/abs/2612.02036 ; code: not found
evidence      preprint
claims        Tokens are coded in sealed blocks with trellis-coded quantization (CPTC, Viterbi search, fixed model-independent codebook), after a randomized Hadamard rotation and a per-channel block-mean subtraction; each token row scaled by its standard deviation. A BF16 sink and a BF16 recent window stay uncompressed; a block is sealed only once all its tokens exist. Decode kernels "read the codes directly and reconstruct values in registers without writing them back to memory". Claims: KV memory 6.6x smaller; "as little as 0.37 points" lost on Qwen3-14B; peak decode throughput at 64K context 2.81x BF16 at 4 bits and 3.44x at 2 bits; "effectively lossless at three bits and above"; sealing kernel 2.3x faster than CPTC's native kernel on H100. Calibration-free. Hardware for the end-to-end throughput number not found in the part read. First 16 tokens are 1.5% of the cache but 38% of attention-output error at 2-bit keys (Qwen3-8B, AIME-25).
value_to_us   The strongest published claim that a low-bit KV kernel can be faster than bf16 at long context, which is the opposite of the engine's M4 result and of LIT-A-ATTN-12. The mechanism that would explain it is the one our falsified run pointed at: decode is bandwidth bound (INHERITED: 67.1 MB of K+V per step at 32k), so fewer bytes win only if the decoder keeps up with the memory bus. Their design choices map onto our page model: seal whole pages (our P=16) after they fill, keep sink and recent pages bf16, decode in registers. Worth a kernel-level read of the full paper before any S5 reopening.
disposition   challenger arm candidate for a lossy KV tier (would need a prereg with S1 exact decode as control). Not adoptable today: no code, eleven days old, throughput hardware unverified by us.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-12 (4-bit is slower per step on MI355X); LIT-A-ATTN-16 (throughput parity only)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 2.1 verbatim; appendix and limitations unread.
```

```text
id            LIT-A-ATTN-14
aspect        A-ATTN, A-KERN
title         InnerQ: Hardware-Aware Tuning-Free Quantization of KV Cache for Large Language Models
authors       Mohammadreza Tayaranian, Amir Ardakani, Warren J. Gross (McGill University)
venue         arXiv 2602.23200 (version unknown)
date          first posted unknown (id implies February 2026); read 2026-12-12
links         https://arxiv.org/abs/2602.23200 ; code: not found
evidence      preprint
claims        Group-wise integer quantization along the inner (channel) dimension, group 32, so one scale covers a contiguous run the kernel reads in order. Keys 3-bit per-token groups; values 2 or 3 bit per-channel groups; first 32 and last 96 tokens stay FP16. Fused kernel dequantizes and multiplies against an FP16 vector. On an NVIDIA Jetson edge platform at batch 1: average 2.7x speedup over the FP16 baseline and about 1.3x over prior KV quantization (KIVI, a community TurboQuant). GSM8K average over five models: FP16 26.52, KIVI 22.08, TurboQuant 25.50, InnerQ_Base 26.16. Accuracy was measured with "a simulated quantized KV cache", not through the real kernel.
value_to_us   Closest hardware analogue to our target among the quantization papers: a unified-memory edge device at batch 1, where decode attention is limited by memory bandwidth. Their layout argument is the same defect our M4 receipt names (a serial loop over D, half-empty tiles): put the scale groups along the direction the kernel vectorises. Informs the layout of any int4 kernel rewrite.
disposition   idea only (layout rule). Lossy; accuracy not measured through the real kernel.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-12 on whether low-bit decode is faster than full precision (different hardware class: Jetson vs MI355X)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 73k characters verbatim; the per-layer latency table came from an automated summary and is left out.
```

```text
id            LIT-A-ATTN-15
aspect        A-ATTN, A-KERN, A-PREFIX
title         Optimizing Inference for Long Context and Large Batch Sizes with NVFP4 KV Cache
authors       Eduardo Alvarez, Wei-Ming Chen, Huizi Mao (NVIDIA)
venue         NVIDIA Technical Blog
date          2025-12-08; read 2026-12-12
links         https://developer.nvidia.com/blog/optimizing-inference-for-long-context-and-large-batch-sizes-with-nvfp4-kv-cache/ ; https://github.com/NVIDIA/TensorRT-Model-Optimizer
evidence      technical report (vendor blog)
claims        KV stored in NVFP4 (4-bit with block scaling and FP8 E4M3 scale factors) "reduces the memory footprint of the KV cache by about 50% compared to FP8 KV cache", accuracy loss "less than 1%" against BF16 and FP8 on LiveCodeBench, MMLU-PRO, MBPP, Ruler 64K (Qwen3-480B-A35B). "Up to 3x" better TTFT and 20% higher cache hit rate against FP8 KV. On Llama 3.3 70B MMLU: FP8 about 82.5%, NVFP4 about 81.9%, MXFP4 about 77.8%. Blackwell GPUs. Stated limit: "the current implementation of NVFP4 KV cache requires that values be dequantized from NVFP4 to FP8 before attention". Enabled through PTQ or QAT with a calibration pass.
value_to_us   States the shipping CUDA baseline for 4-bit KV, and that it does not compute on codes: the gain is capacity and cache hits, not kernel time. Also the only source here with a direct NVFP4 versus MXFP4 accuracy comparison, which matters because our E8M0 power-of-two scale is the MX-style choice.
disposition   baseline (T-CUDA). The MXFP4 accuracy gap is a caution on our E8M0 scale format.
repro         tooling public; not reproduced by us
conflicts     none on mechanism; agrees with LIT-A-ATTN-12 that the win is capacity
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full page; chart values are approximate as printed.
```

```text
id            LIT-A-ATTN-16
aspect        A-ATTN
title         E8 Lattice Key Quantization for Low-Bit KV-Cache Compression
authors       Sasho Nedelkoski, Alexander Acker, Soeren Becker, Dominik Scheinert, Odej Kao
venue         arXiv 2610.15384v1; header reads "SLMs for Agentic Systems, Paris, France, 2026 (extended version)"
date          2026-10-11 (v1 read)
links         https://arxiv.org/abs/2610.15384 ; code: not found
evidence      preprint (workshop extended version)
claims        Keys rotated by a shared random orthogonal matrix, split into 8-dimension blocks, each replaced by a 16-bit index into a fixed E8-derived codebook of 65,536 codewords (2 bits/dim, 2.25 effective). Scores by asymmetric table lookup: per query block, dot products with all codewords are precomputed, "replacing an 8-dimensional dot product with a lookup". About 6x KV compression, about 20% smaller than scalar 3-bit keys with 2-bit values. Attention KL 0.045 against 0.091 (scalar k3v2) and 0.224 (KIVI k2v2). Better perplexity than scalar k3v2 in 80% of model, dataset and context settings over five models. Single A100, single sequence: throughput parity with fp16 (Llama-3.1-8B, 89.0 tok/s both at 1K).
value_to_us   A score path with no multiply per key block. On a GPU the 65,536-entry table per query block is a gather workload, which is the access pattern Metal handles worst; the paper measures parity, not a gain. Records that lattice codes buy rate, not speed.
disposition   idea only. No measured kernel gain; paged attention explicitly left to future work by the authors.
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-13 (claims speed from low-bit codes; this reports parity)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 3.2 verbatim; results tables from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-17
aspect        A-ATTN
title         TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
authors       Amir Zandieh, Majid Daliri, Majid Hadian, Vahab Mirrokni
venue         arXiv 2504.19874v1; listed as an ICLR 2026 poster on iclr.cc
date          2025-04-28 (v1 read)
links         https://arxiv.org/abs/2504.19874 ; code: none from the authors found (several third-party packages exist)
evidence      peer reviewed (ICLR 2026 per the conference site; the arXiv version was the one read)
claims        Data-oblivious quantizer: a random rotation makes coordinates follow a known Beta law, then a precomputed Lloyd-Max scalar quantizer per coordinate; for inner products an MSE stage plus a 1-bit QJL residual gives an unbiased estimate. Abstract: "for KV cache quantization, we achieve absolute quality neutrality with 3.5 bits per channel and marginal quality degradation with 2.5 bits per channel". Evaluated on needle-in-a-haystack and LongBench (section headings; the result tables were not in the part read).
value_to_us   The reference point every 2026 KV quantization paper compares against (12, 14, 16 all do). Its unbiased inner-product estimator is the principled answer to the key-noise bias described in LIT-A-ATTN-19. Later papers that implemented it as a kernel report it slow (2.45x the FP8 kernel time in LIT-A-ATTN-12).
disposition   baseline for accuracy at a given bit rate; reject as a kernel design on the evidence of 12 and 14.
repro         no author code; not reproduced by us
conflicts     LIT-A-ATTN-12 and 14 disagree on its effective bit rate (3.5 vs 3.75) and both find it slower than simpler formats
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and the first third of the HTML.
```

```text
id            LIT-A-ATTN-18
aspect        A-ATTN, A-PREFIX
title         Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs
authors       Minseok Shin (Horcrux Technologies, Seoul)
venue         arXiv 2611.38968 (id taken from the URL; no arXiv stamp on the copy read; version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.38968 ; https://github.com/skytinstone/hybridquant (commit unknown)
evidence      preprint, single author
claims        Calibration-free store-time quantization of both the KV cache and the Gated DeltaNet recurrent state in Qwen3.5 hybrids, simulated in PyTorch on one A100. "4-bit KV costs at most 0.03 nats"; "4-bit state costs about one nat". On Qwen3.5-4B: KV 4-bit plus state 8-bit gives 40% memory at +0.003 nats; state at 8 bits without error feedback drops GSM8K from 0.600 to 0.345, and error feedback (a full-precision rounding residual per layer) restores it. A Mamba-2 control (Falcon-H1-1.5B) tolerates a 4-bit state (+0.004).
value_to_us   The engine discovers Full, Sliding, GatedDelta and Mamba2 blocks (INHERITED, `discover.rs`). This is the only source found on precision for the recurrent state. Its finding is a design constraint: the gated-delta state is rewritten every token, so quantization error compounds, unlike KV which is written once. Any lossy tier must treat recurrent state separately from KV, and the persistence path must store it exactly.
disposition   idea only (constraint recorded). Simulated quantization, one seed, one model family.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract to section 6.6 verbatim.
```

```text
id            LIT-A-ATTN-19
aspect        A-ATTN
title         Quantized Keys Steal Attention: Bias Correction for KV-Cache Compression in Video Diffusion
authors       Tuna Tuncer, Felix Becker, Thomas Pfeil (TUM and Tensordyne)
venue         arXiv 2605.26266v1
date          2026-05-25 (v1 read)
links         https://arxiv.org/abs/2605.26266 ; code: not found
evidence      preprint
claims        Zero-mean quantization noise on cached keys passes through the convex exponential of softmax and inflates the expected weight of quantized tokens against unquantized recent ones (a Jensen bias, "attention stealing"). Fix: subtract about half the score-space noise variance per score, computed from the step sizes and the query norm, with no extra storage. On MAGI-1 with 2-bit keys: PSNR 23.17 to 24.08, VBench 76.67 to 77.86 (BF16 78.27). Video diffusion only, no LLM result.
value_to_us   A one-line correction inside the score loop for any kernel that mixes quantized pages with bf16 sink and recent pages, which is exactly the layout in 12, 13 and 14 and in our page model. Not shown on LLMs.
disposition   idea only, to include as a factor if a lossy KV arm is ever preregistered.
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract and section 3 verbatim.
```

```text
id            LIT-A-ATTN-20
aspect        A-ATTN, B-DAG
title         TriAxialKV: Toward Extreme Low-Precision KV-Cache Quantization for Agentic Inference Tasks
authors       Hanzhang Shen, Haoran Wu, Yiren Zhao, Robert Mullins (University of Cambridge; Zhao at Imperial College London)
venue         arXiv 2605.17170v1
date          first posted unknown (id implies May 2026); v1 read 2026-12-12
links         https://arxiv.org/abs/2605.17170 ; code: not found
evidence      preprint
claims        Per-token mixed INT2/INT4 precision chosen from a tag on three axes: recency, modality, and semantic role of the span. A sensitivity table per tag is measured offline on 5% of the workload. Fused Triton decode kernel unpacks on the fly inside flash-decoding splits; prefill dequantizes the prefix to FP16 and runs FlashInfer. Abstract: "matches the accuracy of SGLang with BF16 KV cache while supporting 4.5x KV cache size and achieving 30% higher end-to-end throughput". Throughput on OSWorld trajectories against BF16: 1.26x (Qwen3-VL-8B, B200), 1.52x (Qwen3-VL-32B, H100). The authors' own per-category table shows the mixed setting below BF16 on some categories.
value_to_us   Precision assigned by span role is the same axis as ONE_MIND 3.5, where nodes of the typed DAG are spans by kind (system, tool schema, document, turn, tool result). If a lossy tier is ever admitted, the DAG node type is a ready-made tag for a precision policy, and the kernel consequence is that one decode pass must handle pages of different formats.
disposition   idea only, cross-referenced to B-DAG. Needs calibration per workload; lossy.
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 52k characters verbatim.
```

#### Sparse attention at decode time

All methods in this group are lossy against dense attention unless stated. Under ONE_MIND 3.4 item 3 none can enter the default path; each is at most an opt-in arm behind a preregistered tolerance. They are recorded because several now report real wall-clock gains in serving engines, and because served models have started to ship with sparse attention built in.

```text
id            LIT-A-ATTN-21
aspect        A-ATTN
title         MOIRA: Mass-Oriented Indexing with Ragged Attention for Long-Context Decoding
authors       unknown (the page read gives one unseparated string: "Dich Nhat Minh Nguyen Tran Dang Duong Nguyen")
venue         arXiv 2610.04313 (id from the URL; version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.04313 ; code: not found
evidence      preprint
claims        Training-free sparse decode inside vLLM. For each request, layer and KV head, keep the fewest 64-token pages whose estimated share of attention mass reaches a target gamma. Mass per page is estimated from the page's per-channel key mean and variance; the cut is found by bisection, not sorting. A "self-planning" kernel launches a fixed number of thread blocks per row, each reads the row's page count from GPU memory and exits if it has no work, so the step stays inside CUDA graphs. H200, vLLM 0.30, bf16, RULER at 128k: Llama-3.1-8B dense 71.51 at 19.0 ms per token; gamma 0.99 gives 71.83 at 7.7 ms (2.46x) reading 27.4% of pages. Qwen3-4B: 83.62 dense, 83.70 at gamma 0.99 (2.25x). At gamma 1 the output matches FlashAttention-3 to within one bf16 ulp. Stated limits: slower than dense at concurrency 1 up to about 32k; saves bandwidth, not memory; two small models, one GPU.
value_to_us   The most engine-shaped of the sparse methods: page granular, per-page statistics computed once when a page fills, a quality knob expressed as attention mass rather than a fixed k, and a kernel that degenerates to dense at gamma 1. Page statistics (mean and variance of keys) are a natural field on a sealed page in our page pool. The reported loss at concurrency 1 below 32k matters for us, since single-stream is the T-M1 case.
disposition   challenger arm candidate for an opt-in lossy long-context mode, with gamma as the preregistered tolerance; control arm is exact S1
repro         code not found; not reproduced by us
conflicts     LIT-A-ATTN-22 and 23 argue selection needs a verified error bound; this uses an estimate with no certificate
read_by       Claude cloud session for Stewart, 2026-12-12. Read: HTML, main body verbatim; limitations from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-22
aspect        A-ATTN
title         vAttention: Verified Sparse Attention (ICLR 2026 listing: "vAttention: Verified Sparse Attention via Sampling")
authors       Aditya Desai, Kumar Krishna Agrawal, Shuo Yang, Alejandro Cuadron, Luis Gaspar Schroeder, Matei Zaharia, Joseph E. Gonzalez, Ion Stoica
venue         arXiv 2510.05688v1; ICLR 2026 poster per iclr.cc
date          2025-10-07 (v1 read)
links         https://arxiv.org/abs/2510.05688 ; https://github.com/xAlg-ai/sparse-attention-hub
evidence      peer reviewed (per the ICLR listing; the arXiv v1 was read)
claims        Top-k alone fails when attention is spread out, sampling alone fails when it is peaked. Keep the predicted heavy tokens deterministically and sample the rest, with the sample size chosen to meet a user-set (epsilon, delta) error bound per head. Matches full-model quality "with upto 20x sparsity"; on RULER-HARD at 32K improves over HashAttention by up to 4.5 points. No wall-clock results are reported.
value_to_us   The source of the idea that a sparse kernel should carry an explicit error contract. An (epsilon, delta) bound is the kind of tolerance ONE_MIND requires a lossy path to preregister. No speed evidence.
disposition   idea only (error contract for any sparse arm)
repro         code public; not reproduced by us
conflicts     shares a name with LIT-A-ATTN-07, which is unrelated
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the HTML verbatim.
```

```text
id            LIT-A-ATTN-23
aspect        A-ATTN
title         Coverage-Verified Sparse Attention: Closed-Loop Quality Control for Long-Context LLM Decoding
authors       Yan-Cheng Li, Chun-Yi Lee (National Taiwan University)
venue         arXiv 2611.10634 (version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.10634 ; code: not found
evidence      preprint
claims        Score 16-token pages by the maximum query-key product, attend the top pages, then measure coverage c, the softmax mass on what was selected. An exact identity ties the output error to (1 - c). Heads below a coverage threshold of 0.90 get more pages. Scoring and the check run every 4 steps and selections are reused between. Training-free. LongBench average over three 7B-class models: dense 41.83, this method 40.70 while reading 11.7% of KV; fixed-budget baselines lose 3 to 5 points. Median decode-step speedup on H200, Qwen2.5-7B, batch 8: 3.07x at 32K, 4.44x at 65K, 6.21x at 128K. The authors say the page-level check "tends to over-accept".
value_to_us   Same page size as the engine (16 tokens) and a closed loop: measure the mass actually covered, repair if short. Coverage is computed from quantities the split-K kernel already produces (the partial softmax sums per split), so the check is nearly free in a 2-pass kernel. Reads fall, memory does not.
disposition   idea only; pairs with LIT-A-ATTN-21 as the verification half of any sparse arm
repro         code not found; not reproduced by us
conflicts     LIT-A-ATTN-21 (no verification step)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the PDF verbatim; an appendix baseline table in the automated summary disagreed with the main table and is not used.
```

```text
id            LIT-A-ATTN-24
aspect        A-ATTN, A-PREFIX
title         Verify Before You Fetch: Reliable KV Cache Compression for LLM Inference
authors       Gaurav Kumar, Agniva Chowdhury, Devanshu Jha, Kumar Krishna Agrawal, Aditya Desai
venue         arXiv 2611.11319 (version unknown)
date          first posted unknown (id implies November 2026); read 2026-12-12
links         https://arxiv.org/abs/2611.11319 ; https://github.com/epsilon-prime/verifiedKV
evidence      preprint
claims        Keep a sampled subset of tokens on the GPU and the full KV in host memory. Each step, estimate the attention denominator with a certificate of relative error; if the certificate fails, fetch more tokens, located through a 2-bit sketch of a quarter of the key channels (1.76% of the cache). "90-100% of dense quality at 32K context length" while "reducing the GPU memory footprint by 8-32x", fetching 2% to 23% of the cache per token. In vLLM on one H100 it decodes 1.6x faster than full offload. Stated limit: the sketch's own error is outside the certificate.
value_to_us   A tiered design where the decision to touch the slow tier is made by the attention kernel with a bound. On unified memory there is no host-to-GPU copy, so the relevant tier boundary for us is RAM to SSD (the engine's SSD KV tier). The pattern, sketch resident and payload fetched on a failed certificate, is the part that transfers. Primary home is A-PREFIX.
disposition   idea only, cross-referenced to A-PREFIX
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first half of the PDF verbatim.
```

```text
id            LIT-A-ATTN-25
aspect        A-ATTN
title         UNIQUE: Universal Top-k Sparse Attention for Training-free Inference and Sparsity-aware Training
authors       Keqi Deng, Shaoshi Ling, Ruchao Fan, Jinyu Li (Microsoft)
venue         arXiv 2605.27740 (version unknown)
date          first posted unknown (id implies May 2026); read 2026-12-12
links         https://arxiv.org/abs/2605.27740 ; code: not found
evidence      preprint
claims        Per page, cache the key mean and one scalar spread. Score a page as query dot mean plus 0.5 times query norm times spread; take the maximum over the query heads of a GQA group; pick the top pages with a two-round 8-bit radix select; gather page ids through the page table inside the kernel. "Up to 11.4x" attention-kernel speedup over dense FlashInfer at 32K (H100, batch 80, page size 8, budget 512). End-to-end 5.3x on a synthetic 16-layer configuration. RULER-32K: full 93.15, this method 90.78 at budget 512 and 92.53 at 2048. The budget unit is inconsistent in the paper (pages in the text, tokens in a caption).
value_to_us   Shows the selection step as kernels (fused scoring, radix top-k) with measured costs, and the same per-page summary as LIT-A-ATTN-21. Its fixed budget is the weaker contract compared with a mass target.
disposition   idea only (radix top-k and fused page scoring as kernel techniques)
repro         code not found; not reproduced by us
conflicts     abstract says "at least" 5.3x end to end where the body says "up to"
read_by       Claude cloud session for Stewart, 2026-12-12. Read: about 40k of 51k characters verbatim.
```

```text
id            LIT-A-ATTN-26
aspect        A-ATTN
title         Joint Subspace Sparse Attention for Efficient Long-Context Decoding
authors       Jiwon Song, Yoongon Kim, Jae-Joon Kim (Seoul National University)
venue         arXiv 2610.19026 (version unknown)
date          first posted unknown (id implies October 2026); read 2026-12-12
links         https://arxiv.org/abs/2610.19026 ; https://github.com/jiwonsong-dev/JSSA
evidence      preprint
claims        Training-free token-level selection: keep an FP8 copy of every key projected onto a rank-32 subspace fitted in closed form from calibration queries and keys (at most 6.25% of the BF16 KV). At decode, the mean query of a GQA group scores the projected keys, the top B positions per KV head are selected, and a gather-free kernel reads full K/V in place. On one B200 at 128K with B = 2048: up to 1.51x (Qwen3-8B), 1.88x (Gemma4-26B), 6.43x (GLM-4.7-Flash) over full-KV decode. On 700B-class models it reaches 96.1% to 99.2% of the throughput of natively trained sparse attention. LongBench at a 256-token budget is within 0.67 points of full attention on three models.
value_to_us   Evidence that a cheap side index (a thin projected key) recovers most of what a trained indexer gives. The side index is a second, smaller key stream per page, which our page layout could hold. Needs a calibration pass per model, which our discovery step would have to own.
disposition   idea only
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-28 and 29 (trained indexers) on whether training is needed
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first 40k of 105k characters verbatim.
```

```text
id            LIT-A-ATTN-27
aspect        A-ATTN, A-SPEC
title         Predict, Reuse, and Repair: Accelerating Dynamic Sparse Attention for Long-Context LLM Decoding
authors       Tianyu Wang, Gourav Rattihalli, Aditya Dhakal, Junbo Li, Zhiwei Ren, Dejan Milojicic, Longfei Shangguan
venue         arXiv 2606.30389v1
date          2026-06-29 (v1 read)
links         https://arxiv.org/abs/2606.30389 ; https://github.com/Tianyu9748/Incremental_FlashAttention
evidence      preprint
claims        In block-sparse decode the selection step is serial with attention and takes up to 41% of per-token latency. About 68% of selected blocks repeat between consecutive steps. So predict the block set with a moving average, start attention on the prediction while the real selection runs, then attend only the missed blocks and merge them through the online-softmax statistics. Because every truly selected block ends up included, accuracy is unchanged against the sparse baseline. Abstract: "reduces per-token decoding latency by up to 40%". H100, FlashInfer block-sparse backend.
value_to_us   The merge of a late partial result into an already computed one is exactly the reduce stage of a 2-pass split-K kernel. It shows the partial softmax state is a general composition point: speculative work can be added or corrected after the fact without recomputing. That property is also what a propose, verify, accept loop (ONE_MIND 3.4 item 4) needs from the attention kernel.
disposition   idea only (partial-state merge as an interface of the decode kernel)
repro         code public; not reproduced by us
conflicts     the paper's introduction and its results table give different average speedups (1.42x and 1.56x against 1.35x and 1.47x)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: first third of the HTML verbatim.
```

```text
id            LIT-A-ATTN-28
aspect        A-ATTN, A-ADAPT
title         DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models
authors       DeepSeek-AI (individual list not read)
venue         arXiv 2512.02556v1
date          2025-12-02 (v1 read)
links         https://arxiv.org/abs/2512.02556 ; reference implementation https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference
evidence      technical report
claims        DeepSeek Sparse Attention: a "lightning indexer" scores every earlier token with a few small heads (a ReLU of a query-key product, runnable in FP8), and the main attention runs only over the top-k scored tokens, 2048 per query in training. Core attention falls from O(L^2) to O(Lk). The indexer "still has a complexity of O(L^2)". The model was converted from a dense checkpoint by training the indexer against the dense attention distribution, then training everything sparse. No substantial quality loss reported against the dense parent at 128K.
value_to_us   A served model family whose attention is sparse by construction. An engine that is "model agnostic by discovery" (ONE_MIND 3.4 item 2) has to recognise an indexer block and run score, top-k, then gather-attend exactly as trained; for these models that is the exact path, not an approximation. The engine's `discover.rs` knows Full, Sliding, GatedDelta and Mamba2 only. These models are far beyond T-M1 and T-MAC, so this is a registry gap, not near-term kernel work.
disposition   idea only; record as a missing block kind for A-ADAPT
repro         weights and reference code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: sections 2.1 to 2.3 verbatim.
```

```text
id            LIT-A-ATTN-29
aspect        A-ATTN
title         Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention
authors       Jingyang Yuan, Huazuo Gao, Damai Dai, Junyu Luo, Liang Zhao, Zhengyan Zhang, Zhenda Xie, Y. X. Wei, Lean Wang, Zhiping Xiao, Yuqing Wang, Chong Ruan, Ming Zhang, Wenfeng Liang, Wangding Zeng
venue         arXiv 2502.11089v2; ACL 2025 (aclanthology.org/2025.acl-long.1126)
date          2025-02-16 first posted; v2 of 2025-02-27 (abstract page) and v1 body read
links         https://arxiv.org/abs/2502.11089 ; code: not found
evidence      peer reviewed
claims        Three attention paths per layer, combined by learned gates: compressed block tokens, a few selected fine-grained blocks, and a sliding window. Selection is by contiguous block and is shared by all query heads of a GQA group, so the kernel loads each selected KV block once per group. Trained from scratch on a 27B model; matches or exceeds full attention on the benchmarks reported; "perfect accuracy" on 64k needle retrieval. Kernel speed is compared on A100 with Triton. The decode speedups (up to 11.6x at 64k) are, per the summary of the paper's table, expected values from memory-access volume, not measurements.
value_to_us   States the hardware rule that the later sparse papers follow: select contiguous blocks, and make every query head in a group select the same ones, so reads are sequential and shared. Our S1 kernel reads K/V once per KV head for the whole group already; any sparse arm should keep that.
disposition   idea only (block-contiguous, group-shared selection as a kernel rule)
repro         no code found; not reproduced by us
conflicts     LIT-A-ATTN-28 selects individual tokens rather than blocks
read_by       Claude cloud session for Stewart, 2026-12-12. Read: v2 abstract page and the first third of the v1 body verbatim; benchmark numbers come from an automated summary of the tail.
```

```text
id            LIT-A-ATTN-30
aspect        A-ATTN, A-SPEC
title         Sparse Attention Still Has a Dense Problem (blog for "SPIN: Shadow Predictive Indexer for Sparse Attention", arXiv 2610.09025, not read)
authors       Yao Fu, Jiahan Chang, Yueying Li, Ritchie Zhao, Bita Darvish Rouhani (NVIDIA)
venue         NVIDIA research blog
date          2026-10-31; read 2026-12-12
links         https://research.nvidia.com/labs/nemotron/spin/
evidence      technical report (vendor blog; the paper itself was not read)
claims        In models with a trained indexer, the indexer still scores every context token at every step in every sparse layer, and "remains a major contributor to decode latency at 512K-1M tokens". SPIN predicts which KV blocks matter from moving averages of past indexer scores and lets the indexer score only those, plus a few random blocks. No retraining. Serving DeepSeek-V4 Flash in vLLM on eight B300 GPUs at 512K context and 96 concurrent requests: 40% block sparsity gives +8.4% output throughput at 59.32 against 59.57 task score; a per-layer budget gives +13.9%.
value_to_us   Confirms from a second vendor that sparse attention moves the dense cost into the selector, and that temporal reuse of selections is the remedy (also LIT-A-ATTN-27). Blocks are sized to the KV page. Relevant only once an indexer block kind exists in the engine.
disposition   idea only
repro         not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full blog post. The linked paper was not read.
```

Related sources read but not given a full record, with the reason:

- "SGLang Day 0 Support for DeepSeek-V3.2 with Sparse Attention" (SGLang Team blog, 2025-09-29, https://lmsys.org/blog/2025-09-29-deepseek-V32). No measurements. Useful fact: the serving pool holds two page sizes at once, 64 for indexer keys and 1 for the token-level sparse read, and a separate key-scale cache for the indexer.
- "DeepSeek-V4: a million-token context that agents can actually use" (Hugging Face blog by Ben Burtenshaw, 2026-04-24, https://huggingface.co/blog/deepseekv4). Secondary source for the V4 report, which was not read. It states that V4 alternates a 4x-compressed sparse attention with a 128x-compressed dense one, stores most KV in FP8 with BF16 for the RoPE dimensions, and runs the indexer in FP4.
- "FlashMemory-DeepSeek-V4: Lightning Index Ultra-Long Context via Lookahead Sparse Attention" (Yan Wang and 14 co-authors, arXiv 2606.09079, version unknown). Runs an indexer every 64 steps to decide which compressed KV stays on the GPU; reports 2.8x aggregate throughput at 1M context on eight H20 GPUs and a fall from 76.0% to 48.0% on one retrieval benchmark. The authors state the project is suspended. Belongs to A-PREFIX if anywhere.
- "SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference" (Yaosheng Fu, Guangxuan Xiao, Xin Dong, Song Han, Oreste Villa; arXiv 2606.04511v1, 2026-06-03; https://github.com/NVlabs/SparDA). Adds a trained "forecast" projection so layer l chooses the blocks for layer l+1 and host-to-GPU prefetch overlaps compute. The benefit is in hiding a host-to-GPU copy that unified memory does not have.
- "LycheeDecode: Accelerating Long-Context LLM Inference via Hybrid-Head Sparse Decoding" (Gang Lin and six co-authors, arXiv 2602.04541v1, 2026-02-04). A few trained "retrieval heads" attend densely and choose tokens that the other heads reuse; up to 2.7x end to end at 128K against FlashAttention-2. Requires training head roles per model.

#### Linear and gated-delta recurrences, sliding and hybrid attention

```text
id            LIT-A-ATTN-31
aspect        A-ATTN, D-ARCH
title         Gated Delta Networks: Improving Mamba2 with Delta Rule
authors       Songlin Yang, Jan Kautz, Ali Hatamizadeh
venue         arXiv 2412.06464v3; ICLR 2025
date          2024-12-09 first posted; v3 of 2025-03-06 read
links         https://arxiv.org/abs/2412.06464 ; https://github.com/NVlabs/GatedDeltaNet
evidence      peer reviewed
claims        Per head, a state matrix S updated each token as S_t = S_{t-1}(alpha_t(I - beta_t k_t k_t^T)) + beta_t v_t k_t^T: a scalar gate decays the memory and a delta-rule term overwrites one key-value association. Prefill and training are parallelised chunk by chunk with a triangular solve inside each chunk and a state hand-off between chunks. At 1.3B parameters it beats Mamba2 and DeltaNet on language modelling and long-context retrieval, and hybrids with sliding-window attention beat a Transformer baseline on the reported averages. All speed figures are training throughput on one H100; nothing on decode or serving.
value_to_us   The definition of the block the engine discovers as `GatedDelta` (INHERITED: `discover.rs` maps `linear_attention` to it and sizes its state as Hv x Dk x Dv plus conv history). It fixes the two kernels the block needs: a serial per-token state update for decode, and a chunkwise form for prefill whose floating-point order differs from the serial one.
disposition   adopt as the reference definition for the gated-delta block kind (it is what the served models implement, not a choice of ours)
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and PDF body verbatim.
```

```text
id            LIT-A-ATTN-32
aspect        A-ATTN, D-ARCH
title         Kimi Linear: An Expressive, Efficient Attention Architecture
authors       Kimi Team: Yu Zhang, Zongyu Lin, Xingcheng Yao, Jiaxi Hu, Fanqing Meng, Chengyin Liu, Xin Men, Songlin Yang, Zhiyuan Li, Wentao Li, Enzhe Lu, Weizhou Liu, Yanru Chen, Weixin Xu, Longhui Yu, Yejie Wang, Yu Fan, Longguang Zhong, Enming Yuan, Dehao Zhang, Yizhi Zhang, T.Y. Liu, Haiming Wang, Shengjun Fang, Weiran He, Shaowei Liu, Yiwei Li, Jianlin Su, Jiezhong Qiu, Bo Pang, Junjie Yan, Zhejun Jiang, Weixiao Huang, Bohong Yin, Jiacheng You, Chu Wei, Zhengtao Wang, Chao Hong, Yutian Chen, Guanduo Chen, Yucheng Wang, Huabin Zheng, Feng Wang, Yibo Liu, Mengnan Dong, Zheng Zhang, Siyuan Pan, Wenhao Wu, Yuhao Wu, Longyu Guan, Jiawen Tao, Guohong Fu, Xinran Xu, Yuzhi Wang, Guokun Lai, Yuxin Wu, Xinyu Zhou, Zhilin Yang, Yulun Du
venue         arXiv 2510.26692v2 (technical report)
date          2025-10-30 first posted; v2 of 2025-11-01 read
links         https://arxiv.org/abs/2510.26692 ; https://github.com/MoonshotAI/Kimi-Linear ; kernel https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda
evidence      technical report with public weights and kernel
claims        Kimi Delta Attention replaces the scalar decay of the gated delta rule with a per-channel decay. The model interleaves 3 such layers per 1 full-attention layer; the ablation finds 3:1 best among 1:1, 3:1, 7:1 and 15:1. State per head is 128 x 128 and fixed. Abstract: "reducing KV cache usage by up to 75%" and "up to 6 times decoding throughput for a 1M context". The paper's own sections disagree on the decode number: the 6.3x is called theoretical and depends on larger batches, while the batch-1 measurement in the text is 2.3x at 1M. Prefill is 2.3x faster than full attention at 512k and 2.9x at 1M. The authors write that linear attention "remains limited by current hardware implementations and the absence of optimized inference infrastructure".
value_to_us   Sets the layer mix an engine should expect from current hybrids: three quarters of layers are fixed-state recurrences and one quarter is full attention over a growing KV. For such a model the paged decode kernel serves only a quarter of the layers, and the rest of the step is state reads and writes. The authors' remark about missing inference infrastructure is a direct statement of an open gap.
disposition   adopt per-channel decay as a variant the gated-delta kernel must cover (model-agnostic discovery); baseline claims not adopted because the paper's decode numbers are inconsistent
repro         weights and kernel public; not reproduced by us
conflicts     internal: 6x, 6.3x (theoretical) and 2.3x (batch 1) for the same decode comparison
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and PDF body through section 7.2 verbatim.
```

```text
id            LIT-A-ATTN-33
aspect        A-ATTN, A-SPEC, A-SCHED
title         KVBuffer: IO-aware Serving for Linear Attention
authors       Longwei Zou, Lin Zhong (Yale University)
venue         arXiv 2605.19049 (version unknown); footer reads "40th Conference on Neural Information Processing Systems (NeurIPS 2026)"
date          first posted unknown (id implies May 2026); read 2026-12-12
links         https://arxiv.org/abs/2605.19049 ; code: not released at submission
evidence      peer reviewed (per the paper's footer; acceptance not independently checked)
claims        Decoding a linear-attention layer token by token reads and writes the whole state matrix every step, which is memory traffic of order d^2 per head. Instead, keep a small paged buffer of recent keys and values beside the state: compute each output from the state plus the buffer, and fold the buffer into the state in one batch when it fills (buffer near 2*sqrt(d) tokens). For speculative verification, buffer the draft tokens and update the state only with the accepted ones, so no per-draft copies of the state exist. Implemented in SGLang. Kernel latency at batch 512 falls to 0.17x to 0.55x of the recurrent kernel on four models; end-to-end batch decoding 1.18x to 1.47x; verifying 8 draft tokens on Qwen3.5-4B is 2.77x faster at kernel level. A gated-delta layer state in Qwen3-Next is 2 MB, and verifying 4 drafts the naive way costs 294.75 MB per request. The state is FP32, buffered K/V are BF16.
value_to_us   The best published decode method found for the gated-delta block. It treats the recurrence the way a split-K kernel treats KV: by bytes moved per token. It also gives the speculative path for these layers a clean form, which ONE_MIND 3.4 item 4 needs (one propose, verify, accept, write-back contract): accepted drafts are committed by a buffer fold, rejected ones are dropped with no rollback. The buffer is a short paged KV, so it can live in our page pool. Caveat for exactness: folding a buffer in one batch reorders fp32 arithmetic against the token-serial update, so the result is not bitwise equal to the serial kernel; one of the two must be declared the reference.
disposition   challenger arm: buffered chunkwise decode for gated-delta layers against the token-serial kernel, with the exactness reference declared before the run
repro         code not public; not reproduced by us
conflicts     LIT-A-ATTN-35 keeps the serial kernel for decode and speculative verification because the chunked form can flip near-tie tokens
read_by       Claude cloud session for Stewart, 2026-12-12. Read: main text verbatim.
```

```text
id            LIT-A-ATTN-34
aspect        A-SPEC, A-ATTN
title         SpecLA: Efficient Speculative Decoding for Linear-Attention Models
authors       Zhibin Wang, Fuliang Liu, Xuying Han, Xue Li, Zhaohua Yang, Rong Gu, Sheng Zhong, Chen Tian
venue         arXiv 2607.16673v1
date          first posted unknown (id implies July 2026); v1 read 2026-12-12
links         https://arxiv.org/abs/2607.16673 ; code: not found
evidence      preprint
claims        Verification kernels for gated-delta targets under draft trees: a state-resident serial kernel, a tree-masked parallel kernel, and a hybrid that splits the tree into chains. Instead of snapshotting the state per draft or replaying tokens, it buffers the per-token update factors and applies only the accepted path inside the next verification call. On one H100 with a 1.3B gated-delta model: "up to 1.70x end-to-end speedup over autoregressive decoding"; reusing buffered factors takes 8.62 ms where token replay takes 29.73 ms; the factor buffer for 8 drafts is 128.5 KiB per layer against 16 MiB of snapshots. The state is 2 MiB per layer and decode is memory bound.
value_to_us   Independent confirmation of LIT-A-ATTN-33's central move (buffer factors, commit only what is accepted) from a second group, extended to draft trees. Primary home is A-SPEC; recorded here because it changes the decode kernel's interface for gated-delta layers.
disposition   idea only here; hand to A-SPEC
repro         code not found; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: body to section 5.1 verbatim.
```

```text
id            LIT-A-ATTN-35
aspect        A-ATTN, A-KERN
title         Chunking Qwen3.5's gated DeltaNet for 1.5x faster prefill on Apple Silicon
authors       "Rayan" (Prysm; first name only on the page)
venue         Prysm Labs engineering blog
date          2026-07-21; read 2026-12-12
links         https://www.prysmlabs.ai/blog/gated-deltanet-apple-silicon ; https://github.com/prysmlabs-ai/alloy (commit unknown)
evidence      technical report (company blog) with public code
claims        Hand-written Metal kernels for the gated-delta layers of Qwen3.5 0.8B (18 of its 24 layers). Decode: a serial kernel in which one thread owns one 128-float column of one head's state in registers for the whole call. Prefill: two kernels, the first resolving causality inside 8-token chunks in closed form (a triangular inverse evaluated by repeated squaring on SIMD-group matrices, parallel over chunks and heads), the second a serial scan over chunks with the state tile in 32 KB of threadgroup memory. On an M4 Max: prefill of 4096 tokens at 5988 tok/s, decode at 293 tok/s; chunked prefill is 1.54x the serial kernel end to end at 4096 tokens. The chunked kernel "reorders the f32 arithmetic" and can flip an occasional near-tie token, so the serial kernel is kept for decode and for speculative verification. The decode recurrence is 0.44 ms of a 4.0 ms step. The Metal compiler's time grows faster than linearly with shader size, so the scan loop is not unrolled.
value_to_us   The only source found with gated-delta kernels in Metal Shading Language and measured numbers on Apple hardware, and it is public code. It reaches the same rule the engine applies to attention: the serial kernel is the exact reference, the parallel one is a different rounding and needs its own gate. The engine runs gated-delta layers through MLX's own `mx::fast::gated_delta_update` (INHERITED, `rt_mlx_model_executor.cpp`) and has a chunkwise scan benchmark on Metal 4.1 that is not wired in; it owns no decode kernel for this block kind.
disposition   baseline for native gated-delta kernels on Metal (best shipping implementation found for this block kind on Apple Silicon)
repro         code public; not reproduced by us
conflicts     LIT-A-ATTN-33 (uses the chunked form for decode)
read_by       Claude cloud session for Stewart, 2026-12-12. Read: full post.
```

```text
id            LIT-A-ATTN-36
aspect        A-ATTN, D-ARCH
title         Gemma 3 Technical Report
authors       Gemma Team, Google DeepMind (the arXiv page lists Aishwarya Kamath, Johan Ferret, Shreya Pathak and others, ending with Léonard Hussenot; 116 further authors are not shown on the page)
venue         arXiv 2503.19786v1
date          2025-03-25 (v1 read)
links         https://arxiv.org/abs/2503.19786
evidence      technical report
claims        Five local layers for every global layer, starting with a local one; local layers attend over a sliding window of 1024 tokens. "We observe minimal impact on perplexity when changing this ratio", and the window "can be reduced significantly without impacting perplexity". The stated purpose is to cut KV-cache memory at long context. For the 27B model at 32,768 context the report lists 54.0 GB raw and 72.7 GB with KV in bf16.
value_to_us   The engine discovers `Sliding` layers but the S1 paged kernel rejects windows and falls back to the gather path (INHERITED, S1 design section 3). In this model family five layers in six are sliding, so the fallback is the common case, not the exception. For a sliding layer the kernel needs only the pages that overlap the last 1024 tokens (64 pages of 16), which is a bounded read independent of context length, and pages that fall out of the window can be released.
disposition   adopt as a required kernel case: windowed paged decode (a start offset into the block table) under the same bitwise gate as S1
repro         weights public; not reproduced by us
conflicts     none found
read_by       Claude cloud session for Stewart, 2026-12-12. Read: abstract page and HTML body through section 5.5.
```

Related sources read but not given a full record, with the reason:

- "Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention" (Ali Hatamizadeh, Yejin Choi, Jan Kautz; arXiv 2605.22791v1, 2026-05-21; https://github.com/NVlabs/GatedDeltaNet-2). Adds separate per-channel erase and write gates to the recurrence. Results are accuracy and training throughput only. Matters to us only as a third variant of the same state update that discovery may meet.
- "Log-Linear Attention" (Han Guo, Songlin Yang, Tarushii Goel, Eric P. Xing, Tri Dao, Yoon Kim; arXiv 2506.04761v2, 2025-06-05; ICLR 2026 poster per iclr.cc; https://github.com/HanGuo97/log-linear-attention). Keeps a logarithmic number of states per head in a Fenwick-tree partition of the prefix. No served model uses it yet; no inference measurements.
- "RWKV-7 'Goose' with Expressive Dynamic State Evolution" (Bo Peng and 17 co-authors; arXiv 2503.14456v2, 2025-03-30; https://github.com/RWKV/RWKV-LM). A different recurrent family with a 64 x 64 state per head and a transition that is diagonal plus rank one. The engine does not discover it. Its authors note that the kernel is numerically sensitive and that different kernels changed training dynamics.
- "Jet-Nemotron: Efficient Language Model with Post Neural Architecture Search" (Yuxian Gu, Qinghao Hu, Shang Yang, Haocheng Xi, Junyu Chen, Song Han, Han Cai; arXiv 2508.15884v3; NeurIPS 2025 poster per neurips.cc; https://github.com/NVlabs/Jet-Nemotron). Replaces all but two or three attention layers of a pretrained model with a gated-delta block. Its stated takeaway is that "KV cache size is a more critical factor than parameter count for generation throughput" (2,885 tok/s with a 154 MB cache against 61 tok/s with 7,168 MB, one H100, 64K input, maximum batch).
- "vLLM Now Supports Qwen3-Next: Hybrid Architecture with Extreme Efficiency" (vLLM Team blog, 2025-09-11, https://vllm.ai/blog/2025-09-11-qwen3-next). No measurements. Useful facts: vLLM serves the linear layers with Flash Linear Attention Triton kernels, sizes the full-attention block so both layer kinds occupy the same physical block size in one hybrid cache manager, and lists prefix caching for hybrid models as future work.

### A-ATTN.4 What the summaries say when read together

These are observations about the literature. They are inputs to the novelty decision (I6), which is made in ONE_MIND.md, not here.

1. Decode attention is treated everywhere as a memory-bandwidth problem. The 2026 papers report bandwidth utilisation, bytes per step, and KV load time separately from compute (04, 05, 08, 12, 33, 34). The engine's receipts are already in those units.
2. Paging is not where anyone finds kernel speed. A block table costs a little in isolation (05), or is removed altogether by virtual memory (07). The measured gains over a tuned kernel come from scheduling (01, 05) and from reading shared pages once (06).
3. Fewer bytes only become speed when decoding them keeps pace with the memory bus. That is the line between the results that report a gain (08 lossless, 13 trellis codes, 14 on Jetson) and those that report a loss (09, 12, and the engine's S-5). The losing kernels share a diagnosis: unpacking in a serial inner loop or against half-used tiles.
4. Only one compressed-KV decode path is exact (08). Everything else in the quantization and sparse groups changes outputs and would need a preregistered tolerance.
5. Lossy methods converge on the same layout: seal a page when it fills, keep the first tokens and the recent window in full precision, and attach per-page metadata (scales, key mean and variance, a thin projected key). The engine's page pool can carry all of it. The first tokens matter out of proportion (13: 1.5% of the cache, 38% of the error).
6. Recurrent state is not KV. It is rewritten every token, so quantization error compounds (18), and its decode cost is traffic of the whole state per token (33, 34). The published remedies buffer recent tokens and fold them in batches.
7. For recurrent layers, as for attention, the serial kernel is the exact reference and the parallel or chunked kernel rounds differently (33, 35). The two sources disagree on which to use for decode.
8. The partial softmax state (running max, sum, accumulator) has become the standard composition point: split-K reduce (05), prefix-node merge (06), speculative repair (27), coverage checks (23). A kernel that exposes it can take all four.
9. Model shape has moved under the kernels. In current small hybrids the paged full-attention kernel serves a sixth to a quarter of the layers (32, 36). Windowed and recurrent layers are the common case.
10. Headline numbers need their baselines read. Three sources here quote a large factor against a weak baseline or a theoretical estimate (09, 29, 32), and several contain internal inconsistencies, noted in their `conflicts` lines.

### A-ATTN.5 Gaps, and sources found but not read

- Not read, fetch failed: "Thin Keys, Full Values: Reducing KV Cache via Low-Dimensional Attention Selection" (arXiv 2603.04427).
- Not read, cited by a source above: the vLLM unified Triton attention kernel paper (arXiv 2511.11581) that vllm-metal ports; "SPIN: Shadow Predictive Indexer for Sparse Attention" (arXiv 2610.09025; only its blog was read); the DeepSeek-V4 technical report; the hybrid KV cache manager paper cited by vLLM (arXiv 2503.18292).
- Found by search, not read: "Vegas: Self-Speculative Decoding with Verification-Guided Sparse Attention" (arXiv 2602.07223) and "Accelerate Speculative Decoding with Sparse Computation in Verification" (arXiv 2512.21911), both for A-SPEC; "Adaptive Memory Decay for Log-Linear Attention" (arXiv 2605.06946); "Bilateral Log-Linear Attention" (arXiv 2611.18974); "KV Cache Optimization Strategies for Scalable and Efficient LLM Inference" (Yichun Xu, Navjot K. Khaira, Tejinder Singh; arXiv 2603.20397v1), a survey read only for its taxonomy.
- No source found: a published prefill attention kernel for Apple GPUs with measurements against MLX's (only an unreviewed package, 37); any paper that requires bitwise equality between a paged kernel and a reference, as the engine's S1 gate does (the closest are 21 at full coverage, within one bf16 ulp, and 05, within FP16 tolerance); Mamba2 decode kernels on Metal; multi-sequence varlen decode that is bitwise equal to per-sequence results.
- Full-text reading still owed before any decision rests on them: 08 (kernel and calibration details), 13 (appendix with hardware and limits), 33 (appendix), and every block whose `date` is marked unknown.
