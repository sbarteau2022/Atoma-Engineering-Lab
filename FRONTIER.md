# FRONTIER.md

Frontier literature document for the One Mind system (ONE_MIND.md §4.7). One file, grouped by aspect id (§4.0.1). It holds summaries of other people's work and nothing else. Every claim below is **EXTERNAL**: reported by others, never a result of this system, never cited in ONE_MIND.md §9. Decisions drawn from it are made in ONE_MIND.md §4.6 and §6, not here.

Each aspect section is written by its own deepdive session. Sections are independent; a session edits only its own section.

---

## A-DET — Determinism and batch invariance

Scope (ONE_MIND.md §4.0.1): row-invariant kernels, reproducible reductions, exact verify paths; plus replay and reproducibility where they depend on the engine. Our source components: engine determinism gates and lesson L13.

### A-DET.0 Search record

| Field | Value |
|---|---|
| Date of search | 2026-12-12 |
| Date window | 2025-01 to 2026-12 (one foundational 2025 blog post and two 2025 papers kept because the 2026 work is built on them) |
| Sources | Web search over arXiv, conference pages (NeurIPS 2025, ICML 2026, MLSys 2026), vLLM documentation, vendor and personal blogs |
| Query terms | batch-invariant kernels deterministic LLM inference; bitwise reproducible LLM inference across hardware; floating point non-associativity GPU; verifiable inference nondeterminism; deterministic replay LLM agent; speculative decoding lossless bitwise verification; KV cache prefill decode divergence; tensor parallel invariant kernels; Apple Silicon Metal MLX nondeterminism |
| Entries | 27 summaries, LIT-A-DET-01 to LIT-A-DET-27 |
| Reading depth | arXiv was not reachable directly from the session. Every page was read through a fetch tool that returns the first ~40k characters verbatim and an extracted summary of the rest. Numbers that come only from that extracted summary are marked **‡** and must be re-checked against the PDF before they are relied on in a preregistration. LIT-A-DET-16 was read at abstract level only (the full text was rate limited). |
| Not reproduced | Nothing in this section has been reproduced by us. Every `repro` field says so. |

Named but not read (queued for a follow-up pass; ids marked ‡ were seen only in other papers' reference lists and are unverified): TOPLOC (arXiv:2501.16007); Atil et al., non-determinism of "deterministic" settings (arXiv:2408.04667 ‡); Srivastava, Arora and Boneh, optimistic verifiable training (NeurIPS 2024); DeepSeek-V4 report (arXiv:2606.19348 ‡); Zhong et al., VeXact / RL batch-invariant kernels (arXiv:2605.14220 ‡); margin-aware speculative verification (arXiv:2601.15498 ‡); Qi et al., FP16 vs BF16 (arXiv:2510.26788 ‡); Khatchadourian, DFAH (arXiv:2601.15322 ‡); Causal Agent Replay (arXiv:2606.08275); prefix-invariant low-precision fast matmul (arXiv:2609.39816); SGLang deterministic-inference blog post; Demmel and Nguyen, reproducible summation (ARITH 2013) and ReproBLAS.

### A-DET.1 The frontier at a glance (EXTERNAL claims only)

| Question | What the literature reports | Entries |
|---|---|---|
| Why is temperature-0 inference not reproducible? | Not concurrency. Kernels pick a reduction order from the batch shape (split-K matmul, split-KV attention, split RMSNorm), and float addition is not associative. Load decides batch shape, so load decides bits. | 01, 02, 03 |
| Cheapest same-hardware batch invariance | Three families: (a) batch-invariant kernels everywhere (vLLM, SGLang; 1.6× to 10× stock per the Detent paper); (b) pin the kernel *selection* and keep fast kernels (Detent, 1.04–1.17× stock; Vosti, formally specified); (c) fast path plus verified recomputation (LLM-42, MarginGate) or fixed-shape padding (CoRun). | 05–11 |
| Invariance across prefill/decode, chunking and prefix reuse | Production deterministic modes were shown to fail it on some models; one system specifies and proves it (KV entry equals cold recompute). | 10, 04 |
| Invariance across tensor-parallel sizes | Needs a fixed reduction tree shared by intra-GPU matmul and inter-GPU all-reduce. | 11 |
| Bit identity across GPU generations and CPU | Two routes: pin IEEE FMA paths and avoid tensor-core accumulation (12); or leave floats entirely for exact integer or fixed-point arithmetic (15, 16). A third line reproduces the GPU's undocumented tensor-core rounding on a CPU (13, 14). | 12–18 |
| Is a speculative verify pass the same decode? | No. A wider pass rounds differently from a width-1 pass; about 40% of first divergences sit on exact bf16 logit ties. Exactness returns only when verify and decode use the same shape, or after full width-1 recomputation. | 19, 20, 21 |
| What if bit identity is not available? | Statistical verification against a seeded sampler (DiFR). | 22 |
| Replay above the engine | Token-wise trace replay for fair serving benchmarks; boundary record and cut-point replay for agents; replay admission depends on which state and randomness are controlled. | 23, 24, 25 |
| Apple Silicon / Metal | Almost nothing: one blog post measuring MLX batch variance, one paper showing a Metal integer GEMM bit-identical to CPU, one CPU simulator timed on an M4 Pro. No paper reports batch-invariant float kernels on Metal. | 27, 15, 13 |

Gaps the literature leaves open (observations about the sources, not decisions): no published work on batch-invariant float kernels in Metal Shading Language; no production engine that combines lossless speculation with a verify path proven bitwise equal to decode (19 is a Python loop on one GPU); no paper covers determinism for linear-attention or gated-delta recurrent state (Vosti excludes linear-attention and MoE); the selection-pinning systems (09, 10) do not publish Apple Silicon numbers and one of them publishes no code.

### A-DET.2 Root cause and measurement

#### LIT-A-DET-01 — Defeating Nondeterminism in LLM Inference

```text
id            LIT-A-DET-01
aspect        A-DET (also A-ATTN, A-KERN)
title         Defeating Nondeterminism in LLM Inference
authors       Horace He, in collaboration with others at Thinking Machines Lab
venue         Thinking Machines Lab blog ("Connectionism"); DOI 10.64434/tml.20250910 ‡
date          2025-09-10; read 2026-12-12 (stored copy)
links         https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/ ; code https://github.com/thinking-machines-lab/batch_invariant_ops (commit unknown)
evidence      technical report (blog post with code)
claims        Root cause is lack of batch invariance, not concurrency: a typical forward pass has no atomic adds; kernels change reduction strategy with batch size and server load sets batch size. Three kernels need invariant versions: RMSNorm (split reduction at small batch), matmul (split-K, tensor-core instruction choice, small-batch padding; one fixed config costs "about 20%" vs cuBLAS), attention (breaks when the KV cache is reduced separately from current tokens under chunked prefill or prefix caching; fix is to update KV cache and page table before the attention kernel, and to fix the split SIZE not the split COUNT ‡, e.g. KV length 1000 → three splits of 256 and one of 232). Experiment ‡: Qwen3-235B-A22B-Instruct-2507, temperature 0, 1000 completions of 1000 tokens gave 80 unique outputs, first divergence at token 103; with batch-invariant kernels all 1000 identical. Cost ‡ (Qwen-3-8B, one GPU, 1000 sequences): vLLM default 26 s, unoptimized deterministic 55 s, with improved attention kernel 42 s. Bitwise-identical sampler and trainer gave 0 KL "true on-policy" RL ‡.
value_to_us   Defines the property our determinism mode claims (`Mode::Deterministic`, "identical outputs across batch shapes") and the three kernel classes any G-INF-1 / G-INF-3 audit must cover. The fixed-split-size rule and "update KV before attention" bear directly on paged decode and chunked prefill (A-ATTN, stage I3).
disposition   adopt — as the definition of batch invariance and the kernel checklist; already the cited basis of the engine design.
repro         code public; weights are public models; not reproduced by us
conflicts     LIT-A-DET-10 and -09 show kernel invariance alone is not sufficient end to end; LIT-A-DET-11 shows it does not cover tensor-parallel size; LIT-A-DET-14 argues the ~20% cost is avoidable for verification.
read_by       Claude cloud session (model id not recorded in repo files), 2026-12-12; first part verbatim, experiments via extraction summary
```

Value: the cleanest statement of the invariant. A kernel is batch-invariant when the reduction order for each element does not depend on batch size; invariance breaks only when batch size changes the reduction strategy. Everything after 2025 in this section is an argument about how to get that property at lower cost or wider scope.

#### LIT-A-DET-02 — Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference

```text
id            LIT-A-DET-02
aspect        A-DET
title         Understanding and Mitigating Numerical Sources of Nondeterminism in LLM Inference
authors       Jiayi Yuan, Hao Li, Xinheng Ding, Wenya Xie, Yu-Jhe Li, Wentian Zhao, Kun Wan, Jing Shi, Xia Hu, Zirui Liu
venue         arXiv:2506.09501v2; NeurIPS 2025 (oral)
date          first posted 2025-06-11; v2 2025-10-24 read
links         https://arxiv.org/abs/2506.09501 ; code https://github.com/nanomaoli/llm_reproducibility (commit unknown)
evidence      peer reviewed
claims        Under BF16 greedy decoding DeepSeek-R1-Distill-Qwen-7B shows "up to 9% variation in accuracy and 9,000 tokens difference in response length" across GPU count, GPU type and eval batch size. Setup: 12 configs = {L40S, A100} × {2, 4 GPUs} × batch {8, 16, 32}, vLLM. Std of accuracy BF16 / FP16 / FP32 on AIME'24: 9.15% / 5.74% / 0. LayerCast keeps weights in 16-bit and computes in FP32; reported as close to FP32 stability with ~34% less memory than FP32 ‡. Guarantee is empirical, not bitwise.
value_to_us   Evidence that reasoning-length outputs amplify last-bit differences, which is the case our long-horizon harness lives in. LayerCast is the reference "more precision" mitigation and a baseline for any claim that invariance beats precision.
disposition   baseline — precision-based mitigation to compare against kernel invariance; not a route to bitwise gates.
repro         code public (vLLM patch); not reproduced by us
conflicts     LIT-A-DET-12 reports being 1.17–3.1× faster than this style of FP32-compute mitigation with bit identity across three GPU generations; the paper's own text and Table 9 disagree on one FP32 divergence figure ‡.
read_by       Claude cloud session, 2026-12-12; abstract and first sections verbatim, later tables via summary
```

Value: quantifies the downstream damage (accuracy and length variance), and shows FP32 reduces but does not formally remove divergence. Higher precision narrows ties; it does not make order irrelevant.

#### LIT-A-DET-03 — Beyond Reproducibility: Token Probabilities Expose Large Language Model Nondeterminism

```text
id            LIT-A-DET-03
aspect        A-DET
title         Beyond Reproducibility: Token Probabilities Expose Large Language Model Nondeterminism
authors       Tairan Fu, Gonzalo Martínez, Javier Conde, Carlos Arriaga, Pedro Reviriego, Xiuyuan Qi, Shanshan Liu
venue         arXiv:2601.06118v1; abstract page lists journal reference IEEE Transactions on Computers 2026 (not verified)
date          first posted 2026-01-03; v1 read
links         https://arxiv.org/abs/2601.06118 ; code https://github.com/aMa2210/llm-nondeterminism/ (commit unknown)
evidence      preprint (journal reference unverified)
claims        Measures per-token probability spread over 50 runs instead of text diffs. About 90% of probabilities vary by less than 0.01% and roughly 1% reach 5%; effects concentrate at mid-range probabilities. Batch size is the factor that induces nondeterminism on a single GPU. Hardware: NVIDIA A100, RTX A6000, H200 and Huawei Ascend-910. BF16, temperature 1, MMLU prompts, batch sizes 2–16.
value_to_us   A measurement method: compare probabilities up to first divergence, not only decoded text. Useful as a diagnostic when a bitwise gate fails and we need to size the error.
disposition   idea only — diagnostic metric; no mitigation offered.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session, 2026-12-12; PDF verbatim through section 6
```

#### LIT-A-DET-04 — The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference

```text
id            LIT-A-DET-04
aspect        A-DET, A-PREFIX
title         The Illusion of Equivalence: Systematic FP16 Divergence in KV-Cached Autoregressive Inference
authors       Ranjith Chodavarapu, Lei Xu
venue         arXiv:2604.15409v1
date          first posted 2026-04-16; v1 read
links         https://arxiv.org/abs/2604.15409 ; code unknown
evidence      preprint
claims        Cache-ON and cache-OFF (full recompute) decoding under FP16 give different tokens in 100% of run pairs across 3 models × 3 decoding strategies (n = 3,500 each), greedy included; FP32 gives 0.0 flip rate. Hardware: one H100 NVL, PyTorch 2.5.1, HF Transformers 4.53.0, custom loop, cuBLAS deterministic flags set. Cause stated as FP16 accumulation order differing between the two paths. Only fix offered is FP32.
value_to_us   States the failure our G-INF-2 and prefix-reuse gates must exclude: a KV-cached path is a different reduction order from recompute unless the engine makes it the same. Shows a stock stack does not give this for free.
disposition   idea only — a warning and a test shape (cache vs cold recompute); the paper's fix (FP32) is not ours.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-10 achieves bitwise equality between cached and cold paths in BF16 by construction, so the divergence is an implementation property, not a law. The paper's Table 1 (KL ≈ 10–13) and Table 2 (KL ≈ 0.11 ‡) are not reconciled on the page; treat magnitudes with caution.
read_by       Claude cloud session, 2026-12-12; first sections verbatim, Table 2 via summary
```

### A-DET.3 Batch-invariant serving on one hardware configuration

#### LIT-A-DET-05 — vLLM batch invariance (shipping implementation)

```text
id            LIT-A-DET-05
aspect        A-DET, A-MLX (baseline engine)
title         Batch invariance (vLLM documentation, "latest" developer preview)
authors       vLLM project contributors
venue         project documentation; tracking issue vllm-project/vllm #27433
date          page read 2026-12-12; no version label on the page (earliest docs page seen in search: v0.12.0)
links         https://docs.vllm.ai/en/latest/features/batch_invariance/
evidence      code only (documentation of a shipping feature)
claims        "Batch invariance is currently in beta." Enabled with env var VLLM_BATCH_INVARIANT=1. Hardware: NVIDIA GPUs with compute capability 8.0+, AMD Instinct (gfx90a, gfx942, gfx950), Intel XPU with the Triton attention backend. Deterministic output "regardless of batch size or order" on a validated model list ‡ (DeepSeek, Qwen3, Llama 3, Gemma 2, GPT-OSS and others). Limits ‡: some tensor-parallel all-reduce sizes unsupported; FlashInfer, AITER and QuickReduce all-reduce disabled under tensor parallelism; one model family excluded from the decode-vs-prefill test. "May impact performance"; no number given.
value_to_us   The best-documented shipping implementation and the natural same-hardware baseline for PR-INF-1 on CUDA. No Apple Silicon support is listed, so vllm-metal's determinism status is unknown from this page.
disposition   baseline — deterministic-mode comparator on T-CUDA.
repro         code public; not reproduced by us
conflicts     LIT-A-DET-10 reports this mode failing bitwise tests on Gemma3-4B; LIT-A-DET-09 and -08 report it at 2.83–10.3× stock latency and up to 74% throughput loss.
read_by       Claude cloud session, 2026-12-12; header verbatim, model list and limits via summary
```

#### LIT-A-DET-06 — LLM-42: Enabling Determinism in LLM Inference with Verified Speculation

```text
id            LIT-A-DET-06
aspect        A-DET, A-SPEC
title         LLM-42: Enabling Determinism in LLM Inference with Verified Speculation
authors       Raja Gond, Aditya K Kamath, Ramachandran Ramjee, Ashish Panwar
venue         arXiv:2601.17768v2 (cited by LIT-A-DET-10 as SOSP 2026 ‡; not confirmed on the arXiv page)
date          first posted 2026-01-25; v2 2026-01-30 read
links         https://arxiv.org/abs/2601.17768 ; code announced at https://github.com/microsoft/llm-42 (not checked; commit unknown)
evidence      preprint
claims        Decode-verify-rollback: decode on the fast non-deterministic path, then replay a fixed-size window of T tokens through a verifier whose input shape and reduction schedule are fixed; on mismatch roll back to the last matching token; verifier KV entries overwrite decode-phase KV. Kernel audit: cuBLAS GEMM and RMSNorm are position-invariant but not batch-invariant; FlashAttention-3 with num_splits=1 is both; ring all-reduce is neither. Costs of the alternative: batch-invariant Triton GEMM 194 vs cuBLAS up to 527 TFLOPS ("a slowdown of 63%"); SGLang deterministic mode up to 56% overhead. With 1 of 11 requests deterministic LLM-42 reaches 911 tokens/s, 2.2× SGLang deterministic and within 3% of the non-deterministic best case. More than half of requests finish with no rollback. Built on SGLang; hardware four H100 ‡. Recomputed tokens 6.81% at window 32, 46.41% at window 256 ‡.
value_to_us   The same shape as our speculation design: a fast path, an exact verify, a bitwise rollback of KV (G-INF-3). Its distinction between position-invariant and batch-invariant kernels is the right vocabulary for the engine's row-invariance evidence. Its weakness is ours to avoid: prefill and decode are not mutually invariant, so prefix-cache sharing is unsupported ‡.
disposition   challenger arm — "selective determinism by verified recomputation" as an alternative to always-invariant kernels; compare against the engine's deterministic mode on cost per deterministic token.
repro         code announced; not reproduced by us
conflicts     LIT-A-DET-08 reports LLM-42 rollback ratios of 17.94–45.41% ‡ on other models; LIT-A-DET-09 reports a ported LLM-42 at 1.15–1.20× its own latency ‡; LIT-A-DET-07 cuts its overhead with a margin gate.
read_by       Claude cloud session, 2026-12-12; sections 1–4.1 verbatim, evaluation via summary
```

#### LIT-A-DET-07 — MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference

```text
id            LIT-A-DET-07
aspect        A-DET, A-SPEC
title         MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference
authors       Kexin Chu, Yang Zhou, Wei Zhang
venue         arXiv:2605.30218v1
date          first posted 2026-05-28; v1 read
links         https://arxiv.org/abs/2605.30218 ; code unknown
evidence      preprint
claims        Run the default BF16 batched step; if the top-1 minus top-2 logit margin is below a per-model threshold τ, run a deterministic verifier and, if the token differs, emit the verifier token and overwrite only the current K/V column. Batch-induced token flips occur at 0.3–1.3% of steps; the final-layer K/V perturbation spikes 41× (K) and 44× (V) at the first divergence on Llama-3.1-8B. 100% sequence-level determinism on MATH500 at trigger rates of 4.90% (Llama-3.2-1B, +9.3% over BF16) to 49.50% (DSR1-Distill-Qwen-7B, +84.5%); on Llama-3.1-8B +29.0% vs LLM-42's +64.6%. τ is chosen by sweep as the smallest tested value reaching 100% on MATH500. Hardware A6000, batch 8; greedy only.
value_to_us   Shows that token flips are a near-tie phenomenon, which is exactly lesson L13. But its guarantee is empirical: τ is calibrated on a dataset, and earlier K/V columns (computed on the non-invariant path) are never repaired, so state is not bitwise equal to a reference even when tokens are.
disposition   idea only — margin as a cheap trigger for extra checking; rejected as a basis for bitwise gates because the guarantee is statistical and token-level, not state-level.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-19 finds every first divergence within a 0.375 margin on its setup but also shows gated repair with a stale cache still differs on 58 of 100 prompts; only a full width-1 rebuild reaches 0.
read_by       Claude cloud session, 2026-12-12; title through section 4.4 verbatim
```

#### LIT-A-DET-08 — CoRun: Padding is Simple and Efficient for Deterministic LLM Inference

```text
id            LIT-A-DET-08
aspect        A-DET, A-SCHED
title         CoRun: Padding is Simple and Efficient for Deterministic LLM Inference
authors       Shiju Zhao, Jiacheng Yang, Qihang Chen, Junhao Hu, Jiaqi Zheng, Guihai Chen, Xusheng Chen
venue         arXiv:2608.14376v1
date          first posted 2026-08-14; v1 read
links         https://arxiv.org/abs/2608.14376 ; code unknown
evidence      preprint
claims        Most kernels are position-invariant but not batch-invariant, so fix the shape instead of the kernel. Isolated prefill (each prefill is its own batch of one, keeps split-KV); fixed-shape decode (one CUDA graph captured for 256 query tokens, unused slots masked padding, split-KV disabled); fixed-tree collectives; RNG bound to the request, not the batch slot. Throughput +15–324% over vLLM batch-invariant mode; one decode step at batch 32: standard 19.4 ms, batch-invariant 88.4 ms, CoRun 32.6 ms. Batch-invariant kernels are 2.12–5.61× slower for mean/RMSNorm/softmax and up to 36.2× for matmul at batch 32. Implemented in vLLM 0.25.0 on Qwen3-235B-A22B, DeepSeek-V3, Hy3; hardware not stated. Contract excludes other hardware, kernel versions, numeric formats and tensor-parallel degrees.
value_to_us   The scheduler can buy invariance: a fixed decode shape with masked padding makes fast kernels invariant in practice. Our ABI v3 design already flags the catch (padded rows must be masked out of K/V writes and recurrent state, and bucket changes alter summation order), so this is a costed version of a path we considered. Request-bound RNG matches `derive_seed(request_seed, seq_id, step)`.
disposition   challenger arm — fixed-shape decode vs row-invariant kernels at low and high concurrency; the paper itself says padding loses at low concurrency.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-09 lists CoRun among deterministic modes it outperforms without padding; its LLM-42 rollback figures ‡ are far above those in LIT-A-DET-06.
read_by       Claude cloud session, 2026-12-12; PDF first ~40k characters verbatim, ablations via summary
```

#### LIT-A-DET-09 — Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed

```text
id            LIT-A-DET-09
aspect        A-DET, A-KERN, A-ADAPT
title         Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed
authors       Peixu Xin, Runchuan Feng, Jiazhen Guo, Kan Wu, Ming Yin
venue         arXiv:2611.10611v1
date          first posted 2026-11-07; v1 read
links         https://arxiv.org/abs/2611.10611 ; code unknown
evidence      preprint
claims        Batch dependence enters through kernel SELECTION, not only kernel arithmetic: FlashAttention-3 split count and tile width, fused-MoE config row chosen by batch token count, all-reduce algorithm chosen by message bytes, the prefill/decode division. Sufficient condition: batch-invariant kernels plus selection invariance imply end-to-end invariance. A small DSL (SelIR) describes each selection; a solver finds the minimum set of knobs to pin (min vertex cut) and their legal values; at runtime every new input combination is checked and the engine stops with an error if a requirement fails. Tuned per load: 1.04–1.17× stock latency per output token, against 1.67–10.3× for existing deterministic modes (abstract; the introduction says 1.59–6.34× for SGLang and 2.83–10.3× for vLLM). Changing only load changes SGLang stock's GSM8K answer on 33 of 1,319 problems. Two FA3 tile widths disagree on 31 of 32 logprobs. Seeded RL rollouts up to Llama-3.1-70B replay bit for bit at 1.03× stock rollout time. Hardware four H100 with tensor parallelism ‡; SGLang 2026 dev build and vLLM 0.26.0 ‡.
value_to_us   The most relevant design idea in this section for Pillar A. Our plan pre-warms "kernel variants per governor band" (ONE_MIND.md §3.4, G-INF-4) and `om-discover` selects kernels and policy per model. Each such selection is a place where load can change bits. Detent's rule is that a selection may depend on the model and the deployment, never on the batch, and that an unseen combination fails loud, which is our fail-loud rule applied to determinism.
disposition   adopt (the principle) — selection invariance as a named contract for every kernel or policy choice; idea only for SelIR and the solver, since no code is public.
repro         code not found; not reproduced by us
conflicts     Guarantee holds only for one deployment, engine version, model and "commitment tuple"; cross-tensor-parallel invariance needs LIT-A-DET-11. Abstract and introduction disagree on the lower bound of competitor overhead.
read_by       Claude cloud session, 2026-12-12; sections 1–3 verbatim, evaluation via summary
```

Value: a second axis beside kernel arithmetic. A system can ship perfectly invariant kernels and still be load-dependent because a dispatcher picks among them by batch.

#### LIT-A-DET-10 — Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference

```text
id            LIT-A-DET-10
aspect        A-DET, A-PREFIX, A-SCHED
title         Vosti: Specifying, Implementing, and Verifying Deterministic LLM Inference
authors       Jianxing Qin, Alexander Du, Danfeng Zhang, Matthew Lentz, Danyang Zhuo
venue         arXiv:2609.38981v1
date          first posted 2026-09-30; v1 read
links         https://arxiv.org/abs/2609.38981 ; code https://github.com/QDelta/Vosti ‡ (commit unknown)
evidence      preprint
claims        A system-level specification: for a fixed configuration W (weights, dtypes, platform, implementation), the per-request views of two executions with the same prompt and sampler state must be prefix-comparable with equal logit bit patterns and tokens. Test matrix of four execution variations — batch composition, chunked prefill, prefill vs decode (P–D), prefix reuse — on one H200 in BF16. On Llama3.1-8B, vLLM default matches 177/296, 49/90, 53/384, 3/14; vLLM invariant modes and SGLang Det. FA3 pass all; SGLang Det. Triton fails P–D (3/384). On Gemma3-4B every production deterministic configuration fails some category (e.g. vLLM Inv. Triton 242/296, 0/90, 192/384, 13/14). Vosti passes all 5,488 comparisons across seven Llama and Gemma models. Engine in Rust with Verus proofs; kernels in Triton; kernel choices bound at init and independent of runtime state ("rejects a missing configuration rather than autotuning"); exact prefix matching by rolling hash then exact token-and-parent check; a Verus inductive proof that every live or retained reusable KV entry equals the cold-recompute value; an SMT (Z3) verifier that a kernel performs the same operations in the same order for a packed run and a singleton run. Decode throughput 1.36–3.19× vLLM's batch-invariant modes on an H200; still slower than default modes and SGLang deterministic modes. Baselines vLLM 0.28.0 and SGLang 0.5.19.
value_to_us   The closest published system to our engine's architecture: Rust control plane, exact-prefix paged KV keyed by hashes, fixed kernel choice. Its Definition 2.1 is a ready statement of what G-DET and G-INF-1 mean at the request level, and its four-way matrix (batch, chunk, P–D, prefix) is a gate battery we can run against the reference oracle and the native engine. Its KV theorem is the property our `pages.rs` chain hashes are meant to protect.
disposition   adopt — the specification and the four-variation test matrix as the definition of engine-level determinism; challenger arm — machine-checked proof of the KV invariant (Verus) for the Rust page table, to be weighed at I6.
repro         code reported public ‡; not reproduced by us
conflicts     Contradicts the assumption that enabling a production deterministic mode is enough (LIT-A-DET-05). Scope limits ‡: single GPU, no linear-attention or MoE models, no cross-hardware claim; "passing does not establish determinism beyond the tested cases"; determinism is not functional correctness.
read_by       Claude cloud session, 2026-12-12; sections 1–5.3 verbatim, evaluation detail via summary
```

Value: turns "deterministic" from a flag into a checkable contract, and shows by test that two shipping deterministic modes do not meet it on every model.

#### LIT-A-DET-11 — Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch

```text
id            LIT-A-DET-11
aspect        A-DET, A-KERN
title         Deterministic Inference across Tensor Parallel Sizes That Eliminates Training-Inference Mismatch
authors       Ziyang Zhang, Xinheng Ding, Jiayi Yuan, Rixin Liu, Huizi Mao, Jiarong Xing, Zirui Liu
venue         arXiv:2511.17826v2; ICML 2026 (PMLR 306:155026-155042)
date          first posted 2025-11-21; v2 2026-05-29 read
links         https://arxiv.org/abs/2511.17826 ; https://proceedings.mlr.press/v306/zhang26ag.html ; code https://github.com/nanomaoli/llm_reproducibility (commit unknown)
evidence      peer reviewed
claims        Batch-invariant ops (BIO) alone do not give identical output across tensor-parallel (TP) sizes, because row-parallel layers reduce locally then across GPUs. Tree-Based Invariant Kernels (TBIK): a Triton matmul that reduces K-tiles through a fixed binary tree, and an all-reduce that follows the same tree, so the accumulation order is independent of TP size. Unique outputs across 12 configs (TP 1/2/4/8 × batch 8/16/32, L40S, seeded sampling): BF16 9–12, BIO about 7–8, BIO+TBIK exactly 1 in every row, with zero probability divergence. Cost: tree matmul reaches 63% of cuBLAS (about 120 vs 190 TFLOPS in BF16); end to end on Qwen3-8B, four H20, TP=4: BIO+TBIK 22–63% over BF16. RL on GSM8K: zero KL between rollout and training, final Pass@1 0.73 vs 0.68 (BIO) vs 0.60 (BF16).
value_to_us   Not needed on T-M1 or a single Mac. It becomes the known method the day the engine spans devices on T-CUDA, and the general lesson holds on one device too: a reduction is only reproducible if its tree is fixed independently of how the work is partitioned.
disposition   idea only for now — adopt when multi-device execution enters the plan; fixed-tree reduction is the design rule to carry.
repro         code public; not reproduced by us
conflicts     Authors call the kernel a demonstration and the all-reduce sub-optimal; no cross-hardware claim; quantized types are future work.
read_by       Claude cloud session, 2026-12-12; main text verbatim, appendices via summary
```

### A-DET.4 Bit identity across hardware

#### LIT-A-DET-12 — Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures

```text
id            LIT-A-DET-12
aspect        A-DET, A-KERN
title         Accelerating the Mitigation of LLM Inference Nondeterminism Across GPU Architectures
authors       Liam Cooper, Shinnung Jeong, Hyeran Jeon, Jeffrey Young, Hyesoon Kim
venue         arXiv:2609.25624v1
date          first posted 2026-09-22; v1 read
links         https://arxiv.org/abs/2609.25624 ; code unknown
evidence      preprint
claims        Root cause "floating-point non-associativity combined with hardware-dependent kernel selection", plus unspecified tensor-core arithmetic. A Triton GEMM that upcasts BF16 weights to FP32 in registers, uses IEEE FMA only (no tensor-core FP32 accumulation), compile-time configs chosen by shape with no autotuning, and a deterministic split-K where the split count is a pure function of K and partials are summed in ascending order with no atomics. The same autotune search on A100, L40S and H100 picks the same config for only 3 of 9 shapes. 1.17–3.1× faster end to end than the prior FP32-compute mitigation; weight-memory traffic halved. GEMM outputs bit-identical on A100 / L40S / H100 across seven shapes ‡; cross-GPU answer differences drop from 30.81–100% (BF16) to zero in all but one cell (0.08%, traced to unpinned attention on H100) ‡. vLLM 0.8, greedy, batch 32 ‡.
value_to_us   The float route to cross-generation identity on CUDA: avoid tensor-core accumulation, pin FMA, make the split a function of the problem and never of the device. Relevant to the question of whether G-INF-1 (bitwise equal to the CPU oracle) is even achievable on CUDA with tensor cores; this paper says yes for linear layers if tensor-core accumulate is avoided.
disposition   challenger arm (T-CUDA) — IEEE-FMA-only GEMM as the candidate for oracle-equal linear layers.
repro         code not found; not reproduced by us
conflicts     Attention, RoPE, norm and sampler are left unpinned ‡, so end-to-end identity is not complete; cross-vendor is open. LIT-A-DET-13/-14 take the opposite route (emulate tensor cores instead of avoiding them).
read_by       Claude cloud session, 2026-12-12; first sections verbatim, results via summary
```

#### LIT-A-DET-13 — Hawkeye: Reproducing GPU-Level Non-Determinism

```text
id            LIT-A-DET-13
aspect        A-DET, A-KERN
title         Hawkeye: Reproducing GPU-Level Non-Determinism
authors       Erez Badash, Dan Boneh, Ilan Komargodski, Megha Srivastava
venue         arXiv:2603.20421v2; MLSys 2026 (Proceedings of Machine Learning and Systems 8, pp. 1830-1842)
date          first posted 2026-03-20; v2 2026-05-15 read
links         https://arxiv.org/abs/2603.20421 ; code https://github.com/badasherez/gpu-simulator (commit unknown)
evidence      peer reviewed
claims        Reverse-engineers NVIDIA Tensor Core matmul so a CPU reproduces GPU results bit for bit. Findings: Ampere FP16 sums 16 products in two groups of eight; Hopper sums all 16 plus the accumulator in one stage with a 25-bit internal mantissa (24 on Ampere); alignment shifts and final conversion truncate toward zero rather than round to nearest; products are not normalized before accumulation. An FP16 dot product can give 0 on an L40S and 0.0020 on an A100. 100% bit-exact replication across 100,000 random 16×16 matmuls (FP16, BF16, FP8 E4M3; Ampere, Lovelace, Hopper). CPU simulator cost: a 4096×4096 matmul takes 47–53 s on an Apple M4 Pro CPU. No LLM-level evaluation.
value_to_us   Explains why a plain CPU reference oracle cannot be bitwise equal to a tensor-core GPU path: the GPU does not implement IEEE accumulation. For G-INF-1 on T-CUDA the choice is to avoid tensor-core accumulate (LIT-A-DET-12) or to make the oracle emulate it (this paper). On Metal the equivalent facts are unpublished, which is a gap we would have to measure ourselves.
disposition   idea only — oracle design input for the CUDA tier; no bearing on T-M1.
repro         code public; not reproduced by us
conflicts     LIT-A-DET-14 extends the same approach to whole models and claims no throughput cost on the GPU side.
read_by       Claude cloud session, 2026-12-12; PDF read in full
```

#### LIT-A-DET-14 — Bit-Exact AI Inference Verification Without Performance Tradeoffs

```text
id            LIT-A-DET-14
aspect        A-DET
title         Bit-Exact AI Inference Verification Without Performance Tradeoffs
authors       Naci Cankaya
venue         arXiv:2606.00279v2
date          first posted 2026-05-29; v2 2026-06-05 read
links         https://arxiv.org/abs/2606.00279 ; code https://github.com/NaciCankaya/hardware_rounding_error_predictor and https://github.com/NaciCankaya/Floating_point_noise_GPU_verification (commits unknown)
evidence      preprint
claims        Separates true nondeterminism (atomics) from non-invariance (deterministic but shape-dependent reduction trees). Atomics are "the sole source of genuine non-determinism" found, limited to specific integer de-quantization kernels (e.g. vLLM's GPTQ path). Unmodified vLLM 0.11.2 and HF Transformers 4.57.3 are bit-identical when GPU SKU, software stack, quantization, kernel, tensor-parallel rank and batch size per forward pass are held fixed and recorded. A CPU emulator that "models every rounding decision" predicts GPU outputs: 0 BF16 differences on Qwen3-4B FFN across A100, L40, L40S, H100 ‡ and 0 of about 71M attention elements at 4,000 tokens ‡. Cross-architecture L2 distance without emulation 0.450–0.576 ‡. Verification cost 3–275 server CPUs before 10× overhead ‡.
value_to_us   Two points. First, a taxonomy: our audits should separate "racy" from "shape-dependent" causes, and int4 de-quantization kernels are where true races were found, which bears on the engine's int4 work. Second, an alternative contract: instead of forcing invariance, record the batch shape per step in the receipt and replay under the same shape. Our step receipts could carry enough to do that.
disposition   idea only — receipt contents (record shape and kernel identity per step) and the racy-vs-shape-dependent audit split.
repro         code public; not reproduced by us
conflicts     Takes the opposite position to LIT-A-DET-01 on whether invariant kernels are needed; MoE not covered by the emulator ‡; NVIDIA only; sampling out of scope ‡.
read_by       Claude cloud session, 2026-12-12; sections 1–2 verbatim, results via summary
```

#### LIT-A-DET-15 — Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence

```text
id            LIT-A-DET-15
aspect        A-DET, A-KERN, D-ARCH (fixed-point)
title         Deterministic, Reproducible Inference in Exact Integer Arithmetic, and Verifiable Distributed Inference as Its Consequence
authors       Sayed Amir Karim
venue         arXiv:2611.13730v1; DOI 10.5281/zenodo.23986737
date          first posted 2026-11-11 (paper header says 2026-11-05); v1 read
links         https://arxiv.org/abs/2611.13730 ; code https://github.com/pelloran-inc/tritify (Apache-2.0 ‡; commit to be fixed "at release")
evidence      preprint
claims        Leave floats entirely. Weights quantized once to balanced ternary with 12 trits (about 19 bits); activations requantized per tensor; i128 reference accumulators with an i64 fast path inside a proven range bound; RMSNorm via integer isqrt; GELU and softmax exp from integer lookup tables; top-k ties broken by index. Integer addition is associative, so SIMD and multithreaded reductions give identical bits. Each op has an integer forward and a float reference, with a gate reporting error, repeat-run determinism and SHA-256 of the output. Results: Qwen2.5-0.5B logits SHA-256 byte-identical between Apple M3 Max (NEON) and AMD EPYC 9454P (AVX-512), 509/512 argmax positions matching the float reference; a ternary GEMM bit-identical between M3 Max Metal and CPU; a 106.9B-parameter model split over three machines bit-identical to a single-host reference. Cost: "on general-purpose CPUs and GPUs the integer path is not a throughput win"; Qwen2.5-0.5B forward at seq 512 takes 11.4 s with SIMD and threads.
value_to_us   The only source with a Metal result: an integer GEMM shader bit-identical to the CPU on Apple Silicon. It is the published form of what our fixed-point crates (`om-fixed`, Q32.31 regulator, CORDIC) assume, and it is honest about the limits: whole-model GPU bit identity is "not yet", and full prefill vs incremental decode changed the integer output ‡ because per-tensor dynamic scales depend on the schedule. Exact arithmetic does not remove schedule dependence if a scale is data-dependent.
disposition   challenger arm — an exact-integer reference oracle (slow, portable, hash-comparable across tiers T-M1 / T-MAC / T-CUDA) beside the float oracle; idea only as a production path because the paper reports no speed parity.
repro         code public; not reproduced by us
conflicts     Agreement with float is within tolerance, not bitwise (3 of 512 argmax differ at near-ties). LIT-A-DET-16 claims bit-for-bit BF16 reconstruction in integers, a stronger fidelity claim.
read_by       Claude cloud session, 2026-12-12; first ~40k characters verbatim, later sections via summary
```

#### LIT-A-DET-16 — BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts

```text
id            LIT-A-DET-16
aspect        A-DET, C-HAR (receipts)
title         BitExact LLM: Cross-Hardware Bit-Identical BF16 Inference with Cryptographic Execution Receipts
authors       Yu Mao
venue         arXiv:2612.14014v1
date          first posted 2026-12-08; v1 abstract page read (full text NOT read: fetch was rate limited)
links         https://arxiv.org/abs/2612.14014 ; code https://github.com/mynotwo/bitexact-llm (commit unknown)
evidence      preprint
claims        (abstract only) BF16 weights decomposed bit for bit into three signed 8-bit integer limbs plus a sparse residual; projections and nonlinearities in overflow-checked fixed-point and integer arithmetic; deterministic integer Gumbel-max sampling. "0-bit logit and token divergence across H100 Triton, H100 cuBLAS, and x86_64 CPU verification" on seven Llama and Qwen checkpoints; mean logit error 137× to 5,015× closer to FP32 than standard BF16 with 100.0% top-1 agreement; eager decode 2.57–7.14 tok/s on H100. Receipts of about 2.5–3.7 KB: optional Ed25519 signature over an RFC 6962 SHA-256 Merkle root of per-token int64 logit digests; per-layer trace commitments with O(log L) bisection; a hash-chained append-only ledger.
value_to_us   Two things, both pending a full read. Integer sampling (Gumbel-max in integers) closes the last float in a deterministic sampler. The receipt design (Merkle root of per-token logit digests, layer commitments, bisection to the first diverging layer) is a concrete shape for G-DET's "byte-identical receipts" and for locating a divergence instead of only detecting one.
disposition   idea only — pending full read; throughput in single-digit tok/s rules it out as a serving path on the stated evidence.
repro         code public; not reproduced by us
conflicts     Says batch-invariant float kernels only pin schedules within one GPU family (consistent with LIT-A-DET-09, -10). Whether batch size, KV-cache and prefill/decode invariance were tested: unknown.
read_by       Claude cloud session, 2026-12-12; abstract only
```

#### LIT-A-DET-17 — EigenAI: Deterministic Inference, Verifiable Results

```text
id            LIT-A-DET-17
aspect        A-DET
title         EigenAI: Deterministic Inference, Verifiable Results
authors       David Ribeiro Alves, Vishnu Patankar, Matheus Pereira, Jamie Stephens, Nima Vaziri, Sreeram Kannan
venue         arXiv:2602.00182v1
date          first posted 2026-01-30; v1 read
links         https://arxiv.org/abs/2602.00182 ; code unknown
evidence      technical report (platform paper from the operator)
claims        "Bit-exact reproducibility on fixed GPU architectures using custom kernels, version-pinned drivers, and canonical reduction orders." Built on llama.cpp ‡ with quantized kernels, no float atomics, fixed thread order and a custom GEMM with a warp-level binary-tree reduction ‡. Across 10,000 runs on two H100 nodes all hashes matched; match rate 100% for same architecture, 0% for A100 vs H100 ‡; deterministic kernels keep 95–98% of cuBLAS throughput ‡. Verification is byte equality of outputs with a committee re-executing inside TEEs.
value_to_us   A second shipping-style system built on a C++ engine (llama.cpp), claiming near-stock speed for same-architecture bit identity. Its admission that A100 vs H100 never match is the practical boundary: same-architecture identity is engineering, cross-architecture identity needs one of the A-DET.4 routes.
disposition   baseline (weak) — claims are from the operator, code is not public, and batch-size coverage in the evaluation is unclear from what was read.
repro         code not found; not reproduced by us
conflicts     The 95–98% throughput figure ‡ is far better than the invariant-kernel costs in LIT-A-DET-06 and -08; it was read only through a summary and the setup (llama.cpp, quantized) differs.
read_by       Claude cloud session, 2026-12-12; sections 1–3 verbatim, evaluation via summary
```

#### LIT-A-DET-18 — Verde: Verification via Refereed Delegation for Machine Learning Programs

```text
id            LIT-A-DET-18
aspect        A-DET, C-HAR (dispute and replay)
title         Verde: Verification via Refereed Delegation for Machine Learning Programs
authors       Arasu Arun, Adam St. Arnaud, Alexey Titov, Brian Wilcox, Viktor Kolobarić, Marc Brinkmann, Oguzhan Ersoy, Ben Fielding, Joseph Bonneau
venue         arXiv:2502.19405v1
date          first posted 2025-02-26; v1 read
links         https://arxiv.org/abs/2502.19405 ; code https://github.com/gensyn-ai/repop-demo (demo of RepOps; commit unknown)
evidence      preprint
claims        RepOps: reproducible operators that fix the order of floating-point operations across hardware, e.g. matmul with the outer loops parallel and the k reduction strictly sequential; FP32 only; single GPU per setup. Overhead vs PyTorch+cuDNN: Llama-1B inference 58% on an A100 40 GB and 218% on a T4; Llama-8B inference 98% on an A100 80 GB. Verde: two executors and a referee bisect checkpoints to the first diverging step, then to the first diverging operator in a Merkle tree of graph-node hashes; re-execution cost under 6% with 20 checkpoints.
value_to_us   The oldest and simplest cross-hardware rule: sequential reduction in a fixed order is reproducible anywhere IEEE-754 is honored, at a real cost. It is what a CPU reference executor does. The bisection protocol over hashed checkpoints is the same idea as LIT-A-DET-16's layer commitments and fits replay from receipts (G-HAR-2, G-DET).
disposition   idea only — bisection over hashed state for divergence localization; RepOps as a description of the oracle, not a serving path.
repro         demo code public; not reproduced by us
conflicts     Its matmul overhead figures disagree between sections (under 30%, 30–60%, 60–70%). LIT-A-DET-13 shows tensor cores do not honor the IEEE assumption RepOps relies on.
read_by       Claude cloud session, 2026-12-12; HTML read in full
```

### A-DET.5 Exact verify paths (lesson L13)

#### LIT-A-DET-19 — Vega-Fafnir: Is Greedy Decoding the Same Decoding?

```text
id            LIT-A-DET-19
aspect        A-DET, A-SPEC
title         Vega-Fafnir: Is Greedy Decoding the Same Decoding? Where Rounding Noise in Speculative Verification Comes From and What Removing It Costs
authors       Mohammed Nayeem Khan, Navin Kumar R
venue         arXiv:2611.27554v1
date          first posted 2026-11-23 (PDF cover says 2026-11-19); v1 read
links         https://arxiv.org/abs/2611.27554 ; code unknown
evidence      preprint
claims        On Qwen3-0.6B in bf16 (128 new tokens, GSM8K and ARC prompts, one RTX 4090, PyTorch 2.11, custom Python loop), against a width-1 cached reference: a 4-token verification pass changes the greedy output on 60% of 150 prompts; padding changes 68%; batching four changes 69.3%. Pass width changes matmul shapes, hence rounding; cache entries written by a wide pass carry the same noise; widths 2 and 3 give identical logit rows, as do widths 4, 5 and 6, and none is bit-identical to width 1. Every first divergence has a top-1 minus top-2 margin of 0.375 or less; 39.2% of first divergences sit at exact bf16 logit ties, against 1.5% of all positions. Remedies: a margin gate that falls back to width 1 with a stale cache still differs on 58 of 100; rebuilding the generated cache with width-1 passes reaches 0 of 100 at 7.2 model passes per token; fixed-width decoding (every pass width 5, with filler tokens) reaches 0 of 100 at 0.75 passes per token. A rerun of the reference differs on 0 of 60.
value_to_us   This is lesson L13 measured by someone else: our S1V verify failed its tolerance gate on "exact or one-ULP bf16 ties" alone. The paper adds three things. It locates the cause in pass width (kernel shape), confirms that a wide-written cache is contaminated so repair must rewrite state and not just the token, and shows the cheapest exact remedy is to make decode and verify the SAME shape rather than to make verify agree with a width-1 decode. That is the row-invariant-kernel requirement G-INF-3 already states, with a second route (fixed width) beside it.
disposition   challenger arm — for PR-SPEC-1: (a) row-invariant verify kernel, the current plan, against (b) fixed-width decode and verify with filler rows; adopt its measurement protocol (first-divergence margin, tie share, passes per token) for the G-INF-3 evidence.
repro         code not found; not reproduced by us
conflicts     One small model, one shared GPU, greedy only, prompt-lookup drafting only; the width-1 reference is "a convention". LIT-A-DET-07 claims a margin gate restores determinism; this paper shows a gate with a stale cache does not.
read_by       Claude cloud session, 2026-12-12; abstract and first ~40k characters of the PDF verbatim, two figures via summary
```

Value: the first paper to ask our exact question — whether speculative verification is the same computation as decoding — and to price each way of making it so.

#### LIT-A-DET-20 — Batch Speculative Decoding Done Right (later titled Correctness Forensics for Batch Speculative Decoding)

```text
id            LIT-A-DET-20
aspect        A-SPEC, A-DET
title         Batch Speculative Decoding Done Right (v3 HTML); arXiv listing for v3/v4: Correctness Forensics for Batch Speculative Decoding: Diagnosing the Ragged Tensor Problem
authors       Ranran Haoran Zhang, Soumik Dey, Ashirbad Mishra, Hansi Wu, Binbin Li, Rui Zhang
venue         arXiv:2510.22876 (v3 read; v4 exists)
date          first posted 2025-10-26; v3 2026-02-15 read; v4 2026-08-31
links         https://arxiv.org/abs/2510.22876 ; code https://github.com/eBay/spec_dec (commit unknown)
evidence      preprint
claims        When sequences in one batch accept different numbers of draft tokens the batch becomes ragged, which desynchronizes position ids, attention masks and KV cache; existing batch implementations violate output equivalence. An unpad–append–repad realignment with recomputed position ids (EqSpec) and same-length grouping (EXSpec) reach about 95% exact match with standard decoding and up to 3× throughput at batch 8; alignment overhead is 39.4% of computation at batch 8. The remaining ~5% is attributed to floating-point non-determinism and argmax tie-breaking ‡. A100 80GB, PyTorch 2.7, greedy.
value_to_us   Two separate failure classes for batched speculation: bookkeeping bugs (positions, masks, KV alignment) and numeric ties. Our G-INF-3 must exclude both, and 95% is the level a careful implementation reaches when it fixes only the first.
disposition   baseline — the state of non-bitwise "lossless" batch speculation; its invariants are a checklist for the rollback path.
repro         code public; not reproduced by us
conflicts     Calls 95% exact match "decoding-equivalence"; LIT-A-DET-19 and our G-INF-3 require 100% bitwise.
read_by       Claude cloud session, 2026-12-12; v3 HTML first part verbatim, tables partly via summary
```

#### LIT-A-DET-21 — VeriCache: Turning Lossy KV Cache into Lossless LLM Inference

```text
id            LIT-A-DET-21
aspect        A-PREFIX, A-SPEC, A-DET
title         VeriCache: Turning Lossy KV Cache into Lossless LLM Inference
authors       Jiayi Yao, Samuel Shen, Kuntai Du, Shaoting Feng, Dongjoo Seo, Rui Zhang, Yuyang Huang, Yuhan Liu, Shan Lu, Junchen Jiang
venue         arXiv:2605.17613v1
date          first posted 2026-05-17; v1 read
links         https://arxiv.org/abs/2605.17613 ; code unknown
evidence      preprint
claims        Draft with a compressed KV cache (token dropping or quantization), verify with the full KV cache held in CPU memory, accept the longest matching prefix. "Up to 4X higher throughput than full-KV inference while producing identical outputs." A footnote defines "identical" as identical under greedy decoding "except for randomness caused by hardware"; residual KL under 0.01 nats is attributed to hardware nondeterminism ‡. Built on vLLM and LMCache ‡.
value_to_us   A compressed-KV drafter is a candidate for the SSD and compression tiers (A-PREFIX, A-SPEC). For A-DET the point is the footnote: a system can call itself lossless while its verify path is not bitwise equal to plain decoding. Under G-INF-3 that claim would not pass.
disposition   idea only — belongs to A-PREFIX / A-SPEC deepdives; here it is evidence that published "lossless" claims carve out numeric noise.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-19 shows the carved-out noise changes outputs on a majority of prompts in its setup.
read_by       Claude cloud session, 2026-12-12; first sections verbatim, evaluation via summary
```

### A-DET.6 Verification without bit identity

#### LIT-A-DET-22 — DiFR: Inference Verification Despite Nondeterminism

```text
id            LIT-A-DET-22
aspect        A-DET
title         DiFR: Inference Verification Despite Nondeterminism
authors       Adam Karvonen, Daniel Reuter, Roy Rinberg, Luke Marks, Adrià Garriga-Alonso, Keri Warr
venue         arXiv:2511.20621v1; poster at the Second Workshop on Technical AI Governance Research, ICML 2026 (workshop, not main conference)
date          first posted 2025-11-25; v1 read
links         https://arxiv.org/abs/2511.20621 ; code https://github.com/adamkarvonen/difr (commit unknown)
evidence      preprint (workshop poster)
claims        When outputs cannot be bitwise reproduced, verify statistically. Token-DiFR: share a sampling seed, recompute the token as the argmax over Gumbel-noised logits, score the claimed token by a clipped logit margin ‡; over 98% of tokens match exactly between honest provider and verifier across hardware. Detects 4-bit quantization with AUC > 0.999 within 300 output tokens. Activation-DiFR: send a seeded random projection of activations; detects 4-bit quantization with AUC > 0.999 using 2 output tokens at 25–75% less communication than prior methods. Hardware H200 and A100, vLLM, Llama-3.1-8B and Qwen3 models.
value_to_us   The fallback for comparisons where bitwise equality is out of reach by design, e.g. the same plan on T-M1 Metal and on T-CUDA. It gives a calibrated "same model, same config" test with a known false-positive rate instead of an ad hoc tolerance, which is what a non-bitwise parity criterion in I8 would need.
disposition   idea only — candidate cross-tier parity statistic where the I8 criterion is "stated tolerance" rather than bitwise.
repro         code public; not reproduced by us
conflicts     Accepts nondeterminism as given; LIT-A-DET-12, -15, -16 aim to remove it. The paper's own exact-match figure differs between sections (98% vs 95% ‡).
read_by       Claude cloud session, 2026-12-12; first sections verbatim, method detail via summary
```

### A-DET.7 Replay above the engine

#### LIT-A-DET-23 — AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking

```text
id            LIT-A-DET-23
aspect        A-DET, A-SCHED, C-HAR (benchmark method for PR-INF-1)
title         AgentReplay: Token-Wise Trace Replay Is Essential for Fair Serving System Performance Benchmarking
authors       Zaifeng Pan, Michael Wang, Chris Wu, Xinwei Qiang, Zhengding Hu, Zhongkai Yu, Yufei Ding
venue         arXiv:2609.32283v1 ("Preprint. Under review.")
date          first posted 2026-09-26; v1 read
links         https://arxiv.org/abs/2609.32283 ; code unknown
evidence      preprint
claims        In agent workloads one changed token changes later prompts, tool calls and turn counts, so greedy decoding and length-only replay do not make serving benchmarks comparable. Record a trace (dependency graph, input and output token ids, optional MoE expert ids, tool durations) and at each output position commit the recorded token while still running the forward pass and sampler; replay MoE routing and tool durations too. On Qwen3.6-35B-A3B with vLLM, 50 runs: greedy output-token CV 43.38% (Astropy) and 103.49% (SymPy); cumulative-time CV falls from 25.58% to 0.66% and from 114.93% to 1.30% under token-and-tool replay. Length-only replay misstates MoE expert load (top 32 experts get 77.7% of prefill assignments vs 13.8% under token-wise replay).
value_to_us   A method for PR-INF-1 and PR-SYS-1: compare engines on identical token trajectories so a throughput difference is the engine's and not a different conversation. It is also teacher-forced execution, which is how a recorded run can be re-executed on another tier for parity. Our scheduler already fixes seeds before a plan is submitted, so adding a "commit recorded token" mode is a small step.
disposition   adopt (method) — token-wise trace replay as the benchmark protocol for engine comparisons; no code to take.
repro         code not found; not reproduced by us
conflicts     Authors note it cannot show that quantization or approximate KV compression preserves quality, and speculative decoding is not covered.
read_by       Claude cloud session, 2026-12-12; PDF verbatim to page 14, remainder via summary
```

#### LIT-A-DET-24 — Chronicle: Cut-Point Replay for Regression Testing of LLM Agents

```text
id            LIT-A-DET-24
aspect        C-HAR, A-DET
title         Chronicle: Cut-Point Replay for Regression Testing of LLM Agents
authors       Tisha Chawla, Susheem Koul
venue         arXiv:2609.20625v1
date          first posted 2026-09-17; v1 read
links         https://arxiv.org/abs/2609.20625 ; code https://github.com/theagentplane/chronicle (commit unknown)
evidence      preprint
claims        Record every boundary crossing (model call, tool call, routing decision) as an immutable envelope with input, output and drift metadata; replay fully from the record, or stub some boundaries and run others live with new code ("cut-point replay"). Recording overhead median 23 µs per crossing; full replay 0 divergences over 20 repetitions with 0 model calls. On 6 curated incidents cut-point tests fail the unguarded code 6/6 and pass the fix, where full-stub replay passes the fix 0/6; kills 51 of 192 mutants vs 0. Limits: streaming recorded only assembled, parallel tool calls not captured, envelopes capture interface and not side effects, benchmark small and self-built with a simulated deterministic model.
value_to_us   Replay by recording is the complement of a deterministic engine: it makes the harness replayable even against a model that is not. For G-HAR-2 the cut-point idea matters — replay must be able to hold the model fixed and run changed harness code live, or it cannot test a fix.
disposition   idea only — forwarded to the C-HAR deepdive; relevant here because an engine that IS deterministic lets the model boundary be re-executed instead of stubbed.
repro         code public; not reproduced by us
conflicts     none found
read_by       Claude cloud session, 2026-12-12; PDF read to the reference list
```

#### LIT-A-DET-25 — Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld

```text
id            LIT-A-DET-25
aspect        C-HAR, A-DET
title         Replay Fidelity in LLM Agent Evaluation: Randomness, Hidden State, and Test Oracles in AppWorld
authors       You Liu, Quanchao Lu
venue         arXiv:2611.11216v1
date          first posted 2026-11-10; v1 read
links         https://arxiv.org/abs/2611.11216 ; code unknown
evidence      preprint
claims        Replaying 71 archived failed agent runs in fresh environments: with one seed set at start, 42 of 71 (59.2%) reproduce outputs, database state and verdict; re-seeding before every recorded interaction raises that to 68 of 71 (95.8%). The gap is 26 cases, shrinking to 4 if only state and verdict are compared and to 0 on verdict alone. Running the test oracle before exporting state would itself change admission (42 → 35).
value_to_us   Replay fidelity is a function of what is compared (outputs, state, verdict) and of where randomness is re-seeded. Our seed derivation is per (request, sequence, step), which is the per-interaction control this paper finds necessary. It also warns that the checker can perturb the state it checks.
disposition   idea only — forwarded to C-HAR for G-HAR-2 (define what replay must match: typed decisions and deliverable hashes, as the plan already says).
repro         code not found; not reproduced by us
conflicts     One old environment version and one harness; one section of the PDF text is garbled and its figures were not used.
read_by       Claude cloud session, 2026-12-12; PDF read to the reference list
```

### A-DET.8 Context and dissent

#### LIT-A-DET-26 — Stochastic CHAOS: Why Deterministic Inference Kills, and Distributional Variability Is the Heartbeat of Artificial Cognition

```text
id            LIT-A-DET-26
aspect        A-DET
title         Stochastic CHAOS: Why Deterministic Inference Kills, and Distributional Variability Is the Heartbeat of Artificial Cognition
authors       Tanmay Joshi, Shourya Aggarwal, Anusa Saha, Aadi Pandey, Shreyash Dhoot, Vighnesh Rai, Amitava Das, Raxit Goswami, Aman Chadha, Vinija Jain
venue         arXiv:2601.07239 (v2 exists; version of the PDF read not confirmed)
date          first posted 2026-01-12; v2 2026-10-11
links         https://arxiv.org/abs/2601.07239 ; code unknown
evidence      preprint
claims        Argues against deterministic (greedy, temperature-0) inference as a default for deployment and evaluation: it collapses the output distribution to one completion, encourages benchmark memorization, suppresses exploration-dependent abilities and hides rare unsafe behavior. Evidence: on GLUE variants across 17 models, stochastic decoding with 10 samples is reported more robust than deterministic decoding (e.g. LLaMA-3 8B 0.89–0.96 vs 0.74–0.79 ‡). The paper grants that deterministic modes "remain indispensable for debugging, regression testing, and exact on-policy RL."
value_to_us   The dissent is aimed at greedy decoding, not at reproducible engines. It supports a distinction our design already makes: determinism is a property of the engine (same plan and seed give the same bits), not a choice of decoding policy. Seeded sampling keeps the distribution and stays replayable.
disposition   reject as design guidance for the engine — its target is a decoding default; noted so the preprint can answer it.
repro         code not found; not reproduced by us
conflicts     Opposes the framing of LIT-A-DET-01; the comparison confounds decoding mode with multi-sample aggregation (observation from the read, not the paper's statement).
read_by       Claude cloud session, 2026-12-12; first ~40k characters verbatim, evidence sections via summary
```

#### LIT-A-DET-27 — Why Your Apple Silicon LLM Isn't Reproducible: The MLX Determinism Problem

```text
id            LIT-A-DET-27
aspect        A-DET, A-MLX
title         Why Your Apple Silicon LLM Isn't Reproducible: The MLX Determinism Problem
authors       Aditya Karnam Gururaj Rao
venue         Level Up Coding (Medium) blog post; originally published on the author's site
date          2025-09-14 (page metadata 2025-09-16); read 2026-12-12
links         https://levelup.gitconnected.com/why-your-apple-silicon-llm-isnt-reproducible-the-mlx-determinism-problem-869305430401 ; code unknown
evidence      technical report (blog post, informal measurements)
claims        Tests whether the batch-variance finding of LIT-A-DET-01 holds on Apple Silicon. An MLX matmul of one row alone vs the same row inside a 2048×4096 batch differs by about 1449 (units and input scale not given) on an M2 MacBook Pro, growing with matrix size; NumPy on CPU differs by 0.00. Ollama on an M1: a Q4_K_M model gave 1 unique response out of 100 under 100 concurrent requests, while an fp16 model was not deterministic. The author's explanation that integer quantization removes the problem is asserted, not tested.
value_to_us   The only public measurement found of batch variance in MLX on Metal. It is weak evidence (no input scale, no run-to-run counts), but it agrees with the engine's own position that MLX kernels cannot be assumed batch-invariant and that invariance on Metal has to be established kernel by kernel with our own gates.
disposition   idea only — motivates measuring; not citable as a result.
repro         code not found; not reproduced by us
conflicts     LIT-A-DET-14 finds integer de-quantization kernels are where true races live on CUDA, the opposite of this post's "quantized is deterministic" inference (different stack, so not a direct contradiction).
read_by       Claude cloud session, 2026-12-12; page read in full
```
