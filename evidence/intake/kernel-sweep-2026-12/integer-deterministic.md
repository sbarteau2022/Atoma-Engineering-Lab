# Kernel sweep, Dec 2026: integer, fixed-point and deterministic kernels

Family: integer, fixed-point and deterministic inference kernels. Written 2026-12-21. It builds on `Exact versus fixed point inference.md` and does not repeat it.

**Bottom line.** Nothing released can replace `rt_fx_*.h`.
- Every whole-model exact system with code is CUDA-, CPU- or wgpu-only, or keeps its engine closed.
- Each one is coarser than our format:
  - Unison uses a 22-bit grid per row, BitExact 22 bits.
  - Sable uses int8 activations and matches bf16's greedy token at only 86.3% of positions.
  - tritify's GPU path covers the ternary GEMM only.
- None has a GDN layer.
- The two systems with an Apple GPU result have not released their engines. Unison (arXiv 2612.08359) has an M5 Max result and its code is "to be released". Idemcore's engine is closed.

The new literature *confirms* the exact-sum design: every cross-vendor system that works converges on exact integer reductions. No published method beats exact sums plus ties-to-even for our case. One published result attacks round-to-nearest for recurrent state: arXiv 2609.39185 shows it erases small updates. At our 61-bit GDN state that effect is far below anything measurable. A deterministic integer Weyl dither is the documented fallback if H-FX-3 fails.

## 1. Verdict table

| Item | Paper (id, date) | Code (repo@commit, license) | Platform | What it does for us | Verdict | Why |
|---|---|---|---|---|---|---|
| Unison / "Canonifier" canonical function | arXiv 2612.08359, 2026-12-04 | Not released ("prototype, Lean proofs and experiment data… to be released with the final version", ref [3]) | H100, L4, B200, MI300X/325X/350X/355X, **Apple M5 Max GPU**, M1 Ultra (CPU scalar steps) | Specifies inference as exact integer sums, rounding only at fixed points. Bit-equal NVIDIA/AMD/Apple on 5 models. Exhaustive 2^32-input checks of the Metal scalar functions | **ADAPT** (two ideas) | Closest design to ours, and the only cross-vendor result on an Apple GPU. Coarser grid than ours. No GDN. No code to port |
| tritify (Karim) | arXiv 2611.13730, 2026-11-10 | pelloran-inc/tritify@db52e0c, Apache-2.0 (Rust + 4 WGSL shaders) | CPU (x86/ARM), wgpu GPU incl. Metal M3 Max for the GEMM only | Integer requant, LUT nonlinearities, emulated-i64 WGSL ternary GEMM | REFERENCE | GPU path is the ternary GEMM only. Requant rounds half away from zero. LUT index is `round(f64)` in the reference code. Our format is finer and our Metal kernels already cover more ops |
| Sable (integer F_O + prover) | arXiv 2611.14083, 2026-11-10; zk-Sable 2612.01392 | moonmath-ai/Sable@4e77500, MIT (Python/torch + 12 .cu) | CUDA (RTX PRO 6000) | Full integer Qwen function with every rounding fixed: rsqrt table, base-2 exp table, SiLU table, RoPE in the 8-bit domain | REFERENCE | Static int8 activations, half-up rounding (`fdiv(acc + s/2, s)`), 86.3% greedy match to bf16. Far coarser than FX. Table generation via mpmath matches what our 100-digit generator already does |
| BitExact LLM | arXiv 2612.14014, 2026-12-08 | mynotwo/bitexact-llm@ed6463a, Apache-2.0 (Python/Triton) | H100/H800/L20, x86 CPU, M4 Pro **CPU**; "MPS… unsupported" (docs/REPRODUCING.md) | Limb-split bf16 weights, integer norm/RoPE/SiLU, PCG64 Gumbel-max | REFERENCE | Rounds half up (`intops.py`: "round-half-up throughout"). Torch/Triton, no Metal. Eager decode 2.57–7.14 tok/s on H100 |
| SamePath XV | arXiv 2612.11575, 2026-12-07 | Afterglow231/SamePath@f1f9143, Apache-2.0: **README + figure only**; "full source… within ~2 weeks" (SGLang fork, ~17.9k lines) | NVIDIA Ampere–Blackwell, AMD CDNA3 | Same-order + int8 fixed-point reductions | REFERENCE (CUDA later) | No code yet. Re-check in January for the CUDA backend |
| Certunda | arXiv 2612.12468, 2026-12-08 | No repo found (paper names none; web search found none) | H100, MI300X | Certified correct rounding of fp32 tensor-core sums; integer base-2 running max for attention | REFERENCE | Needs a validated hardware error model per GPU. None exists for Apple |
| DetLLM (Barry) | NeurIPS 2026 MLSys workshop | None. The NeurIPS page links only OpenReview yCJPh9NkW1 | A100/H100, CPUs | Integer Qwen3-0.6B | REFERENCE | No code |
| Idemcore | Zenodo 10.5281/zenodo.23949090 (cited by Certunda; not opened) | idemcore/idemcore-verifier@8fa0814, Apache-2.0: verifier and logs only. "The inference engine itself is not… open source" | x86, ARM phone, NVIDIA Turing–Blackwell, MI350X | Log format, SHA-256 chain verifier | REFERENCE | Engine closed |
| Low-discrepancy (Weyl) dither for recurrent state | arXiv 2609.39185, 2026-09-30 | nssprogrammer/ssm-dither@5fd80de, MIT | Triton (T4), notebooks | Proves round-to-nearest erases state updates below s/2. Deterministic integer dither, error bounded by C·s·(1+log T) | **ADAPT (reserve)** | The one result against RNE in a recurrence. Irrelevant at our state width unless H-FX-3 shows drift. Integer, deterministic, so twin-compatible |
| MLX int8 NAX qmm | MLX PR #4802 (commit c910808, 2026-11-27); hardened #5115 (4b128c5); **disabled by default** #5178 (274bf4f, 2026-12-18) | ml-explore/mlx@dd1e87f, MIT | **M5 GPU neural accelerators only**, M ≥ 32, bf16 | Quantizes activations to int8 per group, int8 MMA | REFERENCE | Lossy (int8 activations), M5-only, prefill-sized. Shows Apple GPUs from M5 on have int8 matrix units. That matters for a later digit-split FX qmm, not for the M1 |
| MLX issue #4819 "opt-in mode where a batched row matches M=1" | MLX issue, opened 2026-11-02 | No PR linked (page copy of 2026-11-03) | Metal | Documents that `qmv` / `qmv_wide` / `qmv_mma` / split-K are chosen by M, flipping 30–38 of 256 greedy tokens | REFERENCE (float mode) | Confirms that our own `rt_qmv_rows.h` was the right call for float mode. Nothing to adopt |
| Detent | arXiv 2611.10611, 2026-11-07 | No repo named in the abstract or the passages read | vLLM/SGLang, multi-GPU CUDA | Pins only the batch-dependent values kernel selection reads (split count, tile, MoE row). 1.04–1.17x stock latency vs 1.67–10.3x for deterministic modes | **ADAPT** (float mode, one idea) | The rule "pin the selection, keep fast kernels" applies to our float-mode launch-shape rule. No code needed |
| Thinking Machines batch_invariant_ops | Blog 2025-09; repo | thinking-machines-lab/batch_invariant_ops@f22b1fb (2025-11-03), MIT | CUDA/Triton | Batch-invariant matmul, log_softmax, mean | REFERENCE (CUDA later, float) | Float, single-device. Superseded by Detent's measurements |
| BlockLock, IsoExec, Vosti, fixed-order fused-upcast GEMM | 2611.06977, 2612.27534, 2609.38981, 2609.25624 | Not checked beyond the abstracts | CUDA | Float batch invariance by geometry, contracts or proofs | REFERENCE | Float, single-vendor or CUDA. Abstract-level only |
| NADPE (MMA accumulation emulation) | arXiv 2612.26952, 2026-12-16 | IDSLab-SKKU/NADPE@2a9a372, Apache-2.0 | CUDA/vLLM | Shows that MX/FP8 results differ between Hopper and Blackwell only through MMA accumulation design | REFERENCE (CUDA later) | Argument for int8-exact MMA on the CUDA port, never float MMA |
| Bit-exact INT8 requant with sparse corrections | arXiv 2612.26065, 2026-12-16 | Not checked | ONNX CPU | Multiplier+shift vs float requant | REFERENCE | We never emulate a float requant. Ours is a pure shift |
| Integer-Exact Microscaling | arXiv 2611.00486 (abstract only) | Not checked | INT8 matrix units | 4-bit formats that run as one exact INT8 GEMM | REFERENCE | Relevant only if an M5/CUDA FX qmm uses int8 MMA |

## 2. ADOPT / ADAPT items

There is no ADOPT item. Nothing released runs integer LLM ops on Metal except tritify's ternary GEMM, which our `rt_fx_qmv_mlx.h` already supersedes for 4/8-bit affine weights.

### 2a. Unison: exhaustive-domain gate for scalar functions (ADAPT, test-only)
- **What Unison did.** Unison checked its integer-emulated exp and MLP activation on the Apple M5 Max GPU against the reference "across all 2^32 binary32 inputs", and its Gumbel generator across all 2^32 hash inputs. It also checked "per-operation Metal dispatch logs" so that no arithmetic ran on the CPU.
- **What we take.** For every FX scalar op whose input is one 32-bit word (or a bounded pair), the twin-vs-Metal gate runs the **whole domain**, not sampled cases. The ops are rtfx_exp2_frac, sigmoid62, softplus, SiLU, the isqrt step and CORDIC sin/cos over all 2^32 angle words. On an M1 that is a few seconds per op. Add a check that the step's ops were all encoded as Metal dispatches.
- **Files.** The FX-0/FX-2 tests (`native/rt/tests`, the `test_fx_*` cases), plus a new mode in the existing Metal-vs-twin harness. No kernel changes.
- **Gates.** Bit equality on every input word. Fail loud names the first differing input. The gate is model-agnostic by construction.
- **Risk.** Run time on the 8 GB M1 if the output buffers are full-size. Chunk at 2^24 and compare digests per chunk.

### 2b. Unison: a measured accuracy yardstick for H-FX-2 (ADAPT, prereg wording)
- **Unison's measurement.** Its canonical exact function (22-bit row grid, exact sums, 30-bit attention grid) changed **0** MMLU/GSM8K/BFCL answers against HF fp32 on 7 of 8 dense models. The eighth, Qwen3-30B-A3B, changed 2/1000 on MMLU. Stock vLLM bf16 changed 3–14 per 1,000 MMLU questions and 3–14 per 200–400 GSM8K questions (Table 10, read in full text).
- **Coarse grids fail.** A two-digit (14-bit) weight grid and a 22-bit attention grid both measurably moved outputs. The 22-bit grid matched 437/440 generations at 64k–128k, because probabilities average 2^-17 there.
- **Where FX sits.** FX keeps 30 significant bits per activation, and its attention weights are 40-bit mantissas on floating buckets down to 64 binades below the maximum, not an absolute grid. FX is strictly finer than Unison on every axis.
- **What we take.** An extra H-FX-2 measure: "changed answers vs a float64 reference" on the fixed GSM8K 0–63 set, with Unison's 0/400 as the published bar.

  This also answers the owner's question about old float runs against new FX runs. They *will* differ token by token, because they are different functions. Unison's numbers predict that an exact, fine-grid function differs from the fp32 truth *less* than bf16 does, not more.
- **Files.** ONE_MIND.md §3.4.5.5, PR-FX-1 text only, if the owner agrees. Nothing in code.

### 2c. Detent: pin the selection, not the kernel (ADAPT, float mode only)
- **Detent's result.** Batch invariance = kernel invariance ∧ *selection* invariance. Engines lose 1.6–10x by keeping one conservative kernel, when it suffices to pin the few batch-dependent values that selection reads (split count, tile width, MoE row).
- **For us.** The float mode must "keep bits stable across launch shapes". Write down `rt_qmv_rows.h`'s selection inputs (rows per step, any split or tile chosen from M) and prove each is either a function of the model shape alone or pinned per deployment. MLX issue #4819 shows that library MLX fails exactly this (qmv vs qmv_wide vs qmv_mma vs split-K chosen from M).
- **Gate.** The existing float-mode stability test across 1..32 rows. Any selection input that reads M must be listed and pinned. Fail loud on an unpinned one.
- **Risk.** None to FX, which is order-free by construction (H-FX-5).

### 2d. Weyl dither for the GDN state write (ADAPT in reserve, only if H-FX-3 fails)
- **The lemma.** If |δ| < s/2, round-to-nearest stores no change, so "the update is lost entirely". Round-to-nearest error grows linearly, as s·T·min(f, 1−f). A golden-ratio Weyl threshold keeps it within C·s·(1+log T) and costs 1.00–1.13x RTN in their Triton kernel (T4).
- **Why it does not bite at our width.** Our state words hold up to 2^61 per head (`rt_fx_gdn.h`, kFxStateTop), so s is about 2^-61 of the head's largest word. Erasure needs a write below that. **Keep ties-to-even.**
- **The fallback.** If the 4,096-token drift curve shows monotone growth anyway, the drop-in fix is integer and deterministic: the threshold = frac(o_{r,c} + t·α) from an integer phase counter.
- **Pitfalls the paper documents.** The increment must not be near a simple fraction. The offsets must not alias with α; Knuth's hash constant nearly equals the golden increment. The phase must not be computed in float32.
- **Files.** `rt_fx_gdn.h` (state write) and `rt_fx_gdn_kernels.h`. It stays twin-compatible because the threshold is a pure integer function of (layer, head, r, c, position).
- **Risk.** It breaks the "only ties-to-even rounds" sentence in §3.4.5.5, so it must be preregistered as a named arm, not slipped in.

## 3. What is not out there (we must engineer it)

1. **Integer GDN on any GPU.** No released code or paper does an integer gated-delta update outside the FPGA tile (2611.18422, already covered). LoReS (2611.01864) and the KV/state study (2611.38968) keep the update in float and quantize only the stored state.
2. **Integer LLM kernels on Metal, released.**
   - Unison ran its integer function on an M5 Max GPU, but its code is unreleased.
   - Unison reports that the M5 GPU "deviates from IEEE 754", so its scalar steps run "in integer code". That supports our no-float-in-FX rule.
   - tritify's WGSL covers a ternary GEMM only.
   - Nobody has published M1 integer timings.
3. **Integer attention without an absolute probability grid.** Unison, Sable and Softermax all quantize probabilities onto a fixed grid (30-bit, 10-bit and Q(10,6) respectively). Our bucketed floating-binade form (192-bit sums, split-invariant) has no published counterpart.
4. **Exact 4/8-bit affine-group qmv with integer activations.** Everyone else either slices bf16 weights into limbs (Unison, BitExact, SamePath) or quantizes activations to int8 (Sable, MLX NAX). Our case, native int4/int8 weights times 30-bit mantissas with exact group sums, remains unmeasured.
5. **CORDIC or table RoPE for LLMs.** Unison and Sable ship RoPE as hash-pinned cos/sin tables. No 2026 paper does CORDIC RoPE for an LLM; PDG-CORDIC (2612.04877, abstract only) is posit-format hardware for activations. Our CORDIC port is our own. The tables approach is a fallback if CORDIC proves slow on the M1. It costs memory: positions × rope_dims/2 × 2 words.
6. **Rounding rule.** Among the released integer engines:
   - BitExact and Sable round half up.
   - tritify rounds half away from zero.
   - Unison rounds ties to even, like us.

   No paper measures RNE against those biased rules at LLM scale beyond the FPGA tile already cited. Our choice stands on that tile and on first principles, not on a head-to-head.

## 4. Search record

**Paper searches** (Firecrawl research index; dates are created dates):
- "bit-exact deterministic LLM inference integer arithmetic reproducible across hardware" (from 2026-11-01)
- "integer-only softmax LayerNorm RMSNorm SiLU transformer inference fixed point" (from 2026-09-01)
- "batch-invariant kernels deterministic inference vLLM SGLang" (from 2026-10-15)
- "CORDIC or lookup table rotary position embedding fixed-point hardware" (from 2026-06-01)
- "Apple GPU Metal integer kernel deterministic LLM decode MLX" (from 2026-08-01)
- "fixed-point gated DeltaNet linear attention recurrent state integer quantization rounding drift" (from 2026-09-01)

**Web searches:**
- Unison/Canonifier code
- Idemcore
- DetLLM code
- Certunda code

**Developer index:** "MLX batch invariance deterministic … qmv qmm metal".

**Full-text passages read:**
- 2612.08359 Unison: App. A.1–A.4, B.1–B.2, G.3–G.4 Table 10, refs
- 2612.14014 BitExact: intro, §3–5
- 2612.12468 Certunda: implementation and conclusion
- 2611.10611 Detent: §2–3, Table 6
- 2609.39185 Weyl dither: §3, §6.4–6.5

**Abstract only:** 2611.13730, 2611.14083, 2612.11575, 2611.06977, 2612.27534, 2612.26952, 2612.26065, 2612.28716, 2609.38981, 2609.25624, 2611.00486, 2612.04877, 2611.01864, 2610.09969, 2609.30846.

**Pages opened:**
- the NeurIPS page for DetLLM (no code link)
- MLX issue #4819, a stored copy dated 2026-11-03, so its status may have moved since

**Code cloned and read** (into /tmp/claude-0/sweep-int/repos):
- tritify@db52e0c: kt-int/src/lib.rs, the WGSL shaders
- Sable@4e77500: zk/model.py
- bitexact-llm@ed6463a: intops.py, docs
- SamePath@f1f9143: README only, no code
- idemcore-verifier@8fa0814: README
- ssm-dither@5fd80de: README, LICENSE
- batch_invariant_ops@f22b1fb: layout, LICENSE
- NADPE@2a9a372: LICENSE
- ml-explore/mlx@dd1e87f: quantized.cpp `use_qmm_int_nax`; commits c910808, 4b128c5, 274bf4f

**Not verified:**
- the Idemcore preprint text
- any Certunda or Detent repository
- I-Parakeet's code
- the SamePath code, which does not exist yet
