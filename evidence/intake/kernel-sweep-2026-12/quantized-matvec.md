# Kernel sweep, Dec 2026: quantized mat-vec for decode and small batch (1 to 32 rows)

Written 2026-12-21. Research only. No repository was edited and nothing was run on a GPU. This builds on `multi-row-qmv-frontier.md` and `Exact versus fixed point inference.md`; it does not repeat what they cover. Our state when this was written: the float row kernel (`native/rt/rt_qmv_rows.h`) and the FX row kernel (`RTFXK_ROWS` in `rt_fx_kernels.h`, ONE_MIND line 1378) were both rebuilt weight-stationary on 2026-12-21, and both are untested on the M1.

**Bottom line.** Nothing released in the window can replace either of our row kernels on the M1 without a redesign. Since 2026-11-15, neither MLX nor llama.cpp has changed its few-row Metal mat-vec path (one MLX change to `qmv_impl` is a watch item, see V1). The new material falls into three groups:
- One CUDA library to adopt later: vLLM's Humming, in its batch-invariant mode, for the float backend.
- Two exact-integer designs on int8 tensor cores (Unison and tritify) to adapt for the CUDA FX backend.
- Several Apple data points that support our design choices.

Labels: **[SRC]** means I read the code at the commit named. **[PAPER]** means I read passages of the full text. **[ABS]** means I read the abstract only.

---

## 1. Verdict table

| # | Item | Paper | Code (repo@commit, license) | Platform | What it does for us | Verdict | Why |
|---|---|---|---|---|---|---|---|
| V1 | MLX #5100, "Avoid qdot_safe fallback for group-aligned K in affine_qmv" | none | ml-explore/mlx@245dac1 (2026-12-11), MIT [SRC] | Metal | Rewrites `qmv_impl` (the non-fast vector kernel) and deletes `load_vector_safe` and `qdot_safe`. It lands after v0.32.5 (2026-11-25). | REFERENCE (pin watch) | `rt_qmv_rows.h` copies `qmv_fast`, which this change does not touch. Any shape MLX sends to `qmv` (K not a multiple of 512, or N not a multiple of 8) may round differently after an MLX bump. Re-run the float twin before moving past 0.32.5. |
| V2 | llama.cpp #34822, "more rows a simdgroup for k-quant MUL_MAT_ID mat-vec" | none | ggml-org/llama.cpp@e3f4539a (2026-12-18), MIT [SRC] | Metal | 4 output rows a simdgroup for short rows (K ≤ 1024, MoE only). Measured: q5_K at 1/2/4/8 tokens went from 26.7/49.0/92.9/181.6 µs to 17.6/27.8/44.6/81.1 µs on an M3 Ultra. | REFERENCE | It changes MoE expert kernels only; "Dense mat-vec is unchanged". We already run 4 output rows a simdgroup (inherited from `qmv_fast`). |
| V3 | llama.cpp Metal path, 2026-11-15 to 2026-12-20 | none | llama.cpp@8f504eec, log of `ggml/src/ggml-metal` [SRC] | Metal | No commit touches `mul_mv_ext` or `mul_mv_mma`. The relevant ones are #33034 (short-K lanes, K < 32), #35093 (TQ1_0 ternary) and #32677/#33989 (BF16 src1). | REFERENCE | The earlier report's §1 table and §5 plan still hold. |
| V4 | metalSPARSE | 2611.14545 (2026-10-27) [PAPER] | github.com/Tekraj15/metalSPARSE appears in search. Clone and ls-remote asked for credentials (private or moved). License not seen. | Metal (M2 8 GB, M4) | A decode GEMV tiered by batch. At B = 4 to 7, x is transposed once so that **one half4 load serves four batch rows**. At B = 8, 8×8 `simdgroup_matrix`. Measured on the M2: "Verifying four draft tokens costs 0.99 of one token". MLP chain at 87.5 GB/s, 96% of STREAM. | ADAPT (layout idea only) | It uses fp16 weights with 2:4 sparsity, so the kernel does not fit our MLX affine format. The x-interleave idea transfers (§2.3). No code to adopt. |
| V5 | Vega-Fafnir | 2611.27554 (2026-11-20) [PAPER] | none seen | one GPU, unnamed in the passages I read | Qwen3-0.6B bf16. 4-token verification changes 60% of 150 prompts against width-1 decoding. Widths fall into groups that share a kernel ({2,3}, {4,5,6}). A fixed width W = 5 makes drafted and plain decoding agree on 100 of 100 prompts, at 0.75 passes a token. | REFERENCE (design evidence) | Independent confirmation of our float-mode premise: the rows of a pass round differently from width 1 unless the kernel is row-invariant. Its cheaper fallback (fixed-width passes) gives up agreement with width 1, which our gate requires. |
| V6 | Unison: exact linear layers on int8 tensor cores | 2612.08359 (2026-12-04) [PAPER] | Artifact cited as ref [3]; URL not seen in the passages | NVIDIA, AMD, Apple M5 | Each row is cut into 3 int8 digits on a 2^-22 grid. 8 int8 MMAs are summed exactly in int32, then rounded once. Bit-identical across L4, H100, B200, MI300X and M5 Max. Measured: an exact linear layer costs at most 2.5× bf16 at single-request row counts and 5.1 to 6.1× at 1k+ rows. Per token at 8k on an H100: 1.53× stock vLLM. | ADAPT (CUDA FX) | This is the tensor-core recipe for our FX qmv on CUDA. Our weights are already ≤ 8-bit integers, so only the activation needs digits (§2.1). |
| V7 | tritify | 2611.13730 (2026-11-10) [PAPER] | pelloran-inc/tritify@db52e0c, tag v0.0.1, Apache-2.0 [SRC: file list, headers] | CPU, WGSL, CUDA | `kt-cuda/src/digit_gemm.cu` (147 lines) does int8 × int8 → int32 WMMA m16n16k16 per digit plane, flushes to int64 every `kt_flush` k-tiles, and proves the bound in Rust. WGSL has emulated int64 (`int64.wgsl`) but only ternary kernels. | REFERENCE (CUDA FX starting point) | The authors say it is not batch- or schedule-invariant because of dynamic per-tensor scales; our per-vector exponent avoids that. The kernel is a small Apache-licensed template for the int8 digit GEMM; the format is not ours. |
| V8 | vLLM Humming (quantized GEMM, successor to Marlin in vLLM) | launch blog 2026-10-21 (not opened) | vllm-project/humming@33fbe72 (2026-12-21), Apache-2.0 [SRC]. Wired in vllm@3b733a5 `mixed_precision/humming.py` | CUDA SM75+ | INT1 to 8 weights with bf16/fp16 activations; integer or FP zero points; dense and MoE; JIT. The **`use_batch_invariant`** option fixes `warp_shape_k == block_shape_k`, turns Stream-K off and keeps one `mma_type` across M (`humming/tune/base.py:336-351`, `docs/config.md:210-214`). vLLM marks it `supports_batch_invariance = True`; Machete and Marlin are not marked. README claim (vendor, not checked): "~3–4× over cuBLAS at small M; up to ~2× vLLM Marlin on H200". | ADOPT (CUDA float backend, later) | Apache license, maintained, batch-invariant by configuration. Mapping MLX affine (s·q + b) to its zero-point form must be proven exact before adoption (§2.2). |
| V9 | vLLM Machete and Marlin | Marlin 2408.11743 (already read) | vllm@3b733a5 `csrc/quantization/{machete,marlin}`, Apache-2.0 [SRC: present] | CUDA SM90 / SM75+ | Still shipped. Neither is flagged batch-invariant in vLLM's kernel classes. | REFERENCE | Humming covers the same ground with an invariance switch. |
| V10 | RegLUT | 2612.08817 (2026-12-05) [PAPER] | oadtq/reglut@5f2bc53, MIT [SRC: tree, license] | ARM NEON and x86 CPU, ternary | Measured on an M1 CPU: "T-MAC … the fastest kernel (1.05× Q4_0 on the M1, one thread)" for single-token decoding. LUT kernels lose at batch because their partial sums leave registers; RegLUT keeps a 16-row block in registers and is bit-exact against a scalar reference. | REFERENCE | CPU and ternary only. It is a third independent statement of our rule: keep accumulators in registers and bound them by a block, not by M. |
| V11 | Decode Late, Multiply Once | 2610.31913 (2026-10-22) [PAPER] | none (RTL and software models) | ASIC (systolic array) | Σ q·x = Σ_v v·(Σ_{q=v} x): 2^k bins, then 2^k multiplies. Exact in integers. | REFERENCE | On the M1 it trades multiplies (cheap FFMA) for 16 to 256 bin registers per row per group, the wrong direction for our register budget. |
| V12 | User-Schedulable Approximations (Halide codecs) | 2611.17526 (2026-11-12) [PAPER] | not seen | Arm CPU and Metal (M3 Max) | On Metal, "GEMMs at M=8 are slower because Halide loads simdgroup_matrix fragments only from memory, whereas GGML builds dequantized fragments in registers". GEMV pays Halide's runtime per launch. | REFERENCE | Confirms the llama.cpp in-register fragment build is the one to copy for any MMA path. |
| V13 | MMA arithmetic design space; bit-accurate MMA models | 2612.26952 (2026-12-16) [PAPER]; 2511.10909 [ABS] | not seen | NVIDIA, AMD | FP MMA aligns products to the largest exponent and truncates to F fractional bits with round-to-zero (F = 13 on Hopper FP8, 25 on Blackwell FP8). | REFERENCE (risk for QX on CUDA) | "Integer-valued fp16 or bf16 MMA is exact" holds only when each chunk's dynamic range fits F. Use int8 IMMA (exact int32) on CUDA, not FP MMA. |
| V14 | DropKS (Strassen-Winograd on Apple) | 2612.03052 (2026-12-02) [ABS] | not seen | Apple CPU and GPU, prefill | Cuts time to first token 8.5 to 20% in mlx-lm. | REFERENCE (avoid) | It is a prefill method, and 2609.39816 [ABS] shows fast matrix multiplication breaks prefix invariance. |
| V15 | BaseRT | 2607.00501 [ABS] | basecompute/baseRT@a517339, Apache-2.0 for bindings and converter only. README: "The engine ships as a separate prebuilt binary". No .metal source in the tree [SRC] | Metal | Claims up to 1.35× MLX decode on M3 and M4 Pro (not checked). | REFERENCE | No kernel source to adopt. |
| V16 | Integer-Exact Microscaling; Shifter Quantization | 2611.00486 [ABS]; 2611.33080 [ABS] | not seen | INT8 / INT4 MMA units | New weight formats built to fit native integer MMA. | REFERENCE | Both need re-quantized weights, which breaks the model-agnostic rule (we consume the MLX affine format as shipped). |
| V17 | Evaluating LLM inference optimizations on Apple Silicon | 2610.31479 (2026-10-22) [ABS] | not seen | four Apple machines | "public Metal lacks asynchronous copy"; under their single-request benchmark every speculative method tested lowered throughput. | REFERENCE | A caution on the verify-pass economics. It is not a kernel. |

---

## 2. ADOPT and ADAPT items in detail

### 2.1 V6 and V7: the exact int8-digit GEMM, for the CUDA FX qmv (ADAPT)

**What we would take.** Unison's arithmetic idea (Ozaki-style digits, exact int32 tensor-core sums, one rounding at the end) and tritify's `digit_gemm.cu` as a structural template: packed 16×16 digit tiles, WMMA int8, int64 flush with the bound asserted on the host. Neither format is ours, so this is a new kernel, not a port.

**Why it fits our FX design better than theirs.**
- Unison cuts **both** operands into 3 digits (8 products, the ninth dropped by definition). Our weights are already integers q < 2^8 (MLX affine, unsigned). Centred as q − 128, they are one signed int8 digit, so only the activation needs splitting.
- Our FX activation is an int32 mantissa with its top bit at 29 (§3.4.5.5), so 4 int8 digits. That is **4 int8 MMAs per layer, all exact, none dropped**, against Unison's 8.
- The −128 shift returns through the same per-group X_g = Σx term we already carry for the bias.

**Exactness bound to state in the twin.** For a digit product, 128 × 128 × 64 per group stays below 2^20. Flush to int64 per group, or every 2^11 k-values, to stay under 2^31. tritify's `kt_flush · 16 · 40² ≤ 2^31 − 1` is the same pattern.

**Files it changes.** None on Metal. It is a new CUDA counterpart of `rt_fx_qmv.h` / `RTFXK_ROWS`. The CPU integer twin is unchanged: the twin is the specification, and the CUDA kernel must equal it bit for bit.

**Gates.**
- Twin equality at M ∈ {1…33}, every RB and split, and on adversarial digit patterns at the accumulator bounds. Unison ran 2.1 billion outputs at the bounds on an H100.
- Model-agnostic: the kernel reads group size, width and shape at run time.
- Fail loud: refuse K or group shapes whose int32 bound is not proven on the host, as tritify does at compile time.

**Risks.**
- Unison's 2.5× cost at small row counts is for bf16 × bf16 split both ways. Ours should be lower, but no one has measured W8 × A4-digit.
- IMMA has an M-tile of 8 or 16, so 1 to 32 rows pad to tiles. Cost then steps per tile, which is fine for exactness.
- tritify itself is not schedule-invariant. Copy its kernel, not its scale policy.
- Unison's artifact URL was not visible in the passages I read, so I saw none of its code.

### 2.2 V8: Humming for the CUDA float backend (ADOPT, later)

**What we would take.** The `humming-kernels` package, called with `use_batch_invariant=True`, for W8A16 and W4A16 at group 64 with bf16 activations.

**What it replaces.** Nothing today. For the CUDA backend it stands in for a hand-written `rt_qmv_rows` CUDA port.

**What our gates require.**
1. **Row invariance across M from 1 to 32 at the bit level.** Humming promises batch invariance by fixing K tiling and the MMA type. Our gate is stronger: a row of an M-row launch must equal the same row launched alone. That has to be measured, not assumed. Run the `any_m_any_rb_one_call_equals_each_vector_alone` pattern on the CUDA host at M = 1…33 with Humming's config dumped per M, and fail loud if `use_stream_k` or `block_shape_k` differs between M values.
2. **Format mapping.** MLX affine is w = s·q + b. Humming's FP zero point (`is_fp_zero_point=True`, `docs/config.md:144-153`) presumably means w = s·(q − z). I did not read its dequantize code. The mapping z = −b/s is not exact in bf16, so it would change the weights, not just the bits. Before adopting, read the dequantize path. If no exact mapping exists, a bias-carrying variant (a second GEMV with X_g sums) or our own kernel is needed. **This is the main adoption risk.**
3. **Bits will not match Metal float.** That is allowed: float mode is promised stable across launch shapes, not across devices. Cross-device equality is FX's job.

**Risks.** JIT compile at first use ("a few seconds per layer", README). The performance figures are the vendor's.

### 2.3 V4: interleaved x so one load serves several rows (ADAPT, small)

metalSPARSE at B = 4 to 7 stores x transposed (half4 = the same k for 4 batch rows), so one 8-byte load feeds 4 rows' FMAs.

Our weight-stationary float kernel streams one row of x at a time (`x_thread[vpt]`, about 16 registers at 4 bits). An interleaved layout [K/vpt][RB][vpt] would turn RB separate loads into contiguous ones. It changes neither the arithmetic nor its order. Each row is still summed exactly as `qmv_fast` sums it, so the float twin is unaffected.

**Files.** `rt_qmv_rows.h` (load path only) and the executor's x staging.

**Gate.** Unchanged: bit-equality with MLX `qmv_fast` per row at every M.

**Risk.** The extra transpose dispatch costs as much as it saves at small M. Time it only after the PR-ROWS-1 M1 run says loads, not ALU, dominate.

---

## 3. What is NOT out there (we must engineer it)

1. **An exact-integer, multi-row, weight-stationary quantized mat-vec on Metal.** Nothing public. The integer engines I found run on CPU and NVIDIA, or on Apple only through fp32 scalar paths (Unison on the M5 and M1 Ultra), WGSL ternary (tritify on the M3), or int8 MMA on M5 neural accelerators (MLX `qmm_int_nax`, which is lossy and was turned off by default in #5178). Our `RTFXK_ROWS` has no published counterpart. The M1 has no integer MMA, so SIMT integer is the only route.
2. **A row-invariant float few-row MMA with proven column independence on the M1.** MLX `qmv_mma` and llama.cpp `mul_mv_mma` both assume it. No paper or commit measures it (M6 in the earlier report is still owed). metalSPARSE's footnote, which cites "Kumaresan, 2026", says simdgroup_matrix on M1 to M4 runs on the FP32 scalar ALUs. That is second-hand: I did not open the Kumaresan source.
3. **A register and spill readout for the M1 without Xcode.** Still only applegpu's disassembler. Nothing new appeared.
4. **A batch-invariant CUDA qmv that consumes the MLX affine format as shipped** (scale and bias, unsigned q). Humming may need a mapping (§2.2). Marlin and Machete expect GPTQ/AWQ-style zero points.
5. **A measured cost of W8 × (int32 activation as 4 int8 digits) on tensor cores.** Unison measured bf16 × bf16 split into 3 × 3 digits; our case is cheaper on paper and unmeasured.

---

## 4. Search record

**Paper searches** (firecrawl_research_search_papers; window `from` given):
1. low-bit quantized GEMV kernel small batch decode (from 2026-10-01, by date)
2. LUT-based mixed-precision matmul low-bit weights (from 2026-09-01, by date)
3. Apple silicon Metal GPU quantized inference kernel MLX (from 2026-06-01)
4. mixed-input GEMM INT4 × FP16, Marlin/Machete, batch 1 to 32 (from 2026-07-01)
5. deterministic batch-invariant quantized matmul, integer accumulation (from 2026-08-01)
6. speculative verification skinny GEMM (from 2026-08-01)
7. T-MAC / LUT GPU kernels (from 2026-05-01)
8. register spill, GEMV occupancy (from 2026-07-01)
9. weight-only GEMM successors to Marlin, FLUTE, Machete (from 2026-09-01)
10. FLUTE / LUT tensor core / non-uniform GEMV (from 2026-10-15)
11. integer-only decode, int8 × int32 exact matvec (from 2026-10-01)

**Full-text passages read [PAPER]:** 2611.27554 Vega-Fafnir; 2611.17526; 2612.08817 RegLUT; 2610.31913; 2611.14545 metalSPARSE (twice); 2612.26952; 2611.13730 tritify; 2612.08359 Unison (twice).

**Abstract only [ABS]:** 2612.03052 DropKS; 2610.31479; 2607.00501 BaseRT; 2612.26065; 2611.19008; 2609.31641; 2612.18027; 2611.33080; 2611.00486; 2611.08363; 2605.13915; 2611.04380; 2611.15671; 2609.11356; 2611.06977 BlockLock; 2608.14376 CoRun; 2611.10611 Detent; 2611.10334; 2610.36623; 2511.10909; 2606.12765 Rigel; 2609.39816; 2611.30027; 2611.29663.

**Code read** (git over HTTPS, in /tmp/claude-0/sweep-qmv/):
- ml-explore/mlx@f7a8b55 (2026-12-21): log back to 2026-12-07; `git show 245dac1`.
- ggml-org/llama.cpp@8f504eec (2026-12-20): log of `ggml/src/ggml-metal` since 2026-11-15; commit messages of e3f4539a and 7135e2fd.
- vllm-project/vllm@3b733a5 (2026-12-22), sparse checkout of `mixed_precision/` and `csrc/quantization/{marlin,machete}`.
- vllm-project/humming@33fbe72: README, `docs/config.md`, `humming/tune/base.py`.
- oadtq/reglut@5f2bc53: tree and LICENSE.
- pelloran-inc/tritify@db52e0c: tree, LICENSE, `int64.wgsl`, the head of `digit_gemm.cu`.
- basecompute/baseRT@a517339: tree, README.

**Could not reach.** github.com/Tekraj15/metalSPARSE asked for credentials, so the repo is private or moved. The Unison artifact URL did not appear in the passages I read.

**Not verified.** I checked no PR numbers beyond commit subjects (the GitHub API was not used). The Humming and BaseRT performance figures are the vendors' own. "Kumaresan, 2026" is second-hand through metalSPARSE.
