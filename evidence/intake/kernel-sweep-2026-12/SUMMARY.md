# Kernel preprint and code sweep, late 2026: what we can reuse

Written 2026-12-21. Five parallel research passes covered preprints from mid-November to 2026-12-21 and the released code beside them. Each pass wrote one family report in this folder:
- [quantized-matvec.md](quantized-matvec.md)
- [decode-attention.md](decode-attention.md)
- [linear-attention-gdn.md](linear-attention-gdn.md)
- [integer-deterministic.md](integer-deterministic.md)
- [metal-step-runtime.md](metal-step-runtime.md)

I checked the claims that change what we do against the cloned source. These commits exist with the subjects the reports give: MLX e9ad529 (#5126, in v0.33.0), 1e90e424 (#5174), 5beed19 (#4922) and 9ef1889 (#4973); llama.cpp d35dc4d (#31669); mlx-lm e9308d7 (#1559). lithos-metal is Apache-2.0 and has the probes the report names. One claim was wrong: on the M1, #4973 moves SDPA to the split kernel from **9** rows, not from 3 (the threshold is `gen < 15 ? 8 : 32`).

## Bottom line

Nothing released replaces our M1 kernels without redesign. That covers the float row kernel and the whole FX family: rows, norm, SwiGLU, residual, RoPE, attention and GDN. No public kernel on any GPU does integer GDN, or exact integer attention that gives the same answer for every split count, or a whole integer decode on Metal. Several pieces can be taken as they are, or as ideas that leave our bits alone. Three things in MLX's recent changes would quietly break our float bit-stability on an MLX upgrade.

## Take now (no redesign)

| # | What | Source (verified where noted) | Where it lands | Bits |
|---|---|---|---|---|
| 1 | One completion handler per command buffer, not per op. The author measured 12% less host encode on an M5 Max | MLX #5174, 1e90e424, MIT (verified) | Comes with the MLX bump. Read on the M1 through `--step-profile` (PR-CB-1) | host only, no change |
| 2 | Packed serial GDN kernel. Its reduction order is written out in source, and its bits do not depend on T or B | mlx-lm #1559, e9308d7, MIT (verified) | Float-mode GDN through `metal_kernel`. Needs a per-step state store added for verify (about 6 lines) and a pinned Metal math mode | float mode becomes shape-stable |
| 3 | Replay instead of rollback for GDN in speculative verify: keep pending k/v/g/β and replay the accepted tokens with the same update | llama.cpp #31669, d35dc4d, MIT (verified) | `RTFXK_GDN_HEAD` and the float GDN verify. Removes per-draft state copies | serial kernel, so the same bits |
| 4 | FX decode attention launched per KV head: one threadgroup serves all query heads of the group and the verify rows, and reads each K/V row once (vllm-metal, FlashInfer and FoldAttention all do this) | idea only. vllm-metal's code varies with batch composition | `RTFXK_ATTN_PART` | exact sums, so FX bits and digests do not change |
| 5 | Interleave x so one load serves several rows | metalSPARSE, arXiv 2611.14545 (code repo not reachable) | float `rt_qmv_rows.h` | arithmetic order unchanged |
| 6 | Probe for raw Metal encode, GPU cost per dispatch, and ICB replay | lithos-metal `probes/p7_dispatch_overhead`, 6653b7d, Apache-2.0 (verified) | an M1 tool beside `--step-profile`, so `encode_ms` reads as MLX overhead over raw Metal | none |
| 7 | Check every Metal scalar op (exp, sigmoid, CORDIC and the rest) over all 2^32 inputs, not samples. Use "0 changed answers vs fp32" as the bar for H-FX-2 | Unison, arXiv 2612.08359 (code not released). The only bit-exact cross-vendor result on an Apple GPU (M5 Max) | FX gates | test only |
| 8 | Count stalled decay updates per head in H-FX-3. A deterministic Weyl dither is the fallback if the drift test fails | arXiv 2612.29580; arXiv 2609.39185 with code ssm-dither@5fd80de, MIT | FX-6 gate | our int64 state is far from that band (hand count, not measured) |

## Hazards found (fix before any MLX upgrade)

1. **The GDN chunk pin.** In v0.33.0, MLX #5126 stops keeping the gated-delta chunk size from the first call. Our `fix_gated_delta_chunk()` relies on that cache. After a bump, decode would run the sequential kernel and prefill would run chunk 8, so the float bits would again depend on launch shape. Today the executor refuses an MLX library that differs from the one it was built with, so nothing breaks until we bump. Fix: set the chunk through `mx::config::update` (present in 0.32.5) instead of the warm-up call. Also refuse by name the GDN shapes MLX's fused kernel does not take (it accepts only Dk = Dv = 128 and six head pairs, and falls back silently for anything else).
2. **SDPA routing by row count.** MLX #4973 sends M1 verify calls of 9 rows or more to the split kernel, whose bits depend on row count. Any baseline arm must name the MLX version.
3. **qmv_impl rewrite.** MLX 245dac1 rewrites `qmv_impl`. Re-run the float bit twin on shapes that take that path before bumping.
4. **Supporting evidence.** MLX issue #4819 shows library kernel choice by row count flipping 30–38 of 256 greedy tokens. That is the reason we keep our own row kernels.

## What it says about the command-buffer plan

Every Apple measurement from October to December agrees on two points. Removing dispatches alone is worth 0 to 8% at batch 1, and persistent or grid-barrier kernels are neutral or slower (arXiv 2610.31479; mkc; a base-M3 probe). lithos-metal already built ICB replay for Qwen3.5-0.8B and reached only 0.96x mlx-lm on an M5 Pro (the authors' number, not reproduced). This lowers what we should expect from replay (T-S1f). PR-CB-1 already gates it on measured encode share. The report adds one arm: MLX also commits on `MLX_MAX_MB_PER_BUFFER`, which counts input elements, so weight reads alone can force commits.

## Later, on the CUDA backend

- Humming (vllm-project/humming@33fbe72, Apache-2.0) with `use_batch_invariant`.
- FlashInfer decode with `fixed_split_size`.
- vLLM's fused GDN decode and ReplaySSM.
- For FX on CUDA: exact integer sums from int8 tensor-core MMAs (Unison; tritify@db52e0c `digit_gemm.cu`, Apache-2.0). Our weights are already int8, so only the activation needs splitting: about 4 MMAs a layer against Unison's 8.
- Avoid carrying integer values in fp16 MMAs (arXiv 2612.26952: alignment truncates).

## Still ours to build (nobody has published it)

- An integer or fixed-point GDN update on any GPU.
- Exact attention whose answer does not depend on the split count, on any GPU.
- A whole integer LLM decode on Metal.
- Exact qmv of int4/int8 weights times 30-bit activations.
- M1 (Apple7) dispatch and kernel timings.
