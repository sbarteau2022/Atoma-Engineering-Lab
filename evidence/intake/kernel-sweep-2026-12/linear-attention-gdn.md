# Kernel sweep, Dec 2026: linear attention and recurrent-state kernels (Gated DeltaNet)

Swept 2026-12-21. Family: the GDN decode step, chunked prefill, causal conv1d, state precision and quantization, decay numerics, and deterministic or fixed-point state updates. Builds on FRONTIER.md LIT-A-ATTN-18/31–35 and LIT-A-KERN-08 and on the two reports named in the brief, and does not repeat them. Code was read from shallow git clones under `/tmp/claude-0/sweep-gdn/`. Papers were read through the Firecrawl research index; how far each was read is in §4.

## 1. Verdict table

| # | Item | Paper | Code (repo@commit, license) | Platform | What it does for us | Verdict | Why |
|---|---|---|---|---|---|---|---|
| 1 | MLX `fast::gated_delta_update` changes in v0.33.0 | none | ml-explore/mlx tag v0.33.0 (`e3bfb832`, 2026-12-18): `e9ad529` #5126, `5beed19` #4922, `d7fe877` #5102, `7666ea5` #5074. MIT | Metal (M1 included; #5074 is the NAX path for M5-class GPUs only) | This is the served float path today. #5126 removes the 0.32.5 behaviour that `fix_gated_delta_chunk()` depends on. #4922 adds `state_at` and `intermediate_states`. #5102 adds a `[B,T]` mask | ADAPT | It changes how we pin bits: an upgrade breaks the pin unless we do the work in §2.1 |
| 2 | mlx-lm "packed" GDN kernel, bitwise-pinned to an explicit-tree comparator | none | ml-explore/mlx-lm `e9308d7` (#1559, 2026-08-27), read at `bd0c171` (2026-12-16), `mlx_lm/kernels/gated_delta.py`. MIT | Metal, via `mx.fast.metal_kernel`, so it uses the same entry point as ours | A serial (token-order) float decode, verify and prefill kernel. Its reduction order is written out in the source (`shuffle_xor` 1,2,4,8,16), so it does not depend on how `simd_sum` lowers. Bits do not depend on T or B | ADOPT (float mode) | It ports straight into `mx::fast::metal_kernel` with no redesign. It gives the launch-shape-invariant float GDN that the chunk-8 pin cannot |
| 3 | llama.cpp "GDN: use replay instead of rollback" | none | ggml-org/llama.cpp `d35dc4d` (#31669, 2026-11-23), read at `50283ac`. `ggml/src/ggml-metal/kernels/gated_delta_net.metal`, `ggml_gated_delta_net_ext` in `ggml.h`. MIT | Metal, CUDA, Vulkan, WebGPU, CPU | Speculative rollback without state snapshots. The pending k, v, g, β of the last ubatch are kept and the next call replays `n_rep` of them "with the same state update as the main loop" before the new tokens | ADAPT | For a serial kernel the replay is bit-identical to stepping the tokens, so it fits both our math modes |
| 4 | "Cannot Forget, Cannot Stop: Rounding to Nearest Stalls the Recurrent State of Hybrid Reasoning Models" | arXiv 2612.29580 (2026-12-17) | no code link found | vLLM, CUDA | Mechanism: round-to-nearest drops any decay step below 0.5 ULP, so the slowest GDN heads stop forgetting. Proposes a deterministic store S = c·U with the decay absorbed into one fp32 scale per head | ADAPT (gate and metric for FX) | It names the failure mode our FX state must be shown free of (§2.4) |
| 5 | "Lost in Rounding: bf16 Recurrent State Makes Hybrid Reasoning Models Think Longer" | arXiv 2611.12127 (2026-11-09) | none seen | vLLM | On Qwen3.5-9B a bf16 RTN state raises 32K cap hits from 118 to 223 and lowers accuracy from 85.6% to 70.8% (abstract). Stochastic rounding with an integer-hash RNG matches fp32 | REFERENCE | Supports keeping the float state in fp32, as MLX already does. Nothing to port |
| 6 | StateTier, "Run Exact, Rest Compressed" | arXiv 2612.07603 (2026-12-04) | in SGLang, no repo link seen | CUDA (RTX 4090 runs Qwen3.5-0.8B) | Running state in fp32; resting snapshots in int8 with one scale per value row. Proves a resting error contracts (Lemma 3.1, Prop. 3.3) | REFERENCE | It is a lossy tier, and LIT-A-ATTN-18 fixes our persistence path as exact. Usable only as an optional named lossy tier for prefix-cache copies, never inside FX |
| 7 | State quantizers: PACE (2610.29545), LoReS (2611.01864), LinQuant (2610.39418), STEPQuant (2609.38169), LeapQuant (2609.38166), plus three more in §4 | Oct–Nov 2026 | various | CUDA | Lossy 4-bit and 8-bit state storage. LinQuant gives INT8 and INT4 prefill kernels | REFERENCE | They conflict with the exact-state rule. Two of their findings matter to us: errors gather along value-axis columns, and the slowest heads are the fragile ones |
| 8 | vLLM fused GDN decode and ReplaySSM | none | vllm-project/vllm@`3b733a5` (2026-12-21): `csrc/gdn/fused_gdn_decode*.cu`, `tests/kernels/mamba/test_replayssm_*`. Apache-2.0 | CUDA only | One CTA per (request, value head). Fuses the post-conv prep (gates, q/k norm), the recurrence and the gated norm. Up to 16 MTP tokens a call; the decode accepts any state dtype | ADOPT for the later CUDA backend only (float mode) | License is fine. It is CUDA only, so it does nothing for M1 |
| 9 | SGLang GDN backends: ReplaySSM spec verify, determinism guards | none | sgl-project/sglang@`d567be5` (2026-12-22), `python/sglang/srt/layers/attention/linear/gdn_backend.py`. Apache-2.0 | CUDA | Refuses FlashInfer and CuTe-DSL prefill under deterministic mode, because bf16 chunk-boundary states break prefix-hit determinism. ReplaySSM keeps a checkpoint plus a (d, k, g) ring, with hi/lo bf16 parts for compensated materialization | REFERENCE | Confirms our rules (snapshots must be the exact running state; the chunked and serial paths are different roundings). The docstring cites PR #28511; I did not open that PR |
| 10 | flash-linear-attention v0.6.2 | none | fla-org/flash-linear-attention tag v0.6.2 (`dcca11b`, 2026-12-18); fix `e093346` (#2081). MIT | CUDA, Triton, Ascend | A −∞ log gate (state reset) made the chunk cumsum produce NaN. The fix floors the log gate at `GATE_LOG_MIN = -110` inside the cumsum | REFERENCE | A decay-numerics lesson (§2.4). No Metal code |
| 11 | Flash-GDN2 (Part 1) | arXiv 2612.14177 (2026-12-09) | no repo seen | B200 (SM100) | GDN-2 kernels; "4.2-6.1x in T=1 decode (6,484 GB/s)" against cuDNN FROST (abstract only); FP8 state pooling | REFERENCE | Blackwell only, and a different block variant |
| 12 | cuDNN Linear Attention | arXiv 2611.36424 (2026-11-26) | ships in cuDNN (abstract says open source; not checked) | GB200 | Persistent fused kernels with split-dv for low B·H, and the q/k L2 norm and gate transforms fused in. "Up to 7.1x" forward over FLA Triton (abstract) | REFERENCE (CUDA later) | Aimed at training; the split-dv idea for low B·H applies to our decode at small batch |
| 13 | FlashQLA paper | arXiv 2611.32039 (2026-11-24) | in FLA (already in ONE_MIND) | CUDA | Context parallelism for GDN prefill | REFERENCE | Long-context, multi-GPU |
| 14 | KDA inference on AMX CPUs | arXiv 2612.12960 (2026-12-08) | none seen | Xeon AMX | Whole-head locality in a core's L2; serial whole-head decode with no barriers. 1.17–1.59x decode-kernel speedup (abstract) | REFERENCE | A layout idea for the CPU integer twin if its speed ever matters |
| 15 | CoPI (2612.23679), BLoCS-GDN (2612.27978), DeltaFlow (2612.06791; RTL at github.com/PercyHayes/DeltaFlow, not opened) | Dec 2026 | — | PIM, ASIC, systolic array | Replay of accepted updates beside the state; GDN hardware pipelines | REFERENCE | Hardware proposals |
| 16 | Native Sparse DeltaNet | arXiv 2612.30355 (2026-12-18) | none seen | GPU | 4 KiB paged recurrent memory | REFERENCE | A new layer kind that discovery may meet later |
| 17 | Prysm Alloy (LIT-A-ATTN-35) | blog | prysmlabs-ai/alloy@`0d2dd37` (2026-09-11). Apache-2.0 | Metal | The commit was "unknown" in FRONTIER and is now pinned. The GDN kernels come out of Alloy's own Python-to-MSL compiler on a PyTorch stack (`packages/alloy-metal/src/alloy/_compiler/`) | REFERENCE | No hand-written `.metal` GDN file to lift; porting means adopting their compiler |

## 2. ADOPT and ADAPT items

### 2.1 MLX v0.33.0 `gated_delta_update` (ADAPT; must be done before any MLX upgrade)

What I read:
- **Chunk choice.** In 0.32.5, `gated_delta_chunk_size` calls `config::get("MLX_GATED_DELTA_CHUNK", T > 8 ? (nax ? 16 : 8) : 1)`. `config::get` keeps the first default it sees, so the first call's T fixes the kernel for the rest of the process. Our `rt_mlx_model_executor.cpp` `fix_gated_delta_chunk()` (around line 2341) relies on exactly this: it runs a T=64 call first to pin chunk 8 (R-030).
- **The #5126 change.** It reads the config with default −1 and recomputes `T > 8 ? 8 : 1` on every call. Its test is titled "chunk size does not stick to the first call".
- **Effect on us.** On 0.33, the warm-up no longer pins anything. Decode and verify calls (T ≤ 8) would run the sequential kernel and prefill would run chunk 8. Those are different roundings, so the bits would depend on launch shape again. Our version check in `warm_compiled()` refuses a mismatched library, but only at load time.
- **Fix that works on both versions.** Call `mx::config::update("MLX_GATED_DELTA_CHUNK", C)` explicitly; `mlx/config.h` with `update` and `scoped_update` exists in v0.32.5. Our code refuses the environment variable by name, not this API.
- **Which C to pin.**
  - Today's pin, C = 8, has two problems. The chunk kernel takes `metal::fast::log(max(g, 1e-6f))` and `fast::exp`, so the decay passes through approximate log and exp and is floored at 1e-6, which is a log gate of about −13.8. It also inverts (I − KKᵀβ) by repeated squaring on SIMD-group matrices.
  - The sequential kernel `gated_delta_seq` multiplies by g exactly, in token order.
  - So C = 1 makes the served float path agree in kind with the FX twin, the Prysm rule (serial is the reference) and a replay design (§2.3). It costs prefill speed, which is not measured on M1.
  - Pinning C = 1 also makes `intermediate_states = true` (#4922, sequential only) and `mask` (#5102, sequential only) give the same bits as plain calls. `gated_delta_verify` could then be one launch returning the M states, instead of M launches with M state copies.
- **Gates.** A new R-030-style parity run judges C = 1. Add a bitwise check that one T = M call with `intermediate_states` equals M T = 1 calls, state and y.
- **Fail loud on shape.** `supported_gated_delta_shape` accepts only Dk = Dv = 128 with six (Hk, Hv) pairs; anything else silently takes the ops fallback, which is a third rounding. That conflicts with model-agnostic discovery. Refuse by name, or route other shapes to item 2's kernel.

### 2.2 mlx-lm packed / explicit-tree GDN kernel (ADOPT for the float mode)

- **What it is.** Two `mx.fast.metal_kernel` sources, `gated_delta_step_xtree` and `gated_delta_step_packed_btree`, which can be lifted into our C++ `mx::fast::metal_kernel` as source strings (MIT; keep the notice).
- **Arithmetic.** Per token and value row it computes `state *= g`, the k·state dot, `delta = (v − kv)·β`, `state += k·delta` and the q·state readout. Each lane keeps a sequential 4-element chain, then the butterfly is written out in the source.
- **Layout.** The packed variant puts 8 value rows in one SIMD-group, with 32 state floats per lane in registers. Grid is (32, Dv/8, B·Hv).
- **Tests in the repo.** `tests/test_gated_delta.py` pins packed = xtree = simd_sum kernel with `array_equal`.
- **What it replaces.** The `mx::fast::gated_delta_update` calls in `rt_mlx_model_executor.cpp`:
  - `gated_delta_rows`: N sequences become one launch with B = N, because rows are independent (b, hv) programs.
  - `gated_delta_verify`: M tokens become one launch after adding a per-step state store (about 6 lines, mirroring MLX's `store_steps`). That addition is the one change beyond a straight port.
- **Gates.**
  - Bitwise row check: B = N in one launch equals N one-row launches, and T = M equals M steps.
  - A parity run, because the bits differ from the chunk-8 baseline.
  - The kernel's preconditions (Dk = 128, Dv % 8 = 0, fp32 g and state, scalar gate) become named refusals rather than silent fallbacks.
- **Risks.**
  - Bit equality holds only if the compiler keeps the source's mul/add order. MLX picks a Metal math mode per compile (`device.cpp` `math_mode`, read at HEAD only). Pin the mode for this kernel and record it in the digest.
  - The tests' claim that the tree equals `simd_sum` holds only "on current Apple GPUs", which is why the explicit tree is the contract and not `simd_sum`.
  - Speed on M1 is unmeasured, and the PR gives no numbers.

### 2.3 llama.cpp replay instead of rollback (ADAPT for speculative verify in both modes)

- **What to take.** The contract of `ggml_gated_delta_net_ext`: the inputs `pend_k`, `pend_v`, `pend_gb` and `n_rep[n_seqs]`, plus the flag `keep`. The kernel first replays the first `n_rep` pending tokens with the main loop's update. With `keep` it returns the state after the replay.
- **Why it suits us.** Our FX `RTFXK_GDN_HEAD` already steps a chunk in token order and "equals the same number of decode steps bit for bit". The served float path would too under §2.1 or §2.2. So replay commits exactly the accepted prefix with no extra rounding, unlike the KVBuffer fold (LIT-A-ATTN-33), which reorders.
- **Memory (computed, not measured).**
  - A per-draft fp32 snapshot costs Dv·Dk·4 B = 64 KiB per value head at D = 128.
  - Pending factors cost about (Dk + Dv)·4 B + 8 B ≈ 1 KiB per head per token (fp32).
  - In FX they are the int32 block mantissas we already form, plus the per-vector exponents.
- **Changes.**
  - `rt_fx_gdn_kernels.h` `RTFXK_GDN_HEAD` gains a replay prefix.
  - `rt_fx_gdn.h` twin gains the same; `rt_fx_gdn_mlx.h` gains the pending inputs.
  - The float verify path in `rt_mlx_model_executor.cpp` drops its per-row state copies.
- **Gates.** Twin = Metal bit for bit with replay. "Replay n then step m" equals "step n + m" bit for bit. Refuse `n_rep > n_pend` by name.
- **Risk.** The pending buffers must be part of the snapshot or persistence record, or a resume after a crash loses them.

### 2.4 Rounding-stall finding, 2612.29580 (ADAPT as an FX gate)

- **The mechanism.** Any update below 0.5 ULP of the stored grid is lost under round-to-nearest. In GDN that hits the decay of the slowest heads. "Across models, roughly a third of heads exceed bf16's stall band, and the slowest 10%... exceed fp16's band as well." The median memory of the slowest tenth is 11.9–13.8 bits, so 1 − g is about 2⁻¹² to 2⁻¹⁴.
- **What it means for our FX.** Our state is int64 with one exponent per head and the top bit at or below 61, rounded ties-to-even once per word.
  - A decay step on word x stalls only when x·(1 − g) < 2⁻¹ ulp.
  - With 1 − g = 2⁻¹⁴, that is words more than about 46 bits below the head's top bit. This is my arithmetic, not a measurement.
  - So FX should be far from the stall band, but H-FX-3 only measures Frobenius drift against float64.
- **Add to H-FX-3 (FX-6).**
  - A per-head stall census on checkpoint activations: the count of words where `round(x·g) == x` while g < 1.
  - The census of 1 − g per head.
- **Optional deterministic design, if the FX state width ever shrinks.** The paper's S = c·U store applies the head-wide scalar decay to one scale instead of every word, so decay is never rounded. In FX terms, g multiplies the per-head mantissa once per token. Writes are then divided by c, so the rounding moves to the writes.
- **Float mode.** Keep fp32 state; the 1e-6 g floor in MLX's chunk kernel is one more reason for C = 1 (§2.1).

## 3. What is not out there (we must build it)

1. **An integer or fixed-point GDN kernel on any GPU.** None found. The only bit-exact integer GDN remains the FPGA/ASIC tile (2611.18422, already in the prior report). Our `rt_fx_gdn*` is still first of its kind; nothing replaces it.
2. **A standalone Metal causal-conv1d decode kernel.** None found:
   - MLX and mlx-lm use the general `conv1d` (mlx-lm: `nn.Conv1d` with groups = conv_dim).
   - llama.cpp has `ssm_conv` in `ssm.metal` (not read in detail).
   - FLA's `causal_conv1d_update` fix (#2126) is Triton.
   - Our FX `RTFXK_GDN_CONV` has no external reference to check against beyond the twin.
3. **Any GDN timing on M1.** None found, for MLX's chunk or sequential kernels, mlx-lm's packed kernel, or llama.cpp's Metal kernel. Prysm's numbers are M4 Max. P2-36 must measure them.
4. **A float GDN kernel whose determinism contract holds across MLX versions.** None in MLX: #5126 changed which kernel runs with no change to the API. Only mlx-lm's explicit-tree kernel states a reduction-order contract.
5. **A recurrent-state rounding analysis for wide integer grids.** All state-precision work is ≤ fp32 floating point. The stall census in §2.4 is ours to run.

## 4. Search record

**Code read (cloned 2026-12-21):**
- mlx@`dd1e87f` (fetched with tags; v0.32.5 and v0.33.0 diffed): `gated_delta_update.cpp`, `kernels/gated_delta_update.h`, `fast.h`, the python `fast.cpp` docstring, and commits #5126, #4922, #5102, #5074, #4760, #4792.
- mlx-lm@`bd0c171`: `kernels/gated_delta.py`, `layers/recurrent.py`, `models/qwen3_5/layers.py`, the test names.
- llama.cpp@`50283ac` (blobless, deepened 1,500): `ggml.h` GDN API, `gated_delta_net.metal` (structure), commits `d35dc4d` #31669 and `3f4c934` #34215. PR numbers are taken from the commit subjects.
- flash-linear-attention@`8492b74`: commit log since 2026-10-15, plus `e093346` #2081, `a2bb746` #2152 and `5ba74d3` #2126 (bodies).
- sglang@`d567be5`: `gdn_backend.py` (validation and ReplaySSM docstring).
- vllm@`3b733a5`: file list, the `fused_gdn_decode.h` header, the ReplaySSM equivalence test docstring.
- alloy@`0d2dd37`: grep only.
- Not read: vllm-metal; the llama.cpp `ssm.metal` details; the DeltaFlow repository.

**Paper queries** (firecrawl_research_search_papers; dates from 2026-09-01 or 2026-10-15):
- "Gated DeltaNet inference kernel decode recurrent state"
- "quantization of recurrent state linear attention hybrid model precision drift"
- "Apple Silicon Metal kernel linear attention Gated DeltaNet on-device inference"
- "integer fixed-point recurrent state update linear attention bit-exact deterministic"
- "speculative decoding verification hybrid linear attention state rollback replay kernel"

**Full-text passages read:** 2612.29580 (methods, Algorithm 1 text, head census, Appendix I, Table 2) and 2612.07603 (§3.3, Prop. 3.3, setup, Table 5).

**Abstract only:**
- Kernel and serving papers: 2612.14177, 2611.36424, 2611.32039, 2612.12960, 2612.23679, 2612.27978, 2612.06791, 2612.30355, 2610.31479.
- State-precision and quantization papers: 2611.12127, 2610.29545, 2611.01864, 2610.39418.
- Titles only: 2609.38169, 2609.38166, 2610.39931, 2610.15709, 2610.15139.

**Already in FRONTIER or the earlier reports, skipped:** 2611.38968, 2611.14246, 2611.18422, 2611.13730, 2611.27554, 2610.31479.
