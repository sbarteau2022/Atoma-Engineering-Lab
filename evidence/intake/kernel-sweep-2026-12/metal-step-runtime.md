# Kernel sweep, Dec 2026: the step around the kernels on Apple Silicon (metal-step-runtime)

Sweep date 2026-12-21. Family: command-buffer encoding overhead, indirect command buffers (ICB) and replay, persistent kernels and megakernels, whole-step fusion, MLX compile and graph caching, mlx-lm / vllm-metal / llama.cpp step overhead, Metal 4. Our own measure is `om-server --step-profile` (`encode_ms` / `wait_ms` / `graph_nodes`, PR-CB-1 in ONE_MIND §3.4.5.5, line ~1310). Exploratory M1 numbers already on record (§3.4.5.2, MC-T-S1a timing, swap over the bar): overlap on vs off is 50.96 vs 47.20 tok/s at 8-bit and 76.12 vs 65.98 at 4-bit, and compiled (C) is about 3 percent slower than B.

**Bottom line.** Nobody ships something we can drop in that removes the step overhead *inside MLX*. MLX has no ICB or command-buffer capture: there is no `IndirectCommandBuffer` or `MTL4` use anywhere in `mlx/` at `dd1e87f`. Two upstream MLX changes cut host encode cost and come free with a version bump. One Apache-2.0 engine, lithos-metal, has already built our T-S1f replay design (an ICB, GPU-resident step state, a token ring and a re-encode fallback). It also measured it on Qwen3.5-0.8B, and there it reached only 0.96x mlx-lm. Every Apple-side measurement from Oct to Dec 2026 says the same thing: once encoding overlaps the GPU, removing dispatches is worth 0 to 8 percent at batch 1, and persistent grid-barrier megakernels are neutral or slower. That moves the expected value of T-S1f down. It does not change PR-CB-1's decision rule.

## 1. Verdict table

| # | Item | Paper (id, date) | Code (repo@commit, license) | Platform | What it does for us | Verdict | Why |
|---|---|---|---|---|---|---|---|
| 1 | MLX: one completion handler per command buffer instead of one per op | none (PR #5174, merged 2026-12-20) | ml-explore/mlx@1e90e424, MIT. On main only; **not** in v0.33.0 | Metal, all M | Lowers the host `encode_ms` our profile measures. Author's numbers on an M5 Max: a 28-layer decode-shaped graph went from 345 handlers to 14, encode 443.9 to 389.8 µs (-12.2%), pipelined 531.2 to 462.8 µs (-12.9%) | **ADOPT** (cherry-pick onto our pin, or bump past it) | Host-only change, no kernel touched. It goes straight at what H-CB-1 measures |
| 2 | MLX v0.33.0: kernel-name construction without `ostringstream` (#5026), compiler fusion rewrite with horizontal fusion (#4953), compile cache key and stream fixes | none | ml-explore/mlx tag v0.33.0 = e3bfb832 (2026-12-18), MIT. We pin v0.32.5 = cfc675e9 (2026-11-25) | Metal | #5026 cuts per-dispatch host string building. The PR shows before/after profiles only as images (no numbers I could read). #4953 now merges elementwise groups that read the same arrays | **ADOPT, gated** | #4953 regroups what `mx::compile` fuses, so the float library path's bits under `--step-program compiled` can move. Rerun PR-TS1A-1 gate 1 and every digest. FX kernels are `metal_kernel` nodes and are not fused, so they should be unaffected, but the gate still has to show it |
| 3 | lithos-metal runtime: an ICB encoded once, a host pump, `StepState`, a token ring, and a re-encode fallback | builds on MPK, arXiv 2512.22219 | lithos-ai/lithos-metal@6653b7d (2026-10-21, latest), Apache-2.0; `runtime/src/metal_core.{h,mm}` (636 lines with `native.mm`) | Metal, M3/M4/M5, macOS 26+. M1 is not a listed backend | This is exactly our T-S1f design, already built and tested ("ICB ≡ re-encode bit-for-bit", 1,000 self-advancing steps from one encode) | **ADAPT** (design and test contract; a port only if PR-CB-1 says build) | It runs outside MLX, so taking it means route B (our own Metal command lists) for every kernel in the step. Their own result on the same 0.8B model: 6.45 ms/token against mlx-lm's 6.2 ms (0.96x) on an M5 Pro, with the host 0.1% busy |
| 4 | lithos probe `p7_dispatch_overhead` | none | same repo, `probes/p7_dispatch_overhead.{m,metal}`, 58+10 lines, Apache-2.0 | Metal, any M | Measures raw CPU encode per dispatch, GPU cost per dispatch, ICB replay and the commit+wait round trip. Published runs: M3 Pro encode 0.18 µs/dispatch serial and 0.54 concurrent; GPU 2.1 vs 1.3 µs/dispatch with ICB replay; sync round trip 0.161 ms | **ADOPT** (as a measuring tool, not code in the engine) | Gives PR-CB-1 the M1's raw-Metal floor to compare against MLX's `encode_ms`. Compiles at run time with the Command Line Tools |
| 5 | lithos GDN mixer megakernel: recurrent state partitioned by value columns, one kernel per mixer | none | same repo, `monolith/compiler/gdn_fusion.py`, Apache-2.0 | Metal, M3+ (measured M5 Max/Pro) | Possible future shape for the 6-dispatch FX GDN chain (conv, norm, head, norm, out, hist) | **REFERENCE** | Float, NVFP4/BF16, no M1 recipe. Their own probes found a dispatch boundary (1.4 to 1.8 µs) cheaper than any in-kernel barrier they built (2.0 to 5.4 µs) |
| 6 | mkc (metal-megakernels): whole decode step in one persistent kernel, launched through `mx.fast.metal_kernel` | none | KevGomes1403/metal-megakernels@964d87c, **no license file** | Metal, base M5 (10-core) only | The only one built on our exact API. Measured against mlx-lm: Qwen3 0.6B/4B/8B 1.003x to 1.081x, Qwen3.5-35B-A3B (GDN) 1.064x to 1.086x | **REFERENCE** | No license, so nothing can be copied. Its grid barrier needs every threadgroup co-resident ("all 10 threadgroups must run at once ... Metal does not formally guarantee this"); our M1 has a different core count |
| 7 | metal-megakernel (Rust + ObjC): Metal 3 vs Metal 4 encoder vs static/GPU-driven ICB vs persistent | none | saurabhghatnekar/metal-megakernel@f4c3899, **no license file** | Metal, M2 Max and base M3 8 GB | Base-M3 probe (`results/community/cross_chip_apple_m3_20261211_142251.log`), GPU cost per stage, 48 stages: Metal 3 single encoder 1.18 µs, Metal 4 encoder 1.20, static ICB 1.35, GPU-driven ICB 1.53, persistent grid barrier 1.94. OLMoE on M2 Max: GPU-driven ICB 0.90x mlx-lm | **REFERENCE** | No license. Data point: on a base chip, ICB and persistent kernels cost *more* GPU time per stage than a plain encoder; they only save host time |
| 8 | MonoKernel | none | deeflect/monokernel@5f32647, Apache-2.0 | Metal, M4 | The whole loop in one dispatch for sub-MB TinyStories models | **REFERENCE** | Only for toy-sized models; nothing transfers to 0.8B |
| 9 | "Evaluating the Applicability of LLM Inference Optimizations on Apple Silicon" | arXiv 2610.31479 (2026-10-22), full text read | none found | M2, M2 Pro, M3 Ultra, M4 Pro | MLX GPU-side dispatch boundary 3.04 µs. CPU graph build+encode 0.54 ms/token, "≈ 0" of it visible once pipelined (M4 Pro). A whole MoE block fused into a persistent kernel: 1.8x *slower*. Plain device stores were 96% stale across threadgroups without atomics. Dependent-chain bandwidth as a share of the independent chain: M2 91%, M4 Pro 68% | **REFERENCE** | The best current Apple measurement of our question. Its conclusion: "attempts aimed only at removing dispatches were neutral or negative" |
| 10 | BaseRT, a native Metal runtime (and its M5 sequel) | arXiv 2607.00501, 2607.19438 (abstracts only) | basecompute/baseRT@a517339, Apache-2.0 *wrapper*; the engine is a **proprietary binary** | Metal, M1+ (macOS 15+), supports `qwen3_5` | Claims decode up to 1.35x over MLX (M3/M4 Pro). Usable only as a black-box speed baseline on the M1 | **REFERENCE** | No engine source to read or port |
| 11 | llama.cpp Metal: `n_cb` extra threads encode command buffers in parallel; the main thread encodes `max(64, 0.1·n_nodes)` first; barriers only where memory ranges overlap | none | ggml-org/llama.cpp@50283ac, MIT; `ggml-metal-context.m` L484-518; range fix b8d32bd (#34985) | Metal | Parallel encoding is the one host-side mechanism MLX lacks | **REFERENCE** (ADAPT only if B's `encode_ms` > GPU time) | Our overlap already hides encoding. This pays only when the host is the critical path |
| 12 | llama.cpp Vulkan command-buffer capture and replay | none (PR #34011, 2026-12-19) | llama.cpp@0e2d1bc, MIT | Vulkan | The worked rules for when a replay goes stale: buffer reallocation, fusion state, use counts, LRU of 256 graphs | **REFERENCE** | The invalidation checklist T-S1f would need (our pool growth retraces) |
| 13 | vllm-metal: independent kernels encoded in one MLX concurrent scope with an explicit `barrier()` (#1189); draft `async_eval` overlap (#1553) | none | vllm-project/vllm-metal@b0bbeae / 0bd720e, Apache-2.0 | Metal / MLX | MLX inserts a barrier whenever a dispatch writes a buffer an earlier one wrote, even for disjoint rows. A custom primitive can opt out | **ADAPT** (small) | Applies wherever our row/FX kernels issue dispatches that write disjoint parts of one output |
| 14 | Metal 4 core API: `MTL4CommandQueue`, reusable `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4ArgumentTable`, untracked resources with explicit barriers | Apple docs "Understanding the Metal 4 core API" (read) | n/a | Every Apple-silicon Mac on macOS 26+ (support.apple.com/102894). Our M1 runs macOS 27.2.1 | Lower host cost per encode and command buffers that can be reused | **REFERENCE** | MLX does not use it. Probe data (item 7) shows the GPU cost per stage is the same as Metal 3. Only relevant to route B |
| 15 | Rigel: Metal 4.1 tensor path on M4 Max | arXiv 2606.12765 (abstract) | MIT per abstract (repo not opened) | M4 Max | `matmul2d` runs on shader cores before M5 | **REFERENCE** | Nothing to gain on the M1 |
| 16 | CUDA megakernels: MPK, Spec-MK, MegaOps, "Why Residency Can Mislead", ForgeMegakernel, "One Megakernel is Not Enough", regime-aware megakernels, GPUOS | 2512.22219 (abstract); 2612.30452 (full text, 2026-12-18); 2611.16248, 2611.00495, 2609.12379, 2610.35336, 2611.20095, 2604.17861 (abstracts) | MPK: mirage-project/mirage (license not checked). The others name no code | CUDA (H100/B200) | Spec-MK on B200: a serial megakernel is 1.02x to 1.19x over SGLang, and draft/target fusion takes it to 1.24x to 1.33x (Qwen3-1.7B, batch 1). "Residency": PDL alone gives TK's 5.7% | **REFERENCE now; candidate for the later CUDA backend** (MPK) | None of them runs on Metal. Their common lesson (several megakernels or none, chosen per regime) agrees with item 9 |

## 2. ADOPT and ADAPT items in detail

**Item 1 (MLX #5174).** What we take: the change to `mlx/backend/metal/{device.h,device.cpp,eval.cpp}` (+370/-28, most of it tests). `gpu::eval` used to register one `addCompletedHandler` block per primitive. Now retention goes into vectors on `CommandEncoder` and is handed off once in `commit()`. This changes no file of ours, only the MLX pin (`OM_MLX_ROOT` build). Gates:
- `test_mlx_step_program` and all digests must stay identical. It is a host-side lifetime change, so no bits should move. If one does, that is a bug in the cherry-pick.
- Fail loud: the PR's own peak-memory bug, fixed before merge (owned buffers released before `completion()`), matters on an 8 GB M1. Rerun the swap-under-1 GB rule.

Risk: it lands on main after v0.33.0, so a cherry-pick onto 0.32.5 crosses #5135 (cross-stream retention), which it builds on. The cleaner path is to bump to the first release that contains both #5135 and #5174.

Prediction for PR-CB-1: the M5 Max decode numbers imply roughly 1.3 µs per op of MLX host encode before the change, against 0.18 to 0.54 µs per dispatch for raw Metal (item 4). On the M1 the absolute cost is higher. Run arm B's `encode_ms` before and after the bump as an extra arm, B'.

**Item 2 (v0.33.0 bump).** It touches nothing of ours, but #4953 changes what `--step-program compiled` fuses. Our C arm was bit-equal to B on Metal only because compile fused nothing bit-relevant there (§3.4.5.2's CI correction shows the CPU library is the opposite case). Gate: PR-TS1A-1 gate 1 (313 replies, both checkpoints) and `traces == programs`, rerun before any timing. H-CB-2 ("compile fuses elementwise ops only") is still true, but horizontally fused groups now cut `graph_nodes`. Record `graph_nodes` before and after the bump.

**Item 3 (lithos-metal runtime, adapt the design).** What we take now, without code:
- (a) Kernel parameters live in buffers, because ICB commands cannot carry `setBytes`. That rules out how our `metal_kernel` calls pass shapes and template constants per call; under replay, the position, length and block table must already be GPU-resident. Our compiled program already has them as inputs (§3.4.5.2).
- (b) A `barrier_before` flag per command, set only on real read/write dependencies at buffer granularity. Their measurement: an ICB barrier orders the flagged command behind *all* earlier ones.
- (c) Buffer offsets must fit in 32 bits (Metal's ICB limit). Our paged K/V pools and stacked weights need checking against it.
- (d) A re-encode fallback that runs the same op list, with the test "ICB ≡ re-encode bit-for-bit, early exit after `done`".
- (e) Several steps per command buffer, bounded by a `max_cb_ms`.

If PR-CB-1 says build (H-CB-1 holds), the port replaces the MLX executor's per-step `async_eval` for the decode program only. It needs our kernels as plain Metal pipelines created with `supportIndirectCommandBuffers = YES`, so the `metal_kernel` sources are reused but MLX's encoder is not. That is route B, and it is a large change.

Gates:
- **Bit-equality twin:** ICB replay must equal re-encode, and re-encode must equal today's MLX step, under `--math fixed` and the float library math.
- **Model-agnostic:** the op list comes from the executor's graph, not a hand-written Qwen schedule.
- **Fail loud:** if the pool grows, the ICB must be re-encoded and counted, the same way a retrace is counted today. Item 12 has the full invalidation checklist.

Risks:
- Their 0.96x on 0.8B (M5 Pro, BF16) says host-free replay does not beat MLX by itself once MLX's encoding is pipelined.
- M1 is not a backend they qualified.
- Their probes run on macOS 26. Compute ICBs themselves are long-standing Metal, but on Apple7 the M1 is unmeasured.

**Item 4 (the p7 probe).** Add it to the next M1 packet as a step before the PR-CB-1 arms. Build: `clang -fobjc-arc -O2 -framework Foundation -framework Metal ... p7_dispatch_overhead.m`. Copy it into `sandbox/` with its Apache header and NOTICE. It touches no engine file and needs no bit gate. What it reports: the M1's raw encode cost per dispatch, GPU cost per dispatch with and without ICB, and the sync round trip. With those numbers, `encode_ms / graph_nodes` from `--step-profile` becomes "MLX overhead over raw Metal", which is the number that decides between replay (T-S1f) and fewer dispatches (part 2).

**Item 13 (concurrent scope).** Where a single primitive of ours encodes two independent dispatches that write disjoint rows or pages of one output, encode them in MLX's concurrent context with an explicit barrier before the consumer. This is in-kernel scheduling only, so it changes no bits. Gate: the existing twin tests. Risk: a missed barrier is a silent race, so keep it to cases where the disjointness is structural.

**PR-CB-1 note (from reading MLX `device.cpp` at dd1e87f, not from any paper).** A commit is triggered by `buffer_ops_ > max_ops` **or** `(buffer_sizes_ >> 20) > max_mb`. `buffer_sizes_` adds `a.data_size()`, which counts *elements* of each unique input buffer, not bytes. M1 is arch suffix `g`, so the defaults are 40 ops and 40 (M elements). The weights are read as uint32 words, so the weight inputs of a 0.8B step alone can force several commits whatever the ops cap is. H-CB-3 sweeps only `MLX_MAX_OPS_PER_BUFFER`. I suggest an amendment, made before any data, that adds `MLX_MAX_MB_PER_BUFFER` = 1000 (effectively off) as an arm.

## 3. What is not out there

- **Replay inside MLX.** No MLX release, branch or PR I saw records or replays command buffers. Upstream work goes the other way: making per-op encoding cheaper (#5174, #5026). If replay is wanted, it is route B and ours to build, with lithos-metal as the Apache-licensed pattern.
- **Any M1 measurement.** Every Oct to Dec 2026 number above comes from M2 or newer, mostly M3 Pro, M4 Pro or M5. Nobody has published raw Metal or MLX dispatch costs on Apple7. Our `--step-profile` plus the p7 probe would be the first.
- **Megakernels with exact integer math.** No persistent or fused kernel anywhere comes with a CPU-twin bit-equality contract. lithos keeps "every output bit" for GEMV geometry choices, and mkc accepts logit ties within 0.25. FX would also have to handle cross-threadgroup publication: 2610.31479 measured plain stores 96% stale, and the base-M3 probe (item 7, unlicensed, data only) shows the same without `seq_cst`. Integer associativity makes order free, but visibility still needs atomics and fences. That part is ours to engineer and to prove in the twin.
- **A GDN megakernel for 8 GB or base-core chips.** The only GDN mixer megakernel (lithos) has recipes for M3+ Pro/Max/Ultra and M5 only.
- **A Metal cooperative launch or occupancy query.** Public Metal still offers neither (2610.31479; mkc's safety note). Any grid-barrier design on the M1 depends on co-residency that Metal does not guarantee.

## 4. Search record

**Paper searches** (firecrawl_research_search_papers):
- "megakernel persistent kernel LLM decode fusion whole decoding step" (from 2025-06)
- "Apple Silicon Metal LLM inference kernel launch overhead command buffer"
- "Metal 4 indirect command buffer GPU-driven inference Apple GPU"
- "MLX framework decode step overhead graph compilation Apple silicon benchmark mlx-lm llama.cpp"
- "persistent megakernel small model single-batch decode latency launch overhead elimination"
- "Apple M-series unified memory LLM decode MLX Metal kernels evaluation" (2026-11-10 to 12-21)
- "CPU launch overhead GPU-resident decode loop graph replay host-free token generation" (2026-11-01 to 12-21)

**Full text read:** 2612.30452 (Spec-MK) and 2610.31479 (Apple applicability), both via firecrawl_research_read_paper.

**Abstract only:** 2607.00501, 2607.19438, 2606.12765, 2604.02344, 2608.08730, 2611.00495, 2512.22219, 2609.12379, 2610.35336, 2611.20095, 2611.16248, 2604.17861, 2601.19139, 2612.18788 (Ozaki-II INT8→FP64 on M5 neural accelerators; may interest the integer family), 2611.17294.

**Web:**
- Search: "megakernel Metal Apple Silicon LLM decode persistent kernel github".
- Apple "Understanding the Metal 4 core API" (read).
- support.apple.com/102894 (Metal 4 on all Apple silicon, macOS 26+).
- mirage issue #773 (Fall 2026 roadmap lists Apple silicon M4/M5 only; read via a stored copy).
- MLX PR pages #5174 (tables read) and #5026 (numbers only in images).

**Code cloned and read** (into /tmp/claude-0/sweep-msr/):
- ml-explore/mlx@dd1e87f (tags v0.32.5 cfc675e9, v0.33.0 e3bfb832; ancestry of #5174, #5026, #4953 and #5135 checked with `merge-base`)
- ggml-org/llama.cpp@50283ac
- vllm-project/vllm-metal@c11c48b
- ml-explore/mlx-lm@bd0c171 (nothing on step overhead since Oct)
- lithos-ai/lithos-metal@6653b7d; jiazhihao/mpk-apple@8734b4f (archived, points to lithos)
- KevGomes1403/metal-megakernels@964d87c
- saurabhghatnekar/metal-megakernel@f4c3899
- deeflect/monokernel@5f32647
- basecompute/baseRT@a517339

**Not opened:** the Hazy Research megakernel code. I found no Metal port of it; Spec-MK cites only the blog post. The Rigel repo. The MPK repo license.

**Caveat:** the lithos 0.8B numbers come from the project's own implementation plan (`plans/implementation-plan.md`, status entries dated 2026-09-24). They are measured by the authors, not reproduced.
