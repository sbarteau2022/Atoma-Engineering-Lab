# RT batching and persistence tracks B1-B5: design and preregistration

Version 0.1.0, 2026-11-29. Status: **PROPOSED**. Owner order: implement B1-B5, run independent work concurrently where measurement validity allows.
Sources: `evidence/rt-batching-probes/RESULTS.md` (P1-P3), vault `llm-serving-batching-2026-11/LLM serving batching papers audit.md`. Rule (owner): judge a paper by whether its logic gives an edge on MLX/Apple silicon when engineered, not by copy-paste portability.

## Measured starting point (LIVE-MEASURED, exploratory)
- Model Qwen3.6Cyber: 40 layers (10 full attention, 30 gated-DeltaNet), MoE 256 experts top-8 + shared expert, 4-bit affine (gates 8-bit), vocab 248,320, KV 20,480 B/token.
- Decode at 8k: eval 12.3-12.8 ms, executor-thread CPU 6.8-7.2 ms, 2,973 unevaluated graph nodes per step (about 2.4 us CPU per node). At 32k: eval 14.4-15.5 ms, CPU 7.2-8.6 ms.
- Bound (not measured): active weights about 3B params at ~4.5 bits, about 1.7 GB per token, so a GPU-bandwidth floor of roughly 8-9 ms at ~200 GB/s. CPU encode can therefore cost at most the gap between that floor and the observed step, an estimated 20-35%, not 2x. To be settled by B2's first measurement.
- 32k prefill about 27 s; 32k prefix KV is 671 MB; uncached file reads 11.6-12.0 GB/s (about 60 ms).
- Two MLX GPU streams did not overlap a GEMM with decode attention (-5.5% / +1.5%).

## Tracks, gates and falsifiers
B1 SSD KV tier (persistent HyperCoreLM fast path)
- Build: content-addressed page files (block hash -> K/V bytes per attention layer + block-aligned GDN snapshot) written behind the existing write-behind path; restore by direct read into PagePool pages (no SurrealDB on the hot path; SurrealDB keeps identity, digests, receipts).
- Gates: restored prefix decode is bitwise equal (E-ID) to recompute; SHA-256 per page verified on read; a corrupted file is rejected without failing the run; restore time for 32k prefix <= 1/20 of recompute (falsifier: > 1/20).
B2 Dispatch reduction
- Step 1 measurement: GPU-only time per step (Metal counters or command-buffer GPUStartTime/GPUEndTime) to bound B2's ceiling. Step 2: cut graph nodes (fuse per-layer elementwise chains with mx::compile, drop no-op reshapes/astype), then preencoded/compiled whole-step decode.
- Gates: bitwise E-ID vs current engine; decode step wall time at 8k and 32k improves beyond noise; falsifier: GPU-only time within 10% of wall (then B2 is closed).
B3 Packed ragged forward + batch invariance
- Build: one [sum L, d] pass for projections/MoE/norms using plan cu_seqlens; attention and GDN per sequence; serial executor kept behind a flag as reference.
- Gates (before speed): request alone vs in mixed batches gives identical tokens and declared logit tolerance; kernel choices independent of batch composition (Detent rule); snapshot equality at page boundaries. Then throughput and TBT at concurrency 1/2/4/8.
B4 Scheduler policy (pure Rust, deterministic)
- Fitted cost model (VelServe Eq. 1) from logged step times + GDN term; tail margin Q and budget N* (Algorithm 1); SRPT prefill order; budget-sized prefill chunks for hybrid models (multiples of page_tokens ending on a boundary); prefix-hit queue ordering; KV/snapshot memory split and admission cap (makespan paper).
- Gates: all existing scheduler tests green; new deterministic unit tests; replayed-trace P99 TBT and TTFT vs current policy.
B5 Engineered prefill/decode overlap
- Naive two-stream falsified (P2). Candidate: concurrent dispatch inside one encoder or a fused prefill+decode schedule. Starts only after B3; gate: measured overlap > noise on the P2 microbench, then engine TBT.

## Order and concurrency
- GPU timing work (B1 restore timing, B2, B3, B5) runs serially on a quiet machine; concurrent GPU jobs invalidate each other's timings.
- B4 is CPU-only Rust with deterministic tests and runs concurrently with GPU-light build work, never during a timing gate.
- Cloud-side helpers cannot reach the repo (cloud shell network is off), so concurrency is on the Mac only.
- Each track runs as its own frontier-loop campaign with owner-set gates; dated amendments only.

## Amendment 2026-11-29 (owner): B4 page contract and replay scoring (frozen)
- Base page P0 fixed; block hashes, recurrent snapshots and SSD-tier keys live at P0 and are never invalidated by a superpage change.
- Superpage S = 2^k·P0 under a hard cap S_max is an allocator property only; block table and kernels always address at P0 (kernel PT = P0); mixed tables (superpage runs, fallback base pages, partial tail) are valid; no code may assume full, aligned or contiguous superpages.
- Hysteresis governor in Rust on step receipts: band ±1 k around best observed, resize only after M consecutive out-of-band windows, one step, cool-down; fixed pool page count; base-page fallback on fragmentation; existing sequences keep their layout.
- B4 replay gate: primary score candidate P99 TBT at 80% load (minimize); hard guard candidate P99 TTFT <= baseline × 1.02 at 50% and 80% load. Strikes reset at this change; cycles 3-4 re-run.
