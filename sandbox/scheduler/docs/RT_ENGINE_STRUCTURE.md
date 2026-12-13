---
title: "v2 runtime split — first-draft structure (Rust scheduler side + C++ rt_* engine)"
document_type: "implementation"
version: "1.2.0"
date: "2026-11-18T06:30:00Z"
implementation_date: null
author: "Claude for Stewart Barteau"
reviewers: []
status: "draft"
related_files:
  - {path: "native/rt/rt_abi.h", lines: null, role: "primary"}
  - {path: "native/rt/rt_engine.cpp", lines: "1-624", role: "primary"}
  - {path: "native/rt/rt_plan_validator.cpp", lines: "1-395", role: "primary"}
  - {path: "native/rt/rt_page_pool.cpp", lines: "1-225", role: "primary"}
  - {path: "native/rt/rt_snapshot_store.cpp", lines: "1-144", role: "primary"}
  - {path: "native/rt/rt_attention_reference.cpp", lines: "1-142", role: "primary"}
  - {path: "native/rt/rt_reference_executor.cpp", lines: "1-391", role: "primary"}
  - {path: "native/rt/rt_sha256.cpp", lines: "1-123", role: "supporting"}
  - {path: "native/rt/rt_paged_attention.metal", lines: "1-108", role: "supporting"}
  - {path: "src/rt/", lines: null, role: "primary"}
  - {path: "native/rt/tests/", lines: null, role: "test"}
  - {path: "examples/rt_reference_smoke.rs", lines: "1-141", role: "test"}
  - {path: "Cargo.toml", lines: null, role: "config"}
  - {path: "build.rs", lines: "18-40", role: "config"}
related_issues: []
related_documents: ["RUNTIME_SPLIT_DESIGN.md", "VLLM_METAL_BASELINE_PREREGISTRATION.md"]
tags: ["v2", "runtime-split", "abi", "paged-kv", "determinism"]
---

# Executive Summary

Evidence label: **COMPONENT-TESTED** for the structure and the CPU reference path; **PROPOSED** for everything about real models, Metal and performance. This is the skeleton of the v2 split: a plain-C contract (`native/rt/rt_abi.h`), a C++ engine that owns pages, snapshots and execution behind it, and the Rust side that builds plans, tracks prefix blocks, chooses eviction victims, discovers model architecture from a checkpoint config, and drives the engine asynchronously from tokio. The only executor is a deterministic CPU toy model used to test the plumbing. No real model runs on this path yet.

# Problem Statement

`RUNTIME_SPLIT_DESIGN.md` fixed the ownership split but nothing implemented it. The existing native path is model-specific (`rs_qwen_*`) and has no paged KV.

# Solution Overview

Behind a new cargo feature `rt-engine` (off by default, so existing builds are unchanged):

| Layer | Files | Role |
|---|---|---|
| Contract | `native/rt/rt_abi.h`, `src/rt/abi.rs` | C structs with pinned sizes (no implicit padding), status codes, functions; Rust mirror with matching compile-time size assertions |
| C++ plan + memory | `rt_plan_validator`, `rt_page_pool`, `rt_snapshot_store` | Deep-copy and validate every plan; generation-tagged pages and recurrent snapshots with pinning, spill/restore |
| C++ engine | `rt_engine.cpp`, `rt_sha256.cpp` | Ticketed submit/collect, one worker thread, callback outside the lock, in-flight cap, SHA-256 receipt per step |
| C++ compute | `rt_attention_reference.cpp`, `rt_reference_executor.cpp`, `rt_paged_attention.metal` | CPU paged varlen causal attention oracle (GQA, sliding window, fixed ascending reduction); toy executor; Metal kernel skeleton (not compiled) |
| Rust scheduler side | `src/rt/{plan,determinism,pages,policy,discover,engine}.rs` | Plan builder mirroring the C++ invariants; seed derivation; chain-hash exact-prefix block index; LRU (H0) and experimental hyperbolic (H1) policies; HF config discovery; async `Engine` wrapper |

# Implementation Details

## Files Modified

New: 35 files under `native/rt/`, `src/rt/`, `examples/rt_reference_smoke.rs`. Edited: `Cargo.toml` (feature `rt-engine`, example), `build.rs` (compiles the seven `native/rt/*.cpp` only with the feature), `src/lib.rs` (`pub mod rt`).

## Languages Chosen and Why

C++20 for the engine (direct path to MLX C++ and Metal later; owner decision 2026-11-17). Rust for scheduling, policy and discovery. Plain C at the boundary so neither side's types cross it.

## Grounding in Verifiable Literature

PagedAttention (arXiv:2309.06180), batch-invariant kernels (Thinking Machines, 2025), vllm-metal v0.28 paged varlen kernel and aligned hybrid state; archived in Qdrant Edge, receipt `evidence/research-ingest/runtime-split-sources-20261117-230011.json`.

## Configuration Changes

`cargo build --features rt-engine`. No runtime flag yet; the existing engine path is untouched.

# Testing Evidence

## What the Tests Showed

- C++ (Apple clang, ASan+UBSan): 6/6 suites pass — plan validator 50, pools 23, SHA-256 7 (NIST vectors), attention 9 (vs dense double-precision reference, batch invariance bitwise), reference executor 9 (chunked-prefill continuity bitwise, determinism, batch invariance), engine 19 (through the C ABI only). The engine suite also passed 3 runs under ThreadSanitizer in a Linux container.
- Rust: `rt::` tests 74 passed with `rt-engine`, 58 without (engine integration tests are feature-gated). Discovery reproduces the Qwen3.6 MoE hybrid fixture: 40 layers, full attention every 4th, 30 gated-delta layers, 65,863,680 recurrent-state bytes per sequence.
- Smoke: `rt_reference_smoke` (prefill + 8 decode steps, 2 sequences) prints identical output and receipts across 3 runs (sha256 of stdout `5b47e14e…`).
- Regression: full default `cargo test` passes (lib 153, all other targets green).

## Test Command to Reproduce

```bash
native/rt/tests/run_tests.sh                       # CXX=clang++ on macOS
cargo test --features rt-engine --lib rt::
cargo run --features rt-engine --example rt_reference_smoke
```

## Was It Proven Necessary?

The contract, ownership rules and determinism properties are now executable and tested, which the design document alone could not show. Whether this engine is faster than the current path or vllm-metal is **not** shown and needs the MLX executor plus the B0 protocol.

# Deployment / Rollout

Feature-gated, off by default. Nothing in the serving path calls it.

# Next Stage of Implementation

1. MLX executor (`RT_EXECUTOR_MLX`): real weights via the discovered `ModelDesc`, MLX ops for stock layers, port `rt_paged_attention.metal` and gate it against `rt_attention_reference.cpp`.
2. Dense-equivalence gate against the existing FP32 reference path, then the determinism gate across batch sizes 1–16.
3. Connect `src/rt` to the tokio scheduler; then N1 vs B0.

# What We Learned

- The two teams writing the Rust builder and the C++ validator independently converged on the same strictness choices; they are now recorded as "Settled rules" in `rt_abi.h`.
- Sub-agents could not spawn nested agents in this environment, so the 5 Layer 1 agents did their domains directly.
- Open limitations: generation wrap-to-retire is reviewed but untested (needs ~2^31 cycles); `discover`'s `weights_sha256` is a manifest fingerprint, not a weight-content hash; mrope is treated as plain RoPE; drafts are rejected by the reference executor; the Metal kernel is not compiled; 3 clippy style hints remain (`is_multiple_of`, `div_ceil`).

# Changelog

1.0.0 — 2026-11-18 — First-draft structure built and component-tested.
1.1.0 — 2026-11-18 — Open items closed, Metal kernel compiled and GPU-gated, scheduler added (see "Update 1.1.0").

# Update 1.1.0 (2026-11-18)

**Open items closed.**
- Generation wrap-to-retire is now tested through `RT_TESTING`-only hooks (`PagePool::debug_set_generation`, `debug_set_host_generation`, `SnapshotStore::debug_set_generation`): device, host-spill and snapshot slots retire instead of wrapping (pools suite 23 → 28).
- `discover::discover_identified` returns the repository's full content identity (`serving::weights::Manifest::read`, the identity pinned in the preregistrations). On `~/Desktop/Qwen3.6Cyber` it hashed 20.0 GB in 33.4 s: identity `87d51dbd…`, which is **not** the Combined checkpoint `509cc925…`. The Combined checkpoint is still missing; B0 stays blocked.
- M-RoPE: for text-only input it is exactly plain RoPE (all three position components equal the token position, so every frequency rotates by the same angle whichever section it is in). Discovery now checks `sum(mrope_section) == rope_dims / 2`.
- Clippy: no warnings in `src/rt` or `examples/rt*`.

**Metal kernel — COMPONENT-TESTED on Apple M5 Pro.** `native/rt/tests/run_metal_tests.sh` compiles `rt_paged_attention.metal` offline (`-Wall -Werror -fno-fast-math`) and runs `test_metal_attention.mm`. Gates fixed before the first run: G1 compiles; G2 every element within `1e-5·(1+|ref|)` of `rt_attention_reference.cpp`; G3 bitwise repeatable; G4 bitwise batch-invariant on the GPU. Result: 10/10, worst error 1.79e-7 (≈1% of the bound) including Qwen3.6 shapes (16 q / 2 kv heads, head_dim 256, 1000-token context). Planted bugs (GQA mapping, causal off-by-one) fail 11 and 12 checks. Not yet: an executor that dispatches it, performance, or build.rs integration.

**Scheduler — COMPONENT-TESTED.** Design: `docs/RT_SCHEDULER_DESIGN.md`. `src/rt/scheduler.rs`: synchronous deterministic `SchedulerCore` + tokio `driver`. 16 core tests (fake engine) and 5 engine gates (reference executor): warm prefix cache equals cold solo runs for attention-only and hybrid (align mode) models; 6 concurrent requests equal their cold runs; eviction under a 12-page pool stays exact; resource conservation checked after every step and at shutdown. Mutation checks: registering a block early and dropping the cache salt are caught by the engine gates; resuming a hybrid hit from the wrong cached state is caught only by the direct snapshot-identity test, because the toy model's recurrent state decays by half per token and rarely flips a greedy token — the engine gate is weak for recurrent-state errors until a real model runs.

**Verification (Mac, 2026-11-18).** C++ 6/6 suites (clang, ASan+UBSan); Metal 10/10; `cargo test --features rt-engine --lib rt::` 99 passed; default `rt::` 78; full `cargo test` 288 passed, full with `rt-engine` 309 passed, 0 failed; smoke output identical across runs.

# Update 1.2.0 (2026-11-18): ABI v2 and RoPE/TPPE

Per-layer descriptors (docs/RT_ABI_V2_DESIGN.md), new `native/rt/rt_position.{h,cpp}` (RoPE half-split/interleaved/proportional, NoPE, TPPE with the frozen recurrence and radial law; TPPE matches the owner's `tppe_pages.py` to 2e−6 at positions 37 and 1000 for both arms), per-slot KV page layout, rewritten reference executor (gated delta, Mamba2, MLP-only, KV sharing), Metal kernel with per-layer slot base. Verification on the Mac: C++ 8/8 suites (ASan+UBSan), Metal 11/11, `rt::` 98 (rt-engine) / 74 (default), full `cargo test` 284 / 308 with rt-engine, 0 failed. Mutation checks: ignoring `kv_source` fails 4 checks.

