---
title: "Recurrent scheduler for the rt engine — synchronous core, tokio driver"
document_type: "architecture"
version: "1.0.0"
date: "2026-11-18T07:00:00Z"
implementation_date: null
author: "Claude for Stewart Barteau"
reviewers: []
status: "draft"
related_files:
  - {path: "src/rt/scheduler.rs", lines: null, role: "primary"}
related_issues: []
related_documents: ["RUNTIME_SPLIT_DESIGN.md", "RT_ENGINE_STRUCTURE.md"]
tags: ["scheduler", "prefix-cache", "determinism", "tokio"]
---

# Context

The engine executes one step plan at a time; something must decide each plan. The owner asked whether the recurrent scheduler should be async. Decision (2026-11-18): **the decision logic is synchronous; only I/O is async.**

# Decision

- `SchedulerCore` is a pure, deterministic state machine: `submit(request)`, `next_step() -> Option<StepPlan>`, `complete_step(plan_id, results) -> completions`. No clock, no awaits, no hashing of wall time, ordered collections only. Same submissions + same engine results ⇒ same plans, bit for bit. It can be replayed from receipts and tested without a runtime or an engine.
- `driver::spawn` is the recurrent tokio loop: drain the submission channel, ask the core for a step, `engine.run(plan).await`, feed results back, answer finished requests, sleep on the channel when idle. One step in flight (pipelining is a later, separately gated change).

# Policy (v1)

| Concern | Rule |
|---|---|
| Resources | The driver allocates every engine page and snapshot once at start and hands them to the core; the core owns them for the run, so refs never go stale. |
| Admission | FCFS, head-of-line blocking (no skipping, deterministic). Admit while `running < max_running` and the request's **worst-case** pages `ceil((prompt + max_new - 1) / page_tokens)` minus prefix hits can be reserved, evicting cached blocks through the `PagePolicy` if needed. Reservation means no preemption is ever required. Recurrent models also reserve 2 snapshots (ping-pong in/out). |
| Step build | Decode first (1 token each, admission order), then prefill chunks (`min(remaining, prefill_chunk, budget)`), within `token_budget` and `max_seqs_per_step`. |
| Prefix cache | Exact prefix only (chain hash + `cache_salt`). A full block is registered as soon as it is computed; it is never written again, so other sequences may read it. A hit is capped so at least one prompt token is computed (the step must sample). |
| Hybrid models | vllm-metal "align" mode: when prefix caching is on, prefill chunks end on page boundaries, and the recurrent snapshot at a boundary is moved into a snapshot cache keyed by that block's hash. A hit on a recurrent model only counts up to the deepest block that has a cached snapshot. |
| Eviction | Refcount-0 cached blocks, chosen by the configured `PagePolicy` (H0 LRU or H1 hyperbolic). `Placement::Host` is treated as drop in v1 (no host tier yet) and counted. Evicting a block frees its cached snapshot. |
| Sampling | Seeded requests use `derive_seed(request_seed, request_id, generated_index)`, so a token's randomness is independent of batching. |

# Gates

1. Replay determinism: identical plan digests and completions across two runs of the same workload.
2. Prefix-cache exactness (with the reference engine): every request's tokens with a warm cache equal its cold solo run, for an attention-only model and for the hybrid model in align mode.
3. Concurrency: N concurrent requests through the driver each equal their cold solo run.
4. Resource conservation: after all requests finish, free + cached pages == all pages and all non-cached snapshots are free.

# Consequences

Worst-case reservation under-uses memory for long `max_new_tokens`; preemption/recompute is the later fix. One step in flight leaves the engine's second in-flight slot idle.

# Alternatives considered

An async scheduler interleaving decisions with awaits: rejected — decisions would depend on timing and could not be replayed. Preemption instead of reservation: deferred — needs recompute or swap and its own gate.

# Literature grounding

PagedAttention block tables and prefix sharing (arXiv:2309.06180); RadixAttention prefix reuse (arXiv:2312.07104); vllm-metal align mode (vLLM blog, 2026-09-22) — all archived in Qdrant Edge.

# Later implementation list

- **DETENT — Prefix- & chunk-boundary invariance for `Mode::Deterministic`** ([arXiv:2611.10611](https://arxiv.org/pdf/2611.10611)): When running in `Mode::Deterministic`, fix both kernel reduction order and prefix/chunk boundaries so that batching, chunking (`prefill_chunk`), and prefix-cache splits never alter reduction trees or floating-point/fixed-point outputs.

# Changelog

1.0.0 — 2026-11-18 — Written before implementation.
1.0.1 — 2026-11-28 — Added DETENT prefix/chunk-boundary invariance to the later implementation list.
