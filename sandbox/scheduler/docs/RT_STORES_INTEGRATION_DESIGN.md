---
title: "rt v2 on the owner's stores — SurrealDB tensor KV and hyperbolic mind, Qdrant Edge, SQLite/HyperDX"
document_type: "architecture"
version: "0.2.0"
date: "2026-11-18T11:00:00Z"
implementation_date: "2026-11-25"
author: "Claude for Stewart Barteau"
reviewers: []
status: "implemented (slice 1, COMPONENT-TESTED)"
related_files:
  - {path: "src/rt/scheduler.rs", lines: null, role: "primary"}
  - {path: "native/rt/rt_abi.h", lines: null, role: "primary"}
  - {path: "src/rt/store/kv_tier.rs", lines: null, role: "primary"}
  - {path: "src/rt/store/schema.rs", lines: null, role: "supporting"}
  - {path: "src/rt/store/surreal.rs", lines: null, role: "supporting"}
  - {path: "src/rt/store/receipts.rs", lines: null, role: "supporting"}
  - {path: "src/rt/store/live_tests.rs", lines: null, role: "test"}
  - {path: "db/surreal/rt/rt_0001_kv_tier.surql", lines: null, role: "primary"}
  - {path: "scripts/rt_stores_gate.sh", lines: null, role: "test"}
  - {path: "scripts/rt_stores_mutation.py", lines: null, role: "test"}
related_issues: []
related_documents: ["RT_ABI_V2_DESIGN.md", "RT_SCHEDULER_DESIGN.md", "RUNTIME_SPLIT_DESIGN.md"]
tags: ["surrealdb", "hyperbolic", "tensor-kv", "qdrant-edge", "sqlite", "hyperdx"]
---

# Context

Owner constraint (2026-11-18): the v2 runtime runs on the owner's stores, with no parallel in-memory system of record. Today the rt engine keeps pages, the prefix index and receipts only in process memory; `Placement::Host` is dropped; the hyperbolic policy uses a toy radius. Everything below was read this session from the live system and the owner's code; nothing is assumed.

# What already exists (verified)

| Store | Where | Contract read |
|---|---|---|
| SurrealDB 3.3.5 | live at `127.0.0.1:8000` (`surreal-db start`), namespace `hypermind`; `hypermind/core` quarantined by the client unless explicitly overridden | schema series `PhyEngLastExam/harness/runtime/hypermind-schema/0001–0012` ("the live database is the authority; do not edit these files"); additive series live elsewhere |
| Tensor KV | `transformer_kv_session` (model id/revision/digest, request and prefix digest, dtype, layer_count, kv_head_count, head_dim, geometry_space, TPPE version + config digest, address/tensor contract digests) and `transformer_kv_page` (per layer, per kv_head, token interval, `key_tensor`/`value_tensor` bytes + SHA-256, `address → atom_address`, trajectory atoms, well, trajectory, phase_state_digest, receipt, revision; immutable after admission per 0009; only hits/active/last_accessed mutable) | `globalmind-runtime` `store.rs` (`create_tensor_session`, `put_tensor_page`, `fetch_tensor_payload`) and `kv_identity.rs` (`ExactKvIdentity`, exact roster lookup by workspace + model digest + prefix digest, restart-safe hydration) |
| Hyperbolic mind | `atom` (immutable content + digest + provenance) and `atom_address` (`h3_lorentz: [f64; 4]` on the hyperboloid, `t2_phase: [f64; 2]` torus phase, geometry model/version, revision; immutable per 0006) | same crate (`crystallize_atom`, `admit_trajectory`, wells, Whitehead topology) |
| Qdrant Edge | embedded shard `Ai Research and Preprint Vault/qdrant-edge-research-v1`, via the PhyEngLastExam harness (`frontier/n3.py::Rag`, `.ple-edge.lock`), no server | research bytes + BM25 text only |
| SQLite / N3 | harness `frontier/n3.py` session store (FTS5 + Poincaré recall, no tensors) | short-term session text and tool outputs |
| HyperDX | not running (no OTLP listener on 4317/4318) | optional, only after local export/readback works |

# Mapping

| rt component | Store | How |
|---|---|---|
| Page spill tier (`Placement::Host`) and restart | SurrealDB tensor KV | spilling a cached block writes, for every KV-owning layer and kv_head, one immutable `transformer_kv_page` for the block's token interval (K and V bytes, digests, receipt); restore fetches by exact identity and verifies digests before the bytes reach the engine. Needs two additive engine calls, `rt_page_read` / `rt_page_write` (copy one page to/from a caller buffer; pinned pages refused). |
| Prefix index | SurrealDB session/page identity | a session per (workspace, model digest, cache salt, prefix chain hash); after restart the scheduler rebuilds its block index from the exact roster instead of starting cold. |
| Page placement policy H1 | hyperbolic mind | each cached block gets an immutable `atom_address`: `t2_phase` = the TPPE phases at the block's last position; `h3_lorentz` = (cosh u, sinh u · n) with u the TPPE hyperbolic radius and n a unit direction from the block's content digest. The hyperbolic policy reads true Lorentz distance arcosh(x0) plus the page's `hits`/`last_accessed_at`, replacing the toy formula. H0 (LRU) stays the control arm. |
| Step receipts, completions, session log | SQLite (N3-compatible file) first, HyperDX export second | every step receipt, plan digest and completion is written locally and read back; HyperDX only mirrors what SQLite already holds. |
| Recall-first scout | Qdrant Edge + Surreal atoms | before the main prefill, a bounded scout may select verified Surreal atoms (Qdrant Edge for research text); hosted APIs get text only. Last slice; costs counted per the recall-first preregistration. |

# Gaps found

1. `transformer_kv_session` pins one `kv_head_count` and `head_dim`; ABI v2 models (Gemma 4: 256 and 512) need per-layer geometry. Fix: an additive migration in the engine's own series adding `layer_geometry: array<object>` (or one session per KV geometry group). The vendored 0001–0012 files are not edited.
2. Tensor dtype/layout: the engine stores f32 pages, layout `[kv][slot][head][dim]`; Surreal pages are per (layer, kv_head) `token_major`. Spill re-slices; restore re-assembles; both directions are covered by a byte-exact round-trip test.

# Gates (before any claim)

1. Spill → restore round trip is byte-exact and digest-verified for every family fixture.
2. Restart: a fresh process rebuilds the prefix index from Surreal and a warm request equals its cold run.
3. Live writes go to an isolated database, never `hypermind/core`.
4. Policy A/B (H0 LRU vs H1 true-hyperbolic) preregistered separately before it runs.

# Owner decisions (2026-11-18)

1. Port the store client into the engine repo; no dependency on the hackathon repo ("if this works meta will be superceeded with this inference engine").
2. New isolated database `hypermind/rt_v2_dev`; copy the distillation atoms into it with the KV nested.
3. Per-layer geometry, model agnostic, through an additive migration.
4. First slice: KV tier + restart.

# Slice 1 as built (2026-11-25)

Evidence label: **COMPONENT-TESTED** (reference executor, throwaway in-memory SurrealDB 3.3.5). Nothing is LIVE-MEASURED: the live `:8000` instance was not touched and `rt_v2_dev` does not exist yet (needs the owner's credentials).

**Engine (ABI v2, additive symbols; `RT_ABI_VERSION` stays 2).** `rt_kv_slot_count` / `rt_kv_slot_get` expose the page layout (one slot per KV-owning layer: base float, kv_heads, head_dim, owning layer). `rt_page_read` / `rt_page_write` / `rt_snapshot_read` / `rt_snapshot_write` copy one page or snapshot byte for byte; wrong size → `RT_INVALID_ARGUMENT`, stale → `RT_STALE_REF`, pinned → `RT_BUSY`; generations unchanged.

**Scheduler (sans-IO).** `SchedulerCore::set_persist(true)` makes the core queue `IoAction::PersistBlock` (new cached block: hash, parent, index, tokens, salt, page ref) and `IoAction::PersistSnapshot` (cached boundary state). The driver drains the queue after `complete_step` and before the next `next_step`, the only point where those refs are unpinned and still hold their data, reads the bytes and hands them to a `PersistSink`. `adopt_block(parent, tokens, salt, with_snapshot)` is the restart path: idle only, recomputes the chain hash, requires the parent to be cached (prefix closure), keeps two snapshots free, caches the block at refcount 0. `driver::spawn_with(…, Some(Persistence { restore, sink }))` adopts and writes restored blocks before the first step and returns a `RestoreReport`.

**Store (`src/rt/store`, feature `rt-stores`).**
- `surreal.rs`: std-only loopback HTTP client ported from `globalmind-runtime` (source commit and file hashes in its header). Keeps loopback-only, user+password together, `core` quarantined; adds chunked bodies and password redaction in `Debug`. Env `RT_SURREAL_*`, falling back to `GLOBALMIND_SURREAL_*`; default DB `rt_v2_dev`.
- `schema.rs`: applies the vendored hypermind series (`db/surreal/hypermind/0001–0012`, byte-identical copies pinned by `SHA256SUMS`, verified at every run), then `db/surreal/rt/rt_0001_kv_tier.surql`, recording `{version, digest}` in `schema_migration`. A recorded digest that differs is a hard error. **Guard:** hypermind 0004 drops legacy `kv_*` tables, so the runner only starts on an empty database or one whose every recorded version is its own; anything else is refused before any statement runs.
- `kv_tier.rs`: one cached block = one transaction creating `atom` + `atom_address` + `transformer_kv_session` (request_digest = prefix_digest = chain hash) + one `rt_kv_layer_geometry` per KV slot + one `transformer_kv_page` per (KV-owning layer, kv_head) with f32 `token_major` K and V `[page_tokens][head_dim]`, SHA-256 digests, a page receipt, `address` → the block's `atom_address`, `trajectory_atoms` = [the block atom] + one `rt_kv_block` (chain link, tokens, salt, layout digest, re-assembled page digest, block receipt). Hybrid models add `rt_kv_block_state` with the snapshot bytes. Idempotent: the same block with the same receipt is reported `AlreadyPresent`; a different receipt is an error. `load` re-checks geometry, every row's interval/shape/dtype/layout, K/V digests, page receipts, the re-assembled page digest, the block receipt and the state digest; any failure rejects that block, never the run.
- `receipts.rs`: local SQLite log (`rt_store_receipt`, constrained kinds and outcomes, WAL), written by the sink worker and the restore path, read back in tests. No tensors.
- `SurrealSink`: write-behind sink on its own thread; failures are counted and logged, never retried silently, never block or alter generation. Dropping it flushes the queue.

**Departures from the 0.1.0 draft, with reasons.**
- *Session granularity.* Draft: one session per (workspace, model, salt, chain). Built: one session per cached block. `transformer_kv_page` is unique on (workspace, session, layer, kv_head, token interval, revision); two different prefixes share the same intervals, so a shared session would collide.
- *Per-layer geometry.* Draft: an array field on the session. Built: a separate table (`rt_kv_layer_geometry`, unique on session + layer); the session keeps the maxima its `> 0` asserts require. Restore refuses any geometry that differs from the engine.
- *"KV nested".* Vendored 0004 removes the 0003 `kv_key`/`kv_value_revision` tables, so in this schema the tensor KV nests through `transformer_kv_page.address → atom_address.atom → atom` (and `trajectory_atoms`). Gate S2 checks every page row against its block atom.
- *Address.* Draft: TPPE phases and radius at the block's last position. Built (PROPOSED prior, `rt-kv-depth-prior-v1`): radius 0.1 + 0.5·(0.35d + 0.65·ln(1+d)) over prefix depth d (the TPPE `linear_log_v1` law shape, so shallow prefixes that more requests share sit nearer the centre), direction and torus phases from the block hash, checked on the hyperboloid (|−t²+|x|²+1| ≤ 1e-9·t²) before every write. Reason: the position stream is model-specific (most local checkpoints are RoPE), and slice 2's H1 policy needs a placement it can move. Addresses are immutable (0006), so slice 2 appends new address revisions rather than editing these.

# Gates and results (2026-11-25)

| Gate | What | Result |
|---|---|---|
| ABI | `test_engine` `state_io_restart_equals_continuous`: prefill on engine 1, export pages + snapshot, import into a fresh engine at different slots, decode | tokens and logits bit-identical; refusals for size, stale, null, pinned |
| G5 (in-memory) | `gate5_restart_warm_equals_cold_{attention_only,hybrid,tppe_arm}`, `gate5_detects_corruption` | warm-after-restart equals cold; first request hits restored blocks; tampered tokens refused; corrupted bytes visibly change output |
| S1 | schema applies 13/13, re-run applies 0, foreign non-empty DB refused and untouched | pass |
| S2 | restart through SurrealDB for attention-only, hybrid, hybrid+TPPE, and mixed geometry (per-layer kv_heads/head_dim, sliding, KV sharing, recurrent): row counts, byte-exact re-assembly vs engine bytes (bitwise), state bytes, addresses on H3×T2 read back from the DB, page rows nested under their atom, warm equals cold, first request hits | pass (4/4 models) |
| S3 | READONLY payload and identity, deleted page row and tampered row (flipped key bytes, original digests) each reject exactly their block with the expected reason, descendants refused as orphans, outputs still equal cold, other page size sees nothing | pass |

Mutation check (`scripts/rt_stores_mutation.py`), each applied alone against S1–S3: restore swaps K into V; page rows not nested; driver never drains IO; restore skips page write; restore drops state; load skips the K/V digest check → **6/6 caught**.

Commands: `native/rt/tests/run_tests.sh` (8/8, ASan+UBSan); `cargo test --features rt-stores` (329 passed, 0 failed, 6 live gates ignored); `scripts/rt_stores_gate.sh` (6/6); `cargo clippy --features rt-stores --lib --tests` (no warnings in `src/rt`).

# Limitations

- Reference executor only; no real checkpoint has produced K/V on this path, so S2 proves the plumbing, not a model.
- f32 pages only; the schema admits f16/bf16/q8_0/q4_0, the engine does not produce them yet.
- Persistence is write-behind: a crash can lose the tail of the queue (restart then simply recomputes those blocks). No fsync-level durability claim.
- Each block is one HTTP transaction with hex-encoded bytes (≈2× payload on the wire); fine for gates, not measured for throughput.
- Restore loads everything for the model + layout up to the pool size; no ranking yet (slice 2's policy decides what comes back first).
- The address is a prior, not a learned placement; no claim that it predicts reuse.
- `rt_v2_dev` and the atom copy are not done: they need owner credentials.

# Next

1. With owner credentials: create `hypermind/rt_v2_dev`, run `schema::apply`, copy the distillation atoms read-only from the source DB (method and roster to be written down before the copy).
2. Slice 2: preregister H0 LRU vs H1 true-hyperbolic placement (arcosh distance from `atom_address`, hits, revisions), then implement.
3. HyperDX export from the SQLite receipt log, after readback.
4. Qdrant Edge recall-first scout (last).

# Changelog

0.2.0 — 2026-11-25 — Slice 1 implemented and component-tested; owner decisions, as-built mapping, departures, gates, mutation results, limitations.
0.1.0 — 2026-11-18 — Draft written after reading the live system; decisions pending with the owner.
