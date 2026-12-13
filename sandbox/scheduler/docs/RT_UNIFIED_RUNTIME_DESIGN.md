---
title: "rt v2: one execution boundary, one in-process protocol, one deterministic gate"
document_type: "design"
version: "0.1.0"
date: "2026-11-27"
author: "Claude for Stewart Barteau"
status: "PROPOSED. Owner decisions are recorded; nothing in this document is implemented. Code waits for design review."
related_documents: ["RT_ABI_V2_DESIGN.md", "RT_ENGINE_STRUCTURE.md", "RT_SCHEDULER_DESIGN.md", "RT_STORES_INTEGRATION_DESIGN.md", "RT_Q3231_BOUNDARY_RECONSIDER.md"]
visual: "claude.ai artifact 'rt v2 Runtime Flow', section 'Target architecture: three unifications' and dossiers RC5-RC7"
---

# Owner decisions

1. **One execution boundary: C ABI v2 + `universal_decoder`.** The Rust `SchedulerCore` (lazy per-block f16/bf16 K/V allocation, request cancellation, deterministic `BTreeMap` planning) drives the in-process C ABI (`rt_abi.h`) over a real operator-graph executor. Decode uses `rt_paged_attention.metal` (deterministic oracle mode and a `simdgroup` fast mode) and `quant_gemv.metal`. Chunked prefill, MoE and recurrent layers use MLX C++ or tiled Metal GEMM.
2. **One in-process protocol.** No GTK2, GPF2, AMST, `.amvk` or stdio-MCP inside the process. Everything in-process passes `StepPlan`, `rt_page_ref`, and GMRC / `ProposerEnvelope` structs.
3. **One deterministic gate: `automaton.rs` in Q32.31.** An offline Nexus 4B, if used, is only a `Retrieval` proposer: never the gate, never self-certifying. Only external verifiers (`math_gate`, the compiler sandbox, `CapabilityAtlas` checks) trigger `update_from_outcome`.

# Rules these decisions add

- **Typed structs in process; frames only at process edges.** GTK2, GPF2, AMST, `.amvk`, the GMRC wire format and MCP's JSON exist only where bytes leave the process, and each is decoded exactly once there. This replaces rule 2 of `RT_Q3231_BOUNDARY_RECONSIDER.md` 1.0.0, which pointed in-process callers at the frame formats.
- **K/V tensors are f16 or bf16,** chosen per model at discovery. Q32.31 remains the rule for runtime-side numbers: scores, confidence, geometry, phases and stored addresses. Weights and logits stay in the model's dtype.
- **Confidence moves only on a verifier receipt.**

# Status today

Marks: **C** = Complete and Certified (built, component-tested), **D** = Design.md (needs or has a design, not built), **R** = Needs to be Reconsidered (exists and conflicts with a decision).

| Element | Today | Mark |
|---|---|---|
| SchedulerCore, deterministic planning | `BTreeMap`/`BTreeSet` state, integer ticks, no clock | C |
| In-process C ABI v2 | Typed structs, tickets, generation-tagged refs; state IO added in stores slice 1 | C |
| Lazy per-block 16-bit K/V | Driver calls `alloc_pages(cfg.page_count)` at spawn; pages are f32. The ABI already defines `RT_DTYPE_BF16` and `RT_DTYPE_F16` | R (RC5) |
| Request cancellation | Engine futures are cancellation-safe; `SchedulerCore` has no `cancel` | D (section 1.2) |
| Operator-graph executor | `globalmind-runtime/src/universal_decoder.rs` does admission and digest only; `GraphNode` ids, ops and bindings are `String` | R (RC6) |
| `rt_paged_attention.metal`, oracle mode | 11/11 GPU gates against the CPU oracle (`RT_ABI_V2_DESIGN.md` 1.1.0); not yet called by the engine | C |
| `simdgroup` fast mode | Not built | D |
| `quant_gemv.metal` | In `core_lm` (q4, q5, q6, generic, and opt variants) with test `metal_q4_q6_and_q5_simdgroup_kernels_match_cpu_reference`; not ported, not re-run here | D (port and re-certify) |
| MLX C++ executor, v0 scope | `native/rt/rt_mlx_executor.cpp` + `.h`: a direct `rt::Executor` (not yet operator-graph-routed) wired into `rt_engine.cpp` behind `RT_HAVE_MLX_EXECUTOR` / Cargo feature `rt-mlx`. Attention-forward (`mx::fast::scaled_dot_product_attention`) and final logit projection run on MLX; hash/position/recurrent-state/sampling stay verbatim CPU code from the reference executor for parity. Scope: fresh-prefill only (`context_len == 0`), no sliding-window attention, no KV-sharing layers — constructor rejects those with `RT_UNSUPPORTED`. `native/rt/tests/test_mlx_executor.cpp` (run via `native/rt/tests/run_mlx_tests.sh`, ASan+UBSan): max-abs logit diff < 1e-2 vs. the CPU oracle and greedy-argmax agreement on a toy 2-attention/2-recurrent model; NOT bit-identical (MLX's accumulation order differs from the reference's serial loop). `cargo test --features "rt-engine rt-mlx"` and the default `--features rt-engine` build (MLX absent) both green, 123/123. Ablation against prebuilt custom Metal kernels on the Mac not yet run (owner-approved, not started) | COMPONENT-TESTED (v0); operator-graph routing and the GEMM-kernel ablation remain D (`RT_ENGINE_STRUCTURE.md`) |
| Real-weight MoE executor (MLX C++) | `native/rt/rt_mlx_model_executor.cpp` via `rt_engine_create_weighted` runs Qwen3.6Cyber end to end through the scheduler (LIVE-MEASURED smoke). Frozen gates run 1: G1b/G3/G4/G6/G7 pass, G1a/G2/G5 fail, root-caused (`RT_MOE_E2E_DESIGN.md` ledger F1/F2) | D (amendments A1/M1b await owner) |
| `StepPlan`, `rt_page_ref` | Built | C |
| No frame formats in the rt process | The rt path uses none of them | C |
| GMRC as a struct | GMRC v1 wire codec in `globalmind-runtime/src/retrieval/mod.rs` | D |
| `ProposerEnvelope` | `payload: String`, `String` identities, digest over newline-joined fields | R (RC6) |
| SurrealDB tensor payloads | K/V bytes come back as JSON number arrays | R (RC4) |
| Gate arithmetic in Q32.31 | Built; `Q32_31::from_f64(0.1)` in both update functions | R (RC7) |
| Only verifiers move confidence | `update_from_outcome(state, verified: bool, success: bool)` trusts its caller | R (RC7) |
| Prediction-error update | `speculative.rs:289` calls `update_from_prediction_error(state, true, error)` | R (RC7) |
| Nexus 4B as a Retrieval proposer | Not in any repo | D |
| External verifiers | `CapabilityAtlas` exists in `globalmind-runtime`; `math_gate` and the compiler sandbox were not found | D |

# 1. One execution boundary

## 1.1 Lazy per-block 16-bit K/V (RC5)

**Today.** The driver allocates the whole pool at spawn, and `rt_page_pool` stores f32. That is twice the memory of 16-bit K/V, and all of it stays resident.

**Proposed.**
- **Dtype.** Chosen at discovery from the checkpoint's declared dtype: `RT_DTYPE_BF16` or `RT_DTYPE_F16`. f32 stays available as an oracle and test dtype.
- **Storage.** Pages hold 16-bit words. A write rounds f32 to 16-bit with round-to-nearest-even. One conversion function is shared by the CPU and Metal paths and is bit-tested. Reads widen exactly. Attention accumulates in f32 in the oracle's fixed order.
- **f16 range.** f16 overflows above 65,504. The engine counts saturations per step and reports them in the step receipt; bf16 has the f32 exponent range.
- **Digests and persistence.** Digests cover the stored 16-bit words, so restore stays byte-exact. SurrealDB pages gain a `dtype` field in an additive migration (`rt_0002`). The RC4 binary payload work carries the bytes.
- **Lazy backing.**
  - Page refs stay logical `(index, generation)`.
  - The engine backs fixed slabs of S pages (a config constant) on the first write to any page in a slab.
  - The scheduler's free set is a `BTreeSet` and `pop_first` hands out the lowest index. Slabs therefore fill in index order, and backing order depends only on the plan sequence, never on timing.
  - Releasing a slab whose pages are all free and uncached happens only at a step boundary, behind a flag that stays off until measured.
- **ABI.** Additive only: the K/V dtype is fixed at engine creation using the existing dtype codes, and a new `rt_pool_stats` call reports backed slabs and the high-water mark.

**Certify.** For each dtype:
- warm output equals cold output;
- the byte-exact restart and corruption gates (gate5) pass;
- the RNE conversion is bit-tested against a reference, including NaN, infinities, subnormals and ties;
- two runs produce identical allocation;
- memory high-water is measured and recorded.

## 1.2 Request cancellation

**Today.** Dropping the driver future is safe for the engine, but the request's pages stay with the core.

**Proposed: `SchedulerCore::cancel(id: u64) -> Result<CancelOutcome, SchedError>`.**

| Request state | Action | Outcome |
|---|---|---|
| Waiting | Remove from `waiting` | `Removed` |
| Running, not in the in-flight plan | `finish(idx, FinishReason::Cancelled)` now | `Finished` |
| Running, in the in-flight plan | Add to a `BTreeSet<u64>` of pending cancels. `complete_step` applies no results for it and then finishes it with `Cancelled` | `Pending` |
| Unknown or already finished | Nothing | `Unknown` (idempotent, not an error) |

Pages of an in-flight request cannot be freed before the step completes, because the engine may still write them.

Other rules:
- Full blocks the request already published stay in the trie and the cache, because they are shared content. Its partial-block page returns to the free set.
- Persist IO already queued for its cached blocks still drains.
- The driver's `cancel(id)` travels on the same channel as `submit`, so cancels are ordered with submits in the core's event sequence.
- `FinishReason` gains `Cancelled`.

**Certify.**
- `check_conservation` holds after a cancel in every state.
- Cancel during an in-flight step, then `complete_step`, yields no tokens for that request.
- Restart after cancel restores the published blocks.
- The same event sequence gives the same plans.

## 1.3 Operator-graph executor (RC6, part 1)

**Today.** `universal_decoder.rs` admits and digests a graph whose nodes are `GraphNode { id: String, op: String, input_shapes, output_shape, tensor_bindings: Vec<String> }`. The engine runs families through `rt_reference_executor.cpp`.

**Proposed.**
- Port the admission logic into this repository as typed IR.
  - The Rust side builds the graph at discovery from the checkpoint config.
  - The graph crosses the C ABI once as plain C structs (`rt_op_node` with a `u16` op code, `u32` node and tensor ids, dtype and shape) through an additive `rt_graph_load` call.
  - `rt_graph_load` returns the graph digest, and steps refer to the graph by that digest.
- `OpKind` is a closed enum with explicit `u16` codes and an `RT_OP_SET_VERSION`. The initial set is the operations the reference executor already runs for the eight discovered decoder families. The list is fixed by reading `rt_reference_executor.cpp` at implementation time, not here.
- Admission:
  - an unknown op code is rejected;
  - each node's input dtypes and shapes are checked against its op's signature;
  - nodes come in topological id order;
  - the digest is computed over canonical little-endian bytes.
- Each op has a dispatch entry per backend: CPU reference (oracle), Metal oracle mode, Metal fast mode, and MLX or tiled GEMM. The selection is made at load time and recorded in step receipts.
- Kernels:
  - **Decode attention:** `rt_paged_attention.metal` in oracle mode (certified).
  - **Fast mode (`simdgroup`):** reorders sums, so it is certified against oracle mode with a stated tolerance, not bit for bit. Oracle mode stays the default for every gate, and receipts name the mode.
  - **Decode GEMV:** port `quant_gemv.metal` with its CPU-reference test, and re-run that test here before marking it certified.
  - **Prefill, MoE, recurrent:** MLX C++ or tiled Metal GEMM, decided by a measured comparison of determinism, dependency size and throughput. Recurrent layers (gated delta, Mamba2) need a chunked scan.

**Certify.**
- For every family at toy scale, graph-executor output equals reference-executor output bit for bit in oracle mode.
- Fast mode stays within its stated tolerance.
- Dropping an op or swapping two inputs is caught by admission or by the output gate.

# 2. One in-process protocol (RC6, part 2)

**Structs that cross module boundaries in process:**
- `StepPlan` and `rt_page_ref`: built.
- `RecallBundle`: the in-process form of GMRC. If retrieval runs in the same process, the bundle is never encoded. GMRC bytes exist only when it crosses a process edge.
- `ProposerEnvelope`, typed:

```rust
pub struct ProposerEnvelope {
    pub strategy: Digest32,
    pub policy_version: u32,
    pub prefix_identity: Digest32,
    pub map_identity: Digest32,
    pub payload: ProposerPayload,
    pub expiry_tick: u64,
}

pub enum ProposerPayload {
    Retrieval(RecallBundle),   // atom refs as 32-byte digests, scores in Q32.31
    Prefill { tokens: Vec<u32> },
    Mtp { draft: Vec<u32> },
    Drafter { draft: Vec<u32> },
}
```

Rules for the envelope:
- **Family comes from the payload variant** (`fn family(&self)`), so the two can never disagree.
- **Expiry is a logical tick.** The gate takes the current tick as an argument and never reads a clock; the process edge converts wall time to ticks.
- **The digest is taken over canonical bytes:** a domain tag (`rt-proposer-v1`), then each field as a `u32` length followed by its bytes, with integers in little-endian. Today's newline-joined format lets `("a\nb", "c")` and `("a", "b\nc")` hash the same.

**Process edges where frames are allowed:**
- the external front door;
- SurrealDB (RC4);
- MCP tools (out of process, control plane only);
- files and other processes that speak GTK2, GPF2, AMST or `.amvk`.

Qdrant Edge is an embedded library, so its Rust API is already in-process typed calls.

**Enforcement.** The boundary types live in a crate (`rt-ir`) that has no `serde` or `serde_json` dependency, so the rule holds at compile time. CI runs `cargo tree -p rt-ir` and fails if `serde_json` appears.

**Certify.**
- A digest test with the newline-collision case.
- Edge decode then encode is byte-exact for each frame format.
- The dependency check passes.

# 3. One deterministic gate (RC7)

**Today** (Ares backend `harness/automaton.rs`, `mcp.rs`, `speculative.rs`):
- `update_from_outcome(state, verified: bool, success: bool)` refuses only when the caller passes `verified = false`.
- `execute_via_automaton(..., verified: bool, success: bool)` forwards caller flags, and the MCP receipt is checked only for being 64 hex characters.
- `speculative.rs:289` calls `update_from_prediction_error(state, true, error)`. The error is the share of a draft that the target model's forward pass rejected. The proposer does not supply it, but the target model is not one of the named external verifiers, so under decision 3 it may not move confidence.
- Both update functions build their step with `Q32_31::from_f64(0.1)`.

**Proposed.**

```rust
pub mod verifiers {
    pub struct VerifiedOutcome {
        verifier: VerifierId,
        input: Digest32,
        verdict: Verdict,
        receipt: Digest32,
        _seal: Seal,
    }
    struct Seal;   // private: only this module can construct an outcome
    pub enum VerifierId { MathGate, CompilerSandbox, CapabilityAtlas }
}

pub fn update_from_outcome(
    state: &mut StrategyState,
    outcome: &verifiers::VerifiedOutcome,
) -> Result<AutomatonTransition, GateError>;
```

- Only the three verifier adapters construct `VerifiedOutcome`. The receipt is the verifier's own digest over its inputs, outputs and version, and it is chained into `outcome_history_digest`.
- The `verified` and `success` booleans disappear from `update_from_outcome` and `execute_via_automaton`. An MCP tool result moves confidence only after a verifier adapter has checked it.
- `update_from_prediction_error` leaves the gate. Speculative acceptance becomes a Q32.31 statistic in a `ProposerStats` record that may steer which proposer runs, but it never touches `StrategyState.confidence`.
- Nexus 4B, if used, can construct only `ProposerPayload::Retrieval`. The gate rejects any envelope from a Nexus-registered strategy that carries another variant. Nexus has no path to `verifiers` and no network.
- **Constants as raw words:** `const STEP: Q32_31 = Q32_31(214_748_365);`.
  - `from_f64` rounds to nearest (`backend/src/fixed.rs:17`).
  - 0.1 × 2^31 = 214,748,364.8, which rounds to 214,748,365.
  - The raw word is therefore bit-identical to today's value, and parity is preserved.

**Certify.**
- A `compile_fail` test shows a proposer module cannot construct `VerifiedOutcome`.
- The `automaton-parity` tests re-run and stay equal.
- A test shows speculative acceptance leaves confidence unchanged.
- A source check finds no f64 in non-test gate code.
- A Nexus envelope with a non-Retrieval payload is rejected.

# Proposed order

Each slice runs: design review, then code, focused tests, the full suite, mutation checks, and an adversarial review. The slices are ordered by size and independence:

1. Request cancellation (scheduler only).
2. Gate hardening: raw constants, sealed outcome, removing prediction error from the gate. This depends on open question 1.
3. Typed `ProposerEnvelope` and the `rt-ir` crate.
4. Lazy 16-bit K/V.
5. The graph executor port and the `quant_gemv` port, then fast mode, then MLX or tiled GEMM.

# Open questions for the owner

1. Gate location: port `automaton.rs` into this repository (`src/gate/`), or keep it in the Ares backend and depend on it? New implementation belongs in this repository, so porting is the default.
2. `math_gate` and the compiler sandbox: does code exist elsewhere, or are they new designs?
3. Nexus 4B: where is the checkpoint, and is it in scope now?
4. MLX C++ or tiled Metal GEMM: decide by measured comparison?
5. Still pending from earlier: approval for a fresh-context reviewer subagent, and whether to commit.

# Changelog

0.1.0 — 2026-11-27 — Written from the owner's three directives. Every element is marked against code read on 2026-11-27. PROPOSED; nothing is implemented.
