# `crates/om-harness` Integration — Design Document

**Status:** Proposed design. Its author's own audit is dated 2026-12-26; the owner has not certified it. Changes it must take before code: `INDEX.md`, "Review of 2026-12-28"  
**Role:** Trusted Execution Core connecting Plane 1 (`om-warden` + `om-jail`) and Plane 2 (`om-expon`)  
**Target Crate:** `crates/om-harness` (existing workspace crate)

---

## 1. Intent & Why

`om-harness` already provides the fail-closed execution core (`Engine`, `ReceiptLog` with `G-HAR-1` private constructors, `DirStore`, `AuditFile`, `replay`/`re_execute`, `agent::run_loop`, and `coord::Coordinator`). This design specifies how `om-warden` (Plane 1) and `om-expon` (Plane 2) integrate into `om-harness` **without** breaking `G-HAR-1`, `G-BND-1`, or `LoopLog` replay determinism.

---

## 1.5 Acyclic Crate Dependency DAG (`F-AUD-2`)

Because `om-code` and `om-telemetry` already depend on `om-harness`, the workspace dependency DAG is strictly one-way (zero cycles):

```text
{ om-ir, om-jail }
        │
        ▼
    om-warden  (defines AstGatePort, TrustedRefPolicy, CageState, framed warden.log)
        │
        ▼
   om-harness  (Engine, run_loop, Coordinator call om-warden; exposes CodePort & ToolPort)
     │     │
     ▼     ▼
 om-code  om-telemetry  (projects LoopLog + warden.log read-only; WatchdogSummary aggregation)
     │
     ▼
   om-expon    (implements AstGatePort, CodebaseGraph SCC/slice, SITREP, R15 Mutator, SkillSpecs)
     │
     ▼
 om-expon-cli  (Phase 4 edge binary listed in ONE_MIND.md §3.2 & §3.3; renders SKILL.md out-of-repo)
```

---

## 2. Plane 1 Integration (`om-warden` → `om-harness`)

### 2.1 Execution Layer Coverage (Locked Decision: All Three Layers)
`om-warden` wraps all three execution surfaces inside `om-harness`:
1. **`Engine` (`engine.rs` / `executor.rs`):**
   - `ProcessExecutor` obtains its `om-jail::JailSpec` strictly from `om-warden` (never caller-supplied arbitrary paths).
   - Before every packet execution, `Engine` checks `warden.check_pre_action(...)`; on `CageState::Locked`, `Engine` refuses immediately with a typed escalation/lockdown error and mints **zero** `Pass` receipts (`G-HAR-1`).
2. **`agent::run_loop` (`agent/run.rs`):**
   - `ToolPort` dispatch checks `warden.check_pre_tool(...)` before forwarding any tool call and `warden.check_post_action(...)` after any write/state-mutating call.
   - **Replay Determinism Preserved:** `agent::run_loop` currently owns no I/O and reads no clock. The scheduled async watchdog sits **strictly outside `replay_loop`** as an unreplayable supervisor abort (signaling via `RunControl` / abort handle), so `LoopLog` binary encoding and `replay_loop` remain 100% deterministic without forcing a schema bump.
3. **`coord::Coordinator` (`coord/coordinator.rs`):**
   - Enforces brigade invariants at the supervisor level:
     - Every subagent receives an **isolated workspace** and a **disjoint write-lease** registered with `om-warden`.
     - Subagent capability sets strictly **deny `shell_exec`** (typed native tool ports only).
     - Exposes a **read-only `WardenPolicyAttestation`** handle that `om-expon::sitrep::agentics` reads to certify brigade isolation without ever gaining write or unlock access to `om-warden`.

### 2.2 Post-Action Write Interception
- For typed file-write tool ports: `om-warden` inspects the target path pre-write and runs `om-code` AST checks post-write.
- For `ProcessExecutor` commands (where permitted for trusted/non-brigade packets): `om-warden` computes a fast workspace tree-diff post-exec and runs AST checks on modified files.

---

## 3. Plane 2 Integration (`om-expon` → `om-harness`)

- `om-expon` operations are exposed to agents strictly as **typed native tool ports** inside `om-harness::agent::ports` (zero JSON inside the boundary; `om-harness-mcp` may expose edge adapters only if explicitly enabled by policy):
  - `expon.compile_graph` (read-only)
  - `expon.slice_symbol` / `expon.blast_radius` / `expon.trace_cycles` (read-only)
  - `expon.compile_review_sitrep` (read-only → mints `SealedReviewReceipt` stored in `DirStore`)
  - `expon.run_mutation_audit` (isolated worktree execution; requires valid `SealedReviewReceipt` digest)
- **Commit / Handoff Gate Coupling (Locked Decision: Hard-Block by Default):**
  - `om-warden`'s commit/handoff gate **hard-blocks by default** (fail closed & fail loud) on any SITREP PII/SPII/secret finding, `Vulnerable` dependency, missing/stale advisory snapshot, failed brigade isolation attestation, or Security Score below plan threshold (default `< 7/10`). Plans may tighten thresholds, never disable secret/isolation/stale-snapshot hard-fails.

---

## 4. Phased Build & Verification Order

| Phase | Crates Touched | Exit Gate (Real, Non-Synthetic) |
|---|---|---|
| **Phase 1** | `om-jail`, `om-dag`, `om-warden`, `om-warden-ctl`, `om-telemetry`, `om-harness` | `ONE_MIND.md` §3.3 + §8.7 (`G-WIRE`) + `adjustment-log/*.row` updated (`F-AUD-5`); `CageBackend` identity tests (`v1` Linux compat + macOS Seatbelt SBPL last-rule-wins real `EPERM` tamper test, `F-AUD-7`); `SV-7b` keyed envelope on `om-dag::Store` (atop `DAG-2b` `record_digest`, `F-AUD-6`) under `TrustedRefPolicy`; split Ed25519 offline unlock ceremony; torn-tail crash recovery test; live tamper → `CageState::Locked` + `killpg` + capability revocation test; exact Tier 2→Tier 1 escalation tests (2 consecutive, 3/10 unremediated, 5/20 probe ceiling, 5-clean reset, Category B 2/10); `om-telemetry` read-only projection test with aggregated `WatchdogSummary` windows. |
| **Phase 2** | `om-expon` (`graph/` + `src/skills/*.rs`), `om-harness` | `ONE_MIND.md` §3.3 + §8.7 updated; zero `.md` files except `README.md` under `crates/om-expon` (`F-AUD-1`); deterministic `CodebaseGraph` compilation on `Atoma-Engineering-Lab`; SCC cycle detection, `slice_symbol`, and `blast_radius` verified against real crates. |
| **Phase 3** | `om-expon` (sitrep + mutate), `om-harness` | R15 precondition enforcement (mutation refused without prior `SealedReviewReceipt`); planted-fault tests (real secret, `todo!()`, untested branch) caught with exact `file:line`; brigade isolation & zero-shell certification verified. |
| **Phase 4 (Secondary)** | `om-expon-cli` (edge wrapper) | Standalone local developer CLI, `skills export`, offline advisory snapshot sync, and `doctor` self-test verified on an external local repo. |

All phases must pass workspace gates before any PR:
- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`
- `cargo run -p om-freeze -- verify`
- `cargo run -p om-freeze -- check holes`
