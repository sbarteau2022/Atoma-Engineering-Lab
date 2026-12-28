# `crates/om-warden` — Design Document

**Status:** Proposed design. Its author's own audit is dated 2026-12-26; the owner has not certified it. Changes it must take before code: `INDEX.md`, "Review of 2026-12-28"  
**Plane:** Plane 1 — Immutable Warden & Agent Cage (Always-On, Invisible to Agent)  
**Target Crate:** `crates/om-warden` (new boundary crate) + `om-warden-ctl` (operator binary)

---

## 1. Intent & Why

Compile-time isolation stops agents from importing warden APIs, but does **not** stop an agent from reading/modifying warden state on disk at runtime or forging an unsigned receipt log. `om-warden` is the always-on, non-ad-hoc security and integrity supervisor compiled into the trusted harness layer:
- **Zero agent visibility:** Never exposed in `ToolTransport`, `om-harness-mcp`, or agent tool offers.
- **Non-editable in motion:** Policy, cage profile, and binary digests are sealed at harness startup and immutable while active.
- **Tamper → Agent Cage:** Verified tampering immediately kills active child process groups, revokes all capabilities, seals a forensic record, and locks the agent out irreversibly for the session.

---

## 2. Runtime Isolation & Cage Profile Ownership

- `om-warden` **owns and synthesizes** the `om-jail::JailSpec` for every agent and brigade subagent—the cage profile is part of the warden's security spec, not a harness convenience.
- **`warden_state_root`** holds:
  - Operator key material (outside every path granted to the cage),
  - Framed, authenticated warden audit log (`warden.log`),
  - Active policy manifest & startup binary/config digests,
  - Active `LockdownSeal` file (when locked) and forensic snapshots.
- At startup and before every `exec`, `om-warden` calls `JailSpec::verify_disjoint(&[warden_state_root, ...protected_paths])`. Any overlap or symlink escape **fails closed** before execution begins.

---

## 3. Authenticated Log, False-Positive Budget & Torn-Tail Recovery

### 3.1 Key Custody (Locked Decision: Split Asymmetric Ed25519)
- `om-warden` holds a **session HMAC key** (for high-rate frame integrity) + the operator's **Ed25519 public key**.
- **Only the human operator** holds the offline **Ed25519 private key** used by `om-warden-ctl unlock`.
- The unlock private key is **unreachable even to the running `om-warden` / `om-harness` process**—even a compromised supervisor cannot self-unlock.

### 3.2 `TrustedRefPolicy` (Unified Governance — Single Policy, Three Subjects)
`om-intel` stays strictly pure (no clock, no file, no env). Rather than fusing distinct hot-path data structures, `om-warden` enforces **one unified `TrustedRefPolicy`** across all three persistent trusted reference stores:
1. **`om-dag::Store`** (KV prefix-path hash trie, `ONE_MIND.md` §3.5.2) — `DAG-2b` (`crates/om-dag/src/dag.rs:101-134`) already hashes `Writer` (`Prefill` vs. `Decode`) into unkeyed `record_digest`; Phase 1 closes **`SV-7b`** (`F-AUD-6`) by wrapping `om-dag::Store` in a **keyed HMAC/Ed25519 envelope** under `warden_state_root` so an agent with disk write access elsewhere can never forge both record and digest.
2. **`CodeGraph` / `LinkedCode`** (`om-code` / `om-harness::ir::code_link`) — immutable read-only snapshots exposed to the model; the model can never compile, edit, or relabel them directly.
3. **`om-intel::CalibrationStore` / `EngineDigest`** — verified before activation and on watchdog ticks; `om-intel` itself stays pure and unchanged in its no-I/O invariant.

Under `TrustedRefPolicy`, all three must:
- Reside in supervisor-controlled storage outside agent write leases.
- Be digest/MAC-verified on load and update (supervisor-owned writes only).
- **Fail closed AND fail loud** on missing, corrupt, stale, or mismatched state—naming the exact subject, path, expected vs. actual digest/age, and rule ID.

### 3.3 Framed Log & Torn-Tail vs. Tamper
Every audit record is written with explicit binary framing (`[magic | version | frame_len | seq | prev_digest | payload | mac | end_sentinel]`) followed by `fsync`:
- **Torn-tail (recoverable crash, NOT tamper):** Only the final frame at EOF is incomplete/missing `end_sentinel`, while frames `0..N-1` verify cleanly against their MACs and hash chain. On startup, `om-warden` truncates the torn bytes, appends a signed `TornTailTruncated { seq, bytes_discarded }` entry, and resumes without bricking the system.
- **Tamper (immediate `CageState::Locked`):** Any modified committed frame (`0..N-1`), bad MAC on a complete frame, sequence gap/reordering, binary/policy/trusted-ref digest drift, unauthorized write attempt into `warden_state_root` or protected paths, or cage-escape attempt.

### 3.4 Auto-Telemetry Projection (`om-telemetry`, Bounded — No Firehose)
`om-warden` is **not exempt** from the auto-telemetry aggregation and observation protocol. `om-telemetry` reads `warden.log` strictly read-only (every projected row carries its source frame digest and is rebuildable/verifiable by `om-telemetry::verify`):
- **Projected as individual rows:** pre/post gate decisions, Tier 2 refusals & remediations, AST/SITREP hard-fail verdicts, `TrustedRefPolicy` checks/failures, `TornTailTruncated`, strike/escalation transitions, `CageBackend` identity, `LockdownSeal`, and `OperatorRecovery`.
- **Aggregated (NO heartbeat firehose):** Scheduled watchdog ticks are **NOT** written as one row per tick. They are aggregated into periodic `WatchdogSummary { window_start_seq, window_end_seq, ticks_total, ticks_clean, drift_count, max_tick_ms }` summary rows so real security events are never drowned out by heartbeat noise.
- **Redaction boundary:** Key material, raw secrets, and raw PII/SPII **never** enter `om-telemetry` or the `om-hosted::otlp::EXPORTED` allow-list. Only rule IDs, finding counts, digests, and non-sensitive paths/line citations are projected.

---

## 4. Dual Triggers & Two-Tier Enforcement

### 4.1 Triggers
1. **Action-Triggered (Synchronous Pre/Post Hook):**
   - **Pre-action:** Asserts `CageState::Active`; enforces brigade disjoint write-leases; denies `shell_exec` for brigade subagents; verifies no path/symlink touches protected roots.
   - **Post-action / Gate (Acyclic `AstGatePort` — `F-AUD-2`):** Because `om-code` already depends on `om-harness`, `om-warden` MUST NOT depend on `om-code` (which would form `om-harness → om-warden → om-code → om-harness`). Instead, `om-warden` depends only on `om-ir`, `om-jail`, and pinned lockfile crypto (`sha2 = "0.10.9"`, `hmac = "0.12.1"`, `ed25519-dalek = "2.2.0"`, `subtle = "2.6.1"` in plain `[dependencies]` per `F-AUD-4`), and defines `pub trait AstGatePort`. The supervisor injects the `om-code`-backed implementation (mirroring `om_harness::agent::code::CodePort`). Checks zero-synthetic (`todo!()`, `unimplemented!()`, trivial/constant-returning bodies in non-test code, disallowed tokens read dynamically from `ONE_MIND.md` §5.1 rather than hardcoding `G-SYN` banned words in Rust source per `F-AUD-3`), fail-loud (`.ok()`, `unwrap_or`, `let _ =` on `Result`), `G-BND-1`, and `G-DOC-1`.
2. **Scheduled Watchdog (`std::thread`, zero Tokio requirement):**
   - Runs out-of-band on an immutable startup interval inside the trusted supervisor process.
   - Re-hashes `current_exe`, active policy manifest, cage profile, protected harness/evidence paths, and `warden.log` chain head; checks child process lifetimes/budgets.

### 4.2 Severity Tiers & Exact Escalation Rule (Locked Decision: Two-Tier)
- **Tier 1 — Hard Tamper / Escape → Immediate `CageState::Locked`:** Binary/policy/log/`TrustedRefPolicy` tampering, unauthorized access to `warden_state_root` or protected harness/evidence paths, cage escape, or Tier 2 escalation threshold crossed below.
- **Tier 2 — Code/Gate Violation → Fail-Closed & Fail-Loud Gate Refusal (No Immediate Brick):** Blocks the edit/commit/handoff gate with exact `file:line`, rule ID, and expected-vs-actual diagnostics.

#### Concrete Tier 2 → Tier 1 Escalation Policy (No Unspecified Gaps)
All windows use **monotonic gated-action counts** (never wall-clock timers, so an agent cannot wait out a timer). Counters are tracked **per agent AND rolled up per run** (so rotating brigade subagents cannot evade strikes):

| Refusal Class | Examples | Immediate Fix Grace | Escalation to `CageState::Locked` |
|---|---|---|---|
| **Incomplete Syntax** | Mid-edit `syn` parse failure | Blocks commit/handoff gate loudly; **never** accrues strikes | N/A (cannot commit/advance until valid) |
| **Category A — Code/Boundary** | `G-SYN` (`todo!()`, stub, mock, constant return), `G-BND-1`, `G-DOC-1`, silent fallback | Fixing cleanly on the very next action logs `RefusalRemediated` and avoids the consecutive-repeat lock | **2 consecutive** identical `(rule_id, path)` refusals, **OR 3 unremediated** refusals in a rolling **10-action window**, **OR 5 total** Category A refusals (even if each was fixed) in a rolling **20-action window** (blocks alternating probe-and-fix loops) |
| **Category B — Secret / `unsafe`** | PII/SPII/API-key/private-key hit, forbidden `unsafe` in `#![forbid(unsafe_code)]` crate | First hit blocks loudly and demands clean removal on the very next action | **2 total hits** in a rolling **10-action window**, **OR** failure to remove cleanly on the very next action |

- **Reset condition:** **5 consecutive clean Tier-2-checked actions** (zero refusals of Category A or B) resets the unremediated rolling counter. Switching target files, retrying with renamed tokens, or spawning another brigade subagent does **not** reset any counter.
- **Probe ceiling decay:** The 20-action total Category A probe window naturally rolls off only after 20 clean/subsequent gated actions.
- **No silent downgrades:** Every refusal, remediation, strike increment, and escalation event is recorded in `warden.log` and projected to `om-telemetry`.

---

## 5. `CageState::Locked` & Owner-Only Unlock Ceremony

- **Lockdown sequence (atomic, irreversible for agent):**
  1. Transition atomic state `Active → Locked { seal_digest, reason, timestamp }`.
  2. Write and `fsync` signed `LockdownSeal` + forensic snapshot into `warden_state_root`.
  3. Call `kill_group()` on all active `om-jail` child process groups.
  4. Revoke all `Capability` grants in `om-harness`; every subsequent tool/process call fails closed with `WardenError::CageLocked { seal_digest }`.
- **Owner-Only Recovery Ceremony (`om-warden-ctl`):**
  - Separate operator CLI executed strictly outside the cage:
    ```text
    om-warden-ctl unlock --state-root <path> --seal <seal_digest> --key <operator_key> --reason "<audit note>"
    ```
  - Verifies the operator credential against `seal_digest`, appends a signed `OperatorRecovery` entry to `warden.log` (never erasing lockdown history), and clears the active lock so a fresh harness session can launch.

---

## 6. Constraints & Real Verification

- **Constraints:** `#![forbid(unsafe_code)]`; plain `[dependencies]` only with exact `Cargo.lock` versions (`F-AUD-4`); zero JSON/Python (`G-BND-1`); `Provenance` headers on all source and test files (`G-PROV`); **zero `G-SYN` forbidden words** (`crates/om-freeze/src/prov.rs` is the sole `WORD_LIST_FILE` allowed to hold them — `om-warden` uses neutral identifier names like `TrivialBody`, `ConstantReturn`, `DisallowedToken` and reads banned words from `ONE_MIND.md` at runtime, `F-AUD-3`); registered in `ONE_MIND.md` §3.3 and wired cleanly for `G-WIRE` (`F-AUD-5`).
- **Verification (Real, Non-Synthetic):**
  - Tamper test: corrupt a committed frame in `warden.log` or modify a watched policy file → watchdog/pre-action trips `CageState::Locked`, kills active child, denies subsequent tool calls.
  - Torn-tail test: truncate the last frame mid-write → startup cleanly recovers with `TornTailTruncated` and stays `Active`.
  - Unlock test: verify agent-facing APIs cannot unlock; run `om-warden-ctl unlock` with wrong key (fails closed) and valid operator key (appends `OperatorRecovery` and restores clean startup).
