# Two-Plane Native Agentic Harness Tooling — Design Audit Packet

**Branch:** `submit/two-plane-design-docs`
**Status:** Proposed design, merged as an idea (owner, 2026-12-28 01:43Z). No code of it is merged, and nothing here is certified
**G-DOC-1 Compliance:** Stored under `evidence/review/two-plane-design/` (never loose root or `crates/*` markdown).

## Documents in This Packet
1. `om-jail-design.md` — OS confinement backends (`LinuxLandlock` + honest `MacOsSeatbelt`), `CageBackend` identity, SBPL last-rule-wins precedence, Landlock TOCTOU guards, `verify_disjoint`.
2. `om-warden-design.md` — Always-on, invisible Plane 1 supervisor, split Ed25519 offline unlock key, unified `TrustedRefPolicy` (`om-dag::Store` `SV-7b`, `CodeGraph`, `om-intel::CalibrationStore`), framed log with torn-tail recovery, concrete Tier 2 -> Tier 1 escalation thresholds, `om-telemetry` bounded projection.
3. `om-expon-design.md` — Separate Plane 2 crate (`om-expon`) housing recurrent typed-IR DAG graph engine, SITREP review compiler, R15-separated diff-scoped AST mutator, compiled `SkillSpec` modules (`src/skills/*.rs`), and Phase 4 standalone `om-expon-cli`.
4. `om-harness-integration-design.md` — Acyclic crate DAG (`{om-ir, om-jail} -> om-warden -> om-harness -> {om-code, om-telemetry} -> om-expon -> om-expon-cli`), three-layer wrap (`Engine`, `run_loop`, `Coordinator`), watchdog outside `replay_loop`, default hard-blocking SITREP gates.

## Execution Context Matrix (Harness Subprocess vs. Agent-Callable)

| Component / Tool | Plane | Execution Context | Agent Control |
|---|---|---|---|
| `om-warden` watchdog, `AstGatePort` pre/post hooks, `TrustedRefPolicy`, `CageState::Locked` | Plane 1 | **Harness-only supervisor / subprocess** | **NONE** — invisible to agent, no tool port, non-editable in motion |
| `om-warden-ctl unlock` | Plane 1 | **Operator-only out-of-band binary** | **NONE** — requires offline Ed25519 private key outside cage |
| `om-jail` (`LinuxLandlock` / `MacOsSeatbelt`, `ProcessGroupGuard`) | Plane 1 | **Harness-only pre-exec confinement** | **NONE** — agent cannot relax or bypass |
| `om-telemetry` `warden.log` projector (`WatchdogSummary`) | Plane 1 | **Harness-only read-only indexer** | **READ-ONLY** — agent cannot write or delete |
| `expon.graph_scc`, `expon.minimal_slice`, `expon.seam_blast` | Plane 2 | **Agent-callable typed port / CLI script** | Read-only query over `TrustedRefPolicy` snapshot |
| `expon.sitrep_review` | Plane 2 | **Agent-callable typed port / CLI script** | Read-only; mints sealed `SealedReviewReceipt` |
| `expon.diff_mutate` | Plane 2 | **Supervisor-executed isolated worktree subprocess** (agent requests via typed port) | Requires valid prior `SealedReviewReceipt`; cannot touch reviewed tree |
| `expon.hygiene_scan`, `expon.version_cert` | Plane 2 | **Agent-callable typed port + Harness gate subprocess** | Fails closed AND fails loud on missing/stale advisory snapshot |

## Native Plugin Packaging Plan (Plane 2 Only)
Plane 1 (`om-warden`, `om-jail`, `om-warden-ctl`) is **never** packaged as an agent plugin. Plane 2 agent-callable tools are grouped into three native plugins (each paired with a `SKILL.md` per tool and compiled `SkillSpec` inside `crates/om-expon/src/skills/`):
1. **`atoma-interrogate`** — `graph_scc`, `minimal_slice`, `seam_blast`, `determinism_radar` + paired `SKILL.md`s.
2. **`atoma-audit`** — `sitrep_review`, `diff_mutate` (R15-separated), `hygiene_scan`, `version_cert`, `claim_verify` + paired `SKILL.md`s.
3. **`atoma-brigade`** — `lease_planner`, `dead_end_graveyard`, `compaction_anchor`, `r22_prereg` + paired `SKILL.md`s.

## Review of 2026-12-28

The owner's ruling: "we have to prove output quality, until then none of the tooling goes. if you second the overall design then merge the idea". The five pages were read against `main`, and the code of pull request 307 beside them. The overall design is seconded, with the changes below. They win over the pages above where the two differ.

**What is seconded**

- Two planes: a supervisor the agent cannot see or change, and tools the agent calls.
- The supervisor's state lies outside every folder granted to an agent, and the key that lifts a lock is not on the machine that runs.
- A review is sealed before anything is changed, and the one who reviews is not the one who wrote.
- A missing or stale input is refused by name, never passed over.
- What each system's sandbox does not hold is written beside what it does.

**What must change before any code of it goes in**

| Point | In the pages | Change |
|---|---|---|
| Output quality | Four build phases; every exit gate tests that a part works, none that an agent's output gets better | A phase 0 comes first: the same tasks and model, with and without the tool, enough runs to tell the two apart, the measure and the bound written down before the first run. A tool that does not raise the score stays out |
| Lock on code violations | The same refusal twice in a row, or 5 refusals in 20 actions even when each was put right, locks the session until a person unlocks it | A lock is for tampering and escape only. A code violation blocks the hand-over for as long as it stands and never ends the run. A weak model that tries, fails and repairs is the one this work is for, and a locked run nobody watches hands in nothing |
| Scores from 0 to 100 and 1 to 10 | Fixed weights, no measurement behind them, and a hand-over blocked below 7 | Gate on the findings themselves. A score may be shown; it gates nothing until it is shown to predict a fault |
| The code graph | "Zero silent type-inference guesses" | Measured on this repository with the code of pull request 307: 5,100 methods (31 % of functions) and all method calls (57 % of calls) are absent, and 92 % of the edges lead to a name that several items share. It must say how much it does not see, or build on `om-code`, which keeps proven and claimed links apart |
| Reach | The tools read Rust source | They do not help a task whose work is numbers, tables and documents. Breaking an input on purpose, to see whether a check notices, is the part that carries over, and is to be designed for any check |
| `om-jail` | Planned as if it held Landlock only | `main` has the Seatbelt jail and the end of the whole process tree since. The page is to start from that. `om-jail` is not certified (ONE_MIND §3.3.2), and no page may say so |
| `om-harness` | Wraps the packet engine: `Engine` checks before each packet, `ReceiptLog`, `AuditFile`, `re_execute` | That engine was retired on 2026-12-25 (ONE_MIND §11, HAR-6). The page is to be written for the agent loop, its tool port and `om-coord` |
| Test runs | `cargo test --workspace` before every pull request | The crates touched and what depends on them; the whole suite at night |
