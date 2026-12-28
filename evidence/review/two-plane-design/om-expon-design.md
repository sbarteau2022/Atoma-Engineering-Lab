# `crates/om-expon` — Design Document

**Status:** Proposed design. Its author's own audit is dated 2026-12-26; the owner has not certified it. Changes it must take before code: `INDEX.md`, "Review of 2026-12-28"  
**Plane:** Plane 2 — Native Model Exponentiators & Brigade Skill/Tooling Hub  
**Target Crate:** `crates/om-expon` (new boundary crate housing all custom native tooling + `skills.md`s)

---

## 1. Intent & Why

`om-expon` is the single canonical **separate** crate (**Option 2**, keeping `om-code` a lean, cheap pure parser/linker and preventing a second god-crate) housing all custom **Model Exponentiator** tooling and their paired **`skills.md`** protocols—built **specifically for the Atoma Agentics Brigade and `Atoma-Engineering-Lab` system first**, with a **secondary distribution plan** that lets outside developers run and test these exact same native tools and skills in their own local environments (beating weak, schema-bloated MCP tooling).

Everything inside `om-expon` is:
- **Real compiled Rust tooling** (not prompt wrappers and hope).
- **Zero JSON and zero Python inside the model boundary** (`G-BND-1`)—typed IR in/out.
- **Zero synthetic code/tests** (`G-SYN`)—every score, graph edge, and certification is derived from real code, real test runs, and content-addressed receipts.
- **R15 Author ≠ Reviewer compliant**—read-only review verdicts are sealed and receipted *before* any mutation operation is accepted.

---

## 2. Primary Target: Atoma Agentics Brigade Architecture

### 2.1 Crate Layout (`crates/om-expon/`)
```text
crates/om-expon/
├── Cargo.toml
├── README.md               # Allowed by G-DOC-1 (ONLY README.md is legal inside crates/*)
└── src/
    ├── lib.rs              # Typed IR exports, AstGatePort impl & om-harness ToolPort bindings
    ├── graph/              # Exponentiator 1: Recurrent Typed-IR DAG Codebase Graph
    │   ├── mod.rs          # Layers on om-code + om-harness::ir::code_link::CodeGraph
    │   ├── scc.rs          # Tarjan SCC & back-edge / recurrent loop tagging
    │   ├── slice.rs        # Minimal context slicer & blast-radius calculator
    │   └── query.rs        # Deterministic interrogator queries (cycles, taint, boundary)
    ├── sitrep/             # Exponentiator 2: SITREP-Compiled Code Review & Certification
    │   ├── mod.rs          # Read-only ReviewRequest -> SealedReviewReceipt
    │   ├── refactor.rs     # Deterministic 0..=100 Refactor Score + component breakdown
    │   ├── security.rs     # Deterministic 1..=10 Security Score + finding citations
    │   ├── versions.rs     # Offline non-JSON Cargo.lock / advisory version certification
    │   ├── agentics.rs     # Brigade isolation, shell=DENIED & least-privilege attestation
    │   └── hygiene.rs      # NIST (AC-6/AU-9/SI-7) + PII/SPII/API-key/secret scanner
    ├── mutate/             # R15-Separated Diff-Scoped AST Mutation Engine
    │   ├── mod.rs          # Requires SealedReviewReceipt digest; runs in isolated snapshot
    │   └── operators.rs    # Native syn-based AST mutant operators (no external cargo-mutants req)
    └── skills/             # Compiled Typed Rust SkillSpecs (zero .md files inside crates/!)
        ├── mod.rs          # SkillSpec registry, SHA-256 digest lock & SKILL.md renderer
        ├── interrogate.rs  # brigade-interrogate protocol & tool bindings
        ├── sitrep.rs       # brigade-sitrep-review protocol & gate contracts
        ├── mutate.rs       # brigade-mutation-audit R15 protocol
        └── r22_replay.rs   # r22-preregister-replay protocol
```

*(Audit Fix `F-AUD-1`: `crates/om-freeze/src/doc.rs:186-215` walks every `crates/<name>` directory recursively and rejects ANY `.md` file other than `README.md`, `ONE_MIND.md`, `FRONTIER.md`. Therefore, canonical skills live as compiled, type-checked Rust `SkillSpec` modules in `src/skills/*.rs` and are rendered to `SKILL.md` files strictly outside the repository via `om-expon-cli skills export --dest <outside-repo-dir>`.)*

---

### 2.2 Exponentiator 1: Recurrent Typed-IR DAG Codebase Graph Compiler
- **Foundation (Locked Decision: Pure-Rust `om-code` Layer):** Layers directly on `om-code::UnitFacts` and `om-harness::ir::code_link::CodeGraph` (keeping `ProvenLink` vs. `ClaimedLink` standing explicit—zero silent type-inference guesses, sub-second deterministic compilation).
- **Governance:** `CodeGraph` / `LinkedCode` snapshots are governed read-only by `om-warden`'s unified `TrustedRefPolicy` (the model can never compile, edit, or relabel them directly). `om-intel` stays strictly pure; `om-expon` surfaces `om-intel` rule provenance when auditing engine crates without coupling into `om-intel`.
- **Typed Graph IR (`CodebaseGraph`):**
  - **Nodes:** `Crate`, `Module`, `Symbol { Fn, Struct, Enum, Trait, Impl, Const, Static, Macro }`, `Test`, `FfiBoundary`, `File`.
  - **Typed Edges:**
    - `Calls`, `DataFlow { producer, consumer }`, `StateTransition`,
    - `RecurrentEdge { scc_id, back_edge: bool, loop_kind }` (Tarjan SCC explicitly preserves and tags recurrent processing loops, feedback edges, and fixpoints),
    - `DependsOn`, `Implements`, `CrossesBoundary` (`G-BND-1` / FFI), `Tests`.
- **Callable Read-Only Operations:**
  - `compile_graph(snapshot_digest) -> GraphReceipt`
  - `slice_symbol(graph_digest, symbol_id, depth) -> MinimalSlice`
  - `blast_radius(graph_digest, changed_paths) -> BlastRadiusReport`
  - `trace_cycles(graph_digest) -> Vec<RecurrentCycle>`

---

### 2.3 Exponentiator 2: SITREP-Compiled Code Review & R15-Separated Mutation
- **Strict R15 Separation (Reviewer ≠ Author):**
  1. `compile_review_sitrep(ReviewRequest { snapshot_digest, objective, scope }) -> SealedReviewReceipt`
     - Strictly **read-only** over `snapshot_digest` and its `CodebaseGraph`.
     - Mints a content-addressed, immutable `SealedReviewReceipt` *before* any mutation can occur.
  2. `run_mutation_audit(MutationRequest { prior_review_receipt_digest, target_diff }) -> MutationReceipt`
     - **Type-enforced precondition:** requires a valid `prior_review_receipt_digest`.
     - Executes native `syn` AST mutations strictly inside an **isolated temporary worktree/copy** via a dedicated supervisor `ProcessExecutor` (read-only Rust toolchain + isolated scratch write root, never touching the reviewed workspace or graph).
     - Runs targeted tests from `blast_radius` and reports exact counts (`generated`, `caught/killed`, `survived`) plus `file:line` and operator for every survivor.

- **Deterministic SITREP Sections (Zero LLM-Guessed Numbers):**
  1. **Objective:** Explicit audit goal.
  2. **Scope of Audit:** Exact tree digest, crate/file list, LOC, symbol counts, exclusions.
  3. **Refactor Score (`0..=100`, higher = higher value in refactoring):** Weighted deterministic score over SCC cycle hotspots, fan-in/fan-out coupling, AST nesting/branch complexity, silent-fallback density, duplicate AST subtrees, and dead/orphan symbols—always emitting the exact per-factor breakdown.
  4. **Vulnerability / Security Score (`1..=10`):** Default rubric (starts at `10`; `-4` per critical / confirmed secret or PII leak / unguarded `unsafe` UB; `-2` per high / RustSec advisory / untrusted boundary crossing; `-1` per medium / NIST gap; clamped to `1..=10`). Every deduction cites a concrete finding ID and `file:line`.
  5. **Testing & Mutation Score:** Exact test pass/fail/ignored counts + linked `MutationReceipt` (killed vs. survived mutants).
  6. **Framework / Dependency Version Certification:** Inspects `Cargo.lock` offline against a pinned **non-JSON binary/IR advisory snapshot** (built by an out-of-boundary edge tool so `om-expon` remains 100% `G-BND-1` compliant). **Fails closed AND fails loud** if the pinned snapshot is missing, corrupt, unreadable, or stale—returning a typed refusal naming the exact snapshot path, expected vs. actual digest/age, and rule ID (never a quiet `Unverified` badge).
  7. **Agentic Isolation & Least-Privilege Certification:** Queries `om-warden`'s read-only policy attestation to certify that when brigade/agentics are enabled: (a) subagents run in isolated workspaces, (b) `shell_exec` is DENIED for subagents (typed native ports only), and (c) least-privilege grants are enforced.
  8. **NIST & Secret/PII/SPII Hygiene Certification:** Deterministic checks for NIST AC-6 (least privilege), AU-9 (audit log protection), SI-7 (integrity verification), plus AST string-literal + regex + Shannon-entropy scanning proving zero PII, SPII, API keys, private keys, or credentials.

---

## 3. Secondary Plan: Outside Developer Local Environment Distribution

Once the Atoma Brigade core is verified and battle-tested inside `Atoma-Engineering-Lab`, `om-expon` supports a clean secondary distribution path for external developers (without requiring the full Atoma stack):

1. **Standalone Local CLI Binary (`om-expon-cli` / edge wrapper crate):**
   - A thin edge binary (outside the `G-BND-1` model boundary, e.g., `crates/om-expon-cli` or feature-gated edge bin) that wraps `om-expon`'s core library for local terminal/agent use (`om-expon graph`, `om-expon slice`, `om-expon sitrep`, `om-expon mutate`, `om-expon skills export`).
   - Optionally emits human-readable SITREP text or JSON *strictly at the CLI edge* for external harnesses (Claude Code, Codex, Antigravity, Cursor), while `om-expon` itself stays 100% typed-IR / zero-JSON.
2. **Portable `SKILL.md` Bundle Export (`om-expon-cli skills export --dest ~/.agents/skills/`):**
   - Renders the compiled, SHA-256-locked `SkillSpec` modules from `crates/om-expon/src/skills/` into `SKILL.md` directories strictly **outside** `Atoma-Engineering-Lab` (`F-AUD-1`), embedding matching binary version assertions so external developers get the exact same hard-line workflows in 1 command.
3. **Local Advisory Snapshot Sync (Edge Only):**
   - An edge command (`om-expon-cli sync-advisories`) fetches RustSec / crates.io metadata at the edge and compiles it into the deterministic binary snapshot that `om-expon` consumes offline.
4. **Local Self-Test Suite (`om-expon-cli doctor` / fixture verification):**
   - Runs real end-to-end verification on a local repo (graph compilation, SITREP generation, planted-fault mutation kill check, PII/secret negative test) so external developers can prove the toolchain works on their own machine with zero synthetic passes.

---

## 4. Constraints & Verification

- **Constraints:** `#![forbid(unsafe_code)]`; plain `[dependencies]` only in `Cargo.toml` (`F-AUD-4`); zero JSON/Python in `crates/om-expon` (`G-BND-1`); `Provenance` headers on all source & test files (`G-PROV`); zero `G-SYN` banned words in any identifier/literal (`F-AUD-3`); zero `.md` files other than `README.md` under `crates/om-expon` (`F-AUD-1`); registered in `ONE_MIND.md` §3.3 (and `om-expon-cli` in §3.2 edge list + §3.3) with all top-level `lib.rs` modules wired to live callers for `G-WIRE` (`F-AUD-5`).
- **Real Verification:**
  - Determinism: compiling `CodebaseGraph` twice on `Atoma-Engineering-Lab` produces byte-identical digests.
  - R15 enforcement: calling `run_mutation_audit` without a valid `SealedReviewReceipt` digest fails at compile/type or runtime gate; mutation run never modifies the source tree digest.
  - Planted-fault test: plant a real secret token, a `todo!()`, and an untested branch in a scratch workspace → `compile_review_sitrep` + `run_mutation_audit` must catch all three with exact `file:line` citations.
