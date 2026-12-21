# Atoma-Engineering-Lab

One home for the unified Atoma system: an agentic harness with replay as a first-class ability, and a deterministic, persistent inference engine built to be model-agnostic (today the served path admits only the two Qwen3.5-0.8B checkpoints, 4-bit and 8-bit, that passed PR-MLX-3) (Rust and Tokio scheduler, C++/Metal core). The twelve earlier Atoma repositories are read-only sources, brought in through an audited intake and then decommissioned.

**The plan is one file: [ONE_MIND.md](ONE_MIND.md).** Design, rules, gates, preregistrations, packets, results ledger and lessons all live there; if it is not in that file, it is not decided. The one companion is [FRONTIER.md](FRONTIER.md), summaries of other people's published work only. Nothing in it is a result of this system.

**Contents:** [Where things stand](#where-things-stand) · [How the pieces fit](#how-the-pieces-fit) · [Build and test](#build-and-test) · [Repository map](#repository-map) · [How work is done](#how-work-is-done) · [Independent reviews](#independent-reviews). ONE_MIND.md opens with a generated index of its own; its §8.8 is the inventory of every implementation (wired, benched, what it uses, next push) and §8.9 the deletion register.

## Where things stand

<!-- readme-facts: ledger=47 prereg=20 crates=23 -->

Plan v0.6.10 (draft, awaiting owner review). Measured on one machine, the owner's 8 GB M1, with Qwen3.5-0.8B (8-bit and 4-bit). No claim about performance against other servers is in our favour yet.

| Area | State | Evidence |
|---|---|---|
| Model forward pass (MLX executor) | **Passes** PR-MLX-3 against a float32 reference. PR-MLX-1 and PR-MLX-2 failed earlier and stay failed. | R-020, R-022, R-030 |
| Serving real tokens | Greedy replies equal the same prompt served alone, 400 of 400, with arrivals mid-generation. | R-033, R-034 |
| Live requests at the edge | No thread per live request: 10 to 11 process threads from 64 to 4,096 live requests, where the old pump held one each (about 140 at 252). The 256 cap is gone. Cloud CPU, reference engine; not a speed claim, not yet run on the M1. | R-041 |
| Speed against mlx-lm and oMLX | **Lost** 72 of 72 verdicts. No cross-request batching yet, 64-token prefill pieces. | R-035 |
| Batched verify and rollback | Exact at 2, 4, 8 and 16 rows. A lookup draft lane exists behind `--draft lookup`, off by default and on the reference engine only; the MLX arm still refuses drafts. Timed on the M1 under PR-SPEC-S1: one verify pass costs 1.26 to 1.28 single steps at 2 rows and 1.79 to 1.81 at 4 (8-bit), but 13.9 to 14.2 at 8 rows; H1 missed, H2 and H4 hold; the cause at 8 and 16 rows is unmeasured. | R-036, R-042, b1-lane-R15 |
| Typed context DAG reuse | Exact on served path (48 reuses, 444 pages byte-equal). Nothing about speed. | R-037 |
| What to keep in the K/V cache | Simulated on 24 recorded agent sessions (frozen PR-MEM-1): the owner's value-density rule recomputes 18% fewer prompt ids than LRU (median of 10 seeds), against a 28.5% ceiling. Not yet run on the engine. | R-043 |
| Relational lookup over the DAG | Measured across sessions, not built into the server. Inside single sessions the walk reduces to most-recent-first (R-044). Across sessions the joined graph of sessions, files and symbols reads tree-like and a half-hyperbolic space fits it 21.5% better than a flat one (R-045, R-046). On a 96-session corpus recorded after the test was frozen, looking files up by fitted node address recalls about 2,000 basis points more than recency, popularity or text at a quarter-window budget, and controls with random directions or a rewired graph fall back to the baselines (R-047). The hyperbolic dimensions are not shown to beat a flat space in that lookup, and a plain walk over the joined graph does at least as well. One repository, read-only question sessions; no K/V reuse or speed is measured. | R-044, R-045, R-046, R-047 |
| Paged decode read | **Closed** on the M1 under PR-PAGED-3. Cause found: the pages are free; reading the new token apart from the cache costs 28 to 51 percent. A write-first read (PR-PAGED-5) is frozen and built (PR 98); its M1 sitting is owed. | R-038, R-039, R-040 |
| Memory geometry | Hyperbolicity gates run. On the one code graph tested, all-hyperbolic beat flat and mixed curvature, so the mixed-curvature bet failed (fits not fully converged). | R-024, R-028, R-029 |
| Harness | Fail-closed engine, MCP and model edges, chained receipts and replay. The agent loop has run on `om-server` with a real model; three recorded runs replay from their files. | harness-R15, a-1-harness-server-R15 |
| Boundary transducer | Ids equal to the reference tokenizer on every Unicode scalar and the baseline prompts. | R-019 |
| Regulator | Receipts and replay built; runs in shadow mode; drift estimator is a named hole. | regulator-R15 |

The full ledger is [section 9](ONE_MIND.md); preregistrations are section 6, frozen by hash in [preregistrations.freeze](preregistrations.freeze).

## How the pieces fit

```mermaid
flowchart LR
    C[Client / harness] -->|HTTP/1.1, h2c, SSE| S[om-server]
    S --> T[om-transduce<br/>bytes to typed ids]
    S --> SCH[om-sched + om-drive<br/>plans, run record]
    SCH --> R[om-regulator<br/>shadow mode]
    SCH --> E[native/rt engine<br/>C ABI]
    E --> X[MLX executor<br/>feature mlx, Mac only]
    I[om-intel + om-discover<br/>machine and model to plan] --> SCH
    D[om-dag<br/>typed context reuse] --> SCH
    E --> K[om-core<br/>chained receipts, replay]
```

```mermaid
flowchart LR
    A[Source repo] --> B[Sandbox copy] --> C[Audit + literature deepdive]
    C --> D[Refactor, no stubs] --> E[Parity proof vs source]
    E --> F[Independent review R15] --> G[Certified, ledger row]
```

## Build and test

```sh
cargo test --workspace                # server edge, probe, resolver, discovery, transducer, harness, regulator
cargo run -p om-server -- intel       # identify this machine and print what is resolved for it
cargo run -p om-server -- intel --model ~/models/Qwen3.5-0.8B-8bit --purpose verify --context 8192 \
    --device-budget 4GiB --working-reserve 512MiB
cargo run -p om-server -- --listen 127.0.0.1:4800

native/rt/tests/run_tests.sh          # native suites under ASan + UBSan
native/rt/tests/run_parity.sh         # intake parity: source against refactor
```

Tokenizer fixtures for the ignored tests live on branch `fixtures/qwen35-tokenizer`; the MLX paths need a Mac. Exact commands per measurement are in the ledger's Reproduce column.

## Repository map

| Path | Holds |
|---|---|
| `crates/` | 23 Rust crates (`om-*`): edge, scheduler, intel, harness, code facts, telemetry, short-term memory, regulator, DAG, transducer, gates |
| `native/rt/` | C++ engine core, C ABI, CPU oracle, MLX executor behind a feature |
| `sandbox/` | Unchanged source copies at pinned commits, never built into the workspace |
| `evidence/` | Receipts per ledger row; `review/` holds one independent review per subject |
| `scripts/` | Measurement and verification scripts named by the ledger |
| `adjustment-log/` | A pull request's ONE_MIND §11 row, one `.row` file each, folded into §11 on main after the merge |

Where each kind of file goes is [section 3.3](ONE_MIND.md) of the plan.

## How work is done

Rule R22 in ONE_MIND §2, brigade style. The orchestrator splits work into scoped packets, gives them to subagents, audits each submission adversarially, tests it, certifies it and merges it, and alone marks dead code in §8.9. Subagents finish their scope, check edge cases and run their tests before they submit to a `submit/<topic>` branch. A scheduled janitor outside the loop deletes only what §8.9 marks, runs the tests, keeps this README and the index current, and checks that no synthetic code and no unseconded claim is in the tree. A separate agent writes engineering write-ups only for results certified as pushed to their limit.

## Independent reviews

Everything is reviewed by someone who did not write it (rule R15); the reviewer's text is kept unchanged under [evidence/review](evidence/review) next to a check of it against the code. Each file's own header states its verdict; this README does not restate them. Certification of a component is intake stage I9.
