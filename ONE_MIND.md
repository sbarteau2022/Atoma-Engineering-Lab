# ONE MIND — the single living document

**One Mind, One Home.** This file is the only design, preregistration, quality-gate, task, results and lessons document for the unified Atoma system. Nothing about the plan lives anywhere else. If it is not in this file, it is not decided.

| | |
|---|---|
| Version | 0.6.7 (draft, awaiting owner review; code so far: server edge §3.4.2, engine core §3.4.3, AtomaIntelligence first slice §3.4.4, run on the cloud host and on the M1; model discovery rebuilt, proven at parity with its source and connected to `om-server intel --model` on the cloud host, its M1 run on a real checkpoint owed) |
| Date | 2026-12-13 |
| Owner | Stewart Barteau |
| Status | **PROPOSED.** Nothing here is frozen until the owner freezes it (section 0.3). |
| Home | The root of [`sbarteau2022/Atoma-Engineering-Lab`](https://github.com/sbarteau2022/Atoma-Engineering-Lab), the unified repository named by the owner on 2026-12-12. This is the only copy that counts. |

---

## 0. How this document works

### 0.1 One file, eleven fixed sections

| § | Section | Changes how |
|---|---|---|
| 1 | Goal and non-goals | Owner only |
| 2 | Standing rules | Owner only |
| 3 | Design (architecture, boundaries, repo layout) | Dated design adjustments, logged in §11 |
| 4 | Intake protocol and source map (how each component enters, and from where) | §4.0 owner only; intake records updated as stages close |
| 5 | Quality gates | Added early, never loosened; a change is a dated amendment |
| 6 | Preregistrations | Frozen by hash before any measurement; amendments are appended, never edited in |
| 7 | Benchmark battery against the frontier | Rosters frozen with pinned versions before the first run |
| 8 | Build plan and task packets | Packets are added, claimed, closed |
| 9 | Results ledger | Append only |
| 10 | What we learned | Append only |
| 11 | Design adjustment log (what changed and why, for the preprint) | Append only |
| 12 | Decommission checklist | Ticked per source repo |
| 13 | Open questions for the owner | Closed by owner answers |

### 0.2 Evidence labels

Every claim in this file carries one label.

| Label | Meaning |
|---|---|
| **MEASURED** | Reproduced inside the unified repo. Has a receipt under `evidence/` and a one-line reproduce command. |
| **INHERITED** | Reported by a source repo at the commit listed in §4. Not reproduced here. May guide design. May never be cited as a result of this system. |
| **DESIGNED** | Specified here, not built. |
| **OPEN** | Unknown or contested. |
| **FALSIFIED** | A preregistered rule was not met. Published as it is. |

### 0.3 How a preregistration is frozen inside a living file

Each preregistration in §6 sits between `<!-- PREREG:<id>:BEGIN -->` and `<!-- PREREG:<id>:END -->` markers. Freezing means the owner approves, `om-freeze` (task P0-07) writes the SHA-256 of that block to `prereg/FREEZE.fbs.bin` with the commit id, and gate G-DOC-2 fails CI if a frozen block's bytes ever change. Corrections are dated amendments appended after the END marker. An old verdict is never edited. A broken measuring instrument is fixed only by a fresh preregistration committed before the next measurement.

### 0.4 What "no synthetic code" means here

1. No stubs, mocks, placeholder returns, scripted proposers or fake executors in any shipped path.
2. Unbuilt functionality is a **hole**: a typed error `OmError::Hole { id, section }` that names its hole id and the section of this file that specifies it. It fails loud at the call site. Hole ids are listed in §8.6. Gate G-HOLE keeps code and document in step.
3. No synthetic benchmarks. Scored runs use real models, real weights, real task sets and real external baselines. Simulations are allowed only as power and headroom analysis, are labelled as simulations, and license no claim about the live system.
4. A test may use a deterministic reference executor as an **oracle** (it computes the true answer slowly). It may not use a fake that returns canned answers.

---

## 1. Goal and non-goals

### 1.1 Goal (owner's words, condensed)

A **Model Agnostic Exponentiator**:

1. **Agentic harness.** Long-horizon, highly customizable, replay as a first-class ability, recursive self-improvement, and a native active-inference constraint network. Agent telemetry and auditability are core constraints.
2. **Ares SpecialOps.** An interactive development platform with a chat interface and a co-work coding and product interface, so solo builders and people without a CS background can produce secure, scalable, enterprise-grade products.
3. **Inference engine.** Deterministic, persistent, continuously self-improving during long-horizon work. High-throughput C++ / Metal / CUDA execution that identifies the model type and adapts the kernel network and forward-pass policy to it. Local-first privacy.
4. **Scheduler.** Rust and Tokio run the scheduler policy, with types ported to TypeScript 7.1 through ts-rs.
5. **Boundary rule.** No Python and no JSON inside the model boundary.
6. **Frontier push.** Combine the best inference optimizations from MLX, vLLM, llama.cpp and CUDA servers, remove MLX's laziness, and require persistence and continuity as system design.

### 1.2 What "done" means

Each of the four pillars beats, or honestly reports losing to, the best available implementation of that aspect on a preregistered battery, and the unified system is shown to be worth more than its parts on a preregistered end-to-end task battery. Then the preprint is rewritten from the results ledger.

### 1.3 Non-goals

- Fixing or extending any source repo. They are read-only harvest sources.
- Shipping a paper because something works. Weak links are optimized first.
- Opening a new runtime before the current one is fully wrung out.
- The Kaggle Gemma 4 competition entry (deadline passed 2026-12-02). Its repo is harvested for the SemDAG paper and failure data only.

---

## 2. Standing rules

Collected from the project instructions and the owner's recorded rules. Each has an id so gates and packets can cite it.

| Id | Rule |
|---|---|
| R1 | **One home.** All work lands only in the unified repo. The twelve source repos are read-only. |
| R2 | **One document.** This file. No side plans, no side preregistrations, no side results. |
| R3 | **No synthetic code, no synthetic benchmarks** (§0.4). |
| R4 | **Reproducibility is a requirement.** Every number has a receipt, a commit id, an environment record and a reproduce command. |
| R5 | **Prove it against the frontier.** Each aspect is measured against the top implementation of that aspect, matched and interleaved. |
| R6 | **Gates first.** Quality gates are written before the code they judge and are never loosened to pass. |
| R7 | **The goal does not move.** The approach or design may be adjusted. Every adjustment is logged in §11 with what and why. |
| R8 | **Fail loud.** Runtime errors are developer errors that point at the hole. A generic MLX or vLLM fallback is allowed only where §3.7 names it, and it announces itself in every receipt. |
| R9 | **Refactor often.** All implementations live in the runtime, not in scripts beside it. |
| R10 | **No Python and no JSON inside the model boundary** (§3.2). Only typed IR crosses it. |
| R11 | **Rust + Tokio scheduler; ts-rs for TypeScript types.** |
| R12 | **Red blocks everything.** A failing suite stops all downstream work. No failure is accepted as "pre-existing" without a root cause. |
| R13 | **Never compromise a gate to fit hardware.** A gate declares its hardware tier (§3.8). It runs in full on that tier or it does not run. |
| R14 | **Math decides.** Each performance cycle opens with a closed-form bound and derives its falsifier from it. A bound that forbids the target kills the cycle and is recorded as the result. |
| R15 | **Author is not reviewer.** No agent certifies its own work. Confidence moves only on an external verifier's receipt. |
| R16 | **Paired timing only.** Candidate against committed baseline, interleaved, quiet machine with idle GPU, one GPU job at a time. |
| R17 | **Two strikes.** Two cycles with no kept gain stop a campaign for an owner report. |
| R18 | **Design on paper before automation runs.** |
| R19 | **Everything finished is pushed, with the README updated in the same change.** Working tree stays clean. |
| R20 | **Save sessions.** Work is decomposed into packets small enough for the owner's local inference to build (§8.2). Cloud sessions coordinate, gate and review. |
| R21 | **Commits go directly to `main` in this repo.** No open pull requests are left behind; work is pushed straight to `main` (owner instruction, 2026-12-12). When parallel sessions touch the same file, they are landed one at a time and every conflict is resolved keep-both, with no section or metadata block lost. |

---

## 3. Design

### 3.1 The system in one picture

```text
 Ares SpecialOps (TS 7.1, React)            chat | co-work coding | product | telemetry views
        │  ts-rs generated types, FlatBuffers stream frames
 ───────┼──────────────────────────────────────────────  process edge (JSON allowed here only)
        ▼
 om-server      HTTP / MCP edge. Decodes each external frame exactly once into typed IR.
        ▼
 om-harness     Agent loop, tools, lanes, missions, receipts, replay, recursive improvement
        │            ▲ typed verdict: continue | revise | stop | reject
        │       om-regulator   Deterministic FEP regulator (Meta Cognitive Automaton). Q32.31.
        ▼            ▲ prediction error, receipts
 ═══════╪════════════╪═════════════════════════════════  MODEL BOUNDARY (typed IR only)
        ▼            │
 om-sched       Rust + Tokio scheduler: admission, chunked prefill, hybrid continuous batching,
        │       governors, propose → verify → accept → write-back loop
        ▼
 om-dag  ◄────► om-store     Recurrent context-relational typed IR DAG = KV reuse structure
        │                    and storage policy. Tiers: GPU page pool, SSD, embedded graph store.
        ▼  C ABI (typed structs, zero JSON in C++)
 native/rt      C++20 / ObjC++ / Metal now, CUDA later. Layer-primitive dispatch on model
                description discovered at load. Reference CPU oracle for bitwise gates.
```

### 3.2 The model boundary (proposed definition, Q2 in §13)

Inside the boundary: `om-sched`, `om-dag`, `om-store` hot paths, `om-regulator`, `om-predict`, `om-engine-sys`, `om-intel`, `native/rt`, and every type in `om-ir`.

Rules inside it:

- Typed structs in process. FlatBuffers for anything persisted or streamed.
- No Python interpreter, no `serde_json`, no stringly typed ids or ops.
- Runtime-side numbers (scores, confidence, geometry, phases, addresses) are Q32.31 fixed point. Weights, logits and K/V tensors stay in the model's dtype (f16 or bf16, chosen at discovery).
- Zero store calls on the decode path.

Allowed at the edge, decoded exactly once into typed IR:

- HTTP and MCP JSON in `om-server`.
- `config.json` and the safetensors header at model load in `om-discover`. These formats are JSON by their own definition. They are read once and become a typed model description.
- `tokenizer.json` and the chat template, at model load, by the same edge crate. They are read once and become a typed vocabulary and a typed template (§3.4.6). The transducer that uses them is inside the boundary and sees neither file.

Outside the boundary entirely: external baseline engines used in §7. They are Python or C++ programs run as separate processes and measured, never linked.

Gate G-BND-1 enforces this mechanically.

### 3.3 Repository layout (proposed)

```text
Atoma-Engineering-Lab/
  ONE_MIND.md            this file
  README.md              three paragraphs and a link here; updated with every change (R19)
  Cargo.toml             one workspace
  crates/
    om-fixed             Q32.31, CORDIC, golden step, exact integer hyperbolic addresses
    om-ir                typed IR: plans, page refs, atoms, DAG nodes and edges, receipts, errors, holes
    om-discover          model identification at load: layer kinds, K/V layout, position scheme
    om-engine-sys        C ABI bindings to native/rt
    om-intel             AtomaIntelligence: hardware record and model facts in, activation out (§3.4.4)
    om-sched             Tokio scheduler, admission, batching, governors, unified spec loop
    om-dag               recurrent context-relational typed IR DAG and its storage policy
    om-store             KV tiers, embedded graph store, receipt store
    om-regulator         FEP regulator: F objective, kappa state, active-inference policy
    om-predict           prediction operator
    om-harness           agent loop, tools, MCP client, lanes, missions, replay, self-improvement
    om-telemetry         receipts, traces, audit export
    om-server            process edge
    om-bench             battery runner, external-baseline drivers, statistics
    om-freeze            preregistration freezer and document gates
  native/rt/             execution engine and its tests
  schema/                FlatBuffers schemas
  apps/ares/             TypeScript 7.1 front end
  bindings/              ts-rs output (generated, never hand edited)
  evidence/              receipts, one folder per ledger row; intake/<component>/ holds audit tool output and parity receipts
  sandbox/               quarantined intake copies at pinned commits (§4.0, stage I1); never built into the workspace, never shipped
  prereg/                freeze hashes only; the text is in §6
```

Crates and folders in this tree that do not exist yet are the planned layout, not broken paths; a packet in §8 creates each one.

**Where things go (owner's standing order 2026-12-13: the repository stays organised; nothing lands that does not fit this).** The root holds only the files listed above. Every submission, by any agent, is checked against these rules before it is counted as in, and whoever integrates it fixes what does not fit in the same change.

| Kind of file | Path | Name |
|---|---|---|
| Unchanged source copy for an intake | `sandbox/<record>/`, mirroring the source's own paths | plus `MANIFEST.sha256` naming the source commit; never edited, never formatted, never referenced by the workspace |
| Harness or parity crate that mounts those copies | `sandbox/<record>/harness/`, `sandbox/<record>/parity/` | ours, not source: not covered by the manifest, own `[workspace]`, mounts marked `rustfmt::skip` (L22) |
| Audit of an intake (stages I2 to I4) | `evidence/intake/<record>/` | `AUDIT.txt` or `AUDIT.md`; one audit per record, amended in place with dated addenda |
| Parity criterion, receipts, traces | `evidence/intake/<record>/parity/` | `CRITERION.txt` committed before the run |
| Independent review (R15) | `evidence/review/` | `<record>-R15.txt`; the reviewer never edits the reviewed text |
| Measured evidence for a ledger row | `evidence/<topic>/<machine>/` | the ledger row names the path |
| Code | `crates/<crate>/` or `native/rt/` | every file has a consumer and a Provenance line |
| Design, preregistration, results, lessons, tasks | this file only | no second plan, notes or status file anywhere |
| Literature | `FRONTIER.md` only | |

Not allowed anywhere: files named after a packet or a session (`p2-21.md`, `notes.md`, `TODO`), scratch output, build products, a second copy of a source file outside `sandbox/`, a branch left open after its work is on `main`. The `<record>` folder name is the same under `sandbox/`, `evidence/intake/` and `evidence/review/`.

### 3.4 Pillar A: inference and server

Base: the Rust-TS-Tokio engine at v2/v3 (control plane in Rust, execution in C++/Metal, C ABI v3). It already has layer-primitive dispatch, exact-prefix paged KV with SHA-256 chain hashes, S1 paged decode, SSD KV tier, scheduler policy and a deterministic CPU reference executor (all INHERITED).

Design commitments carried forward:

1. One execution boundary, one in-process protocol, one deterministic gate.
2. Model agnostic by discovery. No hardcoded model seat. **Required architecture coverage (owner, 2026-12-12)**: dense and sliding-window attention; **Mamba** (state-space layers); **looped** models (one block applied repeatedly in depth); **hybrid gated-DeltaNet** (HGDN, e.g. Qwen3.5/3.6); **sparse MoE**; and **hyperbolic** models (layers whose geometry is hyperbolic, D-ARCH). Each enters as a layer kind with its own L1 oracle (§5.0) before any model using it is certified. The Qwen3.5/3.6 family is the first certified family because the source loader already reads it, not because it is the only target. Today's source loader reads only `qwen3_5` / `qwen3_next` tensor naming with an MoE feed-forward path (INHERITED); discovery parses Mamba2 (Nemotron-H) and Gemma 4 configs but no executor runs them.
3. Exactness is gated bitwise against the reference path. Lossy paths are opt-in behind a preregistered tolerance.
4. One propose, verify, accept, write-back contract for MTP heads, a speculative drafter and store-sourced proposals, with two independent governors.
5. Hybrid dynamic continuous batching.
6. Persistence: KV, recurrent state and the mind survive restart and are restored bitwise.
7. CUDA arrives as a second backend behind the same C ABI and the same gates, after Metal is wrung out.

"Removing lazy MLX" is defined as: resident GPU buffers owned by the engine, pre-warmed kernel variants per governor band, and zero JIT compiles in a 1,000-step replay (gate G-INF-4).

### 3.4.1 Scheduler direction (A-SCHED, stage I6 draft)

**Status: DRAFT.** Written 2026-12-12 from the A-SCHED deepdive (`FRONTIER.md` A-SCHED.0 to A-SCHED.11) and a reading of the source scheduler at `e2ef7dc524`. Stages I1 to I4 have not run, so this is a proposal for I6, not a decision. Every statement about the source is **INHERITED**.

**Where the source is.** `SchedulerCore` is a synchronous, clock-free state machine (`submit`, `next_step`, `complete_step`) driven by one Tokio task. The driver plans, awaits `engine.run`, applies results, copies persisted pages out of the engine, then plans again: **one plan in flight**, although the C ABI already allows `max_in_flight` 1 to 3 (default 2, `rt_abi.h`). Submissions arrive on an unbounded channel. A request gets one reply when it finishes; there is no token stream. Only waiting requests can be cancelled (`cancel_waiting`); cancelling a running one is designed in `RT_UNIFIED_RUNTIME_DESIGN.md` §1.2 and not built. Persistence copies run on the driver task between steps.

**The measured opening.** On the MLX executor, a decode step at 32k context took 14.4 to 15.5 ms wall, of which 7.2 to 8.6 ms was CPU time on the executor thread (graph build and eval: about 2,973 graph nodes at about 2.4 µs each); the GPU bandwidth floor is estimated, not measured, at 8 to 9 ms (`evidence/rt-batching-probes/RESULTS.md` P1; `RT_BATCHING_TRACKS_DESIGN.md`). Whether that CPU time already overlaps the GPU was not separated. If it does not, hiding it is worth up to about 40% of decode step time, which is more than every single-stream kernel change left on the table (L6). If it already overlaps, this line of work is worth nothing, and the first measurement says which.

**Six moves, in order.** Each states what Rust and Tokio specifically add.

| # | Move | Rust / Tokio mechanism | Gate or preregistration |
|---|---|---|---|
| S1 | **Measure the host gap first.** Device-idle time between consecutive steps, and executor CPU against GPU time inside a step, on the MLX path. | Metal command-buffer GPU start and end times into the step receipt; host timestamps from a `Clock` trait, not `Instant::now()` scattered in code. | Falsifier of PR-SCHED-1, run before any S2 code. **Engine-shell half built 2026-12-12 (§3.4.3):** step timeline and totals in the C ABI, probe script. Still owed: GPU stamps in the MLX executor and the run on the Mac. |
| S2 | **Pipelined step loop, depth 2.** Plan and submit step N+1 while step N runs, using the in-flight slot the ABI already has. Decode inputs of N+1 reference step N's sampled tokens on the device (LIT-A-SCHED-49). A finish is seen one step late; the extra token is discarded by a fixed rule and its page slot freed. | The core gains a `plan_ahead` that assumes every running sequence continues; the driver holds two `run` futures and completes them in submit order. The engine's existing ticket and abandoned-ticket protocol already supports this. The C++ executor must encode N+1 while N evaluates (MLX async eval). ABI change: a decode input can name "token k of plan P's output". | PR-SCHED-1. Token-identical output to depth 1 needs row-invariant kernels (L13, A-DET); until then depth-2 output is checked against the oracle, not against depth 1. |
| S3 | **Split the driver into actors.** Ingress (tokenize, validate, bounded queue per lane), planner (owns `SchedulerCore`), egress (per-request token stream, detokenize), persistence (page copies and SSD writes). | Planner on its own OS thread with a current-thread runtime and raised QoS, so tokenizer pools and the HTTP edge cannot steal its core (LIT-A-SCHED-51). Bounded `mpsc` with `try_send` gives backpressure instead of unbounded growth. Each request returns a `Stream` of tokens. Persistence moves off the step path onto its own task, with `spawn_blocking` for file I/O. | G-DET still holds: every input to the planner carries a sequence number, so ordering stays deterministic across tasks. |
| S4 | **Cancellation of running requests.** The source design §1.2 (cancel waiting, running, or in-flight; pages freed after the in-flight step). | Dropping a request's token stream sends a cancel on the same ordered channel as submits; `tokio_util` `CancellationToken` for the harness side. | Source design's certify list plus G-DET. Agents abandon work constantly; without this the KV of abandoned branches stays pinned. |
| S5 | **Receipt-clocked adaptive control.** Every adaptive controller (VelServe budget calibration, admission window, KV to recurrent-state split, retention deadlines) reads only measured step costs that were written into receipts, never the wall clock directly. Measured costs enter the core as logged inputs. | Clock injected as a trait; `tokio::time::pause` in tests; the planner's event log (submits, cancels, step results, measured costs) is the replay input. | PR-SCHED-2. No source in the deepdive treats replay determinism as a scheduler property (`FRONTIER.md` A-SCHED.0); this is the candidate novel contribution. |
| S6 | **Policy moves from the deepdive.** Workflow-level admission window, shrink chunk before evicting, priority-ordered victims, size-thresholded recompute versus SSD spill, bounded skip-ahead against Fill-and-Squeeze, two priority lanes. | Pure functions inside `SchedulerCore`; the actors in S3 supply lanes and spill I/O. | Candidates 2 to 8 in `FRONTIER.md` A-SCHED.0; each becomes its own preregistered arm once S1 to S5 exist. |
| S7 | **Step plans whose host cost does not grow with context (candidate, found by S1's instrument).** Today every decode step re-sends the sequence's whole block table and the engine copies, validates, sorts, pins, hashes and unpins all of it: measured 5 to 6 µs per step at context 0 and 303 to 318 µs at 32k on x86, 3 to 8 µs and 223 to 227 µs on the M1 (§9 R-002, R-004, L15). Since 2026-12-13 the constant is lower (pin and unpin allocate nothing; 115 to 134 µs at 32k on x86, R-013), the growth with context is the same, and most of what is left is the receipt hash over the whole table. The alternative: a sequence is opened once and holds a lease on its pages; a step names the lease and only the pages it appends; the receipt chains a per-sequence block-table digest instead of rehashing the table. | Lease handles are plain ids in `om-ir`; the planner in `om-sched` stops rebuilding block tables, which removes the same linear cost on the Rust side (not yet measured). | Not built. It changes the ABI and the receipt layout, so it is a challenger arm with the current engine as control, and it is ranked only after the S1 run on the Mac says what share of a real step this is. |

**Verification that Rust makes cheap.** The engine's completion protocol (`engine.rs`: early completion recorded as `Done`, abandoned tickets reaped on the next call) is a hand-built race fix. It is model-checked with `loom` before depth 2 relies on it. The page table's conservation invariant (`check_conservation`) is a candidate for machine-checked proof (Verus), per the A-DET entry on the closest published Rust engine.

**What is not proposed.** Prefill and decode disaggregation on one Apple GPU (naive two-stream overlap measured -5.5% and +1.5%, P2), multi-step scheduling that batches tokens back to the client (bursty inter-token latency, LIT-A-SCHED-50), and CPU decode engines (LIT-A-SCHED-52).

### 3.4.2 Server edge: HTTP/1.1 and HTTP/2 (`om-server`)

**Status: BUILT (transport only), 2026-12-12. Not independently reviewed (R15 pending).** The source engine had no HTTP front: its binary only idles, and its `hyper` dependency was declared with HTTP/1 alone and never used (INHERITED, `src/main.rs` at `e2ef7dc524`). There was nothing to port, so this is new code written to the rules, not an intake.

- **Protocols.** One listener; each connection is HTTP/1.1 or cleartext HTTP/2 (prior knowledge), detected from its first bytes. HTTP/2 multiplexes many requests on one connection, with a stream cap and PING keep-alive for long generations.
- **Seam to the engine.** `EngineHandle`: a bounded channel of typed `Submission`s, each with an edge sequence number and a per-request event channel (`Token`, `Done`, `Error`). This is the ingress and egress half of the actor split in §3.4.1 S3. The edge never calls the engine.
- **Backpressure.** `try_send` on the bounded queue: a full queue is an immediate 429 with `retry-after`, never an unbounded backlog. The per-request event buffer bounds how far the engine runs ahead of a slow client.
- **Streaming.** Tokens go out as server-sent events as they arrive, several per frame when several are ready, then exactly one terminal event. The status line waits for the engine's first event, so a refused request gets a real error status instead of a 200 stream that fails.
- **Cancellation.** A client that disconnects drops the event receiver; the engine sees the channel closed. (The engine acting on it is §3.4.1 S4, not built.)
- **Limits, all enforced.** Body size (413), prompt and output token counts (400), unknown JSON fields (400), HTTP/1 header read timeout, HTTP/2 concurrent streams.
- **Shutdown.** On ctrl-c or SIGTERM: stop accepting, let open responses finish up to a drain timeout, report a timeout as an error.
- **Routes.** `GET /healthz`, `GET /v1/engine`, `POST /v1/generate` (token ids in and out). `POST /v1/completions` and `/v1/chat/completions` are hole `H-TOKENIZER-01`.
- **Boundary.** `om-server` is outside the model boundary, so JSON is allowed here; `om-ir` carries no JSON and no `String` ids.

**Not built, stated plainly.** No engine is linked (`H-ENGINE-01`): every generation request answers 501 and names the hole. No tokenizer or chat template (`H-TOKENIZER-01`), so no OpenAI-compatible text API yet. No TLS, so browsers cannot use HTTP/2 against it directly (they require TLS with ALPN); local tools, `curl --http2-prior-knowledge` and gRPC-style clients can. No authentication, no per-lane priority, no metrics endpoint, no HTTP/3. No throughput or latency number has been measured for it.

**Verified.** `cargo test --workspace`: 16 tests (14 end-to-end over loopback sockets on both protocols: streaming order, first token before completion, 32 multiplexed HTTP/2 streams, 429 and 503, cancellation, graceful and timed-out shutdown, every 4xx). The tests play the far side of the engine channel themselves; token values in them are test inputs, not model output. `cargo clippy -D warnings` and `cargo fmt --check` clean. Binary checked by hand with `curl` on HTTP/1.1 and HTTP/2.

### 3.4.3 Engine core: failure rules, step timeline, hardware record (`native/rt`, IR-A-ENG-01)

**Status: BUILT, parity proven on T-CPU and re-run on the M1 (T-M1), 2026-12-12. Not independently reviewed (R15 pending). The Metal and MLX half is not built.** The portable C++ core of the source engine came in through the intake (§4.6): the C ABI v3 header, the ticketed engine shell, plan validator, page pool, snapshot store, embed pool, the CPU reference oracle with its attention and position code, SHA-256, and the eight native test suites. The MLX and Metal sources are separate intakes that need the Mac. What the audit found is in `evidence/intake/engine-core/AUDIT.txt` (19 findings, 12 fixed, 4 accepted with reason, 3 open).

**Failure rules (binding for everything under `native/`).**

1. No catch block drops a message. A failure inside a step is stored on the ticket and returned at collect with the ticket, plan, sequence index, sequence id and cause, for example `ticket 1 plan 55 seq[1] seq_id=8: reference executor: speculative drafts are not implemented by the CPU oracle (draft_count=2)`. The source returned a bare status code here.
2. One shape for every message: `<site>: <what is wrong> (<key>=<value>, ...)`. The site is the ABI function or component that refused; the tail carries the offending value next to the expected one. One line, no prose. A message cut by the 256-byte ABI buffer ends in `...`.
3. No silent fallback. A request the build cannot honour is refused (`RT_UNSUPPORTED`), never downgraded. The source silently stored float32 when bf16 was asked of a build with no bf16 backend.
4. A broken internal invariant is not survivable. The first one latches as the engine fault, every later submit is refused with its text, and `rt_engine_fault_get` returns it. Collect keeps working so in-flight work drains.
5. A failure nobody collected is printed at destroy.

**Step timeline (the engine-shell half of S1).** `rt_collect_detail` returns, per step and on one engine clock: submit, start, executor end, done, collect, the idle gap since the previous step finished, the share of that gap spent in the completion callback, the time inside `rt_submit`, the receipt-hash time, GPU time as the executor reports it, tokens out, failed sequences and queue depth. `rt_engine_timing_get` returns the running totals. Timings and failure text are not part of a receipt, so G-DET is unaffected (tested). `native/rt/tests/run_step_timeline.sh` drives a depth-1 decode loop and prints the breakdown; pointed at the MLX executor on the Mac, the same probe is the S1 measurement PR-SCHED-1 waits for. The MLX executor must still stamp Metal command-buffer start and end into `gpu_ns` for the GPU half.

**Completion mode (audit F17, built 2026-12-13).** Which engine thread calls the completion callback is a setting, `rt_engine_completion_set`, additive to ABI v3 (`RT_EXT_COMPLETION`). `RT_COMPLETION_INLINE` is the default and is the v3 behaviour: the execution thread calls back between two steps, so a slow callback delays the next step by the time it takes, and that time is the step's `prev_callback_ns`. `RT_COMPLETION_DETACHED` has a second engine thread deliver the callbacks, one at a time and in step order; the execution thread hands a finished ticket over and takes the next at once. The mode is fixed at the first submit. `rt_engine_completion_get` reports, in both modes, callbacks delivered and owed, the largest backlog, total, longest and last callback time, and the wait between a step finishing and its callback starting. A callback that throws has broken the contract: the engine latches the fault with what was thrown (it used to terminate the process). Why a mode and not a replacement: the source's own suite parks a callback to hold the worker (`not_ready_and_pinned_pages_busy`), and the source suites must pass unmodified; and detached is not free, since it costs a thread wake per step (L23). Which mode the server runs is a measured choice (the probe takes the mode as an argument), and the resolver counts the engine's threads from it (AI-T1).

**Fault tests (audit F11, built 2026-12-13).** `native/rt/rt_testing.h` exists only in a build with `-DRT_TESTING`. Each hook corrupts one piece of real bookkeeping (the pins of a queued plan's page; a queued ticket's entry in the ticket map) and the engine then meets the corruption on its normal path; no hook writes the fault itself. `test_fault.cpp` runs both sticky-fault paths end to end. This is the owner's answer to Q8: a test may inject a fault. It stays inside §0.4: nothing is faked and no canned answer is returned; the engine's real code runs against a real broken state.

**Hardware record.** `rt_substrate_describe` reports operating system, architecture, logical and performance cores, physical memory, page size, CPU name and which backends were compiled in. A field the platform does not report is zero with its known-bit clear. This is the read-only first step of the owner's goal of an engine that identifies what it is attached to, and it is the machine line every throughput number must carry. Both branches have been run: Linux in the cloud, macOS on the M1 (it read the chip, 4 performance cores, 8 GB and 16 KB pages correctly). The accelerator half is a second call, `rt_accel_describe` (additive, extension bit `RT_EXT_ACCEL`). On macOS it reports what Metal states about the default device: its name, whether its memory is shared with the CPU, the working set the system recommends, and the largest single buffer. It has three answers that stay distinct up to the operator: a device, no device (the platform was asked), and `RT_UNSUPPORTED` on every platform with no probe, because "not looked" is not "none". Both platforms have run it. The macOS file (`rt_accel_metal.mm`, Objective-C++) compiled and passed on the M1 on its first build (R-006): device "Apple M1", unified memory, recommended working set 5,726,633,984 B (two thirds of the 8 GB), largest single buffer 4,294,967,296 B (4 GiB). The Linux answer is tested in the cloud. It uses a compile-time deployment-target check instead of a run-time `@available`, because the run-time form needs a helper from the compiler's own library that a Rust link line does not carry. Device family and measured memory bandwidth are not in the record: bandwidth needs the Metal backend to measure with.

**Where this sits against the owner's goal (2026-12-12): a substrate-aware engine that selects its kernels for the hardware, adapts scheduling while it runs, attaches to every required architecture, and keeps the active-inference policy and a unified MTP and speculative loop whose two governors move independently each step.** In order, with what exists:

| Capability | State today | Next gate |
|---|---|---|
| Know the machine | CPU and memory record built, run on both platforms and carried into Rust (`om-engine-sys`). Accelerator record built for macOS (device name, unified-memory flag, recommended working set, largest buffer), carried into Rust and run on the M1 (R-006) | The rule that reads it (AI-M0, §3.4.4). Measured bandwidth waits for the Metal backend |
| Judge a step | Step timeline and totals built; oracle only | S1 on the Mac with the MLX executor |
| Select kernels per machine and per governor band | Selection mechanism built (§3.4.4): a registry of kernel sets, each usable only on a substrate class it holds a parity receipt for. One set is registered, the oracle; serving is hole `H-KERNEL-01`. Per-band variants not built. `FRONTIER.md` A-KERN and A-DET are the inputs | A throughput kernel set in this repository with its L1 and L2 receipts (Phase 7); row-invariant kernels (G-INF-4, L13) before per-band selection is trusted |
| Adapt policy while running | Not built. Static resolution at attach is built (§3.4.4 stage 1). Design for the running half in §3.4.1 S5: controllers read only costs written into receipts, so an adaptive run still replays | PR-SCHED-2, then PR-AI-1 |
| Attach to every architecture | The descriptor expresses attention, sliding attention, gated-delta (HGDN), Mamba2 and MoE as a feed-forward kind. Looped and hyperbolic layers cannot be described yet. Only the Qwen3.5/3.6 loader runs real weights (INHERITED) | One layer kind and one L1 oracle per family (§3.4 item 2) |
| Unified MTP and speculative loop, two governors | Not built. The oracle refuses drafts. Source design: engine M4 | PR-SPEC-1, after verify equals decode bitwise |
| Active-inference policy over the above | Not built. Shadow mode first (§5.0), G-REG-5 | Phase 4 |

**On beating vllm-metal and MLX now.** Nothing in this change is a speed claim. The candidates that could beat them (depth-2 step loop S2, packed batching, row-invariant and Metal kernels, S7) all need the Mac to be measured, and PR-SCHED-1 forbids building S2 before S1 is read. What this change adds is the instrument that makes those judgements possible, and its first run already found one cost nobody had listed (S7).

### 3.4.4 AtomaIntelligence: from the machine to the activation (`om-intel`)

**Status: FIRST SLICE BUILT 2026-12-12 and run on T-CPU and on T-M1 (R-006). Not independently reviewed (R15 pending). The A-ADAPT deepdive has run (2026-12-13, `FRONTIER.md` A-ADAPT). It is input to a decision that has not been made, so nothing here is a novelty claim.** The name is the owner's. This is new code written to the rules, not an intake: the source has no selection layer. Its drivers fix pool and scheduler values by hand in each example (INHERITED, `examples/rt_generate.rs`, `rt_moe_gates.rs`).

**What it is.** One pure function. Three typed inputs go in and one typed activation comes out.

| Input | Type | Comes from | State |
|---|---|---|---|
| The machine | `om_ir::substrate::Substrate`, and beside it `om_ir::substrate::Accelerator` | the native probes `rt_substrate_describe` and `rt_accel_describe`, through `om-engine-sys` | CPU and memory: built and run on both platforms. Accelerator: built for macOS and run on the M1 (R-006), printed and served, and read by no rule (AI-M0 below is designed). Off macOS the accelerator probe answers hole `H-ACCEL-01` |
| The model | `om_ir::model::ModelFacts`: per layer its mixer kind, feed-forward kind, K/V geometry, window, page sharing, recurrent state; vocabulary size; element type, absent when the checkpoint states none | model discovery reading a checkpoint once (`om-discover`, P2-13): `ModelDescription::facts()` | The type is built. The reader is rebuilt (2026-12-13, IR-A-ADAPT-01 stage I7, below) and reads the five real architectures to the same facts the resolver was tested on. It is proven at parity with its source on the cloud host (I8, R-007). It is not wired to the command (P2-16) and not run on a real checkpoint, so `H-DISCOVER-01` stays open |
| The operator | `om_intel::Operator`: purpose (verify or serve), longest context, device budget, working reserve, weight bytes, optional cap on running sequences | the command line | Built. Nothing is defaulted: a missing value is answered with the hole that would have supplied it |

The activation holds the kernel set bound to each layer kind, the thread plan, and every engine value: `page_tokens`, `page_count`, `host_page_count`, `snapshot_count`, `max_in_flight`, `max_running`, `max_seqs_per_step`, `token_budget`, `prefill_chunk`, `prefix_cache`. Each value carries the id of the rule that produced it and one of five labels saying where the rule's inputs came from: **probed** (read from this machine), **declared** (stated by the operator or the model description), **derived** (exact arithmetic over probed and declared values), **inherited** (carried from the source at `e2ef7dc524`, not re-measured), **designed** (a decision in this file with no measurement behind it).

**Three properties, each tested.** (1) Pure: no clock, no environment, no file; the same inputs give the same activation, so an activation can be replayed like a plan (G-AI-1). (2) Nothing guessed: there is no built-in default for a number that depends on the machine or the model. (3) No oracle in a serving seat: asked to serve with only the oracle registered, the answer is `H-KERNEL-01`.

**Two stages.** Stage 1 resolves once at attach from the three inputs, and is what is built. Stage 2 measures at attach (working memory at the largest step, step cost per governor band) and then adjusts while serving. It is hole `H-CALIB-01`. Its controllers follow §3.4.1 S5: they read only costs written into receipts, so an adaptive run still replays.

**The rules.** One row per `om_intel::RuleId`; gate G-AI-2 keeps code and table equal.

| Rule | Statement | Label of the value |
|---|---|---|
| AI-S1 | The substrate class is the operating system and CPU architecture the probe read. Kernel certification is keyed by it. | probed |
| AI-A1 | The attention style is the set of mixers the layers use (global attention, sliding attention, gated-delta, Mamba2) and whether any feed-forward is a sparse MoE. | derived |
| AI-K1 | A kernel set is eligible when its backend is compiled in, it accepts every layer kind and feed-forward kind in the model, and it holds a parity receipt (§9) for this substrate class. | derived |
| AI-K2 | Verifying may use the oracle. Serving needs a throughput-class set. With none eligible the answer is `H-KERNEL-01`, never the oracle. | derived |
| AI-K3 | K/V pages and state are stored in the chosen set's element type. A difference from the model's own type is stated in the plan as a note, and so is a model that states no type, since the comparison could not be made. | derived |
| AI-T1 | Edge worker threads = logical cores − engine threads − 1 planner thread (§3.4.1 S3), at least 1. Engine threads are 1 in completion mode inline (the default) and 2 in detached (§3.4.3). No rule selects detached: read in both modes on the M1 (R-018), detached is equal or slightly worse with a callback that only signals, so inline stays until a callback is measured to be slow. | designed |
| AI-M1 | Page bytes = `page_tokens` × Σ over page-owning attention layers of 2 × `kv_heads` × `head_dim` × element bytes. A layer that reads another layer's pages adds nothing. | derived |
| AI-M2 | Snapshot bytes = Σ recurrent-state elements × element bytes. | derived |
| AI-M3 | Usable bytes = device budget − weights (serving only) − working reserve. A model whose fixed costs reach the budget is refused. | derived |
| AI-M4 | One running sequence costs ⌈context / `page_tokens`⌉ pages plus two snapshots when the model has recurrent layers. `max_running` is how many fit, or the operator's lower number. A higher number is refused with the number that fits. | derived, or declared |
| AI-P1 | `page_tokens` = 16, the source's addressing contract (Q9). | inherited |
| AI-P2 | `page_count` = every usable byte not held by snapshots, in whole pages. Pages beyond the running sequences' need are the prefix cache. | derived |
| AI-P3 | `snapshot_count` = 0 with no recurrent layer, else 2 per running sequence: the plan validator forbids a step's output snapshot from aliasing any input (`rt_plan_validator.cpp`). | derived |
| AI-P4 | `max_in_flight` = 1: the driver keeps one plan in flight until PR-SCHED-1 is decided. | designed |
| AI-P5 | `host_page_count` = 0: the spill tier is not in this repository (Phase 3). | designed |
| AI-Q1 | `max_seqs_per_step` = min(`max_running`, 256), the plan limit. | derived |
| AI-Q2 | `token_budget` = `prefill_chunk` = 512, the values of the source's real-model drivers. | inherited |
| AI-Q3 | `prefix_cache` = on, as in the source's real-model drivers. | inherited |
| AI-V1 | Logits buffer = `max_seqs_per_step` × vocabulary size × 4 bytes (float32 logits per sequence in the ABI). The working reserve may not be smaller. | derived |

**One designed rule, not in the table because it is not in code: AI-M0, the device budget.** When the chosen kernel set runs on the accelerator, the device budget is the working set the platform recommends for that device (label probed), and the operator may state a lower number. When the kernel set runs on the CPU, as the oracle does, the budget stays the operator's statement: Metal's working set says nothing about what a CPU process may take. It is not built for two reasons. No registered kernel set runs on the device, so the rule would have no case. And it settles Q10 (§13), which is the owner's ruling. Until then a missing device budget answers `H-ACCEL-01`. The M1 run gave the rule its first real inputs and a second clause (L20): Metal recommends 5,726,633,984 B on that machine but allocates no single buffer above 4,294,967,296 B, so a pool sized from the budget cannot be assumed to be one buffer. AI-M0 therefore also says: no pool buffer may exceed the device's largest buffer; a pool that would is split across buffers by the kernel set that owns it, or the plan is refused with both numbers.

**What "optimal" means here.** The derived rows are exact for the layout the engine has: they are the largest pool the stated budget can hold, not an estimate. The inherited and designed rows (AI-T1, AI-P1, AI-P4, AI-Q2, AI-Q3) are starting values that nobody has measured on this system. No value is claimed to give the best throughput. PR-AI-1 (§6) is the test: the resolved activation against the best hand-tuned configuration from a grid search on the same machine and model.

**Kernel sets.** The registry (`om_intel::REGISTRY`) lists only kernels that are in this repository and hold a parity receipt. Today that is one row.

| Kernel set | Class | Backend | Layer kinds | Stores | Certified on |
|---|---|---|---|---|---|
| `reference-oracle` (`native/rt/rt_reference_executor.cpp`) | oracle | reference | global attention, sliding attention, gated-delta, Mamba2, feed-forward only; dense and MoE feed-forward | float32 | linux/x86_64 (R-001), macos/arm64 (R-003) |

A machine class with no receipt gets no kernel: Linux on arm64 is refused today because the parity script has never run there. The MLX and Metal kernels of the source are not rows, because they are not in this repository (Phase 7 intake). When they arrive, each enters as a throughput-class set with its own receipts, and per-layer-kind binding (one set per layer kind, which the plan already records) is how a machine gets Metal attention with a different recurrence kernel.

**Tokenizer and attention style, as the owner asked.** The attention style decides the memory shape of a sequence: which layers own pages, which read another layer's pages, which hold state instead, and whether a snapshot is needed to resume. That is rules AI-A1, AI-M1, AI-M2, AI-M4 and AI-P3, and the two notes below. Of the tokenizer, only the vocabulary size is used so far (AI-V1). Three further tokenizer rules are **DESIGNED**, and wait on the tokenizer itself (`H-TOKENIZER-01`): the chat template fixes where the shared system and tool prefix ends, so the reusable prefix is ⌊prefix tokens / `page_tokens`⌋ pages; the stop and control tokens become the engine's stop set; and a speculative drafter is eligible only if its tokenizer file hashes to the target's.

**What the rules already found.** Typed notes travel with the activation. A note never changes a value; it names a cost the plan is carrying.

1. *The source's capacity figure is one sequence high at 32k.* Its envelope (budget 16,535,624,089 B, 20,480 B per token, one state per sequence) gives 23, 6 and 3 sequences at 32k, 128k and 262k. The same arithmetic here reproduces those three numbers exactly. But a stepping sequence holds two snapshots, because the validator forbids the output from aliasing an input, and with two the count at 32k is 22 (L18).
2. *Sliding layers keep K/V they never read again.* One page holds every attention layer's slot, so a sliding layer keeps K/V for every token. For Gemma 4 E4B (20 page-owning sliding layers, window 512) at a 32k context, 70.3% of a sequence's K/V lies more than a window behind its head. Storing sliding layers in their own window-sized pool would return that memory to the prefix cache. It changes the page layout and so the ABI. It is a challenger candidate, not built (L19).
3. *Verifying costs twice the model's own K/V.* Without the MLX backend the pools store float32, so a bf16 model's pages are twice as large under the oracle. The plan says so (`StorageDiffers`); it is a property of the oracle, not a defect.
4. *A recurrent model has no restore points yet.* With only the two snapshots a step needs, a cached prefix can be resumed only by the sequence that holds its state. How many spare snapshots to trade against pages is the K/V-to-state split, an arm of PR-AI-1.

**At the process edge.** `om-server intel` identifies the machine and prints the record, the substrate class, the accelerator answer, each kernel set and whether it is usable here, the thread plan, the hole behind everything not yet resolved, and the rule table. `om-server` itself identifies the machine at start and refuses to run on one it cannot identify; `--edge-threads auto` (the default) applies AI-T1 to the edge runtime, and a number overrides it. `GET /v1/engine` returns the machine record, the accelerator answer (`probed` false with the reason where no probe exists) and the kernel sets. A missing accelerator probe is reported and does not stop the edge, since nothing runs on the device yet. The engine values (pages, snapshots, running sequences) are resolved and tested but not applied to anything yet, because no engine is linked (`H-ENGINE-01`).

**A model directory (P2-16, built 2026-12-13).** `om-server intel --model DIR [--purpose verify|serve] [--context TOKENS] [--device-budget BYTES] [--working-reserve BYTES] [--max-running N]` reads the checkpoint through `om-discover` (the configuration and the safetensors headers; no weights are loaded) and prints four parts: the model as read (type, listed or unlisted family, layer counts by mixer and feed-forward kind, recurrent state size, element type or "not stated"), the weight files (per file and per stored type, with the manifest fingerprint marked as not a hash of the weights), the weights descriptor for the engine's loader or the reason it cannot be formed, and the activation resolved on this machine with every value's rule. No flag has a default. Without a purpose and a context the activation is not resolved and the report says which to state; a missing byte figure answers the hole that would have supplied it (`H-ACCEL-01` for the device budget, `H-CALIB-01` for the working reserve) and names the flag that states it; serving passes the tensor bytes of the weight files as the weights size, and a directory with no weight file passes none (`H-DISCOVER-01`). A serving plan still ends at `H-KERNEL-01` on every machine, since the only kernel set is the oracle. A directory that is not a checkpoint is an error naming the file, exit 1. Run on the cloud host against the real Qwen3.6 configuration with no weight file: a verify plan at 8,192 tokens with a 5 GiB budget and 512 MiB reserve resolves to 10 running sequences, 5,362 pages and 20 snapshots. It read a real checkpoint with its weight files on the M1 the same day (R-008).

**Baseline model on T-M1 (owner decision 2026-12-13).** The owner asked for the smallest model with published benchmarks on named servers, to judge against. Chosen: Qwen3.5-0.8B, as `mlx-community/Qwen3.5-0.8B-8bit` (the build the published runs name by size) and `-4bit`. Its configuration states family `qwen3_5`, 24 layers (18 gated-delta, 6 full attention), dense feed-forward, hidden size 1024, affine quantization in groups of 64. It exercises the gated-delta and full-attention kinds with a dense feed-forward path, which the Qwen3.6 MoE target does not. Published reference, **EXTERNAL** and never a result of this system: community-submitted oMLX runs on an Apple M1 with 8 GB (oMLX 0.2.6 and 0.2.7, March 2026, 8-bit) report about 62 tokens/s generation and about 840 tokens/s prompt processing at 1k context with 1.8 GB peak memory, falling to about 48 and 746 at 16k with 2.4 GB. Caveats: the pages do not state the exact repository, the prompt or the output length; one 8k run reports 7.2 tokens/s and 4.0 GB without explanation; no published figure was found for this model on mlx-lm, vllm-metal or llama.cpp on an 8 GB machine. So the baselines this system is judged against are measured on the owner's M1 under one stated protocol (same checkpoint, prompt, output length, sampling and context) on each server before any number of ours is compared; the published figures are a plausibility check on those measurements, not the bar.

**Verified.** `cargo test --workspace`: 122 tests on linux/x86_64 (2026-12-13, with the thread-count test of the completion mode; that count is not yet run on the M1). Before it: 121 tests on macOS arm64 and on linux/x86_64 (2026-12-13, after the weights-digest review fixes). The earlier count was 118 on linux/x86_64 the same day, of which 110 had also run on the M1 (R-008). The probe returns the device answer. The accelerator tests cover all three answers: no probe (the cloud host), no device, and the device record the M1 measured. The resolver's tests use the two hardware records this repository has measured (the M1 of R-003 and the cloud host of R-001) and five architectures the source reads from real checkpoint configs (INHERITED, `src/rt/testdata/` at `e2ef7dc524`): Qwen3.6-35B-A3B (gated-delta hybrid, MoE), Nemotron-H 30B (Mamba2 hybrid, MoE), Gemma 4 E4B and Muse Glimmer (sliding and global attention), QwQ-32B (dense). Among them: the M1 record refuses the 18.63 GiB checkpoint with its numbers; a verify plan for Qwen3.6 on the M1 resolves to 5 running sequences, 10,463 pages and 10 snapshots from an 8 GiB budget with 1 GiB reserved; every refusal text is asserted in full. Two machine records in the tests are not measured and are marked as such where they are built.

**Reading the model (rebuilt 2026-12-13, intake IR-A-ADAPT-01 stages I7 and I8).** `crates/om-discover` is the one crate where a model's JSON enters the system. `discover(dir)` reads `config.json` and the header of every `*.safetensors` file and returns the typed `om_ir::model::ModelDescription`, a note saying whether the model's family is in the table of reference-code facts, the manifest fingerprint, and each weight file's tensors, from which the bytes of tensor data and the totals per element type are computed. Four things differ from the source by decision, each an audit finding. *Strict types:* a key is absent only when it is missing or null, and a value of the wrong type is refused with the field and the value; the source read it as absent and took a default (D1 to D7). *Nothing invented:* a model with no rotary evidence is refused instead of given a position scheme (D9); the element type is absent when the configuration states none, where the source wrote F32 (D5); expert and gated-delta geometry stated in part is refused, where the source wrote zero (D10). *Origins carried:* every value the configuration did not state is marked as the reference implementation's, on the description and on the weights descriptor, and a family that is not in the table is accepted and marked unlisted. *Files checked:* a safetensors header must be an object within the format's length limit, with no name twice and with tensor ranges that cover the data exactly (D12, LIT-A-ADAPT-02); a weight file behind a symbolic link is counted, where the source skipped it and so gave a Hugging Face cache snapshot the fingerprint of an empty directory (D24). The fingerprint is the source's formula and is **not a hash of the weights** (D13): it does not change when weight bytes change in place. Whether identity should be stronger is an owner question, not decided here. In `om-engine-sys`, the Rust mirror of the model and weights descriptors is now compared with the C++ compiler's own layout of `rt_abi.h` field by field (`abi::verify_layout`, 71 offsets and 6 sizes), where the source pinned sizes only, and `RawModel::new` takes the K/V element type from the caller because the description may hold none (AI-K3). Tests: 54 in `om-discover` on the six real configurations from the source's test data and on small weight files written by the format's rules, every refusal text asserted in full up to the operating system's own error text; one of them checks that discovery reads exactly the facts the resolver's tests were typed from by hand, for all five architectures. Parity with the source (R-007): on 55 inputs run through both, 33 answers are identical field for field and bit for bit, including all five real architectures apart from Muse Glimmer's unstated element type, and every input of the source's own tests; the other 22 differ exactly where the audit said the source was wrong. **Not shown yet:** any real checkpoint through this side-by-side. The same run on the M1 is R-016. **Weights identity (2026-12-13).** `Checkpoint::weights_digest` is one SHA-256 under the scheme `om-weights-digest-v1`: a tag, the tensor count, then every tensor of all weight files in name order with its name, element type, shape, byte length and data. It is the same for any split of the same weights into files, refuses when there is no tensor to identify, refuses a weight file whose header is no longer the one discovery read, and is computed only when `--hash-weights` asks, since it reads every byte. It answers audit finding D13 for the store of §3.4.5; nothing keys on it yet. The model report also prints a section of what the checkpoint did not state and the reference supplied (the D16 defaults and the rotary parameters of reference-default origin).

**Not built, stated plainly.** The device-budget rule that would read the accelerator record (AI-M0, `H-ACCEL-01`). Any throughput kernel (`H-KERNEL-01`). Calibration and online adjustment (`H-CALIB-01`). Looped and hyperbolic layer kinds, which `ModelFacts` cannot express because the ABI cannot. A receipt for the activation itself (its digest stamped into step receipts, G-AI-5).

### 3.4.5 The kernel network and the running activation (design draft, nothing built)

**Status: DESIGN DRAFT 2026-12-13, from the owner's brief of that day. No code, no measurement of ours, no claim. It states requirements, the reasoning behind them, and what has to be measured before any of it is built. The kernels it speaks of are the MLX and Metal half of the source engine (`rt_mlx_model_executor.cpp`, `rt_paged_sdpa.cpp`, `rt_qmv_rows.cpp`, `rt_metal4_tensorops.mm` at `e2ef7dc524`), which has not been through intake.**

**The owner's brief.** Identify the requirements of the kernel network. AtomaIntelligence should route kernels and optimise throughput during inference, not only once at attach. Move dequantization out of the hot loop. Use the matrix kernels in speculative decode, not only in prefill. Produce fewer bytes per token, possibly through the regulator's recall and reuse and how it shapes the forward pass. Remove the lazy graph builds: the engine holds persistent, continuously updated graphs, the model core becoming a persistent HyperCore, and later the shared mind store the same way.

**The unit: bytes per token.** Defined here as the bytes of memory one generated token makes the machine read: weights, K/V pages and recurrent state. It is the right unit on this hardware. From the baseline (R-009) and the checkpoint sizes (R-008), DERIVED: mlx-lm generates 58.4 tok/s from at most 1.001 GB of 8-bit weights and 100.7 tok/s from at most 0.625 GB of 4-bit weights, which is at most 58 and 63 GB of weights read per second (an upper bound: the files include the vision tower, which text decode does not read). The two figures being nearly equal while the weight bytes differ by 1.6 times says single-stream decode on the M1 is limited by how fast weights can be read, not by arithmetic. Two consequences. A faster kernel for the same one-row pass has little room: the room is whatever separates about 60 GB/s from this machine's real memory bandwidth, which is measured in R-014 (experiment K-E1) as the four printed STREAM Best Rate MB/s figures. Those rates are the bandwidth. They do not replace the at-most-58 and at-most-63 weight-read figures in the previous sentence, which remain an upper bound. And tokens per second is, to first order, bandwidth divided by bytes per token, so the brief's "fewer bytes per token" is the main lever and not one lever among several.

**Four ways to lower bytes per token, in order of how sure they are.**

1. *More rows per pass over the weights.* A pass that carries M rows (M sequences in a batch, or the L drafted tokens of one verify step, or MTP lanes) reads the weights once for M tokens' worth of work. This is where the matrix kernels belong in speculative decode: a verify of L rows is an L-row matmul, and if `a` of them are accepted the cost is one weight pass for `a` tokens, so bytes per token falls by `a`. The source already has the piece that makes this lossless, unwired: `qmv_rows` loads each block of quantized weights once and reuses it for every row of a tile while keeping each row's reduction order equal to the one-row order, which is the owner's R3 decision (verify bitwise equal to decode, rows up to 32). Requirement K-R2 below.
2. *Not recomputing what is already held.* A reused K/V page or recurrent snapshot costs zero weight bytes for the tokens it covers. This is the regulator's recall and reuse, and it is the precise sense in which the regulator lowers bytes per token: it cannot make one row's forward pass read fewer weight bytes without changing the answer, but it decides what is recalled instead of recomputed, and it supplies the drafts whose acceptance length `a` sets item 1. Both are lossless (reuse is authorised by exact-prefix hash, not by nearness; source rule R2).
3. *Reading only what the step needs.* Sparse MoE already reads only the chosen experts. One derived fact worth acting on: with tied embeddings the output head reads the whole 248,320 by 1,024 table every token, about a quarter of this model's weight bytes. Under item 1 that read is shared by the rows of a pass.
4. *Skipping work under the regulator* (layers, experts, the head for low-surprise tokens). This changes the output, so it is not a throughput feature; it is a regulated, declared, measured trade and belongs to PR-REG-2 with its own loss bound. Kept apart from 1 to 3 on purpose (Q12).

**Dequantization out of the hot loop: what it can and cannot mean.** It cannot mean expanding the weights to 16-bit once and keeping them: that multiplies bytes per token by 2 to 4 and, by the reasoning above, would cut single-stream speed by about that much on an 8 GB machine. Three forms that do fit: (a) *factor it out of the inner product.* Affine quantization stores `w = scale * q + bias` per group of 64, so `x . w = scale * (x . q) + bias * sum(x)` over the group. The per-group `sum(x)` is computed once per input row and shared by every output row; the scale is applied once per group and output instead of once per weight. Whether MLX's `quantized_matmul` already does this is to be read in the audit, not assumed. (b) *Share it across rows*: unpack a block of weight words once per tile and use it for all M rows, which is what `qmv_rows` does. (c) *Let the hardware take the scale*: the source carries a Metal 4.1 block-scaled int4 `matmul2d` benchmark (int4 with a scale plane), where no dequantized copy exists at all. For prefill, where M is in the hundreds, a tile may also be dequantized once into a small resident scratch and fed to a dense matrix kernel, as long as the scratch stays cache-sized.

**Requirements of the kernel network.** A kernel network is the set of kernel variants registered for a machine plus the rule that picks one per operation per step.

| | Requirement | Source of it |
|---|---|---|
| K-R1 | Each variant is a registry entry stating: operation, layer kinds, weight format (bits, group, mode), element types, row band, context band, backend and the device capability it needs, whether it is row-invariant, its parity receipt against the oracle, and its measured cost on this machine class (bytes read and time per row) | §3.4.4 registry rule, extended |
| K-R2 | Every band that serves decode or verify (rows up to 32) uses one row-invariant family: row r of an M-row call equals that row alone, bitwise. Prefill bands may use throughput kernels and need not equal decode | Source R3 and T-K3 |
| K-R3 | The choice is a pure function of (band, request), never of a transient shape or the wall clock, and its id is written into the step receipt | Source T-K1, T-K2; S5 here |
| K-R4 | Every variant of every band in use is built and warm before serving. Zero compiles and zero graph builds in a 1,000-step replay, by counter | Source T-K4; §3.4 "removing lazy MLX" |
| K-R5 | Buffers are resident and owned by the engine. A step binds inputs and runs a program that already exists | the brief |
| K-R6 | A band with no registered variant is a refusal that names the hole. No silent drop to a generic kernel; the generic MLX path is a separate, named kernel set that is chosen, never fallen into | project rule (fail loud) |
| K-R7 | Coverage is stated per model: mixers (full, sliding, gated-delta, Mamba2), feed-forward (dense, MoE gather), embedding, norms, output head, per quantization format. `intel --model` prints which operations of a model have a variant and which do not | §3.4 item 2 |
| K-R8 | Each kernel reports bytes read and time into the step timeline, so bytes per token is measured per step, not estimated | the brief; §3.4.3 timeline |

**The running activation (stage 2 of §3.4.4).** Attach-time resolution stays as it is. What changes while serving is which *band* each operation is in. The things that move during inference: rows this step (running sequences plus verify rows plus lanes), the context band of each sequence, memory headroom, thermal state, and the measured cost of recent steps. The things the router sets: the kernel variant per operation, rows per pass over the weights, prefill chunk, draft maximum and MTP lanes (the two governors of the source plan). Rules: it moves in discrete steps with a hysteresis band and a cool-down, so it cannot oscillate; it reads costs only from receipts (S5), so a run replays bit for bit; it switches between programs that are already warm (K-R4), so a switch costs a pointer swap and never a build; and each switch is itself a receipt. It runs beside the step loop and never inside a step.

**Persistent graphs in place of lazy builds.** What the source does today: each step rebuilds an MLX lazy graph in C++ and evaluates it (seven `mx::eval` sites and eight small `mx::compile`d subgraphs in `rt_mlx_model_executor.cpp`). What is asked for: a *step program* per (model, band), built once, holding its weights, scratch and K/V bindings as resident buffers, which a step only binds and runs. Two ways to get there, to be decided by measurement and not here. (A) Keep MLX and compile the whole layer stack per band with state passed in and out; smallest change, but buffers stay MLX's and paged K/V gathers have shapes that move. (B) Own the Metal side: persistent pipeline states and resident buffers, with each step encoding a fixed command list. The source's "resident decode session" in `rt_metal4_tensorops` already does this for attention alone (dependent calls encoded in one command buffer). The likely path is B for decode and verify, where the per-step overhead is a large share of a short step, with MLX kept as a named kernel set for prefill. What must be measured first: how much of a decode step is graph build and dispatch as against kernel time (the S1 timeline on the Mac with the MLX executor attached). PR-SCHED-1 already forbids building before that reading, and the same holds here.

**From CoreLM to a persistent HyperCore.** The model core stops being something built for a request and becomes a long-lived object: step programs, resident weights, page pool and snapshot store, alive across requests, updated continuously by the router (bands) and by reuse (pages kept, snapshots promoted), and restorable after a restart by hydration. The source plan's rules carry over unchanged: the resident layer is the authority for the current step; the persistent store is written behind and never called on the per-token path (zero store calls per step, by counter); coordinates name a page and hashes authorise it; K/V and state are valid for one (weights digest, tokenizer digest, layer geometry, element type) and refused for any other. That last rule turns the open identity question (audit D13) into a blocker for this work: the manifest fingerprint is not a hash of the weights, so it cannot be the key a persistent store trusts. The shared mind store follows the same shape later (Pillar B), with the typed relational DAG as the structure that says what may be reused.

**The source's Metal 4.1 int4 K/V attention kernel: why it measured slower (read audit 2026-12-13, `evidence/intake/metal4-splitkv/AUDIT.txt`).** The owner confirmed Q11's reading and asked for this audit: the kernel lost to bf16 SDPA at 8k and 32k on the source's M5 Pro (889 against 428 µs at 32k, INHERITED) and won by 5% at 128k. Read, not run. Four things, the first DERIVED from the source's own admitted numbers and the rest READ in the code. (1) The tile is 16 rows and a decode step gives each K/V head 8, so half of every matrix product is padding; per multiply-accumulate the kernel runs at the same rate as MLX's SDPA at 32k (0.61 against 0.63 G per ms), and it is 2.06 times slower because it does 2.0 times the work. (2) Each 64-key block is its own split and writes a float32 partial for 16 rows by 256 columns: one byte written per byte of K/V read, so the 3.76 times saving in K/V bytes is about 1.6 times in real traffic, and the source's 0.26x bound is not the bound of this design. (3) The second stage recomputes two exponentials per split for each of 256 columns when they depend on the row and split only (4.2 M where 16 k are distinct at 32k), in a dependent chain as long as the split count. (4) Neither arm is bandwidth bound below about 128k on that machine, so int4 K/V buys capacity there and speed only where bf16 K/V saturates memory, which on the M1 should be far earlier (HYPOTHESIS, unmeasured, and it needs the Metal 4 probe run on the M1 first). What follows for this plan: a 16-row tile is exactly two decode rows of a group-of-8 head, so a two-row verify fills it with no padding, which is the matrix kernel in speculative decode of item 1 above; the kernel's rescue order is per-stage timing, fill the tile, accumulate across blocks inside a split, two-pass reduce; and the honest target at 32k on a bandwidth-rich machine is parity in time with a 3.76 times smaller K/V, not a speed win. Quantize-on-write and the accuracy gate remain unmeasured costs. Nothing here is built or claimed.

**Before anything is built (each becomes a preregistration when its inputs exist).** K-E1: this machine's memory bandwidth, measured, and the baseline's bytes per second against it, to size the room a one-row kernel has. K-E2: MLX `quantized_matmul` read for whether it already factors the scale (form a). K-E3: step time split into build, dispatch and kernel on the MLX executor (S1 on the Mac). K-E4: `qmv_rows` taken through intake and measured for rows 1 to 32 against L sequential one-row calls: bitwise equality, then bytes read and time per accepted token at measured acceptance rates. K-E5: one persistent step program for one layer kind against the lazy build, same kernel, same bits. K-E6: the Metal 4 probe on the M1, then the int4 K/V kernel with per-stage timing there, to test whether it wins where bf16 K/V is bandwidth bound. The order of intake this implies: the MLX model executor and `qmv_rows` first (they close `H-KERNEL-01` for dense and MoE models), then paged SDPA, then the Metal 4 tensor ops.

### 3.4.6 The boundary transducer: text in, typed spans of ids out (items 1, 2, 4 and 6 built 2026-12-13; template and spans not built)

**Owner's direction (2026-12-13).** "Think about the tokenizer and no JSON in the model boundary. It's gotta be either symplectic or typed (or a combination of) IR. What I came up with before was a boundary semantic transducer." This section is that design. It replaces the plan of P2-23, which wrapped a third-party tokenizer and handed bare ids to the server.

**Where the idea already exists (READ, all three sources are read-only).**

- `atoma-rust-runtime`, `immune_system/implementation/src/continuous_active_mind.rs:93`, `BoundaryLexicalTransducer`: bytes to carrier ids by greedy longest match over a byte-seeded vocabulary, then a fold of known spans into macro-ops; the reverse on the way out.
- `MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack`, `hypermind-nested-kv/TokenlessInference.md`: the owner's own audit of that transducer, seven failures F-1 to F-7 and a staged repair, `hypermind-nested-kv/src/boundary_lexical_transducer.rs`, the rebuild that starts it (checked expansion, strict UTF-8, a `DropReceipt` per call), and `MasterDesignDocument/C06-Frontier-Push/PerfectBoundarySymplecticLexicalTransducer.md` (2026-10-29), which fixes its requirement: zero silent drops, every carrier id accounted for, strict UTF-8 with a receipt on failure, no rejection by script or language.
- `Rust-TS-Tokio-Inference-Engine`, `docs/RT_CONTEXT_TRIE_DESIGN.md` L1: "a node is a maximal typed span, produced at the model boundary by the semantic lexical transducer (never inside the engine)", with a closed set of ten kinds and a node identity chained over kind and tokens.

**What the owner's audit already settled (INHERITED from `TokenlessInference.md`; verified there by reading, measured nowhere).** No silent drop: an id with no decoding is an error that names it (F-1). No lossy UTF-8: invalid bytes are counted and refused, never replaced (F-3). Decode of encode is the identity, and encode of decode is not, because folding is not injective (F-4); so a round trip has to be stated in one direction and tested in both. No English-only coherence gate on the output path (F-5). Structured output is chosen from a grammar while generating, not validated afterwards (F-7). Meters come before rewrites.

**The constraint the earlier transducer did not face.** Its vocabulary was its own (bytes plus learned folds). A pretrained checkpoint was trained on the ids its own tokenizer produces: for Qwen3.5-0.8B (READ from its `tokenizer.json` on the M1, 2026-12-13) that is an NFC normalizer, then a split rule that is one regular expression with Unicode classes and a look-ahead (`\s+(?!\S)`), then byte-pair merges (248,044 vocabulary entries, 247,587 merges), with 33 added tokens. The 8-bit and 4-bit folders hold byte-identical `tokenizer.json` and `chat_template.jinja`. Greedy longest match gives different ids for the same text, and different ids are a different prompt. So for any checkpoint we did not train, the transducer must reproduce the checkpoint's own ids exactly. That is a parity floor of the same kind as every other intake, and the Hugging Face `tokenizers` crate is the reference side of it (`sandbox/tokenizer/reference/`, the P2-23 submission moved there). The reference was checked on the M1 on 2026-12-13 with a program outside the repository: on Qwen3.5-0.8B it gives 1,093, 4,028, 8,064, 16,242 and 35,020 ids for the five PR-BASE-1 prompts, the counts mlx-lm reported, and decoding returns each prompt's exact text. That is an observation, not yet a committed test; P2-30 commits it.

**The design.**

1. *The edge reads, once.* `om-discover` already is the one place a model's JSON enters. It also reads `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` and produces two typed values in `om-ir`. Nothing past it sees those files.
2. *`Vocabulary` (typed IR): the description, not what runs.* Pieces as byte strings indexed by id; the merge table as pairs of ids in rank order; the normalizer and the pre-tokenizer each as a closed enum of the steps this build implements, in order; the added tokens with their flags (special, single-word, strip sides, normalized); the ids of BOS, EOS and padding where stated. A step, model type or flag the enum does not have is a refusal that names it. No string-typed op, no regular expression carried as text into the boundary: a pre-tokenizer pattern is either one of the listed ones or refused. It is the input of the compile step of item 4 and is not consulted while transducing.
3. *`Template` (typed IR).* A chat template is a program in a string. Inside the boundary it is a typed sequence per message role: literal ids, the slot for the content, and the kind of span each part opens. How the edge gets from the Jinja text to that sequence is open (Q15).
4. *One transducer, compiled per model (owner, 2026-12-13: "we just need one implementation of it; when AtomaIntelligence identifies the tokenizer it should compile the transducer per model family or model variant, not just hold a series of tables for lookup").* `om-transduce` is inside the boundary, pure, with no `serde_json`. It has one run loop and one program format. At attach, AtomaIntelligence identifies the tokenizer from the `Vocabulary` (new rules AI-X1 to AI-X3 beside the kernel rules: AI-X1 the tokenizer class and every step it uses, each of which the compiler either supports or answers with `H-TOKENIZER-01` naming it; AI-X2 the program's identity, a digest over the vocabulary digest and the compiler version; AI-X3 the span layout taken from the `Template`). It then compiles a `TransducerProgram`, keyed by the vocabulary's digest and not by a family name, so that models sharing a tokenizer share one program and a variant with a different one gets its own with nobody keeping a list: every decision that depends on the model is taken once, at compile time, and none is left for the hot path. Compiled means, concretely: the added and special tokens as one byte automaton; the pre-tokenizer's split rule as a byte-class automaton, not a regular expression interpreted at run time (a rule with look-ahead, as Qwen3.5's has, needs a stated construction, one state of look-ahead for that pattern, and any rule the compiler cannot construct is refused by name); the normalizer folded into the same pass where it is a per-byte or per-codepoint map; the merge procedure as flat arrays indexed by id pair, with no hash map and no string comparison; the template's literal ids and span boundaries already resolved to ids. The run loop executes that program and has no branch on family, tokenizer class or option. Ingress: UTF-8 bytes in, `Transduced { ids, spans, receipt }` out. Egress: ids in, bytes out, incrementally, holding back an incomplete UTF-8 sequence until it completes. The program is built once and kept, as the step programs of §3.4.5 are: it belongs to the persistent core, is keyed by its digest, and a second attach of the same model reuses it. There is no second implementation for models of our own: a byte-carrier vocabulary with learned folds compiles to the same program format.
5. *Typed spans.* Every id belongs to exactly one span `{ kind, start, end }`. The kinds are the closed set of the context-trie design: `system`, `tool_schema`, `document`, `user_turn`, `assistant_turn`, `tool_call`, `tool_result`, `code`, `media_ref`, `span`. Raw text is one `span`. The spans are what the scheduler, the prefix store and the regulator read: a span's identity is the source's chain `SHA-256(parent, "rt-node-v1", kind, salt, tokens)`, so the same text under another kind or parent is another node. This is the join between the tokenizer and the typed DAG of Pillar B.
6. *Receipts.* Each call returns counts, never a silent change: bytes in, ids out, special tokens added and where, ids with no bytes (egress), bytes held back. Invalid UTF-8 in, or an id outside the vocabulary out, is a refusal naming the offset or the id.

**"Symplectic", as this section reads it (the reading is ours, taken from the fixed requirement of the owner's 2026-10-29 document; Q13 asks).** The transform keeps what it is given: on its stated domain it is invertible, and anything it cannot carry is refused or receipted, never dropped. Concretely two laws, each a gate: `decode(encode(b)) = N(b)` for every valid UTF-8 input `b` when no special token is added, where `N` is the checkpoint's own normalizer, with a receipt that says whether `N` changed the input and at how many places; and `encode(decode(i)) = i` for every id sequence `i` that `encode` can produce. Byte-exact return for every input would be a false claim for Qwen3.5: its NFC step rewrites text that is not already in that form, so the loss is named, not denied. The second law is exactly what F-4 says fails once spans are folded; here the fold is the span layer, which sits beside the ids instead of rewriting them, so the ids stay invertible. The geometric half of the owner's earlier design (a span carrying its coordinate, phase and contract, Stage D of `TokenlessInference.md`) belongs to Pillar B and is not designed here.

**Gates (to be added to §5 when the first packet starts).** G-TX-1: on each certified checkpoint, ids equal the reference's on a fixed corpus that includes the PR-BASE-1 prompts (1,093 and 4,028 tokens on Qwen3.5-0.8B) and text in at least Latin, CJK, Arabic, Devanagari, emoji and mixed code. G-TX-2: both round-trip laws on the same corpus. G-TX-3: `om-transduce` has no dependency on `serde_json`, on `tokenizers`, or on a regular-expression engine (G-BND-1 extended). G-TX-4: every refusal names the offset, id or step. G-TX-5: span identities are stable across runs and differ when the kind differs. The criterion file for G-TX-1 is written before the first run (as for discovery, `evidence/intake/tokenizer/parity/`). G-TX-6: compiling the same `Vocabulary` twice gives byte-identical programs with the same digest, and `om-transduce` contains no code path selected by a family or model name (checked by reading the dispatch: one loop). It is called one implementation only once a second tokenizer class has compiled through the same loop; Qwen3.5 alone shows the byte-pair case. Speed is not claimed: a preregistration (bytes per second in, ids per second out, against the reference on the PR-BASE-1 prompts on the M1) is written before the first timing.

**Not in this section.** Tokenless carriers for models of our own (the byte vocabulary and learned folds of the original transducer) compile to the same program format from a different `Vocabulary`; they wait on a model that uses them. Grammar-constrained output (F-7) is a sampler concern and waits on a kernel set that produces logits we serve.


### 3.5 Pillar B: memory and graphs

The SemDAG paper is the reference. The implementation is a **recurrent, context-relational, typed IR DAG** that is both the structure and the policy for storing K/V for reuse.

- Nodes are typed context spans (system, tool schema, document, turn kinds, tool result, atom).
- Only DAG paths authorize byte reuse. No reuse across near-but-different prefixes.
- Edges are relational (tool relations, shared prefixes, conversation tails are the highest-leverage reuse).
- Value of a block: V = P(reuse | typed edges, utility signals) × C(recompute). Eviction is a knapsack under a hard ceiling, leaf-first, recency only as a tie-break.
- Geometry is an **addressing hypothesis**, not an assumption: radius encodes reuse probability (most reusable at the origin), maintained by block shuffling. It ships only if PR-MEM-2 passes.
- The same DAG is what the active-inference forward-pass policy reads (beliefs about reuse) and writes (outcomes).
- The mind (atoms and trajectories distilled from several models) is model agnostic; K/V tensors are never shared across models.

### 3.6 Pillar C: the regulator and the harness

**Regulator.** One deterministic dissipative FEP regulator sits outside the model. F is its objective. Conviction κ is a state variable of the regulator, not a term in F. Its contraction rate is ρ. It emits a typed verdict. It is never a prompt persona and never certifies itself. The kappa contract `CONV_DEF = asym_logodds_v1` is carried unchanged, with Amendment A1 (2026-11-30) applied: interval ≈ (0.047, 0.759); observation is prediction error, not price; the PAMI/PFAR seam κ gets its own definition tag; the trading-only machinery and law L6 are dropped; ρ = 0.10 is uncalibrated for this domain (PR-REG-1).

**Harness.** One dual-profile harness (Full Agentic default, PLE as a restricted sub-profile). Plan before execution, receipts as evidence, fail-closed executor, lanes, missions, capability registry, MCP as the seam for tools and for hosted store migration. Replay is first class: any run can be re-executed from its receipts and must reach the same typed decisions (gate G-HAR-2). Recursive self-improvement changes skills, policies and stored atoms only through the regulator and an external verifier, and every change is reversible from the ledger.

**The agent loop: rulings on the open choices of the loop contract (2026-12-13).** `evidence/intake/harness/PLE_LOOP_CONTRACT.txt` reads the Python loop into 110 rules: 52 carried, 11 not carried, 47 left to decide. The 47 are ruled here on engineering grounds (recommended by the audit's reader, recorded by the certifier; each is reversible and none is the owner's ruling), by the contract's rule number and alternative. *Protocol:* tool calls are typed and native only, with no text fallback, no lenient parser and no switch on an error pattern (C20 a, C21 a, C22 a); JSON is strict and only at the edge, and a cut reply is reported as truncated (C23 a); arguments are validated against the declared schema and a refusal names the field (C24 b); a tool not offered in the run is refused (C26 b); the raw reply is kept verbatim beside the parsed calls (C9 b); calls run one at a time in the model's order (C2 a). *Finish:* a `finish` beside another call refuses the whole turn before any side effect, and the gate's test asserts no sibling ran (C39 b, G-HAR-3); `finish` records a claim, and a verdict needs a verifier's receipt (C41 b); the verifier is external, behind MCP (C19 b); no usable verdict is not an approval (C95 a). *Budgets:* a hard typed exit on the time budget after one warning and one bounded summary turn (C44 b); a hard token ceiling per run, with an unlimited run explicit and receipted (C50 b); one budget object enforced inside the loop (C98 a); token counts are the engine's own when we serve and the endpoint's otherwise, never an estimate from characters (C59); window fractions derive from the window the engine reports, and a missing window is a refusal (C103 a). *State:* the receipt ledger is the only durable state and resume is replay (C15 b, C99 a); plan before execution, the plan a hash-pinned receipt, stages as data (C85 a, C88 a); gates run through the same fail-closed executor with typed timeout and missing-metric outcomes (C89 a); a holdout failure vetoes a merge (C90 a); statistical rules and thresholds are preregistered parameters, and at threshold the loop stops with a typed stalled report (C91 b, C97 a, R17); blocked and order verdicts are typed (C87 a, C94 a, C86 a); revert covers skills, policies and atoms and is itself receipted (C96 a, G-HAR-5). *Context:* archive and pointer in both profiles, no lossy elision (C60 b); the core view is rendered from store atoms and identified by the digest of the pinned set (C65 b); deposit and paged read by id over the store, ranked recall left to Pillar B (C66); recall as a typed span listing atom ids, off in the PLE profile by capability list (C69 a); retrieval is an MCP tool (C70 a); compaction parameters are typed per profile with no built-in default (C67 a) and one policy serves both profiles (C68 b, subject to Q17); notes live in the store, the SQLite and hosted variants are not carried, a hosted store comes later behind MCP (C107 a, C108 b); K/V and TPPE modules of the Python are out of the first loop, the engine owns its K/V (C109 a). *Capabilities:* enforced at dispatch (C100); confine-and-forbid on the executor with a typed deny list per profile, unconfined only if declared in the receipt (C102 a); skills are digest-pinned capability descriptions behind the registry (C105 a); the artifact renderer is not in the loop (C106 b); scheduled notices are one generic policy with the wording as data (C12 b); the last assistant text is kept as a labelled partial summary beside a typed error (C75 b); the brigade shape is carried as a mission with lanes, unbuilt parts as named holes (C92 a, C93 a, subject to Q16). Three rulings that touch other sections: a loop-owned item (archive pointer, core view, notice) is a span of kind `span` with its role in the salt, so the closed set of ten kinds in §3.4.6 stands; clock readings are recorded input events and are not part of a hashed decision, which is how a time budget and G-DET hold together; `om-harness` is typed inside, and JSON appears only in its edge adapters (MCP, HTTP), under the same rule as `om-server`.

### 3.7 Pillar D: model architecture

The served model keeps its own architecture and RoPE. Our architecture work enters in three ordered steps, each behind its own preregistration:

1. Position and phase as page and atom geometry (TPPE, RoPE-first).
2. Superposition holding as the governor of the unified MTP and speculative loop.
3. Stretch: toroidal isotropic attention as a replacement attention primitive.

The HNPA and toroidal transformer repos are Python research code. They are **mathematical references only**; anything adopted is re-derived and implemented in Rust or C++ under gates.

**Fallback (R8).** A generic MLX executor path may exist for a layer kind the native engine does not yet cover. It is selected explicitly, never silently, and stamps `fallback=mlx` into every step receipt. Any benchmark row produced with a fallback active says so in the ledger.

### 3.8 Hardware tiers (R13)

| Tier | Machine | What may be gated here |
|---|---|---|
| T-M1 | M1 laptop, 8 GB (the only machine today) | All Rust-only crates, the CPU reference oracle, document and boundary gates, DAG and store logic, regulator, harness logic, small-model end-to-end |
| T-MAC | Apple Silicon, 36 GB or more (pending new hardware) | 27B to 35B model gates, Metal kernel timing, the Apple-side battery |
| T-CUDA | Cloud or Kaggle GPUs | CUDA backend gates, the CUDA-side battery, any gate too large for T-M1 while T-MAC is absent |
| T-CPU | Any Linux or macOS CPU, including cloud sessions (added 2026-12-12) | Portable native code and Rust-only crates: build, sanitizer suites, the CPU oracle, intake parity (I8). A T-CPU pass does not replace the T-M1 run of the same script; it is recorded as T-CPU and the T-M1 run stays owed. Never a model throughput number. |

A gate written for T-MAC is not run on T-M1 with shrunken settings. It waits or goes to the cloud.

---

## 4. Intake protocol and source map

### 4.0 Intake protocol (owner directive, 2026-12-12)

The owner's words: do not harvest everything and just pull it in. Bring each component into a sandbox, audit the code, refactor it and prove parity at minimum, audit the structure and systems, certify the languages used, and if a more novel and potentially breakthrough approach is available, pursue it. That requires a current preprint deepdive into each aspect.

A **component** is one aspect at the grain the deepdive can judge, for example the scheduler, not the whole server. Each component has one intake record (§4.6) and passes these stages in order. A stage that cannot run on the available tier is **NOT RUN** and blocks the stages after it.

| Stage | Name | Output | Passes when |
|---|---|---|---|
| I1 | Sandbox intake | The source files copied unchanged into `sandbox/<component>/` at the pinned §4 commit, with a manifest of paths and SHA-256 | Manifest hashes match the source commit. The sandbox is excluded from the workspace build and from shipping. |
| I2 | Code audit | Findings: correctness, synthetic code (§0.4), silent fallbacks, dead code, test quality (do the tests check real outcomes or canned ones), unsafe code, error handling (fail loud, R-rule) | Every finding has a severity and a disposition (fix in I7, accept with reason, or blocks). The source's own tests have been run in the sandbox and the result recorded, red or green. |
| I3 | Structure and systems audit | Module boundaries, data flow, ownership and concurrency model, persistence and crash behaviour, determinism, coupling to the rest of the system, fit with §3 | The component's contract (inputs, outputs, invariants, failure modes) is written as §3 text or a typed signature list in the record. |
| I4 | Language certification | A decision for each part of the component: Rust, C++, Metal Shading Language, CUDA, or TypeScript, with the reason | The choice respects the model boundary (§3.2, no Python or JSON inside it) and names what the alternative language would have cost. A part that stays in its source language still needs the reason. |
| I5 | Frontier deepdive | Summaries of current preprints and top implementations for this aspect, each with metadata (§4.7), in the frontier literature document | The search scope (sources, date window, query terms) is recorded, every summary has its metadata block, and the record names the current best published method and the best shipping implementation. |
| I6 | Novelty decision | One of: **refactor** (the source design is at or near the frontier), **adopt** (a published method is better; the refactor implements it), **pursue** (a more novel, potentially breakthrough direction exists) | The decision cites I2 to I5. **Pursue** opens a preregistration in §6 with the refactored source as the control arm, so the novel path is measured, not assumed. |
| I7 | Refactor | The component rebuilt in the workspace to the rules: typed IR, holes not stubs, fail loud, provenance headers | G-RED, G-BND-1, G-SYN, G-PROV, G-HOLE green. Packet format §8.2. |
| I8 | Parity proof | Receipts that the refactored component matches the sandboxed source on the source's own tests and on recorded input and output traces from the source | Parity criterion declared before the run: bitwise where the source is deterministic, otherwise a stated tolerance. **Parity is the floor.** A component that loses to its own source does not merge. Beating the frontier is a separate question answered in §6 and §7. |
| I9 | Certification | The record closed: independent review (R15), gates green, §9 row for the parity receipt, §12 harvest box ticked for that component | G-INTAKE passes for the component. |

The sandbox copy is evidence, not code we own. It may be deleted after I9 because the manifest and the pinned commit reproduce it.

Who runs which stage. I1, I2, I7 and I8 are packet work for local inference (§8.2). I3, I4 and I6 are design work for a cloud session, reviewed by an agent that did not write them (R15). I5 needs web research and runs in cloud sessions, one aspect per session.

### 4.0.1 Aspect map for the deepdive

Each row is one deepdive. Ids are cited by intake records and literature summaries.

| Aspect | Pillar | Scope of the deepdive | Our source components |
|---|---|---|---|
| A-SCHED | A | Request scheduling: continuous batching, chunked prefill, admission, preemption, step budgets, prefill and decode disaggregation | engine `src/rt/scheduler.rs` |
| A-ATTN | A | Attention kernels for prefill and decode: paged attention, flash-style tiling, split-KV decode, sliding and hybrid attention, linear and gated-delta recurrences | engine `native/rt` attention, S1 paged decode |
| A-KERN | A | Kernel engineering per backend: Metal Shading Language (including Metal 4 tensor APIs), CUDA, quantized matmul (int4, FP8, MX formats), fusion, occupancy | engine `native/rt`, Metal 4.1 int4+E8M0 work |
| A-PREFIX | A | Prefix and KV reuse: radix and trie caches, block hashing, cross-request sharing, KV offload tiers, KV compression and quantization | engine `pages.rs`, `policy.rs`, SSD tier, `ctx_trie.rs` |
| A-SPEC | A | Speculative decoding and multi-token prediction: drafters, tree verification, MTP heads, acceptance governors | engine spec and MTP design, superposition holding |
| A-DET | A | Determinism and batch invariance: row-invariant kernels, reproducible reductions, exact verify paths | engine determinism gates, L13 |
| A-ADAPT | A | Model identification and adaptation: architecture discovery at load, per-model kernel and policy selection | engine `discover.rs` |
| A-MLX | A | MLX, vllm-metal and llama.cpp internals on Apple Silicon: lazy evaluation costs, buffer residency, graph compilation | baselines in §7.1; fallback §3.7 |
| B-DAG | B | Structured context and KV memory: typed context graphs, relational KV reuse, policy-driven eviction | SemDAG paper, `ctx_trie.rs`, `m6_*` |
| B-GEO | B | Hyperbolic and product-manifold embeddings, δ-hyperbolicity measurement, learned addressing | Dynanic-Hyperbolic-Neural-Graph, elle-worker `hyper.ts` |
| B-RET | B | Retrieval and agent memory: BM25, dense, graph-RAG, long-term agent memory systems | AtomaDB engine, SemDag-IR-BM25 |
| C-REG | C | Active inference and free-energy control applied to LLM inference and agents; calibration of regulators | kappa contract and A1, elle-worker regulator, `om-regulator` design |
| C-HAR | C | Long-horizon agent harnesses: planning, tool protocols, replay, self-improvement, receipts and audit | research-grade-harness, PLE-Harness, Elle harness |
| D-POS | D | Position encodings and phase geometry: RoPE variants, toroidal and isotropic schemes | toroidal-isotropic-transformer, TPPE design |
| D-ARCH | D | Hybrid architectures and active-inference-inspired model designs | hybrid-HNPA-active-inference-LLM, elle-worker Target C |

The frontier server audit and frontier harness audit (§4.5) feed A-* and C-HAR when they arrive; they do not replace the deepdive.

**Source map (§4.1 to §4.4).** All twelve repos are read-only (R1). "Commit" is the HEAD surveyed on 2026-12-12. Nothing is pulled in as is. Every code component listed below enters only through the intake protocol in §4.0. Every file that reaches `crates/` or `native/` carries a provenance header: source repo, commit, path, intake record id. Disposition says where the refactor in stage I7 starts: **PORT** (from the source code), **REBUILD** (from the design; code is rewritten), **REFERENCE** (documents and research code that inform the deepdive and the novelty decision; never moved), **DATA** (evidence or datasets only).

### 4.1 Inference and server

| Repo @ commit | Harvest | Disposition | Inherited state worth knowing |
|---|---|---|---|
| Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524` | `src/rt/` control plane (scheduler, pages, policy, plan, discover, abi, engine, determinism), `src/cordic.rs`, `golden_step`, `free_address`, `store/`, `predict/`, `native/rt/` engine, `schema/*.fbs`, gate scripts | **PORT** as the spine of Pillar A | S1 paged decode bitwise, 1.42× at 8k and 3.00× at 32k. SSD tier restore 104 ms vs 14.5 to 30 s recompute. P99 TBT 96 to 54 ms. Single-stream decode at about 71% of roofline. Metal 4.1 int4+E8M0 parity 10/10 but throughput falsified. SRPT falsified. Typed-trie placement A/B withdrawn for cause. `serde_json` is still a dependency and must be confined to the edge. |
| atoma-rust-runtime @ `d31b11f6fe` | `immune_system` Q32.31 geometry and Atlas13, `.atoma_map` + WAL crash-safe persistence, `orchestrator` free_energy, outcome_ledger, predict_gate, pami, toroidal recurrent linear attention, server scorecards and their command lines | **PORT** persistence and ledger ideas into `om-store` and `om-regulator`; **REFERENCE** the rest | 56/56 and 35/35 library tests reported. Scorecards from 2026-10-21 name native Dspark with max-draft 3 as the quality-constrained winner on a larger Mac. |
| MetaHackathon @ `3a2ceca9f1` | `MasterDesignDocument/C12` server and caching design, `ablation_benchmarks/{metal_cpp,cuda_rust}` | **REFERENCE** | Design-first repo; most categories are proposed. |
| Frontier server audit | Not yet in the project files (Q3) | **REFERENCE** | Freezes the Pillar A baseline roster in §7.1. |

### 4.2 Agentic harness

| Repo @ commit | Harvest | Disposition | Inherited state |
|---|---|---|---|
| MetaHackathon @ `3a2ceca9f1` | `research-grade-harness/` (Rust, about 10k lines: fail-closed engine, receipts, lanes, mission, capability, registry, rsi, fep, superposition, sqlite sink, MCP client), `hypermind-nested-kv/` (ledger, coherence gate, structured egress, tensor transport, observability SQL), `NO-SYNTHETIC-BENCHMARKS.md` doctrine, C25 to C34 designs | **PORT** engine, receipts, lanes, MCP client. **REBUILD** anything that touches synthetic scaffolds (they do not cross). | Default orchestration is fail-closed and cannot mint PASS. Real-model comparative benchmarks never qualified. |
| PLE-Harness @ `8dc2ff0b39` | Python agent loop and tool protocol (`agent.py`, `serve.py`, `frontier/`), Rust `runtime/globalmind-runtime`, `runtime/core_lm`, `runtime/hypermind-schema/*.surql`, context carving, `engineering_verify` | **REBUILD** the loop in Rust (Python does not cross). **PORT** the Rust runtime crates and the schema series. | Live probes done on two API models. Carving cut prompt tokens 435,634 to 129,781 in one replay (single run, descriptive). PLE profile used more prompt tokens than generic in two comparisons. Cross-harness campaign incomplete. |
| elle-worker @ `58b1ee934a` | `DUAL_ROUTER_ARCHITECTURE_SPEC.md` invariants, `router.ts`, `regulator.ts`, `conviction.ts`, `kappa-*.ts`, `predict.ts`, ingest queue and staging conventions | **REBUILD** in Rust (the transfer matrix in atoma-rust-runtime already maps most of it) | See §10 L1 to L3. `wasm-bridge` cannot load its artifact. Lane v2 flag is off while invariant S1 claims PQC forward secrecy. |
| Elle @ `7cd7236caa` | `elle_rust_harness/crates/{harness-core,harness-crypto,harness-dhng,harness-server,harness-tools}` | **PORT** candidates after audit against `om-harness` contracts | Not surveyed in depth yet (packet P0-10). |
| atoma-vite front end @ `9e9b713fc9` | React front end, `backend/src/main.rs` (Ares governor on :4810), worker | **PORT** to `apps/ares` in Phase 6 | TypeScript 7.1 beta project. |
| Frontier harness audit | Not yet in the project files (Q3) | **REFERENCE** | Freezes the Pillar C baseline roster in §7.3. |

### 4.3 Model architecture

| Repo @ commit | Harvest | Disposition | Inherited state |
|---|---|---|---|
| elle-worker @ `58b1ee934a` | `hyper.ts` `hyperMap()` (Riemannian SGD, Nickel and Kiela), `pfar.ts`, `PREDICTION_OPERATOR_SPEC.md`, `COGNITIVE_MAPPING_IMPLEMENTATION_PLAN.md`, the psi finding and its scripts | **REBUILD** `hyperMap` in Rust; **REFERENCE** specs | `hyperMap` clamps dim to [2,16], 256 nodes, 2048 edges. |
| hybrid-HNPA-active-inference-LLM @ `980b33370e` | Atlas Transformer theory, `README_ATLAS.md` | **REFERENCE** (Python) | Research implementation. |
| toroidal-isotropic-transformer @ `1eec316b68` | `tit.py`, `RESULTS.md` | **REFERENCE** (Python, dependency free, deterministic) | Its reference output is a reproducibility target for the Rust port of the discrepancy math. |
| MetaHackathon @ `3a2ceca9f1` | C03, C05, C06, C35 designs; attention economics and active inference spec; claims registers and failures | **REFERENCE** | |

### 4.4 Memory and graphs

| Repo @ commit | Harvest | Disposition | Inherited state |
|---|---|---|---|
| Dynanic-Hyperbolic-Neural-Graph @ `0182833fdc` | `src/core/` (hyper, lorentz, torus, product, temporal, recovery, resonance, bridge, holdout, bench) and the atlas engine spec | **REBUILD** in Rust on `om-fixed` | Deterministic, no model in the computation path, wormhole edges tested against controls. |
| Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524` | `ctx_trie.rs`, `m6_*` policy simulators and `evidence/rt-m6/`, the context-trie audit | **PORT** the trie and simulators as the starting point of `om-dag` | Round 1 NO-GO. Round 2: below the session crossover (24 sessions at 32k in 15.4 GiB) no eviction policy can win. |
| SemDag-IR-BM25 @ `626c541636` | `PaperTrack/Paper_SemDAG.*`, failure-driven dataset design, run telemetry | **REFERENCE** and **DATA** | The paper is rewritten only after PR-MEM-1 passes. |
| AtomaDB-RAG-PAMI @ `b23d365cc0` | Rust engine, data model and search protocol docs, snapshot receipts design | **REFERENCE**; engine audited in P0-10 | Private data. Backup content never enters the unified repo. |
| MetaHackathon @ `3a2ceca9f1` | C05, C07, C17, C26 designs; `hypermind-nested-kv` | **REFERENCE** / **PORT** as in §4.2 | |

### 4.5 Missing inputs

- The frontier harness audit and the frontier server audit are not in the project files yet.
- `KAPPA_AUTOMATON_IMMUTABLE_CONTRACT.md` (2026-11-29) is not in any attached repo or the project files. Only Amendment A1 is. The engine's prediction-operator design carries the law, so work can proceed from it, but the frozen original should be attached.
- `superposition-holding.md` exists at `atoma-rust-runtime/design/superpositionholding.md`; the vault copy is authoritative if they differ.

### 4.6 Intake records

One row per component. A stage cell holds its date and evidence path when closed.

| Record | Component | Aspect | I1 | I2 | I3 | I4 | I5 | I6 | I7 | I8 | I9 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| IR-A-SCHED-01 | Request scheduler: `src/rt/scheduler.rs` and its driver, Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524` | A-SCHED | | | | | 2026-12-12, `FRONTIER.md` A-SCHED | draft in §3.4.1, waits for I2 to I4 | | | |
| IR-A-ENG-01 | Engine core, portable C++: `native/rt` ABI header, engine shell, plan validator, page pool, snapshot store, embed pool, CPU reference oracle, attention and position reference, SHA-256, eight test suites (29 files), Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`. MLX and Metal sources excluded (own records, T-MAC). | A-SCHED (host loop), A-DET | 2026-12-12, `sandbox/engine-core/MANIFEST.sha256` | 2026-12-12, `evidence/intake/engine-core/AUDIT.txt` (source suites 8 of 8 green as found) | 2026-12-12, same file; contract summarized in §3.4.3. Unreviewed (R15) | 2026-12-12, same file: ABI stays C, core stays C++20. Unreviewed (R15) | 2026-12-12, `FRONTIER.md` A-SCHED.11 (host-side overlap) and A-DET | **refactor**; one **pursue** candidate (S7) held until S1 is measured. Unreviewed (R15) | 2026-12-12, `native/rt/` at `4454d60`; ten suites green under ASan and UBSan | 2026-12-12 on T-CPU, `evidence/intake/engine-core/parity/linux-x86_64/RECEIPT.txt`. Criterion fixed in `run_parity.sh` before the run: manifest verified; the source's eight suites, byte-identical, pass against the refactored sources; a 286-line trace of tokens, receipts, logits bits, page and snapshot bytes and refusal codes is byte-identical. Re-run on the M1 the same day passed (R-003), after which two portability defects were fixed. The post-fix run on the M1 at `b19180f` passed with the scripts exactly as committed (R-005): `evidence/intake/engine-core/parity/darwin-arm64/RECEIPT.txt`, committed from the M1 at `8c8e7c3`, with the same trace hash as T-CPU. Parity has not been re-run on the M1 after `b19180f`; the engine sources changed additively after it (`rt_accel_describe`, `c8c8062`). | open: R15 review, F11 ruling, an M1 parity re-run at the current commit |
| IR-A-ADAPT-01 | Model discovery: `src/rt/discover.rs`, the Rust ABI mirror `src/rt/abi.rs` it builds its output from, and six real config files under `src/rt/testdata/` (8 files), Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524` | A-ADAPT | 2026-12-12, `sandbox/discover/MANIFEST.sha256` (hashes checked against the pinned commit's objects) | 2026-12-12, `evidence/intake/discover/AUDIT.txt`: 20 findings, 11 of them demonstrated on the unchanged source by probes (`sandbox/discover/harness/tests/audit_probes.rs`). The source's 15 tests pass as found, run through a harness because the source crate needs macOS (`evidence/intake/discover/source_tests.txt`) | 2026-12-12, same file; typed signatures of the refactor listed there. Unreviewed (R15) | 2026-12-12, same file: Rust throughout; JSON in one edge crate (`om-discover`), typed description in `om-ir`, ABI mirror and C forms in `om-engine-sys`. Unreviewed (R15) | 2026-12-13, `FRONTIER.md` A-ADAPT: 23 sources summarized, 6 found and not read. Best shipping implementations: name-keyed registries for identification (vLLM, mlx-lm, GGUF), llama.cpp `--fit` for memory fit. Best published methods for choosing engine values: offline flag search (SCOOT) and prediction from model and hardware facts with coefficients measured on the machine (ServeCast). Nothing found that sizes from Apple device facts, or that covers recurrent layer kinds | 2026-12-13, **refactor**. The source's design, a per-layer description read from the checkpoint as data, already goes past what shipping engines do (they map a name to a hand-written class: EXTERNAL LIT-A-ADAPT-01, 03, 04), and no published method for reading a model was found to adopt in its place. Three published rules are taken into the rebuild: a field is typed and required, or the load stops (LIT-A-ADAPT-01; audit D1 to D10); a safetensors header is checked before a tensor name is trusted (LIT-A-ADAPT-02; D12); a value the engine supplied is marked as supplied (LIT-A-ADAPT-03; D9). Not **pursue**: nothing novel is claimed for discovery. The selection layer above it (§3.4.4) is not an intake; its test stays PR-AI-1, amended the same day (§11). Unreviewed (R15) | 2026-12-13, T-CPU: `crates/om-discover` (strict config reader, family tables, safetensors header reader, checkpoint directory, weights descriptor), `om_ir::model::ModelDescription` (typed, with the origin of every supplied value), `om_engine_sys::{abi, raw, weights}` (descriptor mirror checked against the C++ layout field by field, and the C forms). 60 new tests, 106 in the workspace, `cargo clippy -D warnings` clean; G-BND-1, G-SYN and G-PROV checked by hand (the checkers are P0-03 and P0-06). Four findings added while rebuilding (D21 to D24) and one audit sentence corrected, in a dated amendment to `AUDIT.txt` that also lists three changes from the I3 contract. Not run on the M1. Unreviewed (R15) | 2026-12-13, T-CPU, **pass** (R-007): criterion committed at `b1a7d9b` before the recorded run (`evidence/intake/discover/parity/CRITERION.txt`, which also says the list of declared differences was filled in from a first unrecorded run); receipt and trace in the same folder (trace sha256 `fe88adb2…86bde`). The source's 15 tests pass as found; 55 cases side by side, 33 same, 22 different as declared (D1 to D7, D9, D10, D21 to D24), 0 failed. D21 to D24 are shown on the unchanged source for the first time by this run. Not covered: the TPPE path and the two fixtures of D18, which were not carried over; a release build of the source; any real checkpoint. The M1 run is owed. Unreviewed (R15) | Open: R15 review, the M1 run of the parity crate, the D13 identity question |
| IR-A-MLX-01 | MLX model executor (real-weight): `rt_mlx_model_executor.cpp/.h`, `rt_mlx_executor.cpp/.h` (4 files; `rt_paged_sdpa.*` is cited by it and has its own intake, P2-33), embedded MSL kernels; Rust-TS-Tokio-Inference-Engine @ `e2ef7dc524`. A-MLX, A-ATTN, A-KERN | 2026-12-13, `sandbox/mlx-executor/MANIFEST.sha256` | 2026-12-13, `evidence/intake/mlx-executor/AUDIT.md` (F1-F15) | 2026-12-13, same file §3 (contract, residency, determinism, coupling) | 2026-12-13, same file §4 (C++20 + MLX + MSL; registry and bands in Rust) | - | - | - | - | - | R15 done 2026-12-13 for I1 to I4, `evidence/review/mlx-executor-R15.txt`: accepted, seven corrections owed by the author. Open: I6 onward; K-E2 unresolved (P2-20); K-E3 to K-E6 not run |
| IR-C-HAR-01 | Research-grade harness: `research-grade-harness/` (69 files, 10,433 lines of Rust), MetaSuperIntelligenceLabs-GlobalHack-A-thon-SoloDevTrack @ `3a2ceca9f1`. Pillar C | 2026-12-13, `sandbox/harness/MANIFEST.sha256` (69 entries) | 2026-12-13 for slices a and b: `evidence/intake/harness/AUDIT.txt` (engine, receipts, gate, mode, session, sink; 33 findings, 10 S1), `AUDIT-lanes-missions.txt` (28 findings); source tests 68 passed, 1 failed (an input outside the copied folder), 3 ignored, `source_tests.txt`. Slice e: `AUDIT-regulator-rsi.txt` (77 findings, 21 S1; the tree holds no regulator in the plan's sense and no kappa). Slices c and d: `AUDIT-capability-registry.txt` (28 findings), `AUDIT-mcp-client.txt` (26 findings, 6 S1: any process that prints one well-formed line is accepted as the executor) | same files, per slice | same files, per slice | - | - | - | - | - | R15 for slices a and b and the Elle survey: `evidence/review/harness-intake-R15.txt`, accepted. The source meets neither G-HAR-1 nor G-HAR-2 |

### 4.7 Frontier literature document

Deepdive output from stage I5 goes into **one** document, `FRONTIER.md`, at the repo root (owner directive 2026-12-12: summarize the parts of each paper that add value into a single document with metadata attached to each summary). It holds summaries of other people's work and nothing else. Decisions drawn from it are made here, in §4.6 and §6. It is grouped by aspect id (§4.0.1).

Each summary carries this metadata block, every field filled or marked unknown:

```text
id            LIT-<aspect>-<nn>
aspect        aspect id(s) from §4.0.1
title         exact title
authors       full author list as published
venue         arXiv id with version, or conference/journal and year
date          first posted, and the version read
links         paper URL; code URL and commit if any
evidence      peer reviewed | preprint | technical report | code only
claims        what the paper claims, in its own numbers, with hardware and baselines it used
value_to_us   which component and stage it bears on, and why it adds value (or "none" with reason)
disposition   adopt | challenger arm | baseline | idea only | reject, with one-line reason
repro         code public? weights public? reproduced by us? (receipt path if so)
conflicts     other LIT ids that disagree, and on what
read_by       agent or person, model, date
```

Every claim in the document is labelled **EXTERNAL**: reported by others, never a result of this system, and never cited in §9.

---

## 5. Quality gates

Gates are named, binary, and run by command. A gate that cannot run on the available tier reports **NOT RUN**, never PASS.

### 5.0 How one component is proven on its own (the proof ladder)

Owner question, 2026-12-12: how is each implementation proven independently, and does the free-energy regulator have to be proven first, since it changes how the forward pass runs? The answer this plan takes:

1. **The regulator never changes the math of an exact forward pass.** It sits outside the model (§3.6) and its verdict only chooses among plans that are each exact: which requests to admit, the step budget, which pages to keep or spill, how far to speculate. A kernel's output for a given plan is the same whatever chose the plan. Anything that does change the numbers (sparse attention, lossy KV, lossy speculation) is opt-in behind its own preregistered tolerance. Gate G-REG-5 makes this mechanical.

   One source design goes further and must be split before it is ported. The engine's `active_inference.rs` (INHERITED, PROPOSED there) selects an `ExecutionArm` per request: `FullRecompute` and exact `BoundedAttention` are exact; `RecallCached` (return a cached conclusion with depth 0) and HOLA surprise-gated reads are not. Those two are separate components with their own L1 tolerance and their own preregistration. The regulator may pick them only after they pass, and every receipt says which arm ran.
2. **So components are proven with the policy frozen, and the regulator is proven last, as one more factor.** Proving a kernel while an adaptive policy moves underneath it would make the gain impossible to attribute. While components are proven, the regulator runs in shadow mode (Phase 4): it computes and logs its verdicts but does not act, which is also how PR-REG-1 calibrates ρ on real telemetry in parallel.

Each component climbs four rungs. A rung is closed by a receipt; a lower rung never borrows confidence from a higher one.

| Rung | Question | Host | Held fixed |
|---|---|---|---|
| L1 Correct | Does it compute the right answer? | Unit level, against the CPU reference oracle: bitwise where the component is exact, else a preregistered tolerance | Inputs from recorded real traces |
| L2 Parity | Is the refactor at least as good as its source? | Stage I8 (§4.0): source and refactor run the same tests and traces | Everything but the component |
| L3 Isolated performance | Is it faster or better than the frontier alternative for this one job? | Op-level microbenchmark at the shapes our models produce, then a **one-factor swap** inside our engine: only this component changes between arms (source, refactor, frontier alternative where it can be hosted) | Model, weights, plans (replayed from a recorded plan log, §3.4.1 S5), machine, regulator off with a static policy |
| L4 In-system contribution | Does it still help with everything else on? | Ablation in the full system: remove this one component, keep the rest | All other components at their certified versions |

The regulator follows the same ladder: L1 is G-REG-1 to G-REG-4, L3 is PR-REG-2 (active-inference control against cost-only control over the same certified engine), and L4 is the ablation inside PR-SYS-1. Interactions between components are measured only at L4, by a factorial on the few pairs that plausibly interact (for example the regulator and the speculative loop), never inferred from L3 numbers added together.

**Where vllm-metal fits.** It is an external baseline (§7.1), not the test host. Its scheduler is Python and its model path is MLX, so a component swapped into it is measured inside someone else's policy and inside the model boundary we exclude (R-rule, §3.2). Two narrow uses are allowed: as the frontier alternative in an L3 kernel microbenchmark (its Metal kernel called at our shapes), and as a cross-host check that a kernel's ranking against ours does not flip in their engine. Neither is a result of this system.

### 5.1 Global gates (apply to every change from the first commit)

| Gate | Passes when | Tier |
|---|---|---|
| G-DOC-1 | This file is the only plan-like markdown in the repo. Allowed besides it: `README.md`, per-crate one-paragraph READMEs, and `FRONTIER.md` (§4.7, literature summaries only; it holds no decisions, tasks or results) | T-M1 |
| G-INTAKE | Every file under `crates/` and `native/` with a provenance header names an intake record in §4.6 whose stages I1 to I8 are closed; nothing under `sandbox/` is referenced by the workspace build | T-M1 |
| G-PARITY | Every closed I8 cell points to a parity receipt whose criterion was committed before the run | tier of the row |
| G-DOC-2 | Every frozen preregistration block hashes to its recorded value | T-M1 |
| G-DOC-3 | Every row in §9 has an evidence folder, a commit id and a reproduce command that exists | T-M1 |
| G-HOLE | The set of `OmError::Hole` ids in code equals the set in §8.6 | T-M1 |
| G-BND-1 | No crate inside the boundary depends on `serde_json` or any Python binding; no `.py` file under `crates/` or `native/`; no `String`-typed id or op in `om-ir` | T-M1 |
| G-BND-2 | ts-rs output is regenerated and identical to the committed `bindings/` | T-M1 |
| G-SYN | No feature, module or test named or tagged synthetic, mock, stub or scaffold in a shipped path; reference oracles are registered by name | T-M1 |
| G-PROV | Every ported file has a provenance header whose repo and commit appear in §4 | T-M1 |
| G-DET | Two runs of the same plan on the same inputs give byte-identical receipts | per crate |
| G-RED | `cargo fmt --check`, `cargo clippy -D warnings`, `cargo test --workspace` and the native test scripts are green; anything red blocks merge and every downstream run | T-M1 |
| G-REPRO | A clean clone at the receipt's commit reproduces the receipt's numbers within its stated interval | tier of the row |
| G-STAT | A claimed win has at least 5 interleaved rounds per cell, median with bootstrap 95% CI, and the CI excludes parity | tier of the row |
| G-REV | The merge has a review by an agent or person that did not author it, recorded in the commit trailer | T-M1 |

### 5.2 Pillar gates

**Inference (G-INF)**

| Gate | Passes when |
|---|---|
| G-INF-1 | Engine output is bitwise equal to the CPU reference oracle on the contract suite (E-ID / U-BIT style), per supported layer kind |
| G-INF-2 | Restart restores KV and recurrent state bitwise; a truncated or corrupt tier is rejected fail-closed |
| G-INF-3 | Speculation on equals speculation off bitwise; a rejected draft rolls back KV and recurrent state bitwise |
| G-INF-4 | Zero JIT compiles and zero store calls on the decode path in a 1,000-step replay |
| G-INF-5 | One scheduler and one loop contract run every model family in the roster with no model-specific branch outside `om-discover` |
| G-INF-6 | Memory split and admission cap hold under the concurrency grid; no OOM, no silent eviction of a live session's tail |
| G-INF-7 | Every active fallback is stamped in the step receipt |

**AtomaIntelligence (G-AI)**

| Gate | Passes when |
|---|---|
| G-AI-1 | Resolving the same hardware record, model facts and operator statement twice gives an equal activation; `om-intel` reads no clock, no environment and no file |
| G-AI-2 | The rule ids in `om_intel::RuleId` equal the rows of the rule table in §3.4.4 (checker not built; it joins P0-04) |
| G-AI-3 | Every value in an activation carries a rule id and a label; no machine-dependent or model-dependent number has a built-in default |
| G-AI-4 | No kernel set is selected on a substrate class it holds no parity receipt for, and the oracle is never selected for serving |
| G-AI-5 | Every step receipt of a served run carries the digest of the activation it ran under (not built; needs the engine link) |

**Memory and graphs (G-MEM)**

| Gate | Passes when |
|---|---|
| G-MEM-1 | No reuse is ever authorized across near-but-different prefixes (mutation suite catches every planted near-miss) |
| G-MEM-2 | Evicting never orphans a cached child (leaf-first invariant) |
| G-MEM-3 | Cross-model K/V reuse is refused while atoms are shared |
| G-MEM-4 | Any policy experiment has a power analysis and an ORACLE headroom arm before it freezes |
| G-MEM-5 | A geometric address is a pure function of typed inputs, in Q32.31, reproducible across machines |

**Regulator and harness (G-REG, G-HAR)**

| Gate | Passes when |
|---|---|
| G-REG-1 | The conviction law is float-identical to its frozen definition across persistence (L8) and κ stays in its open interval (L2) |
| G-REG-2 | κ only throttles and the drift estimator only widens; a test proves they never push the same direction |
| G-REG-3 | Regulator cost per step is bounded and never blocks the decode path |
| G-REG-4 | Confidence changes only on an external verifier receipt |
| G-REG-5 | For every exact plan, the engine's output is byte-identical whether the regulator is off, in shadow mode or acting; the regulator's only outputs are plan choices from a typed, enumerated set |
| G-HAR-1 | The default executor is fail-closed: with no live executor no PASS receipt can be minted |
| G-HAR-2 | Replay from receipts reaches the same typed decisions and the same deliverable hashes |
| G-HAR-3 | A `finish` submitted beside another tool call is refused |
| G-HAR-4 | Every model call, tool call, memory write and self-improvement change appears in the audit export, and the export alone is enough to reconstruct the run |
| G-HAR-5 | A self-improvement change can be reverted from the ledger and the revert is itself receipted |

**Product (G-APP)**

| Gate | Passes when |
|---|---|
| G-APP-1 | The front end compiles against generated types only; no hand-written wire type |
| G-APP-2 | Every agent action shown in the UI links to its receipt |

---

## 6. Preregistrations

All are **DRAFT** until the owner freezes them (§0.3). Each states the question, arms, workload, metric, decision rule and falsifier. Exact thresholds marked ⟨owner⟩ are set at freeze, before any measurement.

<!-- PREREG:PR-INF-1:BEGIN -->
### PR-INF-1 — Does the unified engine match or beat shipping engines?

- **Arms.** Ours, per claimed flag state, against the roster frozen in §7.1.
- **Workload.** Context 1k / 8k / 32k / 128k × concurrency 1 / 2 / 4 / 8 / 16 × {single turn, agent trace with tool calls and shared prefixes, long-document QA}. Real prompts, real model, matched weights and quantization.
- **Metrics.** TTFT, TBT P50 and P99, decode tok/s, prefill tok/s, batch makespan, peak memory, prefix reuse share, restore-versus-recompute share, accepted draft length.
- **Rule.** G-STAT per cell. A cell is a win, a loss or parity; all three are published.
- **Falsifier.** We lose or tie the best baseline on the agent-trace workload at concurrency ≥ 4. Then the persistence and reuse thesis is not paying for itself and the design is revisited before any further optimization.
<!-- PREREG:PR-INF-1:END -->

<!-- PREREG:PR-MEM-1:BEGIN -->
### PR-MEM-1 — Does typed relational structure beat recency for KV reuse?

- **Arms.** H0 leaf-first LRU, S0 session-aware, R1 value (typed DAG edges × recompute cost), ORACLE (clairvoyant headroom), INF (unbounded).
- **Precondition (G-MEM-4).** ORACLE must beat H0 by at least ⟨owner⟩% on the frozen workload, measured on dev seeds. If it does not, the workload has no headroom and the experiment does not run on it.
- **Workload.** Real recorded agent traces from `om-harness` runs (not a generator), above the session crossover, with measured fan-out of tool schemas, documents and conversation tails reported up front.
- **Metric.** Recomputed tokens and end-to-end makespan on the live engine. Simulation is allowed only for the precondition.
- **Rule.** Structure claim needs R1 > S0 > H0 with G-STAT on fresh seeds.
- **Falsifier.** R1 does not beat S0. Then typed structure adds nothing beyond session awareness, S0 ships, and the SemDAG preprint is not rewritten around structure.
<!-- PREREG:PR-MEM-1:END -->

<!-- PREREG:PR-MEM-2:BEGIN -->
### PR-MEM-2 — Does geometry add anything beyond the typed DAG?

- **Arms.** R1 against R1H (R1 plus hyperbolic radius-as-reuse-probability addressing with block shuffling).
- **Controls.** A content-ablated arm with the same radii and random directions, because a radius that only encodes depth looks like a large gain and is not one (§10 L2).
- **Rule.** Geometry claim needs R1H > R1 with G-STAT, and R1H must beat its own content-ablated control by ⟨owner⟩.
- **Falsifier.** R1H ≤ R1, or the ablated control matches R1H. Then geometry stays out of the hot path and is recorded as a negative result.
<!-- PREREG:PR-MEM-2:END -->

<!-- PREREG:PR-MEM-3:BEGIN -->
### PR-MEM-3 — Is real content hyperbolic at all?

- **Question.** Measure δ-hyperbolicity on real corpus content graphs, not on retriever-manufactured co-recall edges.
- **Rule.** Report δ against matched random and tree controls. No threshold is claimed in advance beyond "distinguishable from the random control".
- **Use.** Gates whether Pillar D step 1 and the manifold auto-wiring are worth building.
<!-- PREREG:PR-MEM-3:END -->

<!-- PREREG:PR-MEM-4:BEGIN -->
### PR-MEM-4 — Does the mind make a model better with no retraining?

- **Arms.** The same model on a known task set against a preregistered baseline; then the same model with read access to the GlobalMind.
- **Baselines for the memory layer.** Roster in §7.2.
- **Rule.** Task success with G-STAT, cost counted in full (retrieval, scout, prefill, retries).
- **Falsifier.** No gain, or a gain that disappears when cost is counted.
- **Note.** Owner rule: this bench does not run until the owner says so.
<!-- PREREG:PR-MEM-4:END -->

<!-- PREREG:PR-REG-1:BEGIN -->
### PR-REG-1 — Calibrate ρ for this domain (Amendment A1.4)

- **Method.** Run the §3.3 estimator of the kappa contract (σ_v² = −Cov(d_k, d_{k+1}), σ_w² = Var(d_k) − 2σ_v², Bartlett floor) on real prediction-error telemetry from `om-regulator` in shadow mode.
- **Rule.** Report ρ̂ beside the frozen 0.10. If ρ̂ is estimable and materially different, that is a new `CONV_DEF` by amendment, never a silent change. If not estimable, 0.10 stands and the readout says "not yet estimable".
<!-- PREREG:PR-REG-1:END -->

<!-- PREREG:PR-REG-2:BEGIN -->
### PR-REG-2 — Does the active-inference policy beat cost-only control?

- **Arms.** F0 cost-only against F1 policy, same engine, same traces.
- **Metric.** Task success per unit cost. Physical energy or entropy is never inferred from token counts.
- **Rule.** F1 > F0 at ⟨owner⟩ effect size with G-STAT, determinism and bounded per-step cost.
- **Falsifier.** F1 ≤ F0. The regulator stays as a verifier and governor only.
<!-- PREREG:PR-REG-2:END -->

<!-- PREREG:PR-SPEC-1:BEGIN -->
### PR-SPEC-1 — Does the governed unified MTP and speculative loop pay?

- **Arms.** Loop off; loop on with fixed draft cap; loop on with the superposition-holding governor and the regulator.
- **Rule.** G-INF-3 first (lossless). Then verified NLL lower and accepted length higher at ⟨owner⟩ effect size, reward tied to task success on the trace, not raw acceptance.
- **Bound to state first (R14).** Expected gain as a function of measured acceptance and KV re-read cost; the inherited estimate is 1.16× without and about 2.6× with single-read KV for all rows.
<!-- PREREG:PR-SPEC-1:END -->

<!-- PREREG:PR-ARCH-1:BEGIN -->
### PR-ARCH-1 — TPPE against RoPE as page and atom geometry

- **Arms.** RoPE-only addressing against TPPE `log_v1` page geometry, model RoPE retained in both.
- **Rule.** Dense-equivalence quality gates plus actual key-read and timing counters. All scout, retrieval, prefill, decode, tool, cache and retry costs counted.
- **Falsifier.** No reduction in key reads at equal quality.
<!-- PREREG:PR-ARCH-1:END -->

<!-- PREREG:PR-HAR-1:BEGIN -->
### PR-HAR-1 — Is the harness competitive with frontier harnesses?

- **Arms.** `om-harness` against the roster frozen in §7.3, **same model, same endpoint, same budgets**, so that only the harness differs.
- **Task sets.** Public agentic task sets frozen at freeze time (§7.3 lists candidates). Never tuned on.
- **Metrics.** Task success, total tokens, wall time, tool calls, replay fidelity, audit completeness.
- **Falsifier.** Lower success at equal or higher cost than the best baseline harness.
<!-- PREREG:PR-HAR-1:END -->

<!-- PREREG:PR-SYS-1:BEGIN -->
### PR-SYS-1 — Is the unified system worth more than its parts?

- **Arms.** (a) best external harness on best external server; (b) `om-harness` on best external server; (c) best external harness on our engine; (d) the unified system.
- **Rule.** (d) must beat (b) and (c) on long-horizon task success per unit cost with G-STAT. That difference is the unification claim.
- **Falsifier.** (d) is not better than both. Then the pieces ship separately and the "one mind" claim is withdrawn from the preprint.
<!-- PREREG:PR-SYS-1:END -->
<!-- PREREG:PR-SCHED-1:BEGIN -->
### PR-SCHED-1 — Does a depth-2 pipelined step loop cut decode step time?

- **Precondition (S1).** Measure device-idle time between steps and executor CPU against GPU time within a step, on the MLX path, at 8k and 32k context, concurrency 1 and 4. If device idle per step is inside run-to-run noise, the question is closed as **FALSIFIED** without building S2, and the result goes to §9.
- **Arms.** Depth 1 (source driver behaviour, control) against depth 2 (S2). Same model, weights, plans and machine, interleaved.
- **Workload.** Real model from the T-M1 roster (Q4), context 1k / 8k / 32k, concurrency 1 / 2 / 4, single-turn and an agent trace with tool calls.
- **Metrics.** TBT P50 and P99, decode tok/s, TTFT, wasted tokens from one-step-late finishes, executor CPU per step.
- **Rule.** G-STAT per cell. Correctness first: depth-2 tokens equal the CPU oracle wherever depth-1 tokens do.
- **Falsifier.** Depth 2 does not beat depth 1 on TBT P50 at concurrency 1 by more than ⟨owner⟩%, or raises TBT P99 at any concurrency.
<!-- PREREG:PR-SCHED-1:END -->

<!-- PREREG:PR-SCHED-2:BEGIN -->
### PR-SCHED-2 — Can an adaptive scheduler replay bit for bit without losing to a wall-clock one?

- **Arms.** W: VelServe-style calibrated budget fed by the wall clock at decision time. R: the same controller fed only by measured costs logged as inputs (S5). Static budget as the floor.
- **Workload.** As PR-SCHED-1 plus a bursty arrival trace at 60% and 80% of measured capacity.
- **Metrics.** Goodput (requests meeting both TTFT and TBT targets), TBT P99, and replay fidelity: plan digests of a re-run from R's event log against the original run.
- **Rule.** R must replay with 100% plan-digest equality, and its goodput must be within ⟨owner⟩% of W with G-STAT.
- **Falsifier.** Replay diverges in any run, or R's goodput is worse than W by more than ⟨owner⟩%. Then determinism costs adaptivity on this tier and the preprint says so.
<!-- PREREG:PR-SCHED-2:END -->

<!-- PREREG:PR-AI-1:BEGIN -->
### PR-AI-1 — Does the resolved activation match the best hand-tuned configuration?

- **Precondition.** A throughput kernel set registered for the test machine (`H-KERNEL-01`), model discovery (`H-DISCOVER-01`), and the accelerator record run on the test machine with the device-budget rule AI-M0 built (`H-ACCEL-01`). Until then this cannot run.
- **Arms.** A1: the activation AtomaIntelligence resolves at attach (§3.4.4 stage 1). A2: the same with calibration and online adjustment (stage 2), once built. G: the best cell of a grid search over the same values (`page_tokens` 16 and 64; `max_running` and `max_seqs_per_step` from 1 to the fit; `token_budget` and `prefill_chunk` 128, 512 and 2,048; spare snapshots per running sequence 0, 1 and 4 on recurrent models; edge threads from 1 to the core count), chosen on a tuning workload disjoint from the scoring workload. R: uniform random search over the same values with as many runs as G, five seeds, chosen on the same tuning workload (added 2026-12-13: EXTERNAL LIT-A-ADAPT-15 reports random search tying a structured search on best latency on one model and one GPU, so a grid alone could flatter A). D: the source drivers' fixed values, as control. A further arm is a candidate and is not specified: P, a setting chosen by prediction from model and hardware facts with coefficients measured on the machine (EXTERNAL LIT-A-ADAPT-18). It joins by amendment when stage 2 is designed.
- **Workload.** The PR-INF-1 grid, on one model per attention style that has a certified kernel set.
- **Metrics.** Decode tok/s, TTFT, TBT P99, peak device memory against the stated budget, out-of-memory count, and the wall time taken to reach the setting (resolving for A, the whole search for G and R).
- **Rule.** G-STAT per cell. Memory first: every run of A1 and A2 stays inside the budget with zero out-of-memory events. Then A is within the margin in a cell if its decode tok/s is within ⟨owner⟩% of the better of G and R.
- **Falsifier.** Any run of A exceeds its budget, or A is worse than the better of G and R by more than ⟨owner⟩% in any cell at concurrency ≥ 4. Then the rule that lost is named in §9, and its replacement is preregistered before it is measured.
<!-- PREREG:PR-AI-1:END -->

<!-- PREREG:PR-BASE-1:BEGIN -->
### PR-BASE-1 — What do shipping servers do with the baseline model on the M1?

Written 2026-12-13, before any baseline server was installed on the test machine. This measures other people's servers, not this system. Its rows are labelled **MEASURED (baseline)** and are what a later number of ours is compared with.

- **Machine.** The owner's M1 (8 GB), on mains power, no other foreground work, the machine record of R-006.
- **Checkpoints.** `mlx-community/Qwen3.5-0.8B-8bit` and `-4bit` at the revisions and hashes of R-008. The same files for every server.
- **Servers.** mlx-lm and oMLX, each at the newest released version on the day, installed in an environment of its own; versions recorded. Default settings; any setting changed is listed.
- **Prompts.** The first 4,000 bytes and the first 16,000 bytes of this file at the commit that introduced this section, as plain text (about 1k and 4k tokens; the token counts the server reports are recorded). No chat template is applied where the tool allows that choice; if a tool applies one, that is recorded.
- **Generation.** One stream, 256 new tokens, temperature 0, no stop strings. One discarded warm-up run, then 5 measured runs per cell, the model staying loaded between them where the tool allows.
- **Metrics.** Prompt tokens/s, generation tokens/s, time to first token and peak memory, each as the tool itself reports it, with the median, lowest and highest of the 5. A tool that does not report a metric leaves that cell empty; nothing is computed in its place. oMLX's own benchmark command is also run at 1k and 4k context, since that is what the published figures come from.
- **Reading it.** No pass or fail. The oMLX row is compared with the published M1 figures (§3.4.4, EXTERNAL): a median within 15% says the setup reproduces them; outside that, the difference is reported and the published figures are not used. A run that ends before 256 tokens, swaps heavily or fails is reported as such and not repeated until it looks better.
- **Amendment 1 (2026-12-13, after the mlx-lm runs and before any oMLX measurement).** oMLX 0.8.5 at its defaults refused to load either checkpoint (HTTP 507: its "balanced" memory guard left it under 400 MB of a 5.00 GB cap with the desktop apps that were open). That is the default-settings result and it stands as recorded. The oMLX cells are now run once more with one setting changed, `--memory-guard aggressive`, the next tier its own error message names, chosen before any oMLX number was seen. Nothing else changes; if it is refused again, that is the result. Also recorded: `mlx_lm.generate` reloads the model on every run and reports no time to first token, so that cell is empty for mlx-lm.
- **Outcome (2026-12-13).** R-009 (mlx-lm) and R-010 (oMLX). Generation speed is the like-for-like figure: the two servers agree within 3% on the 8-bit model (about 56 to 58 tok/s) and mlx-lm is about 10% ahead on the 4-bit (100.7 and 92.7 against 91.6 and 84.1). The reproduction check against the published oMLX figures was not made, since its benchmark could not finish in the memory this machine had free; the mlx-lm 8-bit figures (58.4 tok/s, 1.81 GB at 1k) are close to those published ones (about 62 tok/s, 1.8 GB), which is noted and claims nothing. What the protocol missed, for a later version: a server with a prefix cache must be sent a different prompt per run or have the cache turned off, or its prefill figure is a cache hit; and the apps left open decided whether the 8-bit model fitted under oMLX's guard.
- **Amendment 2 (2026-12-13, owner: certify the two baselines; latest versions, 8k, 16k and 32k contexts, the same sampling, and whether oMLX runs a quantized cache; parity, or say plainly that there is none). Written before any of these runs.**
  - *Versions.* Each server is at its newest released version on the day (release candidates do not count), checked against the package index and the project's release list and recorded. mlx-lm 0.32.2 and `mlx` 0.32.5 were checked against PyPI on 2026-12-13 and are the newest; oMLX is checked on the M1 before the run and upgraded first if a newer release exists.
  - *Conditions that must be the same, each read from the installed code or the effective settings and recorded, not assumed.* (1) Sampling: greedy decoding, with temperature, top-p, top-k, min-p, repetition and presence penalties and any logit processor each server actually applies listed, including anything taken from the checkpoint's `generation_config.json`. (2) Prompt: the same bytes, no chat template, and the same prompt token count reported by both. (3) K/V cache: not quantized on either (no `kv-bits`, TurboQuant or other cache compression), no prefix reuse between runs (oMLX's cache store off for each request, or its documented equivalent), no SSD or hot cache. (4) The same checkpoint files, the same machine state rules as before, the same apps open for both servers. (5) Output: 256 new tokens; the generated text of the two servers is compared per cell and the length of the common prefix recorded.
  - *Cells.* Prompts of about 8k, 16k and 32k tokens: the first 32,000, 64,000 and 127,000 bytes of this file at the commit that introduced this amendment. Both checkpoints, both servers, 1 warm-up and 5 measured runs.
  - *Verdict.* The baselines are **at parity of conditions** in a cell only if (1) to (4) all hold for it. Where a condition cannot be made equal (a setting that cannot be turned off, a cell one server refuses, differing token counts), the cell is reported as **not at parity** with the reason, and its numbers are not put side by side. A refusal or out-of-memory at a context length is the result for that cell and is not retried with looser settings. Generation tok/s, prompt tok/s, time to first token and peak memory are reported as before; a metric a tool does not report stays empty.
- **Outcome of Amendment 2 (2026-12-13, R-011).** The conditions the amendment named are equal in five of six cells, so those five are at parity of conditions; 4-bit at 32k is not (oMLX refused most of its requests). The pair is nevertheless **not certified as equivalent**: the two servers produce different greedy text in half the cells, and oMLX gives different outputs for identical greedy requests with every cache off, which the amendment did not anticipate and which no setting explains. Decision that follows: **mlx-lm is the reference baseline** (repeatable, reports peak memory, completed every cell). oMLX is kept as a second speed figure only (generation within about 7% of mlx-lm either way, prefill 5% to 17% slower) and is not a correctness reference. The baseline to judge against on the M1, generation tok/s by prompt length: 8-bit about 58 (1k), 56 (4k and 8k), 51 (16k), 41 (32k); 4-bit about 101, 93, 83, 73, 56. What a later version of the protocol adds: output equality and run-to-run repeatability as named conditions, and a quiet machine recorded as a gate rather than a note.
<!-- PREREG:PR-BASE-1:END -->

<!-- PREREG:PR-M1-1:BEGIN -->
### PR-M1-1 — What does this M1 measure for bandwidth, Metal 4.1 tensor ops, discovery parity, and the weights of Qwen3.5-0.8B?

Written 2026-12-13 (local date 2026-12-12, America/Chicago), before any of the four runs below. This is packet P2-24. One sitting, in the order written. No arm is repeated because its number looks low or high. A refusal, a failed compile, a failed validation, or a gate that never opens is the result for that arm and is not retried with a different flag.

**What was already done, and is not a result.** The published `stream.c` was downloaded and compiled, and was not executed. `rt_metal4_tensorops.mm` was compiled and linked with the driver below, and that binary was not executed. `nm` on the unrun STREAM binary showed the Mach-O symbol `___kmpc_fork_call` and the outlined loops, which is how this compiler's OpenMP spelling was checked; that is not a bandwidth figure. `cd sandbox/discover/parity && cargo test --offline` was run once with no `OM_PARITY_OUT` and passed (15 source tests, 1 parity test). `cargo test --workspace --offline` passed, 121 tests. Neither test run is the measurement. This session has not run `--hash-weights`. Ledger row R-012, already on `origin/main` when this block was committed, records an earlier observation of the two digests, taken before this protocol. The review file says those values were read at `459a537`; the row's commit column says `1ec0651`; there is no raw output file; the independent program named in the row is not committed; the row's reproduce line uses `--release`. R-012 is not edited. Arm (c) below is a new run, in the default debug build. The new row quotes its own output and says whether the hex equals R-012. It is not run again in `--release` to chase that row.

- **Machine.** The owner's M1, as it reports itself: `machdep.cpu.brand_string` Apple M1, `hw.memsize` 8589934592, `hw.ncpu` 8, `hw.perflevel0` 4 performance cores with `l2cachesize` 12582912, `hw.perflevel1` 4 efficiency cores with `l2cachesize` 4194304, `hw.cachesize` third level 0. macOS 27.2.1 (26B131), arm64. Apple clang 21.0.0 (clang-2100.4.1.1). rustc 1.100.1 (20ddd0171 2026-11-25). Homebrew libomp 22.1.8 at `/opt/homebrew/opt/libomp`. On mains power when this text was written. These facts were read before this text. They fix the array size. They are not a bandwidth.

- **Sitting.** Arms in this order, never overlapping: (a) STREAM, (b) the probe, (c) the parity crate, then the two weight digests. Before the sitting and after each arm, record UTC time, local time, the first three lines of `pmset -g batt`, `sysctl -n vm.loadavg`, `sysctl vm.swapusage`, and the five busiest processes (`ps -Ao pcpu=,comm= -r | head -5`). The lab tree is clean and `HEAD` is the commit that introduced this block. If it is not, nothing runs.

- **Gate, arm (a) only.** The source engine's own timing script (`native/rt/tests/run_m4_splitkv_bench.sh` at the commit in (b)) requires mains power, a one-minute load average below 3.0, and the busiest process below 50% CPU. The same three checks are the gate here. Check immediately before STREAM. If a check fails, wait 60 seconds and check again, at most 15 times. If it never passes, record `ENV-INVALID` and do not run STREAM. Do not loosen the gate. The other arms do not use it. Swap is recorded and is not a gate.

**(a) K-E1, memory bandwidth.** The published STREAM C source, revision 5.10 (`$Id: stream.c,v 5.10 2013/01/17`), fetched at run time from `https://www.cs.virginia.edu/stream/FTP/Code/stream.c`. Refuse to compile if its SHA-256 is not `a52bae5e175bea3f7832112af9c085adab47117f7d2ce219165379849231692b`, the bytes read before this text. Do not edit the file. Do not define `TUNED`, `STREAM_TYPE`, `NTIMES`, or `OFFSET`. `NTIMES` stays 10 and `OFFSET` stays 0, which is what the source does when those are unset. The element type stays `double`.

Array size, fixed here. The STREAM run rule (https://www.cs.virginia.edu/stream/ref.html, "Adjust the Problem Size") says each array must be at least 4 times the sum of all last-level caches used in the run, or 1 million elements, whichever is larger. This run uses all 8 cores, so both cluster L2 caches are in the sum. sysctl reports no third level. The base M1's system-level cache is 8 MB in the published description of this chip (https://en.wikipedia.org/wiki/Apple_M1: "The SoC also has an 8 MB System Level Cache shared by the GPU"). Those 8,388,608 bytes are included because this machine's sysctl does not report them. Sum = 12,582,912 + 4,194,304 + 8,388,608 = 25,165,824. Four times that is 100,663,296 bytes per array, which is 12,582,912 doubles. `STREAM_ARRAY_SIZE` is 20,000,000. That is 160,000,000 bytes per array (160,000,000 / 25,165,824 = 6.36 times the sum) and 480,000,000 bytes for the three arrays. It was not chosen by running the benchmark.

Compile and run from the repository root. `OUT` is a directory under the system temp directory. Nothing is written into the source clone, and no build product is committed.

```
clang -O -Xpreprocessor -fopenmp \
  -I/opt/homebrew/opt/libomp/include \
  -L/opt/homebrew/opt/libomp/lib -lomp \
  -DSTREAM_ARRAY_SIZE=20000000 \
  "$OUT/stream.c" -o "$OUT/stream"
OMP_NUM_THREADS=8 "$OUT/stream"
```

`-Xpreprocessor -fopenmp` is this compiler's spelling of the source's own example `gcc -O -fopenmp`. `clang -fopenmp` is rejected by Apple clang 21 with `unsupported option '-fopenmp'`, which was checked before this text. No other OpenMP variable is set. Immediately before STREAM, record every environment variable whose name starts with `OMP_`, `KMP_`, or `GOMP_`. If any is set other than `OMP_NUM_THREADS`, record `ENV-INVALID` and do not run STREAM. `OMP_NUM_THREADS=8` is set on the command line and nowhere else. The binary is executed once. Stdout and stderr are the raw output.

The result is the four `Best Rate MB/s` figures the program prints, plus the thread counts it prints, the clock-tick line, and the validation line. The program's MB is 10^6 bytes: it computes `1.0E-06 * bytes / mintime`. Nothing is recomputed in place of those four rates. The four `Best Rate MB/s` figures are this machine's bandwidth only when the validation line begins `Solution Validates:`, the integer on the line `(= N clock ticks)` is at least 20, and `Number of Threads counted` is 8. The sentence `you are not getting at least 20 clock ticks per test` is printed on every run and is not that test. Otherwise the failure is the result, the four rates are quoted and are not the bandwidth, and the binary is not rebuilt and not run again. There is no pass threshold on the value of the rates. A comparison with the derived weight-read figure in §3.4.5 is not a substitute. If the row mentions one, the arithmetic is the printed Triad rate divided by 1000, and it is labelled DERIVED.

**(b) K-E6, part one only: does the GPU support the Metal 4.1 tensor ops.** Not a timing. `tests/bench_m4_splitkv_vs_sdpa.cpp` and `run_m4_splitkv_bench.sh` are not compiled and not run. The driver does not call `rt_metal4_bench_block_scaled_int4`, `rt_metal4_bench_moe_postfix`, `rt_metal4_bench_splitkv`, `rt_metal4_bench_gdn_chunkwise`, `rt_metal4_verify_parity`, or the split-kv session.

Source: the local clone of `sbarteau2022/Rust-TS-Tokio-Inference-Engine` at `e2ef7dc5245bcd00abdec78bacff4f7a006b8f55`, read only. Before compiling, `git rev-parse HEAD` in that clone must print that commit, and the SHA-256 of `native/rt/rt_metal4_tensorops.mm` must be `43ebf892fb3c4d7259a103305bef5ed0dc6ef49a75c7b57195d4976775754523` and of `native/rt/rt_metal4_tensorops.h` must be `cfad0279c1b490c1ad335835f547427ae26f7c14725353486f83c079a6475796`. If either check fails, record `SOURCE-REFUSED` and do not compile. Do not copy the two files into this repository. Do not edit the clone.

Driver: `evidence/metal4/m1/probe_main.cc`, SHA-256 `3c347ebb63c72e0c0425270a7ea95456c5d17a6ede1abb73a0d7a29a2c24cd1c`. It calls `rt::rt_metal4_probe()` once and prints `supported`, `has_mtl_tensor`, `compiled_4_1`, and `error`. Compile and link with the flags the source's bench script uses for the `.mm` (`-std=c++20 -O2 -Wall -Wextra -fobjc-arc`), and without MLX. The `.mm` does not reference MLX.

```
clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -c "$SRC/native/rt/rt_metal4_tensorops.mm" -o "$OUT/rt_metal4_tensorops.o"
clang++ -std=c++20 -O2 -Wall -Wextra -I"$SRC/native/rt" -c evidence/metal4/m1/probe_main.cc -o "$OUT/probe_main.o"
clang++ "$OUT/rt_metal4_tensorops.o" "$OUT/probe_main.o" -o "$OUT/rt_metal4_probe" -framework Metal -framework Foundation
"$OUT/rt_metal4_probe"
```

A nonzero compile or link status is the result and is not retried with different flags. The answer is those four lines. What the source does, read before this text and not changed: `get_state` sets `supported` and `compiled_4_1` true after the block-scaled matmul pipeline compiles, and a later failure while compiling the MoE, split-kv, or GDN kernel does not clear those two fields, though `compile_fn` can overwrite `error`. The header comment says the probe compiles all of the kernels. The decision uses the field: the GPU supports the Metal 4.1 tensor ops if and only if the line is `supported=1`. The other three lines are quoted beside it. Stderr is part of the raw output and does not change the field. This yes or no is the gate P2-27 names. This arm takes no timing.

**(c) Discovery parity, then the weights of the real checkpoints.** Debug builds, which is what `cargo test` and `cargo run` do when `--release` is absent. `--offline`, so a crate that is not already cached fails the run instead of being downloaded.

Parity, from the repository root. `<repo>` is that root.

```
cd sandbox/discover/parity && OM_PARITY_OUT=<repo>/evidence/intake/discover/parity/darwin-arm64 cargo test --offline
```

Pass is exit status 0. The criterion is the one already committed in `evidence/intake/discover/parity/CRITERION.txt`: the source's 15 tests pass as found, and the 55 side-by-side cases differ only where that file declares. The test checks the sandbox copies against `sandbox/discover/MANIFEST.sha256` before it compares. The trace's SHA-256 is recorded. It is not required to equal the Linux trace of R-007 (`fe88adb2…86bde`).

Weights, scheme `om-weights-digest-v1`, unchanged. Both checkpoints, because R-008 and the baseline name both:

```
cargo run -p om-server --offline -- intel --model /Users/alexbutkovich/models/Qwen3.5-0.8B-8bit --hash-weights
cargo run -p om-server --offline -- intel --model /Users/alexbutkovich/models/Qwen3.5-0.8B-4bit --hash-weights
```

No other flag. Before each command, record `shasum -a 256` and the byte size of that directory's `model.safetensors`, and the names of every `*.safetensors` in the directory. R-008 does not record the full hash. For the 8-bit command, the file is the one R-008 names only when `model.safetensors` is the directory's only `*.safetensors`, its size is 1,001,176,958, and its SHA-256 begins with `9a887c57` and ends with `e656c`. For the 4-bit command, the only `*.safetensors` must be `model.safetensors`, size 625,229,487, beginning `f5a0d9dd` and ending `c5dd9e`. Any other combination fails the check. The raw output of each command is its full stdout and stderr. If the check fails, the digest is still computed and the ledger says the file is not the one R-008 names. The result is the `weights_digest=` line the command prints, or the refusal it prints. A refusal is not retried. Nothing is keyed on the digest.

- **Reading it.** Bandwidth has no threshold on the value of the rates. The four printed rates are this machine's bandwidth only under the three conditions in (a); otherwise they are quoted and are not the bandwidth. Arm (b) is yes or no by `supported`. Parity passes or fails by the test's exit status. Each digest is the printed hex value or a refusal, and the row says whether that hex equals R-012.
<!-- PREREG:PR-M1-1:END -->

**Amendment 1 (2026-12-13, before any run).** The commit that introduced this block is `a8f1df82009c6c476fd7f74f6bbeccd73c58fa4754380c04e0e15657582f1132`. Pushing it was rejected: `origin/main` had moved to `860ec9d` (P2-26). The rule on a rejected push is to fetch and merge, never to force, so the sitting cannot require `HEAD` to be that commit. The bytes between the markers above are not edited. The sentence in the sitting bullet that requires `HEAD` to be the commit that introduced this block is read with this amendment: the sitting runs when the tree is clean and those bytes are the bytes of `a8f1df8`. A later merge that does not change those bytes does not need another amendment. An edit of those bytes is a new preregistration, and this one is not run.

---

## 7. Benchmark battery against the frontier

Rosters below are **candidates**. Each roster is frozen, with exact versions, flags and machine, inside its preregistration before the first run. Matched model, quantization, prompts and machine. Interleaved rounds. Quiet machine. Every number has a receipt.

### 7.1 Inference and server (PR-INF-1)

| Side | Candidates |
|---|---|
| Apple Silicon | llama.cpp (Metal), MLX-LM / `mlx_lm.server`, vllm-metal, Ollama, LM Studio (MLX) |
| CUDA | vLLM, llama.cpp (CUDA), plus whichever CUDA servers the frontier server audit ranks highest |

The inherited vllm-metal baseline preregistration (arms B0, B1) and the 2026-10-21 scorecards supply the matching protocol and known pitfalls. Their numbers are INHERITED only.

### 7.2 Memory, graphs and KV reuse (PR-MEM-1 to PR-MEM-4)

| Aspect | Candidates |
|---|---|
| KV and prefix reuse | Each roster engine's own prefix or slot cache, used as shipped |
| Retrieval | BM25, dense cosine with the embedding model already used in the schema series, HNSW through Qdrant Edge |
| Graph and agent memory | The strongest open graph-RAG and agent-memory systems named by the frontier harness audit |

### 7.3 Harness (PR-HAR-1)

Roster and task sets come from the frontier harness audit. Constraint already fixed: every arm drives the same model through the same endpoint with the same budgets. The inherited cross-harness campaign (Harness2, DeepSeek harness, PLE probes) defines the receipt normalization to reuse.

### 7.4 Model architecture (PR-ARCH-1 and stretch)

RoPE at matched parameters is the control. The toroidal transformer's published reference output is the reproducibility target for any Rust port of its math.

### 7.5 Statistics (all batteries)

At least 5 interleaved rounds per cell. Median with bootstrap 95% CI. A win requires the CI to exclude parity. Losses and ties are published in the same table. Environment record per run: machine, OS, engine versions, commit, flags, thermal and memory state.

---

## 8. Build plan and task packets

### 8.1 Phases

Each phase ends at a gate. Later phases are decomposed into packets only when the phase before them closes, so the plan cannot drift ahead of the evidence.

| Phase | Name | Exit gate | Tier |
|---|---|---|---|
| 0 | Home, rules and gates | All global gates run in CI and pass on an empty-but-real workspace | T-M1 |
| 0.5 | Intake and deepdive | For each component a phase needs: I1 to I6 closed before that phase's packets are written. Deepdives for A-SCHED, A-ATTN, A-KERN, A-PREFIX and A-DET run first (server first). | T-M1 and cloud sessions |
| 1 | Typed foundation | `om-fixed`, `om-ir`, `om-freeze` green; boundary gates enforced | T-M1 |
| 2 | Engine spine | Control plane and reference oracle ported; G-INF-1 on the oracle; G-DET | T-M1 |
| 3 | Persistence and DAG | `om-store` and `om-dag` ported; G-INF-2, G-MEM-1, G-MEM-2; PR-MEM-1 precondition measured | T-M1, then T-MAC or T-CUDA |
| 4 | Regulator | `om-regulator` and `om-predict` in shadow mode; G-REG-1 to G-REG-4; PR-REG-1 run | T-M1 |
| 5 | Harness | `om-harness` rebuilt in Rust on the engine; G-HAR-1 to G-HAR-5 | T-M1 |
| 6 | Edge and Ares | `om-server`, ts-rs bindings, `apps/ares`; G-APP gates | T-M1 |
| 7 | Metal engine at scale | Native engine certified on the model roster; G-INF-3 to G-INF-6 | T-MAC |
| 8 | Unified loop and batching | PR-SPEC-1, hybrid continuous batching | T-MAC |
| 9 | Batteries | PR-INF-1, PR-MEM-1/2, PR-REG-2, PR-HAR-1, PR-SYS-1 | T-MAC and T-CUDA |
| 10 | CUDA backend | Same ABI, same gates, CUDA side of PR-INF-1 | T-CUDA |
| 11 | Preprint rewrite | Every abstract claim has a MEASURED row | none |
| 12 | Decommission | §12 ticked per repo | none |

Packets from P1-01 on that read source code (P1-01 to P1-08, P2-*) now read from the sandbox and wait for their component's I1 to I6. Their listed source paths say which component and files to intake.

Owner rule carried forward: server first. Phases 2, 3 and 7 are the critical path. Phases 4 to 6 are Rust-only and can proceed on T-M1 while larger hardware is absent.

### 8.2 Packet format (built for local inference)

A packet is one sitting for a local model: one crate or module, one acceptance command, no decisions left open.

```text
ID          P<phase>-<nn>
Goal        one sentence
Tier        T-M1 | T-MAC | T-CUDA
Reads       sandbox paths from a §4.6 record that has closed I1 to I6, or §-anchors of this file (REBUILD)
Writes      exact destination paths in the unified repo; nothing else may change
Contract    types and function signatures to satisfy; rules cited by id
Accept      one command that exits 0, plus the gates that must stay green
Size        target ≤ 400 changed lines; split if larger
Depends     packet ids
Not allowed stubs, canned returns, new dependencies not listed, edits to this file except its own row
```

Workflow: local model builds on a branch → runs Accept → pushes → a different agent reviews (R15) → coordinator runs gates and merges → §8.4 row closed in the same change.

### 8.3 Packets, Phase 0 and Phase 1 (ready to build)

| ID | Goal | Reads | Writes | Accept |
|---|---|---|---|---|
| P0-01 | Create the workspace skeleton with real, empty-of-logic crates that compile and a README that links here | §3.3 | `Cargo.toml`, `crates/*/Cargo.toml`, `crates/*/src/lib.rs`, `README.md` | `cargo build --workspace` |
| P0-02 | `OmError` with `Hole { id, section }` and the hole registry macro | §0.4 | `crates/om-ir/src/error.rs` | `cargo test -p om-ir error` |
| P0-03 | G-BND-1 checker: dependency and file-extension scan | §5.1 | `crates/om-freeze/src/boundary.rs` | `cargo run -p om-freeze -- check boundary` |
| P0-04 | G-HOLE checker: hole ids in code equal §8.6 | §5.1, §8.6 | `crates/om-freeze/src/holes.rs` | `cargo run -p om-freeze -- check holes` |
| P0-05 | G-DOC-1 and G-DOC-3 checkers | §5.1 | `crates/om-freeze/src/doc.rs` | `cargo run -p om-freeze -- check doc` |
| P0-06 | G-PROV and G-SYN checkers | §5.1 | `crates/om-freeze/src/prov.rs` | `cargo run -p om-freeze -- check prov syn` |
| P0-07 | Preregistration freezer: hash a marked block, append to the freeze file, verify | §0.3 | `crates/om-freeze/src/freeze.rs`, `schema/freeze.fbs` | `cargo test -p om-freeze freeze` |
| P0-08 | CI workflow that runs G-RED and every checker | §5.1 | `.github/workflows/gates.yml` | CI green on the branch |
| P0-09 | Environment recorder: machine, OS, toolchain, commit into a FlatBuffers receipt | §7.5 | `crates/om-telemetry/src/env.rs`, `schema/env.fbs` | `cargo test -p om-telemetry env` |
| P0-10 | Read-only audit of Elle `elle_rust_harness` and the AtomaDB engine against §3 contracts; result is rows added to §4 and §10 | Elle, AtomaDB | this file only | reviewer sign-off |
| P0-11 | `sandbox/` intake tool: copy a pinned path set, write the SHA-256 manifest, verify it against the source commit; exclude `sandbox/` from the workspace | §4.0 I1 | `crates/om-freeze/src/intake.rs`, `.gitattributes` | `cargo run -p om-freeze -- intake verify <record>` |
| P0-12 | G-INTAKE and G-PARITY checkers | §5.1 | `crates/om-freeze/src/intake.rs` | `cargo run -p om-freeze -- check intake parity` |
| P1-01 | Port Q32.31 fixed point and CORDIC with their tests | `Rust-TS-Tokio-Inference-Engine/src/cordic.rs`, `cordic_tables.rs`, `src/rt/predict/fixed.rs` | `crates/om-fixed/src/{q3231,cordic,tables}.rs` | `cargo test -p om-fixed` |
| P1-02 | Port golden step and exact integer hyperbolic addresses | `src/rt/golden_step.rs`, `src/rt/free_address.rs` | `crates/om-fixed/src/{golden,free_address}.rs` | `cargo test -p om-fixed` |
| P1-03 | Cross-check Q32.31 geometry against the atoma-rust-runtime implementation (inherited claim: 4.4e-9 agreement over 900 pairs) and record the result in §9 | `atoma-rust-runtime/immune_system/implementation/src/` | `crates/om-fixed/tests/cross_impl.rs` | `cargo test -p om-fixed cross_impl` |
| P1-04 | Typed IR: plan, page ref, step receipt, moved from the ABI mirror with no `String` ids | `src/rt/abi.rs`, `src/rt/plan.rs` | `crates/om-ir/src/{plan,page,receipt}.rs` | `cargo test -p om-ir` and G-BND-1 |
| P1-05 | Typed IR: DAG node kinds, edge kinds, atom identity | `src/rt/ctx_trie.rs` (types only), §3.5 | `crates/om-ir/src/dag.rs` | `cargo test -p om-ir dag` |
| P1-06 | Typed IR: regulator verdict and conviction state types | `src/rt/predict/{law,observe}.rs` (types only), §3.6 | `crates/om-ir/src/regulator.rs` | `cargo test -p om-ir regulator` |
| P1-07 | FlatBuffers schemas moved and compiled in the build | `schema/{kv_blob,predict_receipt,stream}.fbs` | `schema/`, `crates/om-ir/build.rs` | `cargo build -p om-ir` |
| P1-08 | ts-rs export of display types and G-BND-2 | `src/rt/predict/bindings.rs` | `crates/om-ir/src/ts.rs`, `bindings/` | `cargo test -p om-ir export_bindings` |

### 8.4 Packets, Phase 2 (engine spine, ready once Phase 1 closes)

| ID | Goal | Reads (Rust-TS-Tokio-Inference-Engine) | Writes | Accept |
|---|---|---|---|---|
| P2-01 | Port determinism helpers | `src/rt/determinism.rs` | `crates/om-sched/src/determinism.rs` | crate tests |
| P2-02 | Port the exact-prefix block manager with chain hashes | `src/rt/pages.rs` | `crates/om-store/src/pages.rs` | crate tests, G-MEM-1 seed |
| P2-03 | Port page policy (leaf-first LRU default only; experimental arms stay out until §6) | `src/rt/policy.rs` | `crates/om-store/src/policy.rs` | crate tests, G-MEM-2 |
| P2-04 | Port the C ABI header and Rust mirror | `native/rt/rt_abi.h`, `src/rt/abi.rs` | `native/rt/rt_abi.h`, `crates/om-engine-sys/` | `cargo build -p om-engine-sys` **C header ported 2026-12-12 (IR-A-ENG-01).** Rust mirror started the same day: `om-engine-sys` binds `rt_substrate_describe` (§3.4.4). The engine calls are still to do. |
| P2-05 | Port the CPU reference executor, plan validator, SHA-256 and their native tests | `native/rt/rt_reference_executor.cpp`, `rt_plan_validator.*`, `rt_sha256.*`, `rt_attention_reference.*`, `native/rt/tests/` | `native/rt/` | native test script green **Done 2026-12-12 (IR-A-ENG-01), T-CPU.** |
| P2-06 | Port the engine shell (ticketed worker, step receipts) over the reference executor | `native/rt/rt_engine.cpp`, `rt_executor.h`, `rt_internal.h`, `src/rt/engine.rs` | `native/rt/`, `crates/om-engine-sys/src/engine.rs` | reference smoke example, G-DET **C++ shell ported 2026-12-12 (IR-A-ENG-01), T-CPU.** `om-engine-sys` binding still to do. |
| P2-07 | Port page pool, snapshot store and embed pool | `native/rt/rt_page_pool.*`, `rt_snapshot_store.*`, `rt_embed_pool.*` | `native/rt/` | native tests **Done 2026-12-12 (IR-A-ENG-01), T-CPU.** |
| P2-08 to P2-12 | Port the scheduler in five slices: admission; chunked prefill; lazy page assignment; step budget; boundary snapshots | `src/rt/scheduler.rs` (3,555 lines, split by section) | `crates/om-sched/src/` | scheduler tests per slice, G-DET |
| P2-13 | Port model discovery with JSON confined to this one edge crate. It produces `om_ir::model::ModelFacts` (type built 2026-12-12, §3.4.4) and the checkpoint's weight bytes; closes `H-DISCOVER-01` | `src/rt/discover.rs` | `crates/om-discover/` | crate tests, G-BND-1 **Rebuilt 2026-12-13 (IR-A-ADAPT-01 stage I7) and proven at parity (I8, R-007), T-CPU. The hole closes with P2-16.** |
| P2-14 | Port the contract suite and wire G-INF-1 on the oracle | `src/rt/tests.rs`, `src/rt/testdata/` | `crates/om-sched/tests/` | `cargo test --workspace` |
| P2-15 | Accelerator half of the hardware record on macOS: Metal device name, unified-memory flag, recommended working set, largest buffer. Typed in `om-ir`, bound in `om-engine-sys`, printed by `om-server intel` and served on `GET /v1/engine`. **Done 2026-12-12: written on T-CPU, then compiled and passed on the M1 on its first build (R-006).** It narrows `H-ACCEL-01` to the device-budget rule (AI-M0) and to platforms with no probe. New code (REBUILD), Tier T-M1 | §3.4.3, §3.4.4 | `native/rt/rt_accel_metal.mm`, `native/rt/rt_abi.h` and `rt_engine.cpp` (additive), `native/rt/rt_substrate.cpp`, `crates/om-ir/src/substrate.rs`, `crates/om-engine-sys/`, `crates/om-server/src/intel.rs` | `native/rt/tests/run_tests.sh test_substrate` and `cargo test -p om-engine-sys` on the M1 |
| P2-16 | `om-server intel --model <dir>`: hand the discovered model facts and weight bytes to the resolver and print the whole activation | P2-13 output, §3.4.4 | `crates/om-server/src/main.rs`, `crates/om-server/src/intel.rs` | `cargo test -p om-server`, then a run against a real checkpoint on the M1. **Built 2026-12-13 (22 tests in the crate); run on Qwen3.5-0.8B on the M1, R-008** |

### 8.4.1 Packets ready to hand to other agents (2026-12-13)

Written at the owner's request so that several agents can work at once. Each is independent of the others unless "Depends" says so. Rules for every one: work only in this repository; from 2026-12-13 a submission is pushed to a branch named `submit/<topic>` and reaches `main` only by the certifier's merge (never push to `main`, never force a push to any branch); change only the paths under "Writes", plus this packet's own row and one row in §11; never push to a source repository; no stubs, no code without a consumer, fail loud; read `git status` before every commit; on a rejected push, fetch and merge, never force. An agent that reviews must not be the one that wrote the code (R15). "Where" says which machine: the cloud packets can run in parallel; the M1 has one session, so its packets run one at a time and after the baseline run in progress.

| ID | Goal | Where | Reads | Writes | Done when | Depends |
|---|---|---|---|---|---|---|
| P2-17 (**submitted 2026-12-13, accepted in part**: two findings, both fixed by the author; W1 to W4 of `evidence/review/discover-R15.txt` supplied 2026-12-13, Part 3; packet closed, the findings named there remain for the author and owner) | R15 independent review of model discovery and the model report: find wrong descriptions, unchecked inputs, refusals that do not name the cause, tests that prove less than they say | cloud | `crates/om-discover/`, `crates/om-server/src/intel.rs` and `main.rs`, `crates/om-ir/src/model/`, `evidence/intake/discover/AUDIT.txt` | `evidence/review/discover-R15.txt` (findings with file and line, severity, and a failing test or exact input for each) | every finding is reproducible from the file alone; no code is changed by the reviewer | none |
| P2-18 (**submitted 2026-12-13, accepted as a reading with no finding**; W1 and W6 of `evidence/review/intel-R15.txt` supplied 2026-12-13, Part 3; packet closed, the saturation decision remains the author's) | R15 independent review of the resolver and its 19 rules: each rule's arithmetic re-derived by hand against §3.4.4, each evidence label checked | cloud | `crates/om-intel/`, §3.4.4 | `evidence/review/intel-R15.txt` | as P2-17 | none |
| P2-19 (**submitted 2026-12-13, one finding, fixed**; the C++ core reviewed at line level 2026-12-13, W1 and W3 of `evidence/review/engine-core-R15.txt` supplied, Part 4; packet closed, F11, F12 and F17 stay open under Q8, S7 and S1) | R15 independent review of the engine core intake | cloud | `native/rt/`, `sandbox/engine-core/`, `evidence/intake/engine-core/AUDIT.txt` | `evidence/review/engine-core-R15.txt` | as P2-17; `native/rt/tests/run_tests.sh` still passes untouched | none |
| P2-20 | Intake stages I1 to I4 for the row-sharing quantized matmul (`native/rt/rt_qmv_rows.cpp`, `.h` and its tests at `e2ef7dc524`): sandbox copy with manifest, code audit, structure audit, language decision. Includes K-E2: read MLX 0.32.5's `quantized_matmul` Metal kernels and state, with file and line, whether the affine scale is already factored out of the inner product | cloud (reading; it cannot be compiled off macOS) | the source files; MLX at tag v0.32.5 | `sandbox/qmv-rows/` with `MANIFEST.sha256`, `evidence/intake/qmv-rows/AUDIT.txt`, a record row in §4.6 | manifest verifies; every finding has a line number and a label (read, derived or hypothesis) | none |
| P2-21 (**submitted and reviewed 2026-12-13**, IR-A-MLX-01; corrections C1 to C7 applied 2026-12-13) | Intake stages I1 to I4 for the MLX model executor (`rt_mlx_model_executor.cpp`, `.h`, `rt_mlx_executor.*`), the file that would close `H-KERNEL-01`. The audit must list every lazy graph build and `mx::eval` site with what is rebuilt per step, every silent fallback, and every place a kernel choice depends on a transient shape (K-R3, K-R4, K-R6 of §3.4.5) | cloud (reading) | the source files, §3.4.5 | `sandbox/mlx-executor/`, `evidence/intake/mlx-executor/AUDIT.txt`, a record row in §4.6 | as P2-20 | none |
| P2-22 (**submitted 2026-12-13, not accepted as submitted; rewritten the same day as scheme `om-weights-digest-v1`**; R15 of the rewrite found two defects, both fixed: a same-length header edit was hashed under the header discovery had read, and a weight file with no tensor was given a digest. `evidence/review/weights-digest-R15.txt`. The M1 run on Qwen3.5-0.8B is P2-24) | A weights digest for checkpoint identity (audit finding D13, which §3.4.5 makes a blocker for any persistent store): one SHA-256 over every tensor's name, element type, shape, length and data, in name order across all weight files, reported by `om-server intel --model DIR --hash-weights`; never computed unless asked, since it reads every byte | cloud | `crates/om-discover/src/{checkpoint,safetensors}.rs`, §3.4.4 | `crates/om-discover/src/digest.rs`, its tests, the flag in `crates/om-server/src/{main,intel}.rs` | `cargo test --workspace` and clippy clean; tests use the format cases already in `tests/checkpoint_dir.rs`; the M1 run on Qwen3.5-0.8B is then a P2-24 item | none |
| P2-23 (**submitted 2026-12-13, not accepted; superseded by §3.4.6 and P2-29 to P2-31**; the submission is kept as the parity reference `sandbox/tokenizer/reference/`, `evidence/review/tokenizer-R15.txt`) | Tokenizer and chat template at the server edge (`H-TOKENIZER-01`): intake first (the source has none in Rust; candidates are the `tokenizers` crate and a template renderer), then load `tokenizer.json` and `chat_template.jinja` from a checkpoint directory, with token counts for the PR-BASE-1 prompts equal to what mlx-lm reported (1,093 and 4,028 on Qwen3.5-0.8B) | cloud, checked on the M1 | §3.4.2, the checkpoint's tokenizer files | a new edge crate `crates/om-tokenizer/` (outside the model boundary, as `om-discover` is) | the two token counts match on the real tokenizer files; a missing or malformed file is a refusal naming it | none |
| P2-24 (**run once 2026-12-13 at `67c0aa8`, R-014 to R-017; the sitting was reviewed and accepted**) | M1 measurements, one sitting each, protocol written into §6 before the run: (a) K-E1, the machine's memory bandwidth with the published STREAM benchmark built from its source; (b) K-E6 part one, `rt_metal4_probe` from the source engine built on the M1, reporting whether its GPU supports the Metal 4.1 tensor ops; (c) the parity crate (`cd sandbox/discover/parity && cargo test`) and the weights digest of P2-22 on the real checkpoint | M1 | §3.4.5, §6 | ledger rows in §9; evidence files committed from the M1 only on the owner's word there | each row has its command, commit and raw output | (c) on P2-22 |
| P2-25 | Baseline evidence into the repository: copy the raw mlx-lm and oMLX outputs behind R-009 and R-010 (and the Amendment 2 run) from `~/baselines/results/` on the M1 into `evidence/baselines/m1/` with a manifest, leaving out the API key file | M1, on the owner's word | `~/baselines/results/` | `evidence/baselines/m1/` **Done 2026-12-13: 171 files, 1.2 MB (165 raw outputs, four driver scripts, a README and the manifest); the API key is absent and one device identifier is redacted.** | manifest verifies; the ledger rows point at the committed files | the Amendment 2 run |
| P2-26 | Documentation check on the Metal 4.1 tensor API, answered from Apple's documentation and headers with links: which tile sizes `matmul2d` accepts for int4 block-scaled operands (is an 8-row tile allowed); whether the destination must be cleared before each run; what the execution modes are and what they change; which block sizes the scale plane allows. Submitted 2026-12-13; R15 review owed | cloud | `evidence/intake/metal4-splitkv/AUDIT.txt`, Apple's Metal Performance Primitives documentation | `evidence/intake/metal4-splitkv/API_NOTES.txt` | each question is answered with a link, or "the documentation is silent"; no code | none |
| P2-27 | Intake stages I1 to I4 for the Metal 4.1 tensor ops file (`rt_metal4_tensorops.mm`, `.h`, `tests/bench_m4_splitkv_vs_sdpa.cpp`, `run_m4_splitkv_bench.sh`): sandbox copy with manifest, the existing read audit extended to the matmul, MoE and GDN kernels, and a written preregistration (in §6, before any timing) for the two measurements the audit asks for: GPU time with the stage 2 dispatch removed, and the bare block-scaled int4 product at the 16 by 64 by 256 tile in GB/s | cloud for the intake; the measurements run on the M1, the only machine (owner 2026-12-13: the M5 Pro of the source's run is gone), and only if P2-24 b finds its GPU supports the tensor ops; the bf16 arm is measured again on the M1 in the same run, and the M5 Pro figures stay INHERITED and are not compared with M1 figures; contexts 2k, 8k and 32k (at 128k the bf16 K/V of this shape is 268 MB per layer, too much beside everything else on 8 GB); timing runs never overlap a baseline server run on that machine | the source files, the audit | `sandbox/metal4/`, the audit file, §4.6 row, the §6 block | manifest verifies; the preregistration is frozen before a run; the rewrite of the kernel (in-split accumulation, two-pass reduce, full tile) is not started in this packet | P2-26 helps |
| P2-28 | The baseline runs as one script in the repository: build the PR-BASE-1 prompts from a named commit, run mlx-lm and oMLX per the protocol and its amendments, write raw outputs and a summary with hashes; a refused request is reported and ends that cell, never retried | M1 | PR-BASE-1 in §6, the two driver scripts now in `~/baselines` on the M1 | `scripts/baselines/` (shell; outside `crates/` and `native/`) | running it on the M1 reproduces the cell layout of R-009 and R-010 | P2-25 |
| P2-29 (**done 2026-12-13**: two submissions by another agent not accepted, then rebuilt on the M1 on the owner's instruction and merged from `submit/transducer` at `79cb634` after an independent review that found one fault (NFC tables newer than the reference's; fixed); `evidence/review/transducer-R15.txt` part 3, ledger R-019) | Typed vocabulary at the edge (§3.4.6 items 1 and 2): the description the compiler of P2-30 takes, not a runtime table. Build and test, not audit only. Add `om_ir::text::Vocabulary` (no `String` op, no JSON) and `om_discover::vocabulary(dir)` that reads `tokenizer.json` and `tokenizer_config.json` into it. Every normalizer, pre-tokenizer, model type and added-token flag the build does not implement is a refusal naming it. The vocabulary carries a digest of its own content, so a store can key on it as it keys on the weights digest. First family: what Qwen3.5-0.8B's files state | cloud, then the M1 | §3.4.6, `crates/om-discover/src/cfg.rs` for the refusal form, the real tokenizer files of Qwen3.5-0.8B (on the M1 in `~/models/`; their SHA-256 recorded in a testdata MANIFEST if copied) | `crates/om-ir/src/text/`, `crates/om-discover/src/vocabulary.rs`, tests | reads the real files; counts of pieces, merges and added tokens equal the reference's; each unimplemented step refused by a test on an edited real file; fmt, clippy, workspace tests clean; no new third-party crate in the workspace | none |
| P2-30 (**done 2026-12-13**: two submissions by another agent not accepted, then rebuilt on the M1 on the owner's instruction and merged from `submit/transducer` at `79cb634` after an independent review that found one fault (NFC tables newer than the reference's; fixed); `evidence/review/transducer-R15.txt` part 3, ledger R-019) | The one transducer and its compiler (§3.4.6 items 4 and 6): `crates/om-transduce`, pure, inside the boundary: `compile(&Vocabulary) -> TransducerProgram` and one run loop for ingress and incremental egress, with the receipt. Rules AI-X1 and AI-X2 in `om-intel`, so that `om-server intel --model` reports the tokenizer class, the program digest, or `H-TOKENIZER-01` naming the unsupported step. No per-family code path. Parity harness `sandbox/tokenizer/parity/` (its own workspace) runs it beside `sandbox/tokenizer/reference/` | cloud, then the M1 | §3.4.6, P2-29, `sandbox/discover/parity/` as the model of a parity harness | the crate, the harness, `evidence/intake/tokenizer/parity/CRITERION.txt` written before the first run, then the receipt | G-TX-1 to G-TX-4 and G-TX-6: ids identical to the reference on the corpus (the PR-BASE-1 prompts give 1,093 and 4,028), both round-trip laws, no forbidden dependency, every refusal named | P2-29 |
| P2-31 | Typed spans and the template (§3.4.6 items 3 and 5): `om_ir::text::{Span, SpanKind, Template}`, span identity by the source's chain, and chat messages rendered to ids with their spans. Opens `/v1/completions` and `/v1/chat/completions` in `om-server` up to the engine hole | cloud, then the M1 | §3.4.6, `Rust-TS-Tokio-Inference-Engine` `docs/RT_CONTEXT_TRIE_DESIGN.md` L1 and `src/rt/ctx_trie.rs` (read only), the owner's answer to Q15 | types, renderer, routes, tests | the rendered ids for a fixed set of conversations equal the reference's `apply_chat_template` output recorded on the M1 with mlx-lm; G-TX-5; the routes answer `H-ENGINE-01`, no longer `H-TOKENIZER-01` | P2-30, Q15 |
| P2-32 | Independent review, with fixes and tests, of the engine core change of 2026-12-13 (`bac6cac`): completion mode, fault hooks, pin and unpin without allocation. Read `native/rt/rt_engine.cpp` (worker, completer, mode setter, shutdown order), `rt_page_pool.cpp` (pin, unpin, the tally), `rt_abi.h` (the completion section), `rt_testing.h`, `test_completion.cpp`, `test_fault.cpp`. Look for: a path that leaves a callback undelivered or delivers it twice; a shutdown or mode change that can hang; a path that leaves a tally nonzero; a claim in the header the code does not keep. Fix what is wrong with a test that fails before the fix | cloud (Linux) and the M1 | this row, audit F11, F12, F17, `evidence/review/engine-core-R15.txt` part 5 (the author's account and its stated limits) | `evidence/review/engine-core-R15.txt` part 6, fixes with tests, pushed to main | every finding has a severity, a file and line, and either a fix with a failing-then-passing test or a reason it stands; 12 native suites and parity pass on both machines; the two untested limits in part 5 are either tested or confirmed untestable | none |
| P2-33 | Intake stages I1 to I4 for paged attention: `rt_paged_sdpa.cpp`, `.h` and `rt_paged_attention.metal` at `e2ef7dc524`. The MLX executor calls them and they have no record. Sandbox copy with manifest, code audit, structure audit (what it assumes about page size, masks, element types and reduction order; what it shares with `rt_metal4_tensorops`), language decision | cloud (reading; it cannot be compiled off macOS) | the source files; `evidence/intake/mlx-executor/AUDIT.txt` | `sandbox/paged-attention/` with `MANIFEST.sha256`, `evidence/intake/paged-attention/AUDIT.txt`, a record row in §4.6 | manifest verifies; every finding has a line number and a label (read, derived or hypothesis) | none |
| P2-34 | The kernel registry as typed code (§3.4.5 rules K-R1, K-R3, K-R6, K-R7). `om_ir::kernel`: the registry entry (operation, layer kinds, weight format, element types, row band, context band, backend, device capability, row-invariant flag) as closed enums, no strings as ids. `om_intel`: the variant for (band, request) as a pure function over a registry; a band with no entry returns `Hole(H-KERNEL-01)` with the band in the message; `intel --model` prints per operation which bands have a variant. The registry ships EMPTY of throughput kernels (none has passed intake); the tests use the one real entry that exists, the CPU reference oracle | cloud or M1 | §3.4.5, §3.4.4, `crates/om-intel/src/resolve.rs` | `crates/om-ir/src/kernel.rs`, `crates/om-intel/src/kernels.rs`, their tests, the `intel` printout in `om-server` | fmt, clippy, workspace tests; a property test that the choice does not change with call order or repeated calls; no entry is invented for a kernel that is not in `native/` | touches `om-ir`: stay inside `kernel.rs` (P5-04 owns `harness.rs`) |
| P2-35 | Stages I5 and I6 of IR-A-MLX-01: the frontier read for a persistent step program (compiled or cached graphs in MLX 0.32.5, the Metal 4 ML command path, what llama.cpp and MLC do), merged into `FRONTIER.md`, and a written decision between the routes of §3.4.5 for removing the lazy graph build, with the measurement that decides it written as a preregistration in §6. No code | cloud | §3.4.5, `evidence/intake/mlx-executor/AUDIT.txt`, `/frontier-deepdive-method` rules in §4.7 | `FRONTIER.md`, the IR-A-MLX-01 row in §4.6, one §6 block | every summary carries its metadata block; the decision cites audit lines; the preregistration states its kill criterion | none |
| P2-36 | M1 measurements for the kernels, one sitting each, each under a protocol written into §6 first: (a) the MLX executor's step split into graph build, dispatch and kernel time on Qwen3.5-0.8B; (b) K-E3, `qmv_rows` for rows 1 to 32 against one-row calls, with the bitwise row check; (c) the two Metal split-KV timings preregistered by P2-27 | M1 only, one job at a time, never beside a baseline server run | the certified intakes of P2-20, P2-27, P2-33 | `evidence/m1/<measurement>/`, ledger rows in §9 | raw outputs and hashes committed from the Mac; each figure labelled MEASURED with its commit | P2-20, P2-27, P2-33 certified; (a) also needs P2-35 |
| P5-01 (**stage I1 and slices a and b accepted 2026-12-13**, record IR-C-HAR-01, `evidence/review/harness-intake-R15.txt`; slices c, d and e accepted the same day; stages I1 to I4 complete) | Intake stages I1 to I4 for the research-grade harness (`research-grade-harness/` of MetaHackathon at `3a2ceca9f1`, 10,433 lines of Rust), one record IR-C-HAR-01, one sandbox copy made once, the audit submitted in five slices so each is small: (a) `engine.rs`, `receipt.rs`, `gate.rs`, `mode.rs`, `session.rs`, `sqlite_sink.rs` and the tests `engine_n3.rs`, `implementation.rs`; (b) `lanes.rs`, `mission.rs`, `runbook.rs`; (c) `capability.rs`, `registry.rs`, `plugins.rs`; (d) `mcp_client.rs`; (e) `rsi.rs`, `fep.rs`, `active_inference.rs`, `superposition.rs`, `evolution.rs`, `recursive.rs`, `distillation.rs`, `judge.rs` and the rest. The source's own tests are run in the sandbox and the result recorded, red or green. Anything behind the `synthetic-scaffold` feature is named and marked as not crossing (§0.4) | cloud | the source directory, its `NO-SYNTHETIC-BENCHMARKS.md` and `MATH-INVARIANTS.md` | `sandbox/harness/` with `MANIFEST.sha256`, `evidence/intake/harness/AUDIT.txt`, a record row in §4.6 | manifest verifies; each slice states the contract of its modules (inputs, outputs, invariants, failure modes) and a disposition per finding; no workspace code | none |
| P5-02 (**submitted and accepted 2026-12-13**: rebuild harness-core's budget and checkpoint design and harness-tools' path jail, port no code, leave crypto and server, send dhng to the geometry intake) | Read audit of the Elle Rust harness (`elle_rust_harness/crates/{harness-core,harness-crypto,harness-dhng,harness-server,harness-tools}` at `7cd7236caa`): per crate, what it does, which parts repeat P5-01's modules and which add something, with a port, rebuild or leave decision each. This is the harness half of P0-10 | cloud | the five crates; P5-01 slice (a) | `evidence/intake/harness/ELLE_SURVEY.txt`, the Elle row of §4.2 | every statement has a file and line | P5-01 a |
| P5-03 (**submitted and accepted 2026-12-13**, merged at `409289e`: `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`, 110 rules of which 52 carried, 11 not carried and 47 for the owner to decide, and 52 defects of the Python loop) | Read audit of the PLE-Harness agent loop and tool protocol (`agent.py`, `serve.py`, `taskbridge.py`, `frontier/`, at `8dc2ff0b39`). Python does not cross, so the output is the contract a Rust loop must meet: turn structure, tool call format, finish rule (G-HAR-3), budgets, context carving, each with file and line | cloud | those files | `evidence/intake/harness/PLE_LOOP_CONTRACT.txt`, the PLE row of §4.2 | every rule has a file and line; rules that exist only for the competition scorer are marked as not carried | none |
| P5-04 | Typed harness IR: plan, step, tool call, receipt and verdict as typed structs in `om_ir::harness`, with identities as fixed-size digests, no `String` ids, and the FlatBuffers schema for the receipt. Built from what P5-01 a found, not from memory of the source | cloud or M1 | the certified slice (a) of the audit, §3.6 | `crates/om-ir/src/harness.rs`, `schema/harness_receipt.fbs`, tests | fmt, clippy, workspace tests; a round trip test on receipts taken from the sandboxed source's own test run | P5-01 a certified; stay inside `harness.rs` (P2-34 owns `kernel.rs`) |
| P5-05 | The fail-closed engine and receipts rebuilt as `crates/om-harness` (stage I7 for slice a), with the first two gates as tests and the parity run (I8) against the sandboxed source's own engine tests. G-HAR-1: with no live executor no PASS receipt can be minted. G-HAR-2: a run re-executed from its receipts reaches the same typed decisions and deliverable hashes | cloud or M1 | P5-01 a, P5-04 | `crates/om-harness/`, `evidence/intake/harness/parity/` | fmt, clippy, workspace tests; the parity receipt; a missing executor is a refusal that names its hole, with a new row in §8.6 | P5-01 a and P5-04 certified |

**Batches (owner, 2026-12-13).** The packets above are handed out as two sets, each submitted in batches to the engine thread, which audits and certifies before the next batch starts. *Kernel set* (the owner's agent): batch K-A is P2-20, P2-27 and P2-33 (three intakes, reading only); batch K-B is P2-34 and P2-35; batch K-C is P2-36 on the M1, after K-A is certified. *Harness set* (a second agent): batch H-A is P5-01 a and b with P5-03; batch H-B is P5-01 c, d and e with P5-02; batch H-C is P5-04 and P5-05, after H-A is certified. Intake comes before code in both sets: the two submissions rejected on 2026-12-13 both wrote code first.

**What a batch must pass before it is submitted** (the agent runs this itself; the certifier runs it again): `cargo fmt --all --check`; `cargo clippy --workspace --all-targets -- -D warnings`; `cargo test --workspace`, with the test count quoted from the output, not from memory; `native/rt/tests/run_tests.sh` if C++ changed; every new sandbox manifest verifies against the source commit; a search of the files the batch added for `placeholder`, `for now`, `todo`, `unimplemented` and `unwrap_or_default` finds nothing; no file is named after a packet or a session; each packet's own row and one §11 row are updated. The certifier then checks cited files and lines against the source, that tests prove what their names say on real inputs, and placement under §3.3.

### 8.5 Epics for later phases (decomposed when their phase opens)

- **Phase 3.** SSD tier and disk blobs; embedded graph store adapter and the schema series; receipts store; typed DAG from the trie; trace recorder for PR-MEM-1; ORACLE and headroom tooling; crash-safe map and WAL ideas from atoma-rust-runtime.
- **Phase 4.** Conviction law with Amendment A1 applied; prediction operator; free-energy ledger; outcome ledger with scars; drift estimator; shadow mode; ρ̂ estimator.
- **Phase 5.** Fail-closed engine, receipts, lanes, missions, capability registry, MCP client from research-grade-harness; agent loop and tool protocol rebuilt from the PLE design; context carving; replay; PLE sub-profile; self-improvement ledger.
- **Phase 6.** Process edge; stream frames; generated bindings; front end moved to `apps/ares`; receipt-linked UI.
- **Phase 7.** MLX model executor, S1 paged decode, quantized kernels, Metal 4.1 kernels (gated off until their own gate passes), vision capability in the executor, model roster certification.
- **Phase 8.** Row-invariant kernels; packed ragged forward; unified loop; two governors; dynamic batch band.
- **Phases 9 to 12.** As in §8.1.

### 8.6 Hole registry

Every unbuilt capability that code can reach has a row here and a variant in `om_ir::HoleId`. G-HOLE (checker not built yet, P0-04) keeps the two equal.

| Hole | Specified in | What is missing | Filled by |
|---|---|---|---|
| H-ENGINE-01 | §3.4 | No execution engine is linked into `om-server`; generation answers 501 | Phase 2 engine spine (P2-04 to P2-14) and the S3 planner |
| H-TOKENIZER-01 | §3.4.2, §3.4.6 | The chat template and typed spans (§3.4.6 items 3 and 5), so the OpenAI-compatible text routes still answer 501. The typed vocabulary and the transducer exist since 2026-12-13 for the one tokenizer shape of Qwen3.5 (NFC, the seven-alternative split rule, byte-level BPE, added tokens); every other normalizer, split pattern, model type or option is refused under this id, naming the step | P2-31; a second tokenizer class when a model needs one |
| H-DISCOVER-01 | §3.4.4 | Model facts and weight bytes read from a checkpoint and handed to the resolver. The reader (`om-discover`) and the hand-over (`om-server intel --model`) exist since 2026-12-13, run on the cloud host against a real configuration with no weight file. A real checkpoint was read on the M1 (R-008), so the build is done; the id remains the answer a serving activation gets for a directory with no weight file | Built (P2-16, R-008) |
| H-KERNEL-01 | §3.4.4 | No throughput kernel set is registered. Every serving activation answers this | Phase 7 (MLX and Metal intake) |
| H-ACCEL-01 | §3.4.4 | Two things. The device budget when the operator states none: the rule that would supply it (AI-M0) is designed, not built. And the accelerator probe on every platform but macOS, where no probe is written | AI-M0 after Q10 and a device kernel set; a probe per further platform (CUDA with Phase 8) |
| H-CALIB-01 | §3.4.4 | Working memory and step costs measured at attach. An activation with no stated working reserve answers this | Stage 2 of §3.4.4, after the engine link |

---

## 9. Results ledger

Append only. Only **MEASURED** rows count as results of this system.

| Row | Date | Claim | Label | Tier | Commit | Evidence | Reproduce |
|---|---|---|---|---|---|---|---|
| R-001 | 2026-12-12 | The refactored engine core (IR-A-ENG-01) matches its source: the source's eight native suites pass unmodified against it, and a 286-line trace of tokens, receipts, logits bits, page and snapshot bytes and refusal codes is byte-identical (trace sha256 `a19f087d…bfa35`). | MEASURED | T-CPU (cloud, Linux x86_64, g++ 13.3) | `4454d60` | `evidence/intake/engine-core/parity/linux-x86_64/` | `native/rt/tests/run_parity.sh` |
| R-002 | 2026-12-12 | Engine-shell cost per decode step grows linearly with context on the CPU oracle (one sequence, page_tokens 16, medians of 199 steps, 3 rounds): 5 to 6 µs at context 0, 17 to 18 µs at 1,024, 84 to 96 µs at 8,192, 303 to 318 µs at 32,768, of which about 75 µs is the receipt hash. **This is not a model throughput number**; the executor is the oracle and the machine is not Apple silicon. | MEASURED | T-CPU (cloud, Linux x86_64, 4 cores) | `4454d60` | `evidence/intake/engine-core/timeline/linux-x86_64.txt` | `native/rt/tests/run_step_timeline.sh` |
| R-003 | 2026-12-12 | On the owner's M1 (Apple M1, 8 cores of which 4 performance, 8 GB, macOS arm64, Apple clang 21): nine of ten native suites passed as committed under ASan and UBSan; `test_substrate` did not compile (audit F18, fixed). Intake parity re-run on the M1 passed: P1 29 files, P2 8 of 8 source suites, P3 286 trace lines identical between source and refactor (trace sha256 `56524f20…265f2`). `cargo test --workspace` 16 of 16. The hardware record read the machine correctly (`os=2 arch=2 logical_cores=8 perf_cores=4 memory_bytes=8589934592 page_bytes=16384 cpu="Apple M1"`). The run needed a `sha256sum` shim (F19, fixed). | MEASURED | T-M1 | `46f5f86` (before the F18 and F19 fixes) | reported by the on-device session; the parity receipt for this host is produced by the script after the fix | `native/rt/tests/run_tests.sh`, `run_parity.sh` |
| R-004 | 2026-12-12 | Engine-shell cost per decode step on the M1 (CPU oracle, one sequence, page_tokens 16, medians, 3 rounds): 3 to 8 µs at context 0, 11 to 14 µs at 1,024, 57 µs at 8,192, 223 to 227 µs at 32,768, of which 87 µs is the receipt hash and 74 to 75 µs `rt_submit`. The idle gap between steps (the probe's own turnaround, not an engine property) rises from 5 to 17 µs at context 0 to 87 to 90 µs at 32k. **Not a model throughput number.** | MEASURED | T-M1 | `46f5f86` | `evidence/intake/engine-core/timeline/m1.txt` (condensed transcription; the device holds the full lines) | `native/rt/tests/run_step_timeline.sh m1` |
| R-005 | 2026-12-12 | After the F18 and F19 fixes, on the owner's M1 with the scripts exactly as committed (no shim, no compiler wrapper): all ten native suites pass under ASan and UBSan, including `test_substrate` (`os=2 arch=2 logical_cores=8 perf_cores=4 memory_bytes=8589934592 page_bytes=16384 backends=1 known=15 cpu="Apple M1"`); intake parity passes (P1 29 files, P2 8 of 8, P3 286 lines, trace sha256 `56524f20…265f2`, the same hash as R-003); `run_step_timeline.sh m1` exits 0. | MEASURED | T-M1 | `b19180f` | `evidence/intake/engine-core/parity/darwin-arm64/` (`RECEIPT.txt`, `suites.txt`, the two traces), committed from the M1 at `8c8e7c3` on the owner's word | `native/rt/tests/run_tests.sh`, `run_parity.sh`, `run_step_timeline.sh m1` |
| R-006 | 2026-12-12 | AtomaIntelligence and the accelerator record on the owner's M1, sources and scripts exactly as committed (macOS 27.2.1, Apple clang 21.0.0, rustc 1.100.1). `rt_accel_metal.mm` compiled on its first build; `run_tests.sh` 10 of 10 under ASan and UBSan, with `accel kind=1 unified_memory=1 working_set_bytes=5726633984 max_buffer_bytes=4294967296 known=7 name="Apple M1"`; `cargo test --workspace` 46 of 46; `om-server intel` resolves class `macos/arm64`, the oracle usable by ledger row R-003 and `edge_threads=6`; the server starts, logs the machine and accelerator, serves both on `GET /v1/engine` and exits 0 on SIGTERM; `run_step_timeline.sh m1` exits 0 (round 3 shell cost per step: 3.2 µs at context 0, 10.6 µs at 1,024, 57.8 µs at 8,192, 224.8 µs at 32,768, in line with R-004). | MEASURED | T-M1 | `c8c8062` | Committed from the M1 at `8c8e7c3` on the owner's word: `evidence/intel/m1/` (`intel.txt` sha256 `943f8ab7…ca74`, `engine.json` `5bf4a972…e49e`, `run_tests.txt` `d3c5cb93…03cf`, `cargo_test.txt` `15c0cd8d…2c44`, `server_start.txt` `28e3934d…5408`, `toolchain.txt` `35ecd658…f80e`) and `evidence/intake/engine-core/timeline/m1.txt` (`aab20010…2658`) | `native/rt/tests/run_tests.sh`; `cargo test --workspace`; `cargo run -p om-server -- intel`; `native/rt/tests/run_step_timeline.sh m1` |
| R-007 | 2026-12-13 | The rebuilt model discovery (IR-A-ADAPT-01) matches its source wherever the source was right. 55 inputs through both: 33 identical (every layer descriptor field, model scalar and weights scalar, floats by their bits; refusals by both), 22 different exactly as declared beforehand, each an audit finding the rebuild fixes (a mistyped field accepted, an unstated element type filled in, a position scheme invented, state arithmetic that overflows, a linked weight file left out of the fingerprint). The source's own 15 tests pass as found. No tolerance. | MEASURED | T-CPU (cloud, Linux x86_64, rustc 1.97.0, debug build) | `852e5a3` | `evidence/intake/discover/parity/` (trace sha256 `fe88adb2…86bde`) | `cd sandbox/discover/parity && OM_PARITY_OUT=<dir> cargo test` |
| R-008 | 2026-12-13 | AtomaIntelligence read a real checkpoint with its weight files on the owner's M1 and resolved a plan for it. `cargo test --workspace`: 110 of 110 on macos/arm64. `om-server intel --model` on Qwen3.5-0.8B (`mlx-community/Qwen3.5-0.8B-8bit` at revision `87e768fb…c5758`, `model.safetensors` sha256 `9a887c57…e656c`, 1,001,176,958 bytes; `-4bit` at `da28692b…c7462`, sha256 `f5a0d9dd…c5dd9e`, 625,229,487 bytes): read as `qwen3_5_text`, listed family, 24 layers (6 full attention, 18 gated-delta, dense feed-forward), recurrent state 5,050,368 elements per sequence, element type bf16; 847 tensors, tensor bytes 1,001,071,296 (8-bit) and 625,124,032 (4-bit); loader descriptor formed with prefix `language_model.`, 8 and 4 bits, groups of 64, and its rules hold. Verify plan at 8,192 tokens, 4 GiB budget and 512 MiB reserve stated: oracle kernel set, f32 storage, page 393,216 bytes, 15 running sequences, 8,016 pages, 30 snapshots, identical for both quantizations. Serve with the same inputs: not resolved, `H-KERNEL-01`. No model was run and this is not a throughput number | MEASURED | T-M1 (Apple M1, 8 GB, macOS, debug build) | `803cbcf` | Command output as reported from the M1; not yet committed as an evidence file from that machine | `om-server intel --model ~/models/Qwen3.5-0.8B-8bit --purpose verify --context 8192 --device-budget 4GiB --working-reserve 512MiB` |
| R-009 | 2026-12-13 | Baseline, not this system (PR-BASE-1): mlx-lm 0.32.2 (`mlx` 0.32.5) on the owner's M1 with Qwen3.5-0.8B at the revisions of R-008, one stream, raw prompt, 256 new tokens, temperature 0, median of 5 (lowest to highest), as `mlx_lm.generate` reports. 8-bit: 1,093-token prompt 919.0 prompt tok/s (872.9 to 939.9), 58.4 generation tok/s (56.9 to 60.8), 1.811 GB peak; 4,028-token prompt 961.5 (933.0 to 967.5), 56.0 (54.5 to 59.3), 2.055 GB. 4-bit: 1,093 tokens 952.7 (951.9 to 957.9), 100.7 (99.9 to 101.1), 1.519 GB; 4,028 tokens 951.3 (950.6 to 951.7), 92.7 (92.4 to 93.3), 1.679 GB. All 20 measured runs produced 256 tokens. The model is reloaded on every run; time to first token is not reported; swap rose from 0 to 722 MB over the session with the Claude desktop app and Chrome open. oMLX 0.8.5 at default settings refused every request (HTTP 507, memory guard), so it has no numbers in this row | MEASURED (baseline) | T-M1 (Apple M1, 8 GB, AC power) | `651cb11` (protocol and prompt source) | Raw tool outputs in `evidence/baselines/m1/mlx-lm/` (manifest `evidence/baselines/m1/MANIFEST.sha256`); prompt sha256 `e1bea19b…f09319` (1k), `9a201895…feec2b` (4k) | `mlx_lm.generate --model <dir> --prompt - --ignore-chat-template --max-tokens 256 --temp 0 < prompt_1k.txt` (and `prompt_4k.txt`) |
| R-010 | 2026-12-13 | Baseline, not this system (PR-BASE-1, Amendment 1): oMLX 0.8.5 with `--memory-guard aggressive` on the owner's M1, same checkpoints, prompts and open apps as R-009, `/v1/completions`, 256 new tokens, temperature 0. 20 of 24 requests answered, each with 256 tokens; 4 on the 8-bit model were stopped by oMLX's memory guard. Generation tok/s, median of the completed measured runs (lowest to highest): 8-bit 56.89 (55.26 to 61.61, 3 of 5 runs) at 1,093 prompt tokens and 56.16 (52.81 to 58.94, 4 of 5) at 4,028; 4-bit 91.60 (90.78 to 95.99) and 84.06 (83.76 to 86.24), 5 of 5 each. Prompt tok/s and time to first token are NOT comparable with R-009: oMLX's prefix cache reused 1,092 of 1,093 or 2,048 of 4,028 prompt tokens in every measured run. The only uncached prefills are the two 1k warm-ups: 570.09 tok/s (8-bit, straight after load) and 883.53 (4-bit). Peak memory is not reported by its API. Its built-in benchmark ended in error (memory guard) with no results, so the check against the published oMLX figures could not be made. Nothing was retried | MEASURED (baseline) | T-M1 (Apple M1, 8 GB, AC power) | `ff75526` | Raw responses in `evidence/baselines/m1/omlx/guard_aggressive/` (and the refused default-settings run under `default_guard_balanced/`) | `omlx serve --model-dir ~/models --api-key <key> --memory-guard aggressive`, then the cells of PR-BASE-1 |
| R-011 | 2026-12-13 | Baseline, not this system (PR-BASE-1 Amendment 2): mlx-lm 0.32.2 and oMLX 0.8.5 (both the newest non-candidate releases; `mlx` 0.32.5 under both) on the owner's M1 at prompts of 8,064, 16,242 and 35,020 tokens (identical counts on both), 256 new tokens, greedy. Conditions read from the installed code and settings: argmax on both at temperature 0 with no penalty or logit processor, no `generation_config.json`, K/V cache not quantized on either (oMLX's TurboQuant exists and was off), no prefix reuse (0 cached tokens in every oMLX answer), no SSD or hot cache, prefill step 2,048 on both. One condition is not equal: oMLX runs its own bundled copy of mlx-lm (git `0d4d3d04`, 0.32.3.dev8), not the 0.32.2 release. Medians of 5, mlx-lm then oMLX. 8-bit generation tok/s: 55.57 and 56.02 (8k), 50.94 and 49.79 (16k), 40.88 and 40.97 (32k). 4-bit: 83.37 and 87.35 (8k), 72.98 and 67.65 (16k), 56.03 (32k, mlx-lm only). Prompt tok/s, 8-bit: 907.4 and 861.9, 813.0 and 699.1, 629.3 and 519.4; 4-bit: 883.5 and 812.8, 781.2 and 679.4, 610.5 (mlx-lm only). mlx-lm peak memory 2.32, 2.94, 3.47 GB (8-bit) and 1.94, 2.57, 3.09 GB (4-bit); oMLX time to first token 9.4, 23.2, 67.4 s (8-bit) and 9.9, 23.9 s (4-bit). Verdict by the amendment's rule: five cells at parity of conditions; 4-bit at 32k NOT at parity (oMLX's memory guard refused the warm-up and 3 of 5 measured requests). Beyond the rule, and the reason the pair is not certified as equivalent: the generated text matches in 3 of 6 cells only (common prefix 8, 132 and 3 of 256 tokens in the others), and oMLX is not repeatable under greedy decoding with no cache (5, 3 and 3 distinct outputs in 5 identical requests in three cells) while mlx-lm gave one identical text in every cell. Cause not found. Disturbance: a file search ran for about two minutes during oMLX's 8-bit 8k runs; swap rose to 1.37 GB during the mlx-lm runs | MEASURED (baseline) | T-M1 (Apple M1, 8 GB, AC power) | `ed16d2f` (protocol and prompt source) | Raw outputs in `evidence/baselines/m1/amendment2/`; prompt sha256 `f316af51…9177`, `88361b17…d97c`, `54419b3b…d7ab` | PR-BASE-1 with Amendments 1 and 2; oMLX: `omlx serve --model-dir ~/models --api-key <key> --memory-guard aggressive --no-cache`, header `X-oMLX-Cache-Store: off` |
| R-012 | 2026-12-13 | The weights digest of the two baseline checkpoints under `om-weights-digest-v1`, read on the owner's M1 by `om-server intel --model DIR --hash-weights`, twice each with the same value, and recomputed by an independent program written from the scheme's description, with the same value. Qwen3.5-0.8B-8bit (HF revision `87e768fb`): `7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93`. Qwen3.5-0.8B-4bit (HF revision `da28692b`): `b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469`. 847 tensors each; about 3 to 4 s and 2 s. The independent program is not committed. | MEASURED | T-M1 (Apple M1, 8 GB, AC power) | `1ec0651` | `evidence/review/weights-digest-R15.txt` (parts 2 and 3) | `cargo run --release -p om-server -- intel --model ~/models/Qwen3.5-0.8B-8bit --hash-weights` (and the 4bit folder) |
| R-013 | 2026-12-13 | After the F12 change (pin and unpin allocate nothing, an ascending block table is not re-sorted), engine-shell cost per decode step on the CPU oracle, same probe and settings as R-002: 3.7 to 4.2 µs at context 0, 7.6 to 10 µs at 1,024, 32 to 51 µs at 8,192, 115 to 134 µs at 32,768 (R-002: 5 to 6, 17 to 18, 84 to 96, 303 to 318), of which 73 to 77 µs at 32k is the receipt hash. Still linear in context. The same file reads the gap between steps in both completion modes: detached is 13 to 90 µs longer than inline with the probe's own cheap callback (callback about 10 to 28 µs, wait before delivery 15 to 70 µs). Parity after the change: P1, P2 8 of 8, P3 with the trace hash of R-001. **Not a model throughput number.** | MEASURED | T-CPU (cloud, Linux x86_64, 4 cores) | `bac6cac` | `evidence/intake/engine-core/timeline/linux-x86_64.txt`, `evidence/intake/engine-core/parity/linux-x86_64/RECEIPT.txt` | `native/rt/tests/run_step_timeline.sh`, `native/rt/tests/run_parity.sh` |
| R-014 | 2026-12-13 | PR-M1-1 (a), K-E1, on the owner's M1. STREAM 5.10, array size 20,000,000, offset 0, 8 threads requested and counted, one run. Best Rate MB/s: Copy 57296.8, Scale 46762.5, Add 47371.0, Triad 46233.1. These four rates are this machine's bandwidth: the validation line begins `Solution Validates:`, the clock-tick line is `(= 6177 clock ticks)`, and `Number of Threads counted = 8`. The advice sentence the program always prints is in the output and is not that test. Gate attempt 1 passed: AC power, one-minute load 2.66, busiest process 25.2% CPU. No `OMP_`, `KMP_`, or `GOMP_` variable was set; `OMP_NUM_THREADS=8` was set on the command line. Swap was already 1159.44 MB and did not change; it is recorded and is not a gate. DERIVED, and not the bandwidth: the printed Triad rate divided by 1000 is 46.2331. The program's MB is 10^6 bytes. | MEASURED | T-M1 (Apple M1, 8 GB, AC power) | `67c0aa8` | `evidence/bandwidth/m1/` (`stdout.txt`, empty `stderr.txt`, `gate.txt`, `openmp-env.txt`, `fetch.txt`, `compile.txt`, `command.txt`, `state-before-sitting.txt`, `state-after.txt`) | PR-M1-1 (a): fetch `stream.c`, require sha256 `a52bae5e…1692b`, then `clang -O -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp -DSTREAM_ARRAY_SIZE=20000000` and `OMP_NUM_THREADS=8` on that binary, once |
| R-015 | 2026-12-13 | PR-M1-1 (b), K-E6 part one, not a timing. `rt_metal4_probe` from the source engine at `e2ef7dc524` through `evidence/metal4/m1/probe_main.cc`, one call. `supported=1`, `has_mtl_tensor=1`, `compiled_4_1=1`, `error` empty, stderr empty. The GPU supports the Metal 4.1 tensor ops because `supported=1`. Empty `error` alone does not prove the later kernels; empty `error` and empty stderr together mean the MoE, split-kv, and GDN failure paths did not run, so those pipelines were created as well. Nothing was dispatched and no kernel was timed. This is the yes P2-27 names. P2-27 was not started. | MEASURED | T-M1 (Apple M1, 8 GB, AC power) | `67c0aa8` | `evidence/metal4/m1/` (`stdout.txt`, empty `stderr.txt`, `compile.txt`, `source-pin.txt`, `command.txt`, `state-after.txt`) | PR-M1-1 (b): the source pin and the three `clang++` lines in that block, then the linked binary, once |
| R-016 | 2026-12-13 | PR-M1-1 (c), discovery parity on the owner's M1, debug build. `cd sandbox/discover/parity && OM_PARITY_OUT=evidence/intake/discover/parity/darwin-arm64 cargo test --offline` exited 0. 15 source tests passed and 1 parity test passed. The trace records 55 cases: 33 same, 22 different as declared, 0 failed. Trace sha256 `fe88adb2db301d816a239a6a776df80394bf40ab34c8a44acb03cf4713286bde`, the same as R-007's Linux trace, which the protocol did not require. Pass is the exit status. The Linux receipt was not overwritten. | MEASURED | T-M1 (Apple M1, 8 GB, rustc 1.100.1, debug) | `67c0aa8` | `evidence/intake/discover/parity/darwin-arm64/trace.txt`, `darwin-arm64-cargo.txt`, `darwin-arm64-trace.sha256` | `cd sandbox/discover/parity && OM_PARITY_OUT=evidence/intake/discover/parity/darwin-arm64 cargo test --offline` |
| R-017 | 2026-12-13 | PR-M1-1 (c), `om-weights-digest-v1` on both Qwen3.5-0.8B checkpoints, debug build (`target/debug/om-server`), one run each. Each directory's only `*.safetensors` is `model.safetensors`: 8-bit size 1,001,176,958, sha256 begins `9a887c57` and ends `e656c`; 4-bit size 625,229,487, begins `f5a0d9dd` and ends `c5dd9e`. Those are the files R-008 names. 8-bit `7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93`, equal to R-012. 4-bit `b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469`, equal to R-012. 847 tensors each. R-012 is not edited. This run was not repeated in `--release`. Nothing is keyed on the digest. | MEASURED | T-M1 (Apple M1, 8 GB, AC power, debug) | `67c0aa8` | `evidence/weights/m1/` | `cargo run -p om-server --offline -- intel --model /Users/alexbutkovich/models/Qwen3.5-0.8B-8bit --hash-weights` (and the 4bit folder) |
| R-018 | 2026-12-13 | The engine core change (`bac6cac`) on the owner's M1, checked out at `a45ffdb`: 12 of 12 native suites under ASan and UBSan; parity P1, P2 8 of 8, P3 with this machine's trace hash from before the change (`56524f20…842265f2`; it differs from the Linux hash, L17); `cargo test --workspace` 122; clippy clean; `test_completion`, `test_fault` and `test_engine` five times each under ThreadSanitizer with no report. Step timeline (CPU oracle, page_tokens 16, medians of 199 steps, 3 rounds, mains power, one-minute load 2.4): shell cost per step 2.5 to 5.0 µs at context 0, 5.9 to 6.6 µs at 1,024, 28.5 to 28.8 µs at 8,192, 107 to 108 µs at 32,768 (R-004: 223 to 227 µs at 32k), still linear. Gap between steps, inline against detached: 4.2 to 10.2 against 5.5 to 6.7 µs at 0; 4.9 to 6.4 against 6.4 to 7.3 at 1,024; 12.6 to 12.9 against 11.8 to 14.4 at 8,192; 28.2 to 30.1 against 31.5 to 34.8 at 32,768. The probe's callback takes 0.6 to 3.7 µs and a detached delivery waits 1.7 to 6.2 µs, so detached is equal or slightly worse here with a cheap callback. A first timeline attempt made while the machine was indexing (load about 11) was discarded before reading as not meeting the quiet-machine condition; its shell figures were within 3%. **Not a model throughput number.** | MEASURED | T-M1 (Apple M1, 8 GB, Apple clang 21) | `a45ffdb` | `evidence/intake/engine-core/timeline/m1.txt`, `evidence/intake/engine-core/parity/darwin-arm64/RECEIPT.txt` (commit `b3c5e9c`) | `native/rt/tests/run_tests.sh`, `run_parity.sh`, `run_step_timeline.sh m1` |
| R-019 | 2026-12-13 | Boundary transducer against the reference tokenizer (Hugging Face `tokenizers` 0.23, `sandbox/tokenizer/reference/`) on Qwen3.5-0.8B's own `tokenizer.json` (sha256 `87a7830d...b72de4`), criterion and its amendment 1 committed before the runs they govern. M1, `79cb634`: ids identical on the five PR-BASE-1 prompts (1,093, 4,028, 8,064, 16,242, 35,020), 160 named cases, 4,662 white-space cases, 2,000 sampled strings (trace sha256 `8da9418f...e6f634`), on one string per Unicode scalar (1,112,064 of 1,112,064; 31,409,286 reference ids) and on 60,000 random strings; both round-trip laws and one-id-at-a-time egress on every case. Linux x86_64, same commit, by the reviewer: the first four groups reproduce the same trace hash, and the reviewer's own programs (not the harness's) give 0 differences over every scalar and over 60,000 strings from a second seed. Before the fix (`5d323fb`) 188 scalars differed. Vocabulary digest `dbd5f7d7...317cc3`, program digest `d660b8ea...d65a2a` (compiler version 2). 248,044 pieces, 247,587 merges, 33 added tokens. Speed is not measured | MEASURED | `evidence/intake/tokenizer/parity/darwin-arm64/`, `evidence/review/transducer-R15.txt` | `cd sandbox/tokenizer/parity && cargo run --release -- <fixtures>/tokenizer/qwen3.5-0.8b <fixtures>/prompts <out>` with branch `fixtures/qwen35-tokenizer` |

Inherited results that shaped the design are listed in §4 and §10 and are not results of this system.

---

## 10. What we learned

Append only. Inherited lessons are carried in so they are not paid for twice.

| Id | Lesson | Source | Consequence here |
|---|---|---|---|
| L1 | The shipped leaf encoder ψ is exactly Euclidean: the norm clamp puts every point on one sphere, so hyperbolic distance is a monotone function of cosine (Spearman 1.0, 0 inversions in 19,900 pairs). | elle-worker `PSI_ENCODER_FINDING.md` | ψ produces features; a jointly fitted embedding produces coordinates. Never the same function for both. |
| L2 | Putting derivation depth in the radius looks like a 970% mAP gain and is a depth ruler: content ablated to random directions keeps the score. | same | PR-MEM-2 carries a content-ablated control. |
| L3 | δ-hyperbolicity has never been measured on real content; the one reading was on retriever-made edges and said cyclic. | same | PR-MEM-3 runs before any manifold wiring. |
| L4 | The typed-trie placement A/B could not answer its question: no power (a clairvoyant policy beat LRU by under 1%), the workload lacked the phenomenon (97.6% of reuse within one conversation), the hyperbolic arm had no notion of an open session, and geometry encoded depth and a hash. | engine `RT_CONTEXT_TRIE_AUDIT.md` | G-MEM-4. Real traces, not a generator. Session liveness is part of every arm. Method audited before it is used to reject an idea. |
| L5 | Below the concurrent-session crossover no eviction policy can win (24 sessions at 32k in 15.4 GiB). | engine `evidence/rt-m6/HEADROOM_R2.md` | PR-MEM-1 workloads must sit above the crossover and say so. |
| L6 | Single-stream decode is near done (about 71% of roofline). Dispatch was never the limiter. The decisive cost is KV re-reads, and batching is what remains. | engine `evidence/RUN_STATE.md` | Phase 8 is where throughput is; no more single-stream micro-work before it. |
| L7 | Metal 4.1 int4+E8M0 reached parity 10/10 and lost on throughput at 1/7.8 of its own roofline. The cause is occupancy, not the format. | same | Stays gated off until row packing exists. |
| L8 | Synthetic benchmarks produced numbers that meant nearly nothing and forced rework. | MetaHackathon `NO-SYNTHETIC-BENCHMARKS.md` | R3, G-SYN. |
| L9 | The kappa contract quoted an upper bound of 0.953; the frozen law gives 0.759. ρ = 0.10 came from trading and is uncalibrated here. | Amendment A1 | Quote 0.759. PR-REG-1. |
| L10 | κ and F are one dissipative regulator (κ is state, F is objective), not two instruments. The same leaky operator appears at three levels. | Amendment A1 | §3.6 presents one regulator. |
| L11 | An unattended review-submit step blocked a loop twice and would have stalled a run. | engine `RUN_STATE.md` | Campaigns run as branch plus gate script plus independent review. |
| L12 | A PLE-profile harness used more prompt tokens than a generic one in two comparisons; context carving cut prompt tokens by about 70% in one replay. Single runs, descriptive only. | PLE-Harness README | Carving is ported; its benefit is re-measured under PR-HAR-1. |
| L13 | A verify path can fail a tolerance gate on exact or one-ULP ties alone. | engine README (S1V) | Verify must equal decode bitwise (row-invariant kernels) before lossless speculation is claimed. |
| L14 | Documentation drift produced two opposite wrong statements about the same component (the WASM bridge). | elle-worker `CLAUDE.md` | R2: one document, labels on every claim. |
| L15 | The engine shell's own cost per decode step is linear in context, because each step re-sends and re-processes the whole block table (0.22 to 0.32 ms per step per sequence at 32k with 16-token pages: 0.22 on the M1, 0.30 on x86; about 1.5% of the source's measured 14.4 ms real step at 32k if it simply added, per sequence, and it multiplies with batch size). Nobody had listed it; the first run of the step timeline found it. | §9 R-002, `evidence/intake/engine-core/AUDIT.txt` F12 | S7 in §3.4.1. Measure with the instrument before optimizing by intuition: this cost scales with context and with batch size, which is where the throughput plan (L6) is headed. |
| L16 | A status code without its text is a silent failure. The source engine was strict about refusing bad input and still lost the reason whenever the failure happened inside a step. | same audit, F1, F2, F4 | Failure rules in §3.4.3 are binding for `native/`; `test_diag` checks the text, not only the code. |
| L17 | The CPU oracle's floating-point results are not bit-identical across platforms. Linux x86-64 with GCC 13.3 and macOS arm64 with Apple clang 21 agree on every sampled token, receipt and K/V hash in the trace, and differ on 24 logits lines and 8 recurrent-state hashes (of 286 lines). Cause not yet isolated (candidates: fused multiply-add contraction on arm64, different libm results for exp, sin and tanh). | R-001 against R-003 (trace hashes `a19f087d…` and `56524f20…`) | G-DET and every parity criterion hold **per machine**. A bitwise claim across machines needs its own gate (and probably `-ffp-contract=off` plus a pinned math library in the oracle); until then, receipts compare across machines and logits do not. |
| L18 | The source's capacity envelope charges one recurrent state per sequence and reports 23 sequences at 32k. The engine's own validator makes a stepping sequence hold two snapshots, which gives 22. Separately, the source line that derives the 15.4 GiB budget ("48 GiB − 18.63 GiB − ≈2 GiB") does not add up as written (it gives 27.4 GiB); 15.4 GiB is the budget the M6 work fixed, leaving about 14 GiB for the system. | §3.4.4 and `crates/om-intel/tests/real_inputs.rs` against the source's `docs/RT_COMPLETION_PLAN.md` B-6 and `evidence/rt-m6/HEADROOM.md` | Capacity is computed by rule AI-M4 from the engine's real constraints and never quoted. The device budget is an input with a named origin (the operator today, the accelerator record next), not a constant. |
| L19 | Because one page holds every attention layer's slot, a sliding-window layer keeps K/V for the whole context although it reads only its window. For Gemma 4 E4B at a 32k context that is 70.3% of a sequence's K/V. Found by writing the sizing rule down, before any model ran. | §3.4.4 note 2 (arithmetic over the INHERITED Gemma 4 config; the MLX executor's layout is not re-checked here) | Candidate: page pools per layer kind, window-sized for sliding layers. It changes page layout and the ABI, so it is a challenger arm once a sliding model runs here. Sizing rules are written before kernels, because the arithmetic alone finds costs. |
| L20 | On the M1 (8 GB) Metal recommends a working set of 5,726,633,984 B, two thirds of physical memory, and allocates no single buffer above 4,294,967,296 B. The recommendation is larger than the largest buffer, so "the K/V pool is one buffer of budget size" is false on the smallest tier. Read from the device before any kernel ran there. | R-006 (`accel` line of `test_substrate` on the M1) | Rule AI-M0 gains a buffer clause (§3.4.4): a pool larger than the device's largest buffer is split by the kernel set or refused with both numbers. The Metal pool intake (Phase 7) must state how the source allocates its pools and be checked against this on the M1. |
| L21 | A default in a reader becomes a fact downstream. The source wrote F32 for a configuration that states no element type (Muse Glimmer's does not), and the resolver's hand-typed facts carried that F32, so rule AI-K3 compared the stored type with a type nobody had stated. The same pattern produced nine of the audit's findings: a value of the wrong type read as absent, and absent given a default. Found by typing the description, before any model ran. | IR-A-ADAPT-01 audit, D1 to D7, D9, D10 (`evidence/intake/discover/AUDIT.txt`) | The description carries `Option` for what a checkpoint may not state and an origin for what the reference supplied; AI-K3 states when it could not compare. A reader in this repository refuses a wrong type and never substitutes for it. |
| L22 | A formatter follows `#[path]`. Running `cargo fmt` in the parity crate rewrote the two sandbox source copies it mounts, and the change was pushed (`b1a7d9b`) before `git status` was read. The copies were restored one commit later and the trace hash before and after is the same, so no result changed. A manifest that nothing checks protects nothing. | IR-A-ADAPT-01 stage I8, commits `b1a7d9b` and `852e5a3` | Every crate that mounts sandbox sources puts `rustfmt::skip` on the mount, and the parity test checks each copy against the intake manifest before it compares. The same check belongs in the G-INTAKE checker (P0-12) for every sandbox. |
| L23 | Moving the completion callback to its own thread is not free. With a callback that only signals (about 10 to 28 µs here), handing the ticket to a sleeping thread and waking it cost more than calling back in place: the gap between steps was 13 to 90 µs longer in detached mode on the x86 host. The mode pays only when the callback is slower than a thread wake. | R-013, `evidence/intake/engine-core/timeline/linux-x86_64.txt` | The mode is a setting with inline as the default, both modes are measured by the same probe, and no rule selects detached until the M1 reading says so. A fix that sounds like a pure gain gets measured before it becomes the default. |

---

## 11. Design adjustment log

What changed and why, kept for the preprint.

| Date | Adjustment | Why |
|---|---|---|
| 2026-12-12 | First draft of the unified plan. Twelve repos become read-only sources; one repo and one document become the home. | Owner directive: manage drift with a single reference point. |
| 2026-12-12 | Geometry demoted from assumption to preregistered hypothesis (PR-MEM-2, PR-MEM-3). | L1 to L4: every prior geometric claim either reduced to cosine, to depth, or was untestable as run. |
| 2026-12-12 | The agent loop is rebuilt in Rust rather than ported from the Python PLE harness. | R10, R11. |
| 2026-12-12 | Hardware tiers added so that gates wait for the right machine instead of shrinking. | R13, with one 8 GB machine available today. |
| 2026-12-12 | Server edge built (§3.4.2): `om-server` with HTTP/1.1 and HTTP/2, SSE token streaming, bounded-queue backpressure, cancellation signal, limits, graceful shutdown; `om-ir` error type and hole registry (the P0-02 core). Workspace `Cargo.toml` created (part of P0-01). Pushed to main unreviewed under R21; R15 review still owed. | Owner asked to fix the Rust server's gaps, HTTP and HTTP/2 first. The source had no HTTP front to port. |
| 2026-12-12 | Architecture coverage set: Mamba, looped, HGDN, sparse MoE, hyperbolic. Qwen3.5/3.6 is the first certified family, not the only target. | Owner correction. |
| 2026-12-12 | Proof ladder added (§5.0) and gate G-REG-5. Components are proven with the policy frozen and the regulator in shadow mode; the regulator is proven last as one more factor. vllm-metal is a baseline, not the test host. | Owner asked how each implementation is proven independently and whether the regulator must be proven first. |
| 2026-12-12 | Scheduler direction drafted (§3.4.1): measure the host gap, then a depth-2 pipelined step loop, an actor split of the Tokio driver, cancellation, receipt-clocked adaptive control, then the deepdive's policy arms. Two preregistrations drafted. | Owner asked where Rust and Tokio take the scheduler further. The source keeps one plan in flight though its ABI allows two, and its executor spends about half of each decode step on CPU. |
| 2026-12-12 | Q7 answered: the unified repo is private. | Owner decision; AtomaDB data and two sources are private. |
| 2026-12-12 | Intake protocol (§4.0) replaces direct porting. Every component is sandboxed, audited for code and for structure, language-certified, measured against a current preprint deepdive, then refactored and proven at parity with its source before it merges. A novel direction found in the deepdive is pursued as a preregistered challenger arm. Deepdive summaries go in one literature document, `FRONTIER.md`, with a metadata block per summary; G-DOC-1 now allows that one file. New gates G-INTAKE and G-PARITY; phase 0.5; packets P0-11 and P0-12. | Owner directive: do not just pull code in; audit, refactor, prove parity at minimum, and pursue a breakthrough where the literature shows one. |
| 2026-12-12 | The owner named `sbarteau2022/Atoma-Engineering-Lab` as the unified repo. This file moved from the project files to the repo root (v0.1.1); Q1 closed; Q7 restated because the repo is public with Apache-2.0, which differs from the draft's default of a private repo. | R1, R2: one home, one document. |
| 2026-12-12 | Work in this repo is committed directly to `main` (R21). The five open deepdive pull requests (A-KERN, A-PREFIX, A-ATTN, A-SCHED, A-DET) were landed on `main` one at a time into a single `FRONTIER.md`, sections in §4.0.1 order under one shared header, then closed. | Owner instruction: push straight to `main`, do not leave open pull requests. |
| 2026-12-12 | Engine core taken in (IR-A-ENG-01, §3.4.3): 29 portable C++ files through the sandbox, audited (17 findings), refactored so failures keep their text and broken invariants latch a fault, given a step timeline and a hardware record, and proven at parity with the source (R-001). ABI v3 is unchanged; the new calls are additive. New tier T-CPU for portable work run in the cloud. S7 added to the scheduler direction. Pushed to main unreviewed under R21; R15 review and the T-M1 run are owed. | Owner asked to review the C++ and Metal engine, fix what is needed to judge throughput, make failures loud and targeted, and take better designs where they exist. The Metal and MLX half cannot be built off a Mac, so the portable half came first and carries the instrument the Mac run needs. The first instrument run found a host cost that grows with context (R-002, L15). |
| 2026-12-12 | First M1 run of the engine core (R-003, R-004). It found two portability defects the Linux run could not (F18 a build error in `rt_substrate.cpp` under `-Werror` on Apple clang; F19 `run_parity.sh` assumed GNU `sha256sum`) and one property of the oracle (L17). Fixed: `copy_name` moved into the Linux branch, parity script uses `shasum -a 256`, parity evidence now lives in one folder per host. | Owner asked for the repo to be cloned to the M1 and the requested scripts run there. T-CPU passes were not enough: the first M1 run failed one suite. |
| 2026-12-12 | AtomaIntelligence, first slice (§3.4.4). `om-intel` resolves a hardware record, model facts and an operator statement into an activation in which every value names its rule and where the rule's inputs came from. `om-engine-sys` binds the native hardware probe. `om-server` identifies the machine at start, gains `om-server intel` and `--edge-threads auto`, and reports the machine and kernel sets on `GET /v1/engine`. `om-ir` gains the hardware record, the model facts and `OmError::Refused`. Four holes (`H-DISCOVER-01`, `H-KERNEL-01`, `H-ACCEL-01`, `H-CALIB-01`), gates G-AI-1 to G-AI-5, preregistration PR-AI-1, packets P2-15 and P2-16, lessons L18 and L19. The post-fix M1 run is recorded (R-005). Pushed to main unreviewed under R21; R15 review owed. | Owner: the hardware identifier must drive the system, as a feature named AtomaIntelligence that identifies the hardware, activates the proper kernels and a policy based on tokenizer and attention style, and sets the server's values for throughput. It is built as rules with provenance instead of defaults because only one kernel set, the oracle, exists in this repository: the rules decide what can be decided today and name the hole behind the rest. The owner also asked that `test_substrate` be fixed and not bypassed: the fix was in the source at `b19180f` and the clean M1 run confirms it. |
| 2026-12-12 | Accelerator half of the hardware record (packet P2-15, v0.6.1). `rt_accel_describe` added to the C ABI (additive, `RT_EXT_ACCEL`): Metal device name, unified-memory flag, recommended working set and largest buffer on macOS; `RT_UNSUPPORTED` on every platform with no probe. Typed as `om_ir::substrate::Accelerator`, bound in `om-engine-sys`, printed by `om-server intel`, logged at start and served on `GET /v1/engine`. Rule AI-M0 (device budget from the recommended working set) is designed, not built. `H-ACCEL-01` narrowed. 46 Rust tests and 10 native suites pass on linux/x86_64; parity unchanged. **The macOS file has not been compiled or run; the M1 run is owed.** | The owner asked that the identifier name the hardware. On Apple Silicon the device and its memory budget are half of that, and the budget is the input every memory rule starts from. The rule that would use it stays unbuilt because no kernel set runs on the device and because it settles Q10. |
| 2026-12-12 | First M1 run of AtomaIntelligence and the accelerator record (R-006): everything passed as committed, and the Metal file compiled on its first build. Lesson L20 and the buffer clause of AI-M0 added. The accelerator test in `om-server` now also checks the record the M1 measured. The M1 evidence is on the M1 clone, awaiting the owner's approval there to commit. | The run was owed (P2-15's check). The buffer clause is recorded now because the number came from the device, and the Metal pools arrive later. |
| 2026-12-13 | Model discovery intake opened (IR-A-ADAPT-01): sandbox copy, audit with 20 findings, structure contract and language decision (stages I1 to I4), then the A-ADAPT deepdive (I5, 23 sources in `FRONTIER.md`). | Owner: the intelligent part has to work on a real model. The resolver had no way to read one (`H-DISCOVER-01`), and the intake protocol requires the audit and the literature before the rebuild. |
| 2026-12-13 | Novelty decision for model discovery (I6): **refactor**, with three published rules taken in (typed required fields, checked safetensors headers, supplied values marked). PR-AI-1 amended before any run: a random-search arm R beside the grid, the comparison made against the better of the two, and the time taken to reach a setting added as a metric. A prediction arm P is named as a candidate only. | The A-ADAPT deepdive: shipping engines identify a model by name, so there was nothing better to adopt for reading one; one source found random search as good as structured search, and published automatic fitting costs seconds to hours, which a resolver should be compared on. |
| 2026-12-13 | Model discovery rebuilt (I7, v0.6.2): new edge crate `om-discover`, the typed `ModelDescription` in `om-ir`, and the descriptor mirror and C forms in `om-engine-sys`. `ModelFacts.dtype` became optional and AI-K3 gained the unstated-type note. `RawModel::new` takes the K/V element type from the caller, a change from the I3 contract, recorded in the audit amendment with findings D21 to D24. Pushed to main as its own commit, before the parity proof, unreviewed under R21. | The rebuild is what the resolver needs to take a real model. It is pushed before I8 so that the work is visible and the M1 can build it; nothing consumes it until the parity proof and P2-16. The element type became optional because one of the five real configurations states none and the source had filled it in (L21). |
| 2026-12-13 | Model discovery proven at parity with its source (I8, R-007). The comparison crate and the pass rule were committed before the recorded run; the declared differences are the audit's findings. A formatter run rewrote the sandbox source copies in that commit; they were restored in the next and are now guarded (L22). | The intake protocol's floor: a rebuilt component must match its source before anything depends on it. The differences were declared case by case so that a fix and a regression cannot be confused. |
| 2026-12-13 | `om-server intel --model DIR` built (P2-16, v0.6.3): the discovered model and the tensor bytes of its weight files go to the resolver, and the command prints the model as read, the weight files, the loader descriptor and the activation. T-M1 baseline model decided: Qwen3.5-0.8B, with the published oMLX figures recorded as EXTERNAL and the other servers' baselines to be measured on the M1. | Owner: the weights were not on the drive, so pull the smallest model with known benchmarks on specific servers as a baseline to judge against. The command is how AtomaIntelligence is shown a real checkpoint. |
| 2026-12-13 | PR-BASE-1 written: the protocol for measuring mlx-lm and oMLX on the baseline model on the M1, before either was installed. | Owner chose mlx-lm and oMLX as the baseline servers. A baseline measured after the fact, with settings picked on sight of the numbers, could not be judged against. |
| 2026-12-13 | PR-BASE-1 Amendment 2: 8k, 16k and 32k contexts, with the conditions that must be equal on both servers (sampling, prompt tokens, cache quantization and reuse) read from the servers and a per-cell parity verdict. | Owner: to certify the baselines, confirm the latest versions, run the long contexts, verify the same sampling and whether oMLX quantizes its cache; parity, or say that there is none. R-010 had already shown oMLX's prefix cache made its prefill figures incomparable. |
| 2026-12-13 | Amendment 2 run and read (R-011): mlx-lm becomes the reference baseline; oMLX is a second speed figure only. | Conditions were equal in five of six cells, but oMLX's greedy output is not repeatable and differs from mlx-lm's in half the cells, so the pair cannot be certified as equivalent. Owner asked to be told plainly if parity is not there. |
| 2026-12-13 | §3.4.5 added as a design draft: the kernel network's requirements (K-R1 to K-R8), the running activation, dequantization, persistent step programs and the persistent model core, with bytes per token as the unit and five things to measure first (K-E1 to K-E5). | Owner's brief of the day. The baseline itself gave the starting fact: near-equal weight bytes read per second on the 4-bit and 8-bit model says single-stream decode on the M1 is bound by memory reads, so fewer bytes per token is the main lever. |
| 2026-12-13 | Read audit of the source's Metal 4.1 int4 K/V attention kernel (`evidence/intake/metal4-splitkv/AUDIT.txt`), folded into §3.4.5 with experiment K-E6. Q11 answered. | Owner: the int4 Metal 4.1 kernel measured slower than S1; audit it. The audit changes the target: on a bandwidth-rich machine the kernel's value at 32k is capacity, and its speed case is long context and the M1. |
| 2026-12-13 | §8.4.1 added: twelve packets (P2-17 to P2-28) that other agents can take in parallel, three of them the independent reviews owed since the first code. | Owner: give me things to task other agents with so this moves along. |
| 2026-12-13 | P2-21 (MLX executor intake, I1 to I4) submitted by another agent, reviewed (R15) and accepted with seven corrections owed; its audit renamed to the convention. §3.3 gains the placement rules. | Owner: audit it, and keep the repository organised as a standing order. |
| 2026-12-13 | P2-22 (weights digest) submitted by another agent and not accepted as submitted: it hashed tensor data only, per file, and gave a checkpoint with no weight file the hash of nothing. Rewritten as `om-weights-digest-v1`, which binds names, element types, shapes and lengths, is the same for any split into files, and refuses where there are no weights. One public entry in place of ten. | A persistent store keys on this value (§3.4.5); a digest that two different sets of weights can share is not an identity. The scheme carries a tag so a later change cannot be mistaken for it. | The two digests computed on the M1 under the submitted scheme are void. R15 owed on the rewrite. |
| 2026-12-13 | P2-17 (review of discovery) arrived as a message, filed as `evidence/review/discover-R15.txt` with a check of it. Both findings fixed: the `rope_theta` default is cited to its source line and marked as lacking a reference citation; the two D16 defaults are now conventions of the description; the model report prints what the checkpoint did not state. | Owner: the review packets asked for an audit, so the fixes are the author's; from here other agents fix and test. | Packets P2-18 and P2-19 remain; new packets are written as fix-and-test. |
| 2026-12-13 | The seven corrections to the MLX executor audit applied to `evidence/intake/mlx-executor/AUDIT.md` by its reviewer; baseline evidence filed under `evidence/baselines/m1/` and the six merged branches deleted. | Owner: take care of the seven corrections. | The corrected passages are the reviewer's own text, so they carry no independent review; AUDIT.md §12 and the review's addendum say so. |
| 2026-12-13 | P2-18 (resolver) and P2-19 (engine core) reviews arrived as a message and are filed with a check of each. P2-19's one finding fixed: a test now reads the two plan limits from `rt_internal.h`, so the resolver's copies cannot drift. A README text proposed with them was not taken as written: it said the reviews certify the slices. The README gains a table of the reviews and their real state instead. | Certification is stage I9 and nothing has reached it; a review that shows no derivation and reads no C++ line cannot stand in for it. | Both packets stay open for the items each file lists. |
| 2026-12-13 | v0.6.5. P2-23 (tokenizer) reviewed and not accepted; its crate moved out of the workspace to `sandbox/tokenizer/reference/` as the parity reference. New §3.4.6: the boundary transducer, text to typed spans of ids, with a typed `Vocabulary` and `Template` made at the edge and a pure transducer inside the boundary. Packets P2-29 to P2-31, questions Q13 to Q15. | Owner: no JSON in the model boundary; the tokenizer is to be symplectic or typed IR, his earlier boundary semantic transducer. The submission also failed its done condition and the format gate, and added 79 unaudited packages. | The earlier transducer's greedy match cannot be used on a pretrained checkpoint (different ids); the design keeps its laws and receipts and takes the checkpoint's algorithm. Nothing is built. |
| 2026-12-13 | §3.4.6 item 4 rewritten: one transducer implementation, compiled per model at attach by AtomaIntelligence into a `TransducerProgram` (automata and flat arrays, no run-time branch on family, no table lookups by name), kept with the persistent core. Rules AI-X1 to AI-X3 named; gate G-TX-6. | Owner: one implementation; AtomaIntelligence compiles the transducer per family or variant, it does not hold a series of tables for lookup. | Speed of the compiled form is unmeasured and gets its own preregistration. Nothing is built. |
| 2026-12-13 | The M1 baseline evidence behind R-009, R-010 and R-011 is in the repository at `evidence/baselines/m1/` with a manifest (P2-25 done); the ledger rows point at it. The six merged `claude/project-thread-*` branches are deleted. | Owner: do both. |
| 2026-12-13 | P2-22's rewrite reviewed and not accepted as it stood. Two defects fixed, scheme `om-weights-digest-v1` unchanged: the digest re-reads each weight file's header and refuses one that is not the header discovery stored, and it refuses a checkpoint whose files hold no tensor instead of hashing a tagged empty set. The report names the length with the name, the element type, the shape and the data. | A store key has to be the weights on disk. A same-length edit of the element type leaves the file size and the header length alone, and a metadata-only file is not an identity. | The value for an unchanged checkpoint is the one the rewrite defined. The fixes were made by the reviewer of the rewrite, so they have no second review. The M1 measurement remains P2-24. A tensor's byte length is still not checked against its shape and element type: LIT-A-ADAPT-02 records no size table. |
| 2026-12-13 | The fix to the weights digest (`f192744`) checked by the rewrite's author and accepted: 121 workspace tests on linux/x86_64 as on the M1. P2-22 is closed as code; its M1 values enter the ledger with P2-24. | Each side reviewed the other's change, so every line of the digest has a reader who did not write it. | One limit is stated in the review: the header check and the data read are two moments; a store must hash what it loads. |
| 2026-12-13 | A submitted change closing engine core findings F11, F12 and F17 (`6dbeeb0`) reviewed and not accepted; `native/rt/rt_engine.cpp` and the three audit entries are back as they were. It moved the completion callback to its own thread, which zeroed the per-step callback figure of the S1 instrument, added a catch that drops everything, removed a refusal text, marked F11 fixed with a hook no test calls, and answered Q8 without the owner. | PR-SCHED-1: no S2 work before S1 is read on the Mac; §3.4.3: no catch drops a message; Q8 is the owner's. The suites passed with all of it, which is lesson enough: a suite that was not changed does not test a change. | F11 waits on Q8, F17 on S1 and the owner, F12 on S7. `evidence/review/engine-core-R15.txt` part 3 says what a fix of F17 must contain. |
| 2026-12-13 | P2-26 (Metal 4.1 API notes) submitted: `evidence/intake/metal4-splitkv/API_NOTES.txt` answers the audit's four API questions from Apple's specification, programming guide and WWDC26 session 330. An 8-row `matmul2d` tile is forbidden by no documented constraint (the multiple-of-32 rule binds the int4 operand's contraction dimension, already satisfied); multiply overwrites the destination and multiply_accumulate needs it zeroed once per split, with one contradiction inside the specification named and coded around; execution scope is one SIMD-group or the whole threadgroup, nothing between, and simdgroup scope is required for row reductions and cooperative-tensor left inputs; the scale plane allows 32 x 1 E8M0 and nothing else. R15 review owed. | Owner ordered the packet done and submitted. The header `MPPTensorOpsMatMul2d.h` was not read (it ships in the SDK), so whether it refuses an 8-row descriptor, and whether the hardware pads it internally, stay M1 measurements for P2-24 b and P2-27. |
| 2026-12-13 | PR-M1-1 written, before any of its runs. K-E1 is STREAM 5.10 fetched from its published URL and built with one named array size. K-E6 part one is `rt_metal4_probe` through `evidence/metal4/m1/probe_main.cc`, not the timing bench. The discovery parity crate is re-run on the M1 with its output kept, and `om-weights-digest-v1` is computed on both Qwen3.5-0.8B checkpoints. A review of the draft (`evidence/review/m1-measurements-R15.txt`) was not an acceptance; the three findings were fixed in the block before it was committed. R-012's earlier digest values are left as they stand and are compared with this run, not edited. | P2-24 had no protocol, so a number taken first could not be told from one chosen after seeing it. The draft would have treated STREAM's always-printed tick advice as a failure, and would have accepted either checkpoint's abbreviated hash for either command. | Nothing under the protocol has been run. A compile of the two instruments, an `nm` of the unrun STREAM binary, and one unrecorded pass of the parity crate and the workspace tests happened before the text and are not results. |
| 2026-12-13 | PR-M1-1 Amendment 1, before any run: the sitting may be a descendant of `a8f1df8` whose block bytes are unchanged. | Pushing the introducing commit was rejected because `origin/main` had moved, and a rejected push is fetched and merged, never forced. The block's own sentence required `HEAD` to be that commit, which the merge makes impossible. | The bytes between the markers are not edited. Nothing under the protocol has been run. |
| 2026-12-13 | The reviewer items owed on the three R15 reviews supplied, closing P2-17, P2-18 and P2-19 as reviews. discover-R15 Part 3: D1 to D24 dispositioned one by one (D9 and D13 open in part), exact inputs for both findings, all eleven `unwrap_or` sites judged (two new small documentation gaps: the unrecorded global kv-heads and global head-dim fallbacks, describe.rs:855 and :857), and intel.rs, main.rs and om-ir description.rs read whole with four small findings. intel-R15 Part 3: the R-008 figures re-derived by hand and reproduced exactly, with the checkpoint's kv geometry named as the one input not in the tree; saturation examined (never a wrong plan, one fictitious figure in a refusal message, `notes()` inconsistent beside it) with a recommendation to refuse on overflow as om-discover does, the decision left to the author; the registry's one row checked against R-001 and R-003, its all-layer-kinds field not itemised in either receipt. engine-core-R15 Part 4: sixteen findings confirmed at a line each, F11, F12 and F17 stated open under Q8, S7 and S1; every catch read and the no-dropped-message rule holds; the four additive ABI calls checked, no defect; sandbox file set matches its manifest, hashes not recomputed. | Owner assigned the owed items to whoever was free. Read-only review work: nothing edited, built or run by the reviewer, who wrote none of the reviewed code. What remains is decisions and small fixes for the author and owner, named in each addition, not reviewer debt. |
| 2026-12-13 | v0.6.6. Engine core findings F11 and F17 fixed and F12 reduced, by the author of the intake, on the owner's instruction to implement the fixes without asking (`bac6cac`). F17 is a completion mode, additive to ABI v3, with inline as the default; F11 is a test-only header whose hooks corrupt real bookkeeping; F12's constant is about 2.4 times lower at 32k and its linear term is unchanged. 12 native suites, thread sanitizer clean, parity with the trace hash of R-001, 122 workspace tests, on Linux. | The owner's word (also the answer to Q8). **Deviation, recorded:** PR-SCHED-1 says no S2 work before S1 is read on the Mac, and the audit had called moving the callback "S2/S3 work". The change was made anyway on the owner's word; it does not build the depth-2 loop, and it leaves the default behaviour as it was, so the S1 reading is not disturbed. A plain move of the callback to another thread was not possible without breaking a source test that must pass unmodified, which is why it is a mode. Measuring it showed detached costs a thread wake per step (L23). | The M1 build, suites, parity and the timeline in both modes; independent review P2-32; S7 for F12's linear term. |
| 2026-12-13 | P2-24 (M1 measurements, R-014 to R-017) checked against PR-M1-1 and its evidence files: sound, nothing to change. P2-29 and P2-30 (typed vocabulary, transducer; `c7a6942`) reviewed and not accepted; the commit is reverted on main. The run loop held placeholder values, the reader refused the real Qwen3.5 tokenizer file, merge ids were invented, NFC was a flag with no mapping, whitespace was dropped, and no test compared one id with the reference. Clippy failed and the commit message's test count (227) was not the tree's (169). | §0.4: no synthetic code; a red suite blocks everything; the packet's done condition is ids equal to the reference (G-TX-1), which was not attempted. | Resubmission against the five points at the end of `evidence/review/transducer-R15.txt`. `H-TOKENIZER-01` stays open. |
| 2026-12-13 | The 47 open choices of the agent loop contract ruled on engineering grounds and written into §3.6; two that change the product put to the owner as Q16 and Q17. | The owner's standing preference: routine engineering rulings are made and recorded, only goal-changing ones are asked. | §3.6, §13 |
| 2026-12-13 | v0.6.7. P2-29 and P2-30 built and merged: `om_ir::text::Vocabulary`, `om_discover::vocabulary`, the crate `om-transduce` (one program compiled per vocabulary, one run loop each way, receipts), rules AI-X1 and AI-X2 in `om-intel`, the parity harness. Two deviations from §3.4.6 item 4, both stated: the split rule is a hand-written closed-form matcher of the seven alternatives selected by a typed enum, not an automaton generated from a pattern, and the merge table is compressed rows searched by binary search, not a dense array (248,044 squared entries cannot be dense). The normalizer uses the reference's own Unicode data (`unicode-normalization-alignments` 0.1.12, Unicode 9.0.0), because the checkpoint's ids are defined by its shipped tokenizer: with current tables 188 combining marks assigned after Unicode 9 gave other ids (found in review, R-019). G-TX-6's second half (a second tokenizer class through the same loop) is still open. | The owner retired the agent that had submitted twice and said to do the fixes directly. | §3.4.6, §8.4.1, §8.6, R-019, `evidence/review/transducer-R15.txt` |
| 2026-12-13 | Harness intake stage I1 and slice a (engine, receipts, gate, mode, session, sink) accepted and on main at `600817e`; record IR-C-HAR-01 opened. A regulator intake (the conviction law, prediction operator and receipts of `src/rt/predict/`) was started the same day, ahead of the Phase 2 gate, as intake only. | The owner's build order of 2026-12-13 puts the free-energy regulator's unified loop first; intake has to precede its packets (§4.0). | §4.6, `evidence/intake/harness/` |
| 2026-12-13 | Harness intake, first accepted parts: P5-01 slice b (lanes, missions, runbook) and P5-02 (Elle survey). Finding carried into the rebuild: the source meets neither G-HAR-1 nor G-HAR-2 (a prior-receipt file with hand-written PASS lines is accepted; receipts carry no output or plan digest and are not chained), so `om-harness` is a rebuild of the engine and receipt, not a port. | The audit ran the source's own tests (68 passed, 1 failed on a missing out-of-tree input, 3 ignored) and executed nine probes against the unchanged source. | `evidence/intake/harness/`, `evidence/review/harness-intake-R15.txt` |
| 2026-12-13 | Second submission of P2-29 and P2-30 (`249b6f7`) checked and not accepted. It arrived by a forced push of main that removed four commits; `be92b31` restored them. From now on a submission by another agent goes to a branch named `submit/<topic>`; the certifier audits it there and merges it to main when certified. | A forced push destroyed evidence and records; uncertified code on main turns the lint gate red for every other agent (R12). | `evidence/review/transducer-R15.txt`, §8.4.1 |
| 2026-12-13 | Packets P2-33 to P2-36 (kernels) and P5-01 to P5-05 (harness) written at the owner's request, with batches and a submission checklist in §8.4.1. Phase 5 packets are opened ahead of the Phase 2 gate for the intake stages only and for the two pieces that need no engine (typed IR, the fail-closed engine with its receipts); §8.1 already allows Phases 4 to 6 to proceed on T-M1. | The owner wants two agents working in parallel, kernels and harness, submitting batches for audit and certification. | §8.4.1, §4.6 |
| 2026-12-13 | The engine core change run on the M1 (R-018): all checks pass, the shell cost per step at 32k is 2.1 times lower than R-004, and detached completion does not shorten the gap there. | The M1 is the machine the choice is for (L23 said to measure before choosing). | Completion mode stays inline. F12's linear term waits on S7; review P2-32 is still owed. |
| 2026-12-13 | PR-M1-1 run once at `67c0aa8` and entered as R-014 to R-017. K-E1 is the four printed STREAM rates. The probe's `supported` field is 1, which is the yes P2-27 names, and no timing was taken. Discovery parity on the M1 passed by exit status; its trace hash equals R-007, which was not required. Both debug digests equal R-012. A review of the sitting (`evidence/review/m1-measurements-R15.txt` part 2) accepted it. §3.4.5 now points at R-014. The same parity run on the M1, previously listed as not shown, is R-016. | The packet required the protocol before the run, and the run before the rows. | The block was not edited. No arm was repeated. R-012 was not edited. The at-most-58 and at-most-63 weight-read arithmetic is unchanged. P2-27 was not started. |

---

## 12. Decommission checklist

A source repo is decommissioned only when every box is ticked and the owner signs. Nothing here authorizes deletion.

| Repo | Harvest complete | Evidence and data archived | Nothing unique left (audit) | README points to the new home | Owner sign-off |
|---|---|---|---|---|---|
| Rust-TS-Tokio-Inference-Engine | ☐ | ☐ | ☐ | ☐ | ☐ |
| atoma-rust-runtime | ☐ | ☐ | ☐ | ☐ | ☐ |
| MetaSuperIntelligenceLabs hackathon repo | ☐ | ☐ | ☐ | ☐ | ☐ |
| PLE-Harness | ☐ | ☐ | ☐ | ☐ | ☐ |
| elle-worker | ☐ | ☐ | ☐ | ☐ | ☐ |
| Elle | ☐ | ☐ | ☐ | ☐ | ☐ |
| atoma-vite front end | ☐ | ☐ | ☐ | ☐ | ☐ |
| Dynanic-Hyperbolic-Neural-Graph | ☐ | ☐ | ☐ | ☐ | ☐ |
| SemDag-IR-BM25 | ☐ | ☐ | ☐ | ☐ | ☐ |
| AtomaDB-RAG-PAMI | ☐ | ☐ | ☐ | ☐ | ☐ |
| hybrid-HNPA-active-inference-LLM | ☐ | ☐ | ☐ | ☐ | ☐ |
| toroidal-isotropic-transformer | ☐ | ☐ | ☐ | ☐ | ☐ |

---

## 13. Open questions for the owner

| Q | Question | Default taken in this draft |
|---|---|---|
| Q1 | ~~Name and creation of the unified repository.~~ **Answered 2026-12-12:** `sbarteau2022/Atoma-Engineering-Lab`. | This file now lives at that repo's root (§11). |
| Q2 | Is the model boundary in §3.2 drawn where you want it, including the one-time JSON read of `config.json` and the safetensors header at load? | Yes, as written. |
| Q3 | Please attach the frontier harness audit and the frontier server audit, and the original `KAPPA_AUTOMATON_IMMUTABLE_CONTRACT.md`. | Rosters in §7 stay as candidates until then. |
| Q4 | Which model roster is the certification target for Phase 7, and which small model is the T-M1 end-to-end model? | Coverage set by the owner 2026-12-12 (§3.4 item 2): Mamba, looped, HGDN, sparse MoE, hyperbolic. HGDN first (Qwen3.6 MoE on T-MAC). T-M1 baseline model decided by the owner 2026-12-13: the smallest model with published benchmarks on named servers, which is Qwen3.5-0.8B (`mlx-community/Qwen3.5-0.8B-8bit` and `-4bit`; §3.4.4, dense HGDN, needs a dense feed-forward path in the executor). The earlier proposal (`Qwen3.5-4B-MLX-4bit`, `Qwen3.5-2B-MLX-4bit`) is withdrawn: those files were not on the owner's drive and have no published numbers on an 8 GB machine. Per-architecture models for the other four are chosen when their layer kinds open. |
| Q5 | Thresholds marked ⟨owner⟩ in §6. | Set at freeze. |
| Q6 | Is an MLX fallback path (§3.7) deemed necessary, or should uncovered layer kinds simply be holes? | Allowed, explicit and stamped. |
| Q7 | ~~Licence and visibility of the unified repo.~~ **Answered 2026-12-12:** the repo is to be **private**. The owner changes the visibility in GitHub settings. The Apache-2.0 `LICENSE` file from repo creation stays until the owner decides otherwise. | Harvest from every source, private ones included, may proceed through §4.0 once the repo is private. |
| Q8 | May a test inject a fault (an executor built only to throw, or a deliberately corrupted pool) to exercise the engine's sticky-fault paths? §0.4 forbids fakes that return canned answers and does not say whether a fault injector counts. | **Answered by the owner, 2026-12-13: yes** ("go ahead and implement the fixes ... we do what we know is correct"). Built as `rt_testing.h` and `test_fault.cpp` (§3.4.3, audit F11): hooks corrupt real state, the engine's real code meets it. |
| Q9 | The source's real-model drivers use 16-token pages, which makes a 32k context a 2,048-entry block table per sequence per step (L15). Was 16 chosen for a measured reason? | Keep 16 (it is the source's addressing contract, P0). S7 removes the per-step cost without changing the page size. |
| Q10 | On Apple unified memory, how much may the engine take? AtomaIntelligence needs a device budget and will not guess one (§3.4.4, AI-M3). | The operator states it. The record that could supply a default is written (P2-15: the working set Metal recommends); the rule that would read it is AI-M0 (§3.4.4), designed and waiting on this ruling. The A-ADAPT deepdive found no published derivation of a safe figure (EXTERNAL, `FRONTIER.md` LIT-A-ADAPT-05, 08, 10): llama.cpp leaves a fixed 1,024 MiB per device, Apple calls the recommended working set an approximation of a performance threshold, and MLX's server is reported to have panicked 24 GB and 96 GB machines while wiring that whole figure. |
| Q11 | "Matrix units in the spec decode, not just the prefill": §3.4.5 reads this as the matrix (multi-row) kernels, `qmm` and Metal 4.1 `matmul2d`, used for the L-row verify step. Is that the meaning, or is a specific hardware unit meant? | **Answered by the owner 2026-12-13: that reading is right.** |
| Q12 | May the regulator change the forward pass in ways that change the output (skip layers, experts or the head), or only in lossless ways (reuse, rows per pass, draft length)? | §3.4.5 keeps the lossy kind out of the throughput work and under PR-REG-2 with a declared loss bound. Open. |
| Q13 | "Symplectic" for the boundary transducer: §3.4.6 reads it as "invertible on its domain, and whatever cannot be carried is refused or receipted", with the geometry of a span (coordinate, phase, contract) left to Pillar B. Is that the meaning, or must the first transducer already carry geometry in its output? | The reading above. Open. |
| Q14 | For a pretrained checkpoint the transducer must give the checkpoint's own token ids, so its first algorithm is the checkpoint's (byte-pair merges for Qwen3.5), not greedy longest match over carriers. The tokenless carrier vocabulary stays for models of our own. Agreed? | Assumed yes; nothing else can run a pretrained model correctly. Open. |
| Q15 | The chat template is a Jinja program. Either the edge runs a template interpreter (a third-party crate, through intake) and the boundary receives the rendered ids with span marks, or the edge recognises each listed family's template and emits a typed `Template`, refusing an unlisted one. Which? | The typed `Template` per listed family, checked against the reference rendering: it keeps the interpreter out and matches how `family.rs` treats reference facts. Open. |
| Q16 | What may self-improvement change? (A) what §3.6 says: skills, policies and stored atoms only, through the regulator and an external verifier. (B) A plus the Python brigade working on a user's code folder with isolated copies, gates, a reviewer, merge and rollback, which needs a workspace isolation mechanism this plan does not specify. | The loop is being built to A (recommended). B is a larger product. Asked 2026-12-13. |
| Q17 | Is the PLE sub-profile a restriction of the one harness (A: one compaction mechanism; Rust PLE results are then not like-for-like with the old Python numbers), or a behaviour-compatible port (B: a second, lossy policy and the scorer's nudges, tested and replayed twice)? Is a PLE evaluation still a target at all? | Built to A (recommended). Asked 2026-12-13. |
