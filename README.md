# Atoma-Engineering-Lab

<!-- block:intro -->
One home for the unified Atoma system: an agentic harness with replay as a first-class ability, and a deterministic, persistent inference engine (a sans-IO Rust scheduler, a Rust driver that runs it and writes the run's logs, a C++ core with an MLX executor). The engine is built to be model-agnostic; today the served path admits only the two Qwen3.5-0.8B checkpoints (4-bit, 8-bit) that passed PR-MLX-3. The twelve earlier Atoma repositories are read-only sources, brought in through an audited intake.

**The plan is one file: [ONE_MIND.md](ONE_MIND.md).** Design, rules, gates, preregistrations, packets, results ledger and lessons live there; if it is not there, it is not decided. [FRONTIER.md](FRONTIER.md) holds summaries of other people's published work only. ONE_MIND §8.8 is the inventory of every implementation, §8.9 the deletion register.

Edit this README by block, not whole: `python3 scripts/docs/readme_block.py list`, then `get`, `set` or `replace` one block (see the script's help).
<!-- /block:intro -->

## Where things stand

<!-- block:status -->
<!-- readme-facts: ledger=58 prereg=28 crates=45 -->

Measured on one machine, the owner's 8 GB M1, with Qwen3.5-0.8B (8-bit and 4-bit), plus cloud CPU where stated. No speed claim against other servers is in our favour yet.

| Area | State | Evidence |
|---|---|---|
| Model forward pass (MLX) | **Passes** PR-MLX-3 against a float32 reference; PR-MLX-1 and PR-MLX-2 failed and stay failed. | R-020, R-022, R-030, R-057 |
| Serving real tokens | Greedy replies equal the same prompt served alone, 400 of 400, with arrivals mid-generation. | R-033, R-034 |
| Server access | Every route but `/healthz` can ask for the bearer token of a named principal: a viewer reads what the server is, an operator or owner runs it, and a role that does not open a route is answered 403. The principals stand in a file of token digests (`--principals FILE`, its lines made by `om-server auth-issue`), and every decision about one goes into a chained record, checked by `om-server auth-verify` (refused strangers at a stated rate, the rest counted). A run's own record names the decision that let in each request it served. Off by default; an address off loopback is refused without it, and without TLS, unless each is waived by name. With or without it, a request a web page made, or one sent to a host name the server was not told of, is refused. Unmeasured. The gate as it stood with one token was reviewed twice by reviewers who built none of it (2026-12-24: 61 findings, 60 confirmed, none high, fixed or stated as open). The fixes were then read again, which found one high regression made by a fix and four medium points: all fixed before they were pushed but one, which is stated as open. The principals, the roles and the crate the gate moved to were read twice on 2026-12-25 by others who had written none of it (none high, six medium points, all fixed). Not independently reviewed: the jail against the kernel, and the harness's last round of fixes. No assessor has looked. | ONE_MIND §3.4.2, §8.4.48, §8.4.55 |
| Limits of the edge | Every transport limit is one checked record, those that apply shown at `GET /v1/engine`: connections, streams, headers, resets, body time and body bytes. Attack shapes are tests against the real binary. An independent review rejected the first form (a body in tiny chunks held forty times its size); mended, the mend unreviewed. | ONE_MIND §3.4.2 |
| Streaming and TLS at the edge | A streamed token reaches the client before the next one is made, over HTTP/1.1 and HTTP/2, in clear text and over TLS 1.3: at one token every 10 ms and 1 to 32 streams, 0.10 to 0.22 ms after the engine's side of the channel at the median, at most 1.4 times Go's `net/http`. Cloud CPU, a stand-in that keeps time in place of the engine, no model. TLS 1.3 alone, a new key for every connection, off until it is given a certificate. curl, Go, Node, Python and OpenAI's client stream from it. A relay still answers whole replies only. | ONE_MIND §8.4.56 |
| Live requests at the edge | No thread per live request: 10 to 11 threads from 64 to 4,096 live requests; the 256 cap is gone. Cloud CPU, reference engine. | R-041 |
| Speed against mlx-lm | **Lost** 36 of 36 verdicts, today's engine (main `ed03e56`). One stream, decode tok/s, ours against mlx-lm: 8-bit 51.7 vs 52.2 (inside the noise band), 4-bit 77.1 vs 85.3. At 4 streams per-stream decode is about half of mlx-lm's (8-bit 22.9 vs 39.5, 4-bit 22.5 vs 46.4), and first token takes 9 to 26% longer. oMLX not measured this time; R-035 (72 of 72 lost, 16 December) is superseded. | R-047 |
| Batched verify and rollback | Exact at 2 to 16 rows. One verify pass costs 1.26 to 1.28 single steps at 2 rows, 1.79 to 1.81 at 4, 13.9 to 14.2 at 8 (cause unmeasured). Draft lanes that add no weights (copying, recall, the counted rule) run on either engine. The counted rule is on by default on the MLX engine, which measures the price of a verify pass when it opens and leaves the rule out where a pass is dear; `--draft off` turns it off. On GitHub's hosted M1 it is 1.18 times as fast as no drafting at 8 bit, same tokens, and left out at 4 bit, where math and chat prompts did not gain. | R-036, R-042, DRAFT-M1, DRAFT-ON |
| Typed context DAG reuse | Exact on the served path (48 reuses, 444 pages byte-equal). Nothing about speed. | R-037 |
| What to keep in the K/V cache | Simulated on 24 recorded agent sessions: the value-density rule recomputes 18% fewer prompt ids than LRU, against a 28.5% ceiling. Not yet run on the engine. | R-043 |
| Relational lookup over the DAG | Measured across sessions, not built into the server. Across sessions the graph reads tree-like and a half-hyperbolic space fits it 21.5% better than a flat one. On 96 read-only question sessions, lookup by fitted node address recalls about 2,000 basis points more than recency, popularity or text (R-050). On 96 real refactoring sessions (94 diffs pass their checks, 72 of them now in the code) it still beats recency and its controls but not popularity or text, and every frozen reading is undetermined (R-051). Hyperbolic is not shown to beat flat in either, and a plain walk does at least as well. | R-044, R-045, R-046, R-050, R-051 |
| Paged decode read | **Closed** on the M1 under PR-PAGED-3: reading the new token apart from the cache costs 28 to 51 percent. The write-first read (PR-PAGED-5) is frozen and merged; its M1 sitting is owed. | R-038, R-039, R-040 |
| MLX memory | The engine reports what MLX's allocator holds and can cap its buffer cache (packet MEM-1). The cap is off until its M1 run sets a size. | ONE_MIND §8.4.22 |
| Toroidal attention and TPPE on the frozen model | Measured in two sittings on a Kaggle T4, weights untouched; nothing of it is in the server. TPPE in RoPE's place costs 0.01 to 0.08 nats of loss at 1024 tokens and 0.02 to 0.24 at 4096, where on structured records it changes 31 top tokens in 100, as many as removing the rotation: it is not a free exchange without training. A page's toroidal state picks no better pages than published statistics (0.001 of attention mass apart) and gives no better far field. The fixed-size form in softmax's place on all six attention layers costs 0.9 to 2.6 nats. Reading the best quarter of the pages keeps 90 to 97% of top tokens, so page picking is not lossless. Attention at 16384 tokens did not fit the card and is not measured. | R-055 |
| Fixed-point math against full precision | **Passes** PR-FX-ACC-1 on real activations, both checkpoints: worst recurrent-state error 3.15e-8 (8-bit) and 1.10e-8 (4-bit) over 4,096 tokens (kill 1e-2); the fixed run's token equals the float32 top token at 428 and 427 of 429 rows, the rest near ties. Cloud CPU and Kaggle T4. | R-054 |
| Memory geometry | On the one code graph tested, all-hyperbolic beat flat and mixed curvature (fits not fully converged). | R-024, R-028, R-029 |
| Harness | Fail-closed engine, MCP and model edges, chained receipts and replay; API models through the `om-server` relay. A labelled API track of PR-HAR-1 (61 tasks, decides nothing under PR-HAR-1): Beam 30/61, Nemotron 3.5 33/61 (a lower bound, throttled), every run replayed. | harness-R15, [results](evidence/harness/har1-api/live-2/RESULTS.txt) |
| Boundary transducer | Ids equal to the reference tokenizer on every Unicode scalar and the baseline prompts. | R-019 |
| Regulator | Receipts and replay built; shadow mode; drift estimator is a named hole. Learning from history, counted in replay (not served): learning within a run drafts better than history withheld in 5 of 8 cells (0.3 to 2.9% fewer steps per token, none worse); a seed carried across runs adds nothing; a curve fitted once beats it. | regulator-R15, R-053 |
| Persistent embedded mind | Built, empty: embedded SurrealDB copy cloned bucket by bucket from a home, a bad bucket refused by name, cold start with no server, withdrawal that syncs, reads served from memory. Cloud CPU: 100,000 atoms mint in 218 s and reopen in 1.06 s. Nothing minted yet. | ONE_MIND §3.5.4 |
| D-2 block kernel | Built, not served: the toroidal score with a conjunction order `b` (pairs multiplied inside blocks, blocks summed), exact features and sums that do not drift with the number of keys (rebuilt after its second review; the rebuild is unreviewed). A floor the arithmetic cannot resolve is refused by name. No measurement on a model; PR-BLOCK-1 is a draft, and both of its revisions were found unsound. | ONE_MIND §3.7.11 |
| Phase address for memory (helix) | Offline tool only: `om-reuse helix0` counts what a phase key (step of the session, act of the call) could add to recency, popularity and text before any phase arm exists. One development run. Its independent review found the deciding statistic biased by how densely a cell is read, so the tool now prints its counts and takes no decision; PR-MEM-2E is a draft that is not fit to freeze, and a corrected statistic and the run that decides are owed. | ONE_MIND §3.5.7 |
| Clock as an instrument | Built, not wired: a content-driven push on the clock's offset and window readings of any series. The early-warning reading of it is closed by a bound (the offset cannot beat the best reading of the series it is computed from); that it loses to a plain level detector is predicted, not proved. No run log read. | ONE_MIND §3.7.14 |
| Feed-forward byte meter | Built, not wired: the gated feed-forward block as rows per unit, linear top-k reads over it, and a count of the rows each read touched. By the arithmetic it pins, a dense key scan of a fitted table 32 times the hidden width reads three times the block; at 8 times the width it reads 77% of it, so that and routed tables stay open. Nothing trained, no block tapped. | ONE_MIND §3.7.15 |
| Reading a few feed-forward units in place of the block | **No gain** on Qwen3.5-0.8B 8-bit: with half, a quarter or an eighth of its units picked by its own gate, no layer of 24 meets the 0.10 error bound (best 0.225). The 4-bit block is closer (0.105 to 0.180) at fewer bytes, and misses the bound too. Second teacher owed. | R-058 |
| Atlas cryptography | Test bench only, not for use: the Atlas paper's envelope was built and run. It is not framing, so it cannot take HTTP/2's place, and as written it is not fit to protect a connection. A redesign mends two of its faults and has no review. What protects the edge is the sign-in gate and TLS 1.3, in the rows above. | ONE_MIND §3.4.2.2 |
| Contract for subagents | Built: a contract listing the places the code graph ties to a change, a handback held against both trees place by place, and a bound report that must say why a limit holds and what the redesign is. `om-loop dispatch --prereg` gives every subagent one and lands no work without its handback and a reviewer's ruling on what it leaves open (GOVERN-2). Its first version was rejected by its review; the third is reviewed, and what the review found is mended. Whether agents do better work under it is unmeasured. | ONE_MIND §3.6.5, §8.4.69 |

<!-- edge-table:begin -->
The five edges between the engine and the harness, and what closes each (generated from [edges.toml](evidence/system/edges.toml) by `scripts/docs/edge_table.py`).

| Edge | Connects | Closed by | State | Receipts |
|---|---|---|---|---|
| 1 | Loop log and the server's run logs | Run seal | Built: `om-seal` joins every model call to the server record, ticket and admission frame; an edit to any log is refused by name. `om-seal sign` signs a seal and `verify --require` holds it to named keys; where a side keeps a `times.log`, the seal binds its head. | [seal_e2e.rs](crates/om-harness-model/tests/suite/seal_e2e.rs) |
| 2 | Agent loop to step loop | System gate | Built on the reference oracle (proves the path, not a model): recorded sessions served by our engine with replies forced; `om-loop --seal` against a server process killed mid-request, restarted, every log replayed, four planted faults refused. Nightly in CI. Not run: two-slice `dispatch --coord`; the M1 leg (held, no-Mac order). | [relay_load.rs](crates/om-server/tests/relay_load.rs), [system_gate.rs](crates/om-harness-model/tests/suite/system_gate.rs) |
| 3 | Regulator to agent loop | One governor | Built: under `om-loop --governed` the regulator is asked at each reset, recall count and nudge, and its verdict is a chained entry that verifies. Under `om-loop --governor-acts FILE` it chooses the reset trigger from measured past runs and the run follows it; every other point still only records. | [coord_runs.rs](crates/om-harness-model/tests/suite/coord_runs.rs), [past_runs.rs](crates/om-harness-model/tests/suite/past_runs.rs) |
| 4 | Finished run to mind to a later step | First circuit | Built on the reference oracle (proves the path, not a model): a verified run's knowledge becomes atoms, the atoms a recall store, the store a later run's drafts, each hop bound by digest. On recorded replies of a real model, a task's own earlier run saves at most 1.4 % of draft steps beyond the request's own text, another task's run 0.4 % (R-056). A served run on a real model (PR-CIRC-1) is owed. | [circuit.rs](crates/om-harness-model/tests/suite/circuit.rs) |
| 5 | App and site to the agent loop | Typed edge | Half built: `om-ares serve` shows closed runs, their events and receipts behind the sign-in gate, each verified before it is shown, replays one from its files, starts runs of the plans its deployer gives it, and lets a person follow and steer a coordinated one as it goes on; and with `--app` it serves the page a person does that in (`apps/ares`), worked in a real browser by a test. Owed: TLS, a budget over several runs, a second reader of the page (R15). | [serve.rs](crates/om-ares/tests/serve.rs) |
<!-- edge-table:end -->

Full ledger: ONE_MIND §9. Preregistrations: §6, frozen by hash in [preregistrations.freeze](preregistrations.freeze).
<!-- /block:status -->

## How the pieces fit

<!-- block:architecture -->
```mermaid
flowchart LR
    C[Client / harness] -->|HTTP/1.1, h2c, SSE| S[om-server]
    S --> T[om-transduce<br/>bytes to typed ids]
    S --> SCH[om-sched + om-drive<br/>plans, run record]
    SCH --> R[om-regulator<br/>shadow mode]
    SCH --> E[native/rt engine<br/>C ABI]
    E --> X[MLX executor<br/>feature mlx: Metal, CPU or CUDA]
    I[om-intel + om-discover<br/>machine and model to plan] --> SCH
    D[om-dag<br/>typed context reuse] --> SCH
    E --> K[om-core<br/>chained receipts, replay]
```

Every source moves through: sandbox copy, audit and literature deepdive, refactor (no stubs), parity proof against the source, independent review (R15), certification and a ledger row.
<!-- /block:architecture -->

## Build and test

<!-- block:build -->
```sh
cargo test -p <crate>                 # scoped to what changed; CI runs the whole workspace at night
cargo run -p om-server -- intel       # identify this machine and what is resolved for it
cargo run -p om-server -- --listen 127.0.0.1:4800
native/rt/tests/run_tests.sh          # native suites under ASan + UBSan
python3 -I -B scripts/docs/check_readme.py   # this README against the repo
```

Tokenizer fixtures for the ignored tests live on branch `fixtures/qwen35-tokenizer`; the MLX paths need the `mlx` feature (Metal on macOS; elsewhere `OM_MLX_DEVICE=cpu` or `cuda`). Exact commands per measurement are in the ledger's Reproduce column.
<!-- /block:build -->

## Repository map

<!-- block:map -->
Rewritten 2026-12-25 against main `84c8987e` (packet DOCS-1, ONE_MIND §8.4.73): replaced, not added to. Certified comprehensive and current by an independent reviewer ([docs-1-R15.txt](evidence/review/docs-1-R15.txt)). Each crate in full: ONE_MIND §3.3; each implementation: §8.8.

| Path | Holds |
|---|---|
| `crates/` | 45 Rust crates (`om-*`) in four parts: base, engine, harness, tools (below) |
| `native/rt/` | C++ engine core, C ABI, CPU reference executor, MLX executor behind a feature |
| `apps/ares/` | the page `om-ares` serves (TypeScript, no packages) |
| `bindings/` | TypeScript generated from Rust types by ts-rs; never edited by hand |
| `sandbox/` | Unchanged source copies at pinned commits, never built |
| `evidence/` | Receipts per ledger row; `review/` holds one independent review per subject |
| `scripts/` | Measurement, verification, CI and docs scripts |
| `adjustment-log/` | One ONE_MIND §11 row per pull request, folded into §11 after merge |

| Crate | Part | What it does |
|---|---|---|
| `om-edge` | base | what every HTTP listener does before a route: transport limits, accept loop, framing, host and origin rule |
| `om-energy` | base | the chained `energy.log` beside a run: RAPL and NVIDIA (NVML) joules sampled, absent with the reason where unread |
| `om-gate` | base | the sign-in gate: principals and roles, route classes, the chained decision log and its check |
| `om-ir` | base | what every crate shares: errors and holes, the digest, Q32.31 words, lanes, tokenizer and chat types |
| `om-private` | base | record folders and files only the owner's account can reach; hiding a process from the user's others |
| `om-times` | base | the chained `times.log` beside a record |
| `om-core` | engine | model identity, sealed step and request receipts, replay |
| `om-dag` | engine | typed context DAG: what cached state may be reused and what to evict |
| `om-discover` | engine | reads a checkpoint's own files into a typed model description |
| `om-drive` | engine | runs scheduler plans on the reference or MLX engine with the regulator; five logs that replay |
| `om-engine-ir` | engine | types and encodings of a model, a machine and a kernel |
| `om-engine-sys` | engine | the binding to `native/rt` over the C ABI |
| `om-fixed` | engine | Q32.31 arithmetic and CORDIC |
| `om-intel` | engine | hardware, model facts and operator statement to an activation; kernel registry and selection |
| `om-regulator` | engine | the free-energy regulator outside the model: shadow or acting decisions as chained receipts |
| `om-sched` | engine | deterministic scheduler core: three policies, chained decision records |
| `om-server` | engine | the process edge: HTTP/1.1, h2c, TLS 1.3, token and OpenAI-shaped routes, relay to an API model |
| `om-torus` | engine | D-2 toroidal kernels, clock, ledger, hold, and the recall store draft lane R reads |
| `om-transduce` | engine | boundary transducer: one tokenizer program per vocabulary, typed hashed spans |
| `om-ares` | harness | the app edge and its page (`apps/ares`): closed runs, starting and steering runs |
| `om-calc` | harness | the engineering calculator: exact rationals with units, a rechecked workbook |
| `om-cite` | harness | sourced statements: a pinned paper library, the calls that read it and cite from it, the second model's verdict call |
| `om-code` | harness | code facts of Rust and C-family files, the linked code graph, seams, subagent contracts |
| `om-contract` | harness | contract, handback and bound report between an orchestrator and a subagent |
| `om-coord` | harness | the brigade coordinator: monitor, nudges, redesign answers, sealed chain, spool bus |
| `om-frontier` | harness | skills pinned by digest and the frontier loop under owner approval |
| `om-harness` | harness | the agent loop over ports: receipts, replay, sealed executors, the content store |
| `om-harness-mcp` | harness | MCP client over stdio and Streamable HTTP |
| `om-harness-model` | harness | `om-loop`: the model edge, runs, replay, dispatch, governance, kit, ACP |
| `om-hosted` | harness | hosted research library client and the telemetry export |
| `om-jail` | harness | the shell jail: Landlock and a call filter on Linux, Seatbelt on macOS |
| `om-json` | harness | strict std-only JSON reader and writer |
| `om-memory` | harness | short-term memory in an embedded Qdrant Edge shard |
| `om-mind` | harness | the persistent mind in an embedded SurrealDB copy |
| `om-ple` | harness | the harness as a Physical-Engineering's Last Exam entry |
| `om-prereg` | harness | the frozen preregistration format |
| `om-task` | harness | a finished task's logs, page and digests, from its closed record |
| `om-telemetry` | harness | SQLite projection of run folders' receipt chains |
| `om-tile` | harness | the tile address of the TIT experiments: a face walk and well coordinates, with its stored bytes |
| `om-bench` | tools | graph geometry measurements (PR-MEM-3, PR-SIG-1, PR-DIM-1) |
| `om-ffread` | tools | captured feed-forward rows of a real checkpoint and the reads scored on them (T-6) |
| `om-freeze` | tools | preregistration freezer and the document and code gates |
| `om-report` | tools | the report of a finished run, checked byte for byte |
| `om-reuse` | tools | memory reuse, lookup and geometry analyses over recorded sessions |
| `om-seal` | tools | the run seal binding a loop run to the server runs that served it |

Where each kind of file goes: ONE_MIND §3.3.
<!-- /block:map -->

## How work is done

<!-- block:process -->
Rule R22 (ONE_MIND §2): ground each change in the frontier and in the code it lands in, preregister, then build. An orchestrator splits work into scoped packets for subagents, audits each submission adversarially, tests it and merges it; subagents push to `submit/<topic>` branches, never to main. Everything is reviewed by someone who did not write it (R15); the reviewer's text is kept unchanged under [evidence/review](evidence/review), and each file's header states its verdict. A nightly run reviews, fixes and merges open pull requests; a janitor keeps this README and the index current.
<!-- /block:process -->
