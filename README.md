# Atoma-Engineering-Lab

This is the single home for the unified Atoma system: a model-agnostic agentic harness with replay as a first-class ability, an interactive development platform (Ares SpecialOps), and a deterministic, persistent inference engine whose scheduler runs in Rust and Tokio. The twelve earlier Atoma repositories are read-only sources that get brought into this one through an audited intake and then decommissioned.

The whole plan lives in one file, [ONE_MIND.md](ONE_MIND.md). It holds the design, the standing rules, the quality gates, the preregistrations, the benchmark battery against the frontier, the build packets, the results ledger and the lessons learned. There are no side plans; if something is not in that file, it is not decided.

The one companion file is [FRONTIER.md](FRONTIER.md), the frontier literature document. It holds summaries of other people's published work only, grouped by aspect, and today covers five server aspects: scheduling (A-SCHED), attention kernels (A-ATTN), kernel engineering (A-KERN), prefix and KV reuse (A-PREFIX) and determinism (A-DET). Nothing in it is a result of this system.

Status: the plan is draft v0.5.0, awaiting owner review. Nothing from the source repos is copied in as is: each component goes through a sandboxed intake (audit, language certification, a current-literature deepdive in [FRONTIER.md](FRONTIER.md), refactor, and a parity proof against its source) described in section 4.0 of the plan. Two pieces of code are in. `crates/om-server` is an HTTP/1.1 and HTTP/2 edge that streams tokens, with `crates/om-ir` as the typed error and hole registry; no engine is linked to it yet, so generation requests answer 501 and name the missing piece. `native/rt` is the portable C++ engine core (C ABI v3, engine shell, pools, plan validator and the CPU reference oracle), taken in from the source engine, refactored so that every failure says where and why, and proven byte-for-byte equal to its source on tokens, receipts and state. It also carries a step timeline and a hardware record so throughput can be judged from the engine's own clock. The MLX and Metal half of the engine is not in yet; it needs a Mac to build and measure.

Two measurements exist (plan section 9), both made on a cloud Linux CPU with the reference oracle: the parity proof, and the engine shell's own cost per decode step, which grows with context. Neither is a model throughput number, and no performance claim about this system exists yet.

```sh
cargo test --workspace                      # 16 tests (server edge)
cargo run -p om-server -- --listen 127.0.0.1:4800
curl --http2-prior-knowledge http://127.0.0.1:4800/v1/engine

native/rt/tests/run_tests.sh                # 10 native suites under ASan + UBSan
native/rt/tests/run_parity.sh               # intake parity: source against refactor
native/rt/tests/run_step_timeline.sh        # where a decode step's wall time goes (engine shell)
```
