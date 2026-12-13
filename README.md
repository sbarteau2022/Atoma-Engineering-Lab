# Atoma-Engineering-Lab

This is the single home for the unified Atoma system: a model-agnostic agentic harness with replay as a first-class ability, an interactive development platform (Ares SpecialOps), and a deterministic, persistent inference engine whose scheduler runs in Rust and Tokio. The twelve earlier Atoma repositories are read-only sources that get brought into this one through an audited intake and then decommissioned.

The whole plan lives in one file, [ONE_MIND.md](ONE_MIND.md). It holds the design, the standing rules, the quality gates, the preregistrations, the benchmark battery against the frontier, the build packets, the results ledger and the lessons learned. There are no side plans; if something is not in that file, it is not decided.

The one companion file is [FRONTIER.md](FRONTIER.md), the frontier literature document. It holds summaries of other people's published work only, grouped by aspect, and today covers six server aspects: scheduling (A-SCHED), attention kernels (A-ATTN), kernel engineering (A-KERN), prefix and KV reuse (A-PREFIX), determinism (A-DET), and model identification and adaptation (A-ADAPT). Nothing in it is a result of this system.

Status: the plan is draft v0.6.2, awaiting owner review. Nothing from the source repos is copied in as is: each component goes through a sandboxed intake (audit, language certification, a current-literature deepdive in [FRONTIER.md](FRONTIER.md), refactor, and a parity proof against its source) described in section 4.0 of the plan. Three pieces of code are in. `crates/om-server` is an HTTP/1.1 and HTTP/2 edge that streams tokens, with `crates/om-ir` as the typed errors, hole registry, hardware record and model facts; no engine is linked to it yet, so generation requests answer 501 and name the missing piece. `native/rt` is the portable C++ engine core (C ABI v3, engine shell, pools, plan validator and the CPU reference oracle), taken in from the source engine, refactored so that every failure says where and why, and proven byte-for-byte equal to its source on tokens, receipts and state. It also carries a step timeline and a hardware probe so throughput can be judged from the engine's own clock. The MLX and Metal half of the engine is not in yet; it needs a Mac to build and measure.

The third piece is AtomaIntelligence (`crates/om-intel`, plan section 3.4.4), the layer that turns "what machine is this and what model is this" into how the engine is started. `crates/om-engine-sys` runs the hardware probe; the resolver takes that record, a model's layer facts and what the operator states, and returns the kernel set for each layer kind and every engine value (pages, snapshots, running sequences, step budget), each with the rule that produced it. It guesses nothing: a missing input is answered with the hole that would supply it. Today it identifies the CPU and memory, sizes the pools exactly, and applies one value for real (the edge thread count). The GPU half of the record (the Metal device, its recommended working set and largest buffer) is built for macOS and has run on the M1, where it reads an "Apple M1" device, a recommended working set of 5.33 GiB of the 8 GB, and a largest buffer of 4 GiB; no rule uses it yet. It cannot yet select a serving kernel, because the only kernel set in this repository is the CPU oracle, which it will not put in a serving seat.

Reading a model from disk is `crates/om-discover`, rebuilt from the source engine's discovery code through the same intake. It reads a checkpoint folder's `config.json` and the header of every safetensors file into a typed description: each layer's mixer, attention geometry and position scheme, the recurrent state sizes, and where every value the checkpoint did not state came from. It refuses a field of the wrong type instead of substituting a default, and it invents nothing, so a model that states no element type has none. It reads five real architectures (Qwen3.6 hybrid MoE, Nemotron-H, Gemma 4 E4B, Muse Glimmer, QwQ-32B) to the same facts the resolver was tested on. It is not yet proven equal to its source, not yet connected to `om-server intel`, and has not read a real checkpoint; those are the next three steps.

Measurements so far (plan section 9) are the parity proof and the engine shell's own cost per decode step, on a cloud Linux CPU and on the owner's M1, both with the reference oracle. None is a model throughput number, and no performance claim about this system exists yet.

```sh
cargo test --workspace                      # 106 tests (server edge, hardware probe, resolver, model discovery)
cargo run -p om-server -- intel             # identify this machine and print what is resolved for it
cargo run -p om-server -- --listen 127.0.0.1:4800
curl --http2-prior-knowledge http://127.0.0.1:4800/v1/engine

native/rt/tests/run_tests.sh                # 10 native suites under ASan + UBSan
native/rt/tests/run_parity.sh               # intake parity: source against refactor
native/rt/tests/run_step_timeline.sh        # where a decode step's wall time goes (engine shell)
```
