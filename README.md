# Atoma-Engineering-Lab

This is the single home for the unified Atoma system: a model-agnostic agentic harness with replay as a first-class ability, an interactive development platform (Ares SpecialOps), and a deterministic, persistent inference engine whose scheduler runs in Rust and Tokio. The twelve earlier Atoma repositories are read-only sources that get brought into this one through an audited intake and then decommissioned.

The whole plan lives in one file, [ONE_MIND.md](ONE_MIND.md). It holds the design, the standing rules, the quality gates, the preregistrations, the benchmark battery against the frontier, the build packets, the results ledger and the lessons learned. There are no side plans; if something is not in that file, it is not decided.

The one companion file is [FRONTIER.md](FRONTIER.md), the frontier literature document. It holds summaries of other people's published work only, grouped by aspect, and today covers six server aspects: scheduling (A-SCHED), attention kernels (A-ATTN), kernel engineering (A-KERN), prefix and KV reuse (A-PREFIX), determinism (A-DET), and model identification and adaptation (A-ADAPT). Nothing in it is a result of this system.

Status: the plan is draft v0.6.6, awaiting owner review. Nothing from the source repos is copied in as is: each component goes through a sandboxed intake (audit, language certification, a current-literature deepdive in [FRONTIER.md](FRONTIER.md), refactor, and a parity proof against its source) described in section 4.0 of the plan. Three pieces of code are in. `crates/om-server` is an HTTP/1.1 and HTTP/2 edge that streams tokens, with `crates/om-ir` as the typed errors, hole registry, hardware record and model facts; no engine is linked to it yet, so generation requests answer 501 and name the missing piece. `native/rt` is the portable C++ engine core (C ABI v3, engine shell, pools, plan validator and the CPU reference oracle), taken in from the source engine, refactored so that every failure says where and why, and proven byte-for-byte equal to its source on tokens, receipts and state. It also carries a step timeline and a hardware probe so throughput can be judged from the engine's own clock. The MLX and Metal half of the engine is not in yet; it needs a Mac to build and measure.

The third piece is AtomaIntelligence (`crates/om-intel`, plan section 3.4.4), the layer that turns "what machine is this and what model is this" into how the engine is started. `crates/om-engine-sys` runs the hardware probe; the resolver takes that record, a model's layer facts and what the operator states, and returns the kernel set for each layer kind and every engine value (pages, snapshots, running sequences, step budget), each with the rule that produced it. It guesses nothing: a missing input is answered with the hole that would supply it. Today it identifies the CPU and memory, sizes the pools exactly, and applies one value for real (the edge thread count). The GPU half of the record (the Metal device, its recommended working set and largest buffer) is built for macOS and has run on the M1, where it reads an "Apple M1" device, a recommended working set of 5.33 GiB of the 8 GB, and a largest buffer of 4 GiB; no rule uses it yet. It cannot yet select a serving kernel, because the only kernel set in this repository is the CPU oracle, which it will not put in a serving seat.

Reading a model from disk is `crates/om-discover`, rebuilt from the source engine's discovery code through the same intake. It reads a checkpoint folder's `config.json` and the header of every safetensors file into a typed description: each layer's mixer, attention geometry and position scheme, the recurrent state sizes, and where every value the checkpoint did not state came from. It refuses a field of the wrong type instead of substituting a default, and it invents nothing, so a model that states no element type has none. It reads five real architectures (Qwen3.6 hybrid MoE, Nemotron-H, Gemma 4 E4B, Muse Glimmer, QwQ-32B) to the same facts the resolver was tested on. Run side by side with its source on 55 inputs, it gives the identical answer on 33 and differs on 22, each a case where the audit had found the source wrong. `om-server intel --model <folder>` now hands what it reads to AtomaIntelligence and prints the model, its weight files and the plan resolved for it on this machine; every input the plan needs is stated on the command line and none is assumed. On the M1 it has read the real Qwen3.5-0.8B checkpoint (8-bit and 4-bit), the baseline model chosen because others have published numbers for it on that machine, and resolved a verify plan for it; a serving plan stops at the missing throughput kernels. No model has been run yet. With `--hash-weights` the report adds a digest of the weights (`om-weights-digest-v1`: every tensor's name, type, shape, length and data) and refuses a checkpoint that has no tensor, or a weight file whose header is no longer the one discovery read. It always lists what the checkpoint did not state and the reference supplied.

Section 3.4.5 of the plan is a design draft, with nothing built, for the next layer: what a kernel must state to be registered, how AtomaIntelligence would keep choosing kernels while serving, and how the engine moves from graphs built every step to programs that persist. Its starting point is a measured one: the baseline servers read about the same weight bytes per second on the 4-bit and 8-bit model, so on this machine fewer bytes per token is the main route to speed.

Section 3.4.6 is the design, also unbuilt, for how text enters: a boundary transducer that turns bytes into typed spans of token ids. The model's tokenizer files are read once at the edge into a typed vocabulary, AtomaIntelligence compiles one transducer program per model from it at attach, the transducer inside the boundary never sees JSON, every loss is refused or receipted, and its ids must equal the checkpoint's own tokenizer's.

Measurements so far (plan section 9) are the parity proof and the engine shell's own cost per decode step, on a cloud Linux CPU and on the owner's M1, both with the reference oracle, and the PR-M1-1 sitting on this M1: STREAM bandwidth (R-014), the Metal 4.1 tensor-ops probe (R-015), the discovery parity re-run (R-016), and the weights digests of both Qwen3.5-0.8B checkpoints (R-017). None is a model throughput number, and no performance claim about this system exists yet. PR-M1-1 was written before that sitting and run once. A review of the draft found three problems, fixed in the text before it was committed. A review of the sitting accepted the four rows.

```sh
cargo test --workspace                      # 122 tests (server edge, hardware probe, resolver, model discovery)
cargo run -p om-server -- intel             # identify this machine and print what is resolved for it
cargo run -p om-server -- intel --model ~/models/Qwen3.5-0.8B-8bit --purpose verify --context 8192 \
    --device-budget 4GiB --working-reserve 512MiB   # read a checkpoint and print the plan for it
cargo run -p om-server -- --listen 127.0.0.1:4800
curl --http2-prior-knowledge http://127.0.0.1:4800/v1/engine

native/rt/tests/run_tests.sh                # 12 native suites under ASan + UBSan
native/rt/tests/run_parity.sh               # intake parity: source against refactor
native/rt/tests/run_step_timeline.sh        # where a decode step's wall time goes (engine shell)
```

## Independent reviews

Everything here is reviewed by someone who did not write it (plan rule R15). Each review is a file under [evidence/review](evidence/review), holding the reviewer's text unchanged and then a check of that text against the code. None of them certifies a component: certification is intake stage I9, and no component has reached it.

| Subject | File | State |
|---|---|---|
| Model discovery and the model report | [discover-R15.txt](evidence/review/discover-R15.txt) | Two findings, both fixed. The review is partial; four items are owed by the reviewer. |
| Resolver and its 19 rules | [intel-R15.txt](evidence/review/intel-R15.txt) | No finding. No worked derivation; two items owed. |
| Engine core | [engine-core-R15.txt](evidence/review/engine-core-R15.txt) | One finding, fixed with a test. The C++ files were not reviewed line by line; two items owed. Audit findings F11 and F17 are fixed and F12 reduced by the author (part 5); that change still needs its own review. |
| MLX executor audit | [mlx-executor-R15.txt](evidence/review/mlx-executor-R15.txt) | Seven corrections, applied. |
| Weights digest | [weights-digest-R15.txt](evidence/review/weights-digest-R15.txt) | Not accepted as submitted. The rewrite was reviewed, two defects were found and fixed, and the fix was checked by the rewrite's author: accepted. The M1 measurement is R-017. |
| M1 measurements (PR-M1-1) | [m1-measurements-R15.txt](evidence/review/m1-measurements-R15.txt) | Draft not accepted; three findings fixed in the protocol before the commit. The sitting was reviewed and accepted. |
| Tokenizer | [tokenizer-R15.txt](evidence/review/tokenizer-R15.txt) | Not accepted; kept in the sandbox as a parity reference. The design that replaces it is plan section 3.4.6. |
| Typed vocabulary and transducer (first submission) | [transducer-R15.txt](evidence/review/transducer-R15.txt) | Not accepted and reverted: placeholder code, wrong ids, the real tokenizer file refused. The file lists what a resubmission must show. |
| M1 measurements (bandwidth, Metal 4.1 probe, discovery parity, weights digests) | [m1-measurements-R15.txt](evidence/review/m1-measurements-R15.txt) | The protocol was reviewed before the run; the run and its evidence were checked afterwards: sound. |
| Harness intake (research-grade harness, Elle survey) | [harness-intake-R15.txt](evidence/review/harness-intake-R15.txt) | Lanes and missions audit and the Elle survey accepted. The source meets neither G-HAR-1 nor G-HAR-2, so the engine and receipts are rebuilt, not ported. Other slices still to come. |

Where each kind of file goes is in section 3.3 of the plan.
