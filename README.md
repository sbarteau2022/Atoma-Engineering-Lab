# Atoma-Engineering-Lab

This is the single home for the unified Atoma system: a model-agnostic agentic harness with replay as a first-class ability, an interactive development platform (Ares SpecialOps), and a deterministic, persistent inference engine whose scheduler runs in Rust and Tokio. The twelve earlier Atoma repositories are read-only sources that get brought into this one through an audited intake and then decommissioned.

The whole plan lives in one file, [ONE_MIND.md](ONE_MIND.md). It holds the design, the standing rules, the quality gates, the preregistrations, the benchmark battery against the frontier, the build packets, the results ledger and the lessons learned. There are no side plans; if something is not in that file, it is not decided.

The one companion file is [FRONTIER.md](FRONTIER.md), the frontier literature document. It holds summaries of other people's published work only, grouped by aspect, and today covers five server aspects: scheduling (A-SCHED), attention kernels (A-ATTN), kernel engineering (A-KERN), prefix and KV reuse (A-PREFIX) and determinism (A-DET). Nothing in it is a result of this system.

Status: the plan is draft v0.4.0, awaiting owner review. Nothing from the source repos is copied in as is: each component goes through a sandboxed intake (audit, language certification, a current-literature deepdive in [FRONTIER.md](FRONTIER.md), refactor, and a parity proof against its source) described in section 4.0 of the plan. The first code is in: `crates/om-server`, an HTTP/1.1 and HTTP/2 edge that streams tokens, and `crates/om-ir`, the typed error and hole registry. No engine is linked yet, so generation requests answer 501 and name the missing piece. No measurement has been made in this repository, so no performance claim about this system exists.

```sh
cargo test --workspace                      # 16 tests
cargo run -p om-server -- --listen 127.0.0.1:4800
curl --http2-prior-knowledge http://127.0.0.1:4800/v1/engine
```
