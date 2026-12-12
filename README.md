# Atoma-Engineering-Lab

This is the single home for the unified Atoma system: a model-agnostic agentic harness with replay as a first-class ability, an interactive development platform (Ares SpecialOps), and a deterministic, persistent inference engine whose scheduler runs in Rust and Tokio. The twelve earlier Atoma repositories are read-only sources that get brought into this one through an audited intake and then decommissioned.

The whole plan lives in one file, [ONE_MIND.md](ONE_MIND.md). It holds the design, the standing rules, the quality gates, the preregistrations, the benchmark battery against the frontier, the build packets, the results ledger and the lessons learned. There are no side plans; if something is not in that file, it is not decided.

The one companion file is [FRONTIER.md](FRONTIER.md), the frontier literature document. It holds summaries of other people's published work only, grouped by aspect, and today covers five server aspects: scheduling (A-SCHED), attention kernels (A-ATTN), kernel engineering (A-KERN), prefix and KV reuse (A-PREFIX) and determinism (A-DET). Nothing in it is a result of this system.

Status: the plan is draft v0.2.0, awaiting owner review. Nothing from the source repos is copied in as is: each component goes through a sandboxed intake (audit, language certification, a current-literature deepdive, refactor, and a parity proof against its source) described in section 4.0 of the plan. No code has landed yet and no measurement has been made in this repository, so no performance claim about this system exists yet.
