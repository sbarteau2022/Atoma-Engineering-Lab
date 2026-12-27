# om-coord system design
Date: 2026-12-27

## Responsibility
`om-coord` is the brigade-coordinator core. It monitors ordered subagent evidence, detects configured stuck conditions, sends nudges and orders, checks answers, and carries typed coordination messages between agents. It provides in-process buses and a persisted spool boundary; caller wiring and outer policy remain outside the persistence format.

## State and data flow
The monitor reads a sealed chain prefix and derives repeated-call, failure, spend-without-movement, and ignored-nudge signals deterministically. The coordinator evaluates those signals against configured limits and grace periods. Seat actions and bus messages carry bounded names, text, sequence numbers, and digests. The spool records messages and acknowledgements with a chained integrity relation so recovery can determine committed and pending work. Replay and crash tests cover interruption around these transitions.

## Crate boundaries
The crate owns monitor, answer, chain/log, bus, seat, and spool behavior. `om-harness` supplies shared harness data and storage traits; `om-ir` supplies digest primitives. `om-coord` does not implement model HTTP, the agent execution loop, or the outer command-line policy.

## Invariants and security
Inputs are untrusted protocol data. Readers enforce byte and count limits, exact field structure, sequence ordering, digest shape, and end-of-record checks before accepting state. Agent names use `om_harness::ir::harness_loop::valid_name`, the same byte-level rule used by harness tools and workspaces. Removing a duplicate predicate leaves the accepted name grammar and refusal behavior unchanged. Spool operations stay under the configured root and verify integrity before replay; a hash chain detects inconsistency but is not a keyed signature against an actor able to rewrite all stored state.

## Verification
The crate's unit and integration suites cover monitor policy, buses, spool replay, and crash/refusal paths. Workspace CI on this exact crate-scoped revision is required before merge.
