# om-harness system design
Date: 2026-12-27

## Responsibility
`om-harness` is the agentic execution core. It owns the loop state machine, plain data and canonical representations for loop plans and records, execution ports, chained receipts, replay, and traces. Callers provide model, tool, and run-control ports; the harness applies a typed `LoopPlan` and emits a receipt for each `LoopLog` entry.

## State and data flow
The loop evaluates through supplied ports and writes output bytes to `DirStore`, named by SHA-256. The caller owns persistence of receipts: they remain in memory until the caller writes them, and syncing a log does not sync the containing directory. `replay_loop` re-derives a log from the plan and store. This chain is an integrity relation, not a keyed signature; a party able to rewrite both the log and the caller-compared head can forge a replacement chain.

`Engine` wires process and tool executors behind `ToolPort`. A process wall budget terminates the command. Only `ProcessExecutor::supervised` also kills the command's grandchildren. Transport implementations remain at the edge.

## Crate boundaries
`ir` contains loop and harness data types and their canonical representations. `agent` implements state transitions and workspace operations. `Engine`, `ProcessExecutor`, and `ToolExecutor` attach execution backends. `store` owns content-addressed output; `trace` reads and writes run traces; `engineering` checks engineering manifests. `om-jail` provides the shell jail. This crate does not implement model HTTP transport or brigade coordination.

## Invariants and security
Tool calls pass through the loop's capability gate; process commands do not use that tool-call capability gate. Parsers enforce explicit bounds and refusal paths. `ir::harness_loop::valid_name` is the shared byte-level rule for tool, agent, workspace, and task names. Digest encoding and decoding use `om-ir`'s canonical lowercase hex helpers. The `test-seam` feature is off by default and test-only; it exposes both `GatedStore` failure injection and `agent::code::MemoryCode`. Shipped dependencies must not enable it.

## Parser consolidation
The slice parser now calls the shared `valid_name` rule rather than maintaining another predicate. Its name grammar remains 1 to 64 bytes of ASCII letters, digits, underscore, or hyphen. Slice and report code also use `om-ir`'s shared lowercase hex formatter. This removes duplicate implementations without changing accepted names or rendered digest text.

## Verification
Unit and integration tests cover loop transitions, replay, stores, traces, and refusal behavior. Workspace CI on the current PR head is the acceptance evidence for this change.
