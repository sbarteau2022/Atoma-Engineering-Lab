# om-harness-model system design
Date: 2026-12-27

## Responsibility
`om-harness-model` is the command and model edge around `om-harness`. It turns command-line choices and local run records into typed harness inputs and adapts an OpenAI-compatible `/v1/chat/completions` endpoint to the harness `ModelPort`. It also owns dispatch, task-set, gate, turns, and coordination-source parsing for this executable.

## State and data flow
The crate validates inputs and builds typed requests. Its blocking HTTP/1.1 client sends those requests under a wall budget and decodes response bytes into a typed model reply or failure. Retry behavior belongs to the harness loop policy. Task sets, gate files, turns files, and coordinator source declarations are parsed into bounded typed structures before use by the harness and coordinator. The crate owns endpoint/command configuration; it does not own durable receipts or the harness output store.

## Crate boundaries
`om-harness` owns the state machine, shared core data, name validation, and execution interfaces. `om-coord` owns brigade coordination and its spool. `om-ir` owns digest bytes and canonical lowercase hex operations. `om-harness-model` owns local orchestration and model transport; the core crates do not inherit JSON or network dependencies from this edge. The HTTP client is plain HTTP/1.1 and does not provide TLS.

## Invariants and security
Text readers reject non-ASCII digits, signs, noncanonical leading zeros, overflow, malformed lowercase digests, invalid names, extra fields, and truncated inputs. The shared decimal reader accepts one canonical unsigned decimal form; callers retain zero and range checks appropriate to each field. Digest parsing delegates to `om_ir::digest::unhex`, and tool, agent, workspace, and task names use the shared harness `valid_name` rule. Endpoint input and response sizes and time are bounded by the HTTP edge's configured contract; the crate makes no TLS guarantee.

## Verification
The crate tests cover dispatch, task sets, gate and turns files, coordination sources, wire formats, endpoint failures, and refusal cases. Workspace CI on this exact crate-scoped revision is required before merge.
