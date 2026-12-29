# om-contract system design
Date: 2026-12-27

## Responsibility
`om-contract` defines a canonical typed contract between an orchestrator and a subagent on a bounded engineering task. A `Contract` carries the packet, base commit, code-graph digest, touched symbols, affected places, context references, and the maximum unread count. A `Handback` answers each place and context item, names additional file changes, explains untouched symbols, and records any bounds met.

## State and evidence flow
The orchestrator issues the contract from a graph of the base tree. To check a handback, the caller supplies readers for base-tree and submitted-tree files and a `Seen` value derived from its own graphs. The checker does not trust the handback to describe its own changes: it derives moved and reworded symbols and extra changed files from `Seen`, checks place answers and source-line quotes, verifies the context answer count, and reports missing or inconsistent `also` and `untouched` entries. It validates evidence structure; a human still judges whether a stated reason is true or a quote was understood.

## Bounds
A `Bound` is a limit report with one of four kinds: measured, derived, frozen, or resource. It names a goal, claim, cause, evidence, and redesigns. Measured bounds include null and power shares; the instrument needs at least 20 worlds, at most 10 percent false alarms, and at least 50 percent power. Derived bounds list assumptions and their standing. Frozen bounds cannot turn a preregistered test into a ban on pursuing an idea. The claim of a resource bound is to name the need; no check reads for it. The judge checks evidence paths, nonempty bounded evidence files and their SHA-256, shares, reasons, redesigns, and whether the limit remains open. A law requires no open points and independent refutations for distinct causes, each with evidence of other bytes, except a derived limit with every premise held. `open_points` makes unresolved items explicit.

## Canonical text and crate boundaries
Both records use ordered, versioned line formats with one final line feed. Parsing rejects missing or extra fields and checks that re-rendering gives the exact input. Paths of places and files are encoded as a single word (the evidence paths of a bound stand as they are, and hold no space): whitespace, percent signs, and invisible characters use percent-encoded bytes. Control and invisible characters are refused in ordinary fields; a quote line may hold a tab and the emoji selectors U+FE0E and U+FE0F, and quotes are compared through legible line normalization. Digests are exactly 64 lowercase hex digits, decoded with `om_ir::digest::unhex`. `om-ir` owns the digest type and shared codec; this crate owns the contract semantics and SHA-256 record identity. It owns no files, network client, run state, or orchestration policy.

## Limits and verification
The checker cannot prove the truth of a human explanation or prevent someone from guessing a short source line; it checks the structural evidence and exposes that judgment to review. The crate's own tests (`tests/suite/`) exercise canonical render/parse, malformed records, pinned digests, random edits, bounds, and handback checking; `om-code` tests the contract issued from a graph and a handback over real trees. Workspace CI on the current PR head is the acceptance evidence for the digest-reader consolidation.
