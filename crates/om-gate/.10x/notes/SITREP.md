# om-gate: SITREP

Crate 12 of the sweep. Written 2026-12-28 on `27b130ec`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-gate/PREREG.txt`.

**Goal.** One sign-in gate for every edge: nothing passes without a decision, and every decision about a principal is in the log first.
**Dependents.** om-ares, om-edge, om-server.
**Compatibility.** The bytes of the policy (its version), the log (version 2), the decision (version 2) and the principals file stay to the byte.
**Trust boundary.** Whoever can reach the port. The principals file and the log are the account's own. The log's chain has no key.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| GAT-1 | medium | the log's head, written at shutdown, can stay half written after a crash or a full disk, and its name is not synced; the next start then refuses the log's name | its own writer, older than `om_private::write_new_own` | P2 |
| GAT-2 | medium | the new log's header is synced, its name in the folder is not: a power cut can lose the whole log | same | P2 |
| GAT-3 | low | a reader of its own beside `om_ir::reader::Reader` | written before the shared one | P2 |
| GAT-4 | low | `Recorded` and `Spared` do one job in two types, with `pass` written twice | HARDEN-1 added the second beside the first | P2 |
| GAT-5 | low | dead conditions: `stands` lets through what is not a regular file, which the open refused already; branches for systems that are not Unix | kept from an earlier open | P2 |
| GAT-6 | low | about twenty public names with no user outside the crate | never narrowed | P2 |
| GAT-7 | low | `issue` syncs a folder with its own copy of `om_private`'s code | written before the shared one | P2 |

**Math.** None. Whole numbers only.

**Found later:** GAT-8 (medium), two gates could write one log; the gate that holds it locks it.
