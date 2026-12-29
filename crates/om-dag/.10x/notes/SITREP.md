# om-dag: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-dag/PREREG.txt`.

**Goal.** The typed context DAG: span identity nodes, which cached state may be reused, and what to evict.
**Dependents.** om-sched (the served path, `Lru` only), om-reuse (the simulator of PR-MEM-1).
**Compatibility.** Span identities, the record digest, the chunk plan, the eviction order of both policies (om-reuse has recorded results).
**Trust boundary.** Token ids and spans from a request. A wrong equality serves another request's state.

**Equality.** No fault found: an identity covers a fixed 32-byte parent, the kind, the salt with its length and then the ids, and `shared_starts` compares parent, kind, start and salt before any id.

Times are of a release build on this shared machine, two spans a node, all second spans under one parent.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| DAG-1 | medium | `shared_starts`, on the scheduler's lookup path, scans every record: 0.52 ms at 1,001 nodes, 5.8 ms at 10,001, 107 ms at 100,001 | no index by parent; each record is also looked up in the node map before it is filtered | P1 |
| DAG-2 | low | `evict` under the ceiling still walks every node to find the pinned floor: 10 ms at 100,001 nodes with nothing to do | no early return | P1 |
| DAG-3 | low | each victim is found by a scan of all nodes: 0.33 ms a victim at 10,001 nodes, 14 ms at 100,001 | the leaves are not kept | P1 |
| DAG-4 | low | a node's fields are held twice, in `nodes` and in `records`, and kept equal by hand | the record type doubles as the live store | P1 |
| DAG-5 | low | `export`, `from_store`, `Store`, `NodeRecord`, `record_digest` and `insert_reply` have no production caller; the only caller outside this crate is a test of om-sched through `export` | built for a restart and for stored replies that nothing does | owner question |

**What is kept and why.** `Writer::Decode` (the reuse rule rests on it), the `Value` policy and `evict_by` (om-reuse), the second chunk plan (om-sched and the parity program).

**Open for the owner.** DAG-5: delete the restart store and the reply insert (about 250 lines and their tests), or keep them for the restart that §3.5.2 rule 5 and SV-7b speak of.

## After the fixes (2026-12-29)

Results against the predictions: `evidence/crate-audit/om-dag/RESULTS.txt`.

DAG-1 to DAG-4 are fixed. DAG-5 is deleted: the DAG keeps no writer, no decode nodes and no restart store, and only prefilled
prompt spans can be put in. The last commit with the deleted items is `706adeb8`; the scheduler's half of the restart was removed
in `5a9870fa`. `graph.txt` shows the crate as it was before.

Left as it is: one victim a call is still one pass over every node. The guard on a pin count at 2^32 cannot be reached by a test.
