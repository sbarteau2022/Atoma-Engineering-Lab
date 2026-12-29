# om-mind: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-mind/PREREG.txt`.

**Goal.** The persistent mind: typed atoms, links, trajectories and withdrawals in a local SurrealKV copy, checked bucket by bucket, synced with a home and served from memory.
**Dependents.** om-harness-model (`om-loop mind`, `enrol`, `--enrol-mind`).
**Compatibility.** The record encodings and ids, the bucket summaries, the store's schema, the view digest, the text `om-loop mind` prints.
**Trust boundary.** Payloads are text written by models. Rows and files on either copy can be damaged.

Proven with programs run against the `surreal` build (the 9 gate tests pass there). `surreal-ws` was not built and no server was run.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| MND-1 | high | one damaged row costs the good records of its bucket: with a row of an atom damaged, an atom of the same bucket that the home did not have yet is gone after the next open | a sync replaces a damaged target bucket with the source's rows alone | P1 |
| MND-2 | high | by MND-1 a damaged withdrawal that was not written behind yet is deleted at the next open, and the withdrawn run mints again | as MND-1 | P1 |
| MND-3 | high | with the summary rows gone, five stored atoms are not served and nothing is refused: 0 atoms, 0 refused buckets | the load skips every bucket whose summary says 0, and an absent summary says 0 | P1 |
| MND-4 | high | a withdrawal deletes the records and leaves the payload files: the withdrawn text still reads | withdrawal never touches `blobs/` | P1, owner question |
| MND-5 | high | a mind cloned from a home has the atoms and none of their payloads: `payload` fails with "No such file"; ONE_MIND MIND-G3 says a clone's payload hashes to its digest, and no test clones one | a sync carries rows only | owner question |
| MND-6 | medium | a damaged row is never repaired from a good home: the summaries are equal, so the bucket is skipped, and it is refused at every open | the sync compares stored summaries and not rows | P1 |
| MND-7 | medium | one damaged withdrawal row: with a home that has it, `open` fails as a whole; without a home the run is no longer withdrawn and mints again | `enforce_withdrawals` returns the decode error; a refused withdrawal bucket counts as no withdrawal | P1 |
| MND-8 | medium | a mint into a refused bucket answers Ok, and after a reopen the atom is not served | a write does not ask whether its bucket was refused | P1 |
| MND-9 | medium | two writers of one store break it: two threads of 300 `apply` calls each left a summary that does not match its rows, and 2 calls failed. A server home has this shape; a sync also deletes and rewrites a bucket it read earlier | summaries and old rows are read outside the transaction | owner question |
| MND-10 | low | a link named twice in one `link_all` is served twice until a reopen (2 links, then 1, and another digest) | the view does not fold repeated links | P1 |
| MND-11 | low | `canon.rs` has a second byte reader beside `om_ir::reader::Reader` | written apart | P1 |
| MND-12 | low | `Mind::store_dir`, `MindView::empty`, `Store::close`, `MindView::trajectory` and `trajectories` have no caller anywhere | left over | P1 |

**Suspected, not shown.** A home that accepts a connection and never answers may hang `open` (no time limit). A home with one damaged summary row may fail `open` instead of refusing one bucket. `link_all` takes a lower version over a higher one.
**Math.** Fixed point and integers only outside tests.
**What is kept and why.** The bucket summaries (rule 2), the view (rule 1), the `absent` build (R-2), `Mind::link` (the only writer of one link, used by the gates).

**Open for the owner.** Payloads and a home (MND-5). Whether a withdrawal erases payload bytes that no other atom names (MND-4; proposed: yes). Whether two machines may write one home before a server is run (MND-9).

## After the fixes (2026-12-29)

Results against the predictions: `evidence/crate-audit/om-mind/RESULTS.txt`.

MND-1 to MND-12 are fixed, with the three suspected points: a damaged summary at the home did fail `open` as a whole and a lower
version did replace a higher one; a wait on a server home now ends after 30 s. A withdrawal erases the payload files no other
served atom names, noted in `DIR/erase` first. A home holds rows only: a clone says how many payloads it lacks. `graph.txt`
shows the crate as it was before.

Limits. A row damaged so that it still decodes, under its own id (an atom's placement, a link's counts), is kept when no other
copy holds that record: its bucket is reported once, then summed again over it. A payload whose atom row is damaged when it is
withdrawn is not erased. A server home is not tested against a real server.

After the review (same day). While an atom bucket is refused nothing is erased and the note stays, and a line of the note that
cannot be read stops the open. A withdrawal that takes a bucket's damaged rows away, or writes them again, sums the bucket from
its rows where every other row passes; the other rows are then taken unchecked, as the sync's repair takes them. A row replaced
by the home's at an equal version is a conflict in the report. A source bucket that fails is read again while its summary moves. A mind
directory reached by a symbolic link opens; one under a folder others can write is still refused.

## Planted faults from GitHub (2026-12-29)

At `a6b3f658`: 385 tried, 74 not noticed. What became of them: A5 in `evidence/crate-audit/om-mind/RESULTS.txt`. No fault of
the code itself came out of it; reading beside it found that `Store::open` defined its tables before it read the version, so
a store of another version was changed and then refused. The version is read first now. Without the feature `surreal` the public surface is now `Mind::open`, `MindConfig` and the
empty types `Mind` and `OpenReport`; `MintAtom` and the other methods of `Mind` exist only with the engine.
