# om-prereg: SITREP

Crate-by-crate audit, set I. Written on `f79a6b8e`. Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-prereg/PREREG.txt`.

**Goal.** The format of a frozen preregistration: the marked block of ONE_MIND.md and the lines of `preregistrations.freeze`.
**Dependents.** om-freeze, om-harness-model (`om-loop govern`).
**Compatibility.** The freeze file's line, the markers, and which bytes of a block are hashed.
**Trust boundary.** Both texts are the repository's own and may be edited; the digest in the freeze file is what holds a block.

**Findings.** No fault found by reading all of it: a repeated marker, an end before its begin, a CR, a missing last newline, a second line for an id and a malformed field are refused, and nothing indexes a text by a position that was not checked. No float.
**Gap.** The crate has one test of its own. The rest of its behaviour is tested in `om-freeze`, so a run of planted faults on this crate alone would not see them.
**Was a stated limit.** A day was not held to its month's length (`2026-02-30` passed). It is now, with leap years.
**Kept.** All of it: each public name has a user outside the crate.
**Open for the owner.** None.

**After** (`evidence/crate-audit/om-prereg/RESULTS.txt`): the crate has tests of its own, and `check_date` holds a day to its month.
