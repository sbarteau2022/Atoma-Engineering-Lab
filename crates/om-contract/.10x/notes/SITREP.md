# om-contract: SITREP

Crate 17 of the sweep. Written 2026-12-29 on `bf1cc8ba`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-contract/PREREG.txt`.

**Goal.** The three records between an orchestrator and a subagent (contract, handback, bound report), one text and one digest each, and the two judges that say what is wrong with them.
**Dependents.** om-code, om-harness-model.
**Compatibility.** The text of every record to the byte, both digests (domain labels included), every public name and path, the words of the findings that a test or a caller reads.
**Trust boundary.** A handback is written by a model and read here for the first time. The two readers of files belong to the caller, which refuses `..`, links and files over the limit.

| Id | Severity | Finding | Root cause | Packet |
|---|---|---|---|---|
| CON-1 | medium | the crate has no test of its own: all of them stand in om-code and om-harness-model, so a change here is judged by building two other crates | the crate was cut out of om-harness and its tests stayed | P1 |
| CON-2 | medium | `unseen` knows a part of the characters that print nothing: tag characters (U+E0000 on), variation selectors, U+034F, U+061C, U+17B4 and others pass, so two records that read alike can differ and a reader can be shown less than the record holds | a list written by hand instead of Unicode's own (Default_Ignorable_Code_Point, and what turns a line) | P1 |
| CON-3 | medium | a place whose file the base tree does not give is judged against an empty file, and the subagent is told its quote is wrong | `unwrap_or_default` on the reader's answer | P1 |
| CON-4 | low | every place reads its two files again, and splits them into lines again: the work is places times file size | only evidence is read once | P1 |
| CON-5 | low | `writes:` takes an empty name, which every line writes, so any quote answers that place | the name is not checked | P1 |
| CON-6 | low | one file of 1,520 lines holds the types, the text, the bound judge and the handback judge | grown in place | P1 |
| CON-7 | low | `Share::percent` rounds; the power test beside it compares products | two ways to say one thing | P1 |

**Math.** Whole numbers only.
**Looked at and kept:** the third text version is hashed under the label `om-contract-v2`. The first line of the text says the version, so no two versions share a digest, and recorded digests stay right.
