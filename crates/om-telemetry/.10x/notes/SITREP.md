# om-telemetry: SITREP

Crate audit, set H, stage 1 (read and prove, before any fix). Written on `f79a6b8e`.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-telemetry/PREREG.txt`.

**Goal.** A SQLite projection of the loop-log chains of run folders, rebuilt from them and proved against them (packet OBS-1, ONE_MIND §3.3.1, §8.7).
**Dependents.** om-harness-model (`om-loop index`, `project_folder` in `step` and tests), om-hosted (`Database::open`, `contents`, the word lists), om-reuse (`project_folder`), om-task (`project_folder` and the row types).
**Compatibility.** Schema version 11 and every row a recorded run projects to.
**Trust boundary.** A run folder may be damaged or edited. The SQLite file may be edited.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| TEL-1 | medium | A pipe in place of `loop.head` or `plan.bin` holds `verify` for ever (no answer in 3 s, both). A 512 MiB `plan.bin` is read whole before it is refused (peak 520 MB) | `project.rs` reads with `fs::read`; om-harness has a bounded reader that takes a regular file only and reads the log of the same folder with it |
| TEL-2 | medium | `verify` passes a file with every decision row twice (14 rows where the run has 7, table rebuilt without its key), with `cancelled = 7`, with an added table and with an added column | `load` removes duplicate rows before they are compared, reads a flag as `== 1`, and the schema itself is never compared |
| TEL-3 | medium | Four first indexings of one new file at once, 40 rounds: 84 of 160 fail (78 "table run already exists", 6 "not a telemetry file of this lab") | the header is read and the schema made outside one write transaction |
| TEL-4 | low | `index(folder, ":memory:")` and `index(folder, "")` answer `written: true, rows: 36` and keep nothing | SQLite's own special names are passed through |
| TEL-5 | low | `lib.rs` says no duration is projected; `latency_millis` has been since version 2. The test of notice words lists 9 of 14 roles, the test of reading keys 7 of 8 kinds | text and tests left behind |
| TEL-6 | cleanup | `Database::{runs, decisions_by_kind, decision_counts, runs_with_decision, tool_call_outcomes, decision_digests}` and their three row types are used by this crate's tests alone (ONE_MIND §8.7 says so too), and two indexes serve them alone | built for questions no program asks |
| TEL-7 | cleanup | `chain_files`, the head-file reading and `read_file` are a second copy of `om_harness::agent::sitrep`'s | no shared door to a run folder |

**Readers of what is projected.** The tables `turn` and `decision_input` and the columns `run.summary_label`, `run.summary`, `input.cancelled`, `model_call.request_id`, `tool_call.dispatch`, `executor` and `pass` have no reader outside this crate by search; `verify` reads all of them. Of the words, every list has a user (om-hosted).
**Measured.** All 23 recorded run folders in the repository project without error. No float outside one test. Every number that does not fit SQLite's integer is refused by name.
**Kept.** The word tables, `verify`, the one-transaction-per-run rule, all columns (dropping one is a new schema version).
**Open for the owner.** Whether the typed questions of OBS-1 are deleted or wired to a command. Whether `verify` also holds the schema text (a file of version 11 made by this build passes; no version change).
