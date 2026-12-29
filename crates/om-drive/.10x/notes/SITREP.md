# om-drive: SITREP

Read 2026-12-29 on the merge of this branch with main. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (a method with "(none)" can still have callers). Predictions: `evidence/crate-audit/om-drive/PREREG.txt`.

**Goal.** The loop that takes om-sched's plan, runs the engine, keeps K/V pages and recurrent states, and writes a record that replays to the byte.
**Dependents.** om-server, om-seal, om-harness-model.
**Compatibility.** The five logs, the run manifest (version 3, 2 still read), the journal (version 2), the width seeds and activation files, the policy rule texts that are hashed into digests, `times.log` as om-times writes it.
**Trust boundary.** Prompts and requests come from callers through om-server. A run folder on disk can be edited or cut by a crash. The engine is our own native code.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| DRV-1 | medium | A journal whose tail holds zeros longer than one empty record (a file grown before its data reached the disk) makes `verify_unclosed` refuse the whole run. Probe on a killed run: 100 and 400 zero bytes are dropped as torn, 4096 are refused with "the bytes are not a checkpoint". | `read_journal` drops a bad record only when it ends exactly at the end of the file. |
| DRV-2 | low | One flipped byte in a tail length of an early record reads as a torn write: the probe verified 2 of 13 checkpoints and succeeded, with 57,682 of 67,799 bytes counted as torn. The module says damage before the last record is refused by name. Anyone who can edit the file can also cut it, so this is about media damage. | A length past the end of the file is taken as torn without looking for a whole checkpoint behind it. |
| DRV-3 | medium (only `--sched-policy fcfs-lane+width`) | The width rule's cost is the executor's time (`exec_end - start`) over rows; time between steps is not in it, and it grows with width. On the recorded M1 step ledger (journaled arms) the rule's cost says 8 rows are 1.25 to 1.51 times cheaper a row than 4; the time from step to step says 8 rows are between 14 % dearer (4 bit hosted) and 2 % cheaper. The plain arms' token gaps (journal off): 8 streams against 4 give 0.91 to 1.13 times the tokens a second. Those runs did not use the width policy; the rule's cost was applied to their logs. The local M1 was swapping. | The cost was defined as the one time the record already holds. |
| DRV-4 | cleanup | Lane R hashes each recall read into a chain that is never written to the run; only tests read it (`recall_chain` is test-only). Read in code, and the module says so. | A receipt built before it had a place in the record. |
| DRV-5 | cleanup | `activation.rs` has a byte reader of its own, a fifth copy of the one `om_ir::reader` replaced. | Missed when the copies were unified. |
| DRV-6 | cleanup | `lane::prefix_digest_after` has no caller but its own tests (the lane calls `fold_prefix`); `map::relay_ids` is public and used only inside the crate. Checked with `git grep`. | Left behind. |

## After the fixes (2026-12-29)

The table above is the code as it was read. Fixed since:

- DRV-1: zeros to the end of the journal are a cut write (`tests/journal.rs`, `zeros_to_the_end_of_the_journal_are_a_write_that_did_not_finish`).
- DRV-2: a cut tail with a whole checkpoint behind it is refused (`tests/journal.rs`, `every_cut_and_flipped_byte_of_a_journal_is_never_read_as_a_shorter_run`).
- DRV-4: the unread receipt chain is gone from lane R. `om_torus`'s `Chain::record` now has no user outside om-torus.
- DRV-5: the activation file is read by `om_ir::reader::Reader` (`tests/activation.rs`, `a_short_activation_is_refused_with_what_was_needed_and_what_is_there`). The wording of that refusal changed.
- DRV-6: `prefix_digest_after` is removed and `relay_ids` is no longer public.
- DRV-3 is not changed. The limit and its numbers stand in the module note of `width.rs`; the owner decides.
- The crate denies float arithmetic. The one place that did float arithmetic for itself (`price.rs`, rounding a price to hundredths) is integer now, and rounds an exact half up every time.

A1 and A2 of the predictions held, measured again after the review: 39,333 cut and zero-filled journals and 20,496 flipped bytes before the last record, none read as a shorter run. A3 and A4 need the GitHub M1 runner and are not measured. All numbers are in `evidence/crate-audit/om-drive/RESULTS.txt`.

## The independent review (2026-12-29)

| Id | Finding | Now |
|---|---|---|
| R1 | A kill while `manifest.bin` was written left a part file, and the run was then refused as closed. | The manifest is written under `manifest.bin.part`, synced and renamed without replacing. A manifest that does not decode, beside a journal, is read as unclosed. |
| R2 | `verify_run` depends on the build and machine that verify. | Said in its doc; a difference of holes is refused as "recorded by another build or machine". No format change. |
| R3 | `fcfs-lane+width` keeps an answered width that the pages never let a step reach. | Not changed: a limit in `width.rs` beside DRV-3, with numbers. It needs a new policy version. |
| R4 | The last record with lost frames refused the whole run; a damaged tail length in it was refused. | The last record is dropped however it is damaged; a damaged record that another was begun after is refused. |
| R5 | A checkpoint made up inside a request's salt could make a cut run unreadable. | A later checkpoint counts only where the lengths it states put it. |
| R6 | Dropping a `TokenStream` waited for room in a full ingress. | It does not wait; the driver takes what was noted beside the channel. |
| R7 | The flip test read only the checkpoints. | It verifies the run too. |
| R8 | A decision log with a plan of no rows made `row_costs` divide by zero; a pipe as a run's file was waited on. | Both refused by name. |
| R9 | The s390x digest difference. | No byte-order fault: the substrate probe does not name s390x. The test states a machine where no accelerator probe exists; no crate code changed for it. |

**Limits of R4 and R5.** Damage to the last record reads as a cut write: nothing stands behind it to tell the two apart. So an edit inside the last record of a dead run is dropped, not refused; `om-harness-model`'s system gate planted its input log fault there, and now plants it in the record before and checks that the last is dropped and counted.

**Checked and not a fault.**
- A `times.log` of version 1 seals: the om-seal fixture's server log is version 1, and the 14 tests of `om-seal/tests/seal.rs` pass on it.
- The journal as the cause of the long `record` stage at 8 streams: not borne out. In the M1 ledger the journal's own cost is in the `journal` stage; on the local M1 that stage is under 1 ms while `record` is 29 to 36 ms, and journaled and plain runs give the same token rate (within 3 %). What `record` waits for is still unknown: a wait on the writer's queue for state digests is not excluded. On the reference engine the queue wait is a few tens of microseconds a step, with and without a journal; that says nothing about the M1.
- A changed or short restore point is refused (12 restore tests pass).
- A restore together with planning ahead: restores of snapshots need recurrent layers, and those are served at depth 1 (read in `om-sched` and the pipeline).
- A run that fails while its files are written: no manifest, so nothing is read as a closed run, and the journal is still there (read in code, not run).
- `token_budget = max_new - generated` in the recorder can only go below zero if the scheduler oversteps `max_new` (read in code, not run).

**Suspected, not shown.** `attach_journal` leaves the journal attached with no step checkpoints if `times.log` cannot be made afterwards (needs a disk fault). The two log readers in `ledger.rs` read a file of any size (only a regular file now). `om_seal` `ServerRun::open_unclosed` still refuses a run that holds a manifest left in part by the old writer (another crate).

**Depends on open pull requests.** 324 rewrites the restore writer (`restore.rs`, `driver.rs`, `pipeline.rs`, two tests); nothing above is in those files' restore paths, and none of the planned changes needs them. 328 adds one field to a test in `record.rs` and to `tests/mlx_fixture`. 326 does not touch this crate.

**Not checked here** (needs MLX on Metal or real weights): `tests/mlx_pieces.rs`, `tests/mlx_residency.rs`, the `mlx` parts of `tests/activation.rs` and of the unit tests in `record.rs`, the checking-pass prices measured at open (`price.rs`), the memory watch on MLX, restore of MLX states.

**What is kept and why.** `WidthRule::PlannedWidth` (width policy version 3) replays its records. The reading of run manifest version 2 and of `times.log` version 1 reads recorded runs.

**Questions for the owner.**
1. DRV-3: counting the time between steps needs a new value in the input log, or a change of what `encode_ns` means. Both change a recorded format or a policy digest. Do it as a new width policy version, or leave the rule and say what it measures?
