# om-frontier: SITREP

Written 2026-12-29 on `f031097f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-frontier/PREREG.txt`.

**Goal.** The frontier loop (PH-3, rules C85 to C99 and C105): four stages under the owner's approval, a pinned preregistration, a baseline, then cycles of orders, each worked in a copy of the target, gated, reviewed, merged, gated again and rolled back on a regression. State is a chained log in `frontier-loop/`.

**Dependents.** `om-harness-model`, which calls `entry_reason` and `EntryReason` only. ONE_MIND §8.7 lists `frontier`, `gates`, `log`, `skills`, `tree` and `views` as owed a caller (`om-loop`), so none of them is proposed for deletion. ONE_MIND says the crate's own order runner is to be replaced by phase 4 of the loop design; its stages, log and views stay. FR-1 to FR-5 are all in that order runner.

**Compatibility.** The log format `om-frontier-log` version 1 and the blob store. No fix below needs a change to either.

**Trust boundary.** Untrusted: what a worker writes into its copy, what an order's gates write, the plan and gates the orchestrator model gives, the target's own files. Trusted: the owner and the process running the loop.

Each finding below was run, in a scratch test built from the helpers of `tests/frontier.rs`, unless it says otherwise.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| FR-1 | high | An order gate that writes into the copy gets its writes merged, unchecked and unreviewed. An order allowed `src/score` only, with the gate `sh -c 'echo echo score=99 > checks/score.sh'`: the verdict was `Kept` and the target's `checks/score.sh` now prints 99, so the preregistered score gate reads it. The snapshot for rollback does not hold the file either. | The path check and the reviewer's changes are taken before the order's gates run; `merge` reads the copy again and applies every difference |
| FR-2 | high | A file the target gains or changes while an order is worked is deleted or put back, with no word. A file `notes.txt` and an edit to `checks/nonempty.sh`, both made in the target during `work`: after the merge `notes.txt` is gone and the edit is undone. Not in the rollback snapshot. | `merge` diffs the target as it is now against the copy made at the start |
| FR-3 | medium | A worker that replaces a folder by a file stops the run for good. First run: `cannot write a file (src/d: Is a directory)`. Every later run: `cannot delete a file (Is a directory)`, with the log left at `MergeIntent` and the target half merged. | `apply_paths` and `restore` handle files only; `restore` calls `remove_file` on anything that exists |
| FR-4 | medium | The executable bit is lost. A script `checks/tool` that a gate calls through a shell runs in the target and is refused in every order's copy. (A gate program must be an absolute path, so the first proof, a gate `./checks/tool`, failed for that reason too.) A worker's new executable arrives in the target with mode 644. | `read_tree` keeps bytes only |
| FR-5 | low | A target that has its own `FRONTIER_CONTRACT.md` at the root: every order is `VoidPaths`. | The contract's file name is not reserved or refused at the start |
| FR-6 | low | Two file names that are not UTF-8 (`src/n\xff`, `src/n\xfe`) become one key: one file is missing from the copy. | Lossy conversion of names |
| FR-7 | low | The rule that a gate may not run a file the builders may change is passed by `checks/../src/x.sh`, `.//src/x.sh` and the absolute path of the same file. | `check_gates` strips a leading `./` and compares text |
| FR-8 | low | A log whose first entry was appended and whose `HEAD` was not written is refused for good (`cannot read HEAD`), though the module says an entry whose `HEAD` write did not happen is dropped. | `open` needs `HEAD` to exist |

**Redundant.** `codec::Dec` repeats `om_ir::reader::Reader` (replace it; refusal wording changes, bytes do not). `tree::tree_digest` has no caller in the tree, tests included (delete).

**Suspected, not shown.** `run_order` reads `PREREGISTRATION.md` from disk, empty if unreadable, not from the pinned blob, for the reviewer. A skill set that already holds other pins is not held to the log's.

**Kept.** `metric_value` drops values that are not finite. A cut frame is refused, as the module says. A blocked order stays blocked after a resume that lost the `Close` entry. A link made by a worker is refused.

**For the owner.** (1) Fix the order runner now (FR-1, FR-2 and FR-3 lose or change the owner's files), or retire it now ahead of phase 4. Proposed: fix, small: merge exactly the reviewed bytes, and refuse the merge when the target changed under the order. (2) C91 compares with the latest kept readings, so a metric may fall by up to its noise at every merge without limit (read from `regressed` and the fold, not run). Keep as carried, or compare with the baseline as well.

## After the fix

FR-1 to FR-8 are fixed, each with a test in `tests/frontier.rs` that failed before. Predictions: A1 held (the earlier tests are unedited; their helpers gained two fields). A2 held: three runs, two of them killed and resumed, give the same log bytes. A3 failed in part: no log byte differs, but `codec.rs` loses 20 lines, not 40, because the reader has no byte string, bool or f64 of its own. A4 held: 414 MiB at the peak before; 312 MiB after.

Limits left:
- Folders named `target`, `node_modules`, `__pycache__` or `.pytest_cache` are not read (see the fix round below).
- A gate word that holds a path inside a longer text, such as a line of shell, is not seen.
- Over many merges a metric may fall by more than the baseline's noise (C91).
- The target is read before the merge, not locked: a write between that read and the merge is not seen.
- A log left at `MergeIntent` by the earlier build holds no reviewed change and is refused.

## Fix round after the review of 2026-12-29

Each is fixed with a test in `tests/frontier.rs` that failed before. A rollback reads the paths again and, when one is neither as before the merge nor as after it, rolls back nothing and names it; a rollback removes the folders the merge made. The reviewer reads the pinned preregistration. A merge refused because the target moved, and a copy that cannot be read, are logged with the tokens spent. A file keeps its mode. A log cut off before its first `HEAD` starts again.

Behaviour that changed: build output is not read, so an order's copy holds none of it. A gate that needs `node_modules` or a built `target` has to make it in the copy. In the tree state of a rollback snapshot a file with a mode other than 644 is written with tag 2 and four bytes of mode; snapshots of the released format still read.

The limit "the target is read before the merge, not locked" stays.
