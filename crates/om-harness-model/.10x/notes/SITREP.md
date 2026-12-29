# om-harness-model: SITREP

Crate audit, set G. Written 2026-12-29 on `e5ce33f2`, before any fix; the second half of the reading added the same day. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (its head line names `bf1cc8ba`, fixed in the script that writes it). Predictions: `evidence/crate-audit/om-harness-model/PREREG.txt`.

**Goal.** The edge of the agent loop: `om-loop`, which speaks to a model server over HTTP, runs the tool calls in a work folder, holds the
work to a gate, coordinates engineers, and leaves a record of a run that can be replayed and checked.
**Dependents.** om-ple, om-report, om-task (library); om-harness in one test.
**Compatibility.** The `om-loop` command line and its printed text, every record it writes or reads (run record, journal, dispatch, govern and
kit ledgers, gate file, template, turns file, receipts), and the public names the three dependents use (`wire`, `stream`, `dispatch`, `govern`,
`coord_run`, `journal`, `meter`, `aggregate`, `regulate`).
**Trust boundary.** What a model replies, what a repository under work holds, what a tool server answers, and what a run folder holds when it
is opened again.

| Id | Severity | Finding | Root cause |
|---|---|---|---|
| MDL-1 | medium | `om-loop dispatch verify` panics ("attempt to subtract with overflow", exit 101) on a coordinated record that holds its plan entry and nothing more, with the chain worked out again. Run: a real dispatch, the record cut to one entry, a `coord` line added | `last - 1` where `last` is 0 (`dispatch.rs`, `verify`) |
| MDL-2 | low | When the flush after a new memory entry fails, the same commit sent again is answered "already present" and flushes nothing, so a record can name an entry that is not on disk. Run with `strace` making `msync` and `fsync` fail: first commit an error, the next two succeed. The loop itself would name another receipt on a new attempt; a direct caller of the port would not | `memory.rs` returns early when the entry is held |
| MDL-3 | low | The help of `--memory` says the folder is made at the umask. It is made for this account alone (mode 0700, seen), and a folder another account could change is refused | om-memory changed and the text stayed |
| MDL-4 | low | The chain of a record ("entry N PREV LEN") is read and written twice: in `dispatch.rs` and in `govern.rs`, which kit uses. The two readers check numbers in different ways. `lines` and `one` are written twice (govern, kit) | written per feature |
| MDL-5 | low | `wire::parse_arguments` and `turns_file::write_turns` have no user but tests. `MAX_REPLY_BODY` is public and re-exported and nothing outside the crate names it | left over |
| MDL-6 | low | `past_runs.rs` and `record_lines.rs` write a new file by hand where om-private has the rule. No fault found: one holds digests and counts, the other lies in a private folder | written before the shared one |
| MDL-7 | low | `om-loop template check` refuses a template that gives `--code` or `--graph-depth` ("needs --workspace"), a coordinated plan too, whose children are given a workspace. `om-loop dispatch` accepts both options. Run: the binary on a template with each option; a coordinated test plan with `arg --code` added, which the app edge then refused to serve | `template check` reads the options as a run of their own, with no workspace |
| MDL-8 | low | Reading the handback of a run whose `store` folder is gone makes an empty one in that run folder and says the store "does not hold its handback". Run: a governed dispatch in a temporary test, the folder renamed, then `handback::of_run` | `DirStore::open` where `open_recorded` exists; four other readers check `is_dir` by hand before `open` |
| MDL-9 | low | The usage text of `om-loop` names neither `--mcp-url`, `--mcp-key-env` nor `--pack`. Run: the binary with no argument | the text is written by hand beside the option loop |
| MDL-10 | low | The doc comment of `record_lines::mcp_confinement` stands on the constant above it. `acp::within` has no caller. `Args.tap` is always `Some` and `Args.hooks` always true | left over |

**After the fixes (stage 2, 2026-12-29).** MDL-1 to MDL-10 are fixed, and MDL-11, found on the way (a template with `--no-executor`
stopped every child of its dispatch). Four items first kept outside the repository are fixed too (G1 to G4). What each did before and does
now, the measurements and what was not done: `evidence/crate-audit/om-harness-model/RESULTS.txt`. The text below the table is as the crate
stood before the fixes.

**Independent review (of the fixes).** No new hole; two regressions and some small items, all fixed: the bound after a work step (now on what
a change step leaves), protected files behind a link or over 4 MiB (compared by digest again), the stream bound (48 MiB on the wire, 32 MiB
assembled), the usage test (`--coord-*`), one reader for the files of runs, dispatches, records and kits (no links, pipes or devices), `run.txt` 0600 always,
`wire::parse_arguments` removed, the work runner named v6. Every changed behaviour is listed in RESULTS.txt. Source is 39,666 lines, over prediction A4 (39,600).

**Math.** Two uses of floating point: the seconds of a run written into the campaign receipt, and the seconds in one message of a work
plan. Nothing in this crate decides or compares with either. Search was for `f32`, `f64` and `as_secs_f`.
**Size.** 39,609 lines of a limit of 39,700. All source files have now been read. No module and no large branch is dead. The crate is large
because each command has its own reader, printer and ledger. What can come out with no change of output, as estimates from reading (not
measured by doing it):

| What is written more than once, or not needed | About |
|---|---|
| Record chain reader and writer: `dispatch.rs`, `govern.rs` (MDL-4) | 80 |
| Opening a finished run folder (head, plan, log, store): `arms`, `enrol`, `context_command`, `step_command`, `handback`, twice in `dispatch` | 55 |
| The `--workspace` options read by the same match arms: `code_command`, `slice_plan`, `slice_command`, `dispatch` | 50 |
| The rules of a review and of an accept: `govern::judge` and `review_body`, `kit::judge` and `review_body` | 50 |
| Writing a tree out: `copy_tree`, `write_merged` (`dispatch`), `apply` (`govern`) | 25 |
| Line rules shared by gate file, template and task set, with the same error texts | 20 |
| Refusals in `run_in` and `template_refusals` that `parse_args` has already made | 12 |
| MDL-5 and MDL-10 (two functions only tests call would move to the tests) | 30 |

That is about 320 lines, under 1 %. Three items of the table touch `main.rs` or `dispatch.rs` in part; a move of code there is told to the
other thread first. For more room, two cuts make no cycle: `http`, `port`, `wire` and `stream` (2,654 lines) use each other and nothing else
of the crate; `acp` (2,149 lines) uses nothing of the crate and only `main.rs` uses it. A cut moves lines and removes none, and is not part
of this pass (decided).

**Old plans, checked against `evidence/`.** `arms` is used by the recorded runs of PR-COORD-1 (`evidence/harness/coord1/`) and by a drafted
follow-up in ONE_MIND. `kit trial` is required by `kit apply`. `past-runs --paper` is asked for by `scripts/bench/governor_acting.sh`.
`--hooks` and `--whole-replies` are documented as taken and changing nothing, and templates under `evidence/` may give them, so they stay.
`--archive-trigger-permille` and `--archive-keep-turns` (and the `recall` tool they declare) appear in tests and in no recorded command line;
removing the two options is a question below, not a deletion.

**Tests.** 58 files, 31,053 lines. Read: the lines of each file before its first test (about 6,600), which hold the helpers. No test body.
`common/mod.rs` already holds `task_file`, `hex`, `write`, `read_run`, `refused`, `ok` and `om_loop_unlimited`, and files still define their
own. Written more than once: the scripted-call line (`json_call` 7 files, `call` 6), `om_loop` (8 definitions), `s` (5), `offered` (3),
`copy_dir` (3), `copy_tree` (3), the copy of a recorded run (`context`, `enrol`, `recorded_runs`), the text of a review and of a dispatch
template (3 and 4), the constant of a commit. Identical bodies alone are 215 lines; one shared module could take about 250 to 300. No test is
named for removal: no two functions have the same body but helpers, and the test bodies were not compared by what they assert.

**Kept, with the reason.**
- The jail of the shell tool, and the gate command and tool server running without it: decided, ONE_MIND §3.9.
- A second reader of streamed replies beside om-ple's: stated on purpose in the code.
- `kit::apply_killed_midway`: the seam of a crash test.
- A usage function per command: each prints its own text.

**Open questions for the owner.**
1. `om_memory::Memory::withdraw` takes entries back by their receipt and no command calls it. A command stays out of this pass (decided).
   Should one be added later, or does withdrawing stay with a library caller?
2. The two archive options stay: they set a feature that is on (decided).

**Read.** Every file under `src/`, whole. Of the tests, the part of each file before its first test; no test body.
