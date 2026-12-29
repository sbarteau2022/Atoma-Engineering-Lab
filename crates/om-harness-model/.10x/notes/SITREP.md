# om-harness-model: SITREP

Crate audit, set G. Written 2026-12-29 on `e5ce33f2`, before any fix. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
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

Some further items are reported outside the repository until they are fixed.

**Math.** Two uses of floating point: the seconds of a run written into the campaign receipt, and the seconds in one message of a work
plan. Nothing in this crate decides or compares with either. Search was for `f32`, `f64` and `as_secs_f`.
**Size.** 39,609 lines of a limit of 39,700. The reductions found so far are small: MDL-4 about 80 lines, MDL-5 about 15. No large piece of
dead code was found in what was read. For room, two cuts make no cycle: `http`, `port`, `wire` and `stream` (2,654 lines) use each other and
nothing else of the crate, and om-ple already uses two of them; `acp` (2,149 lines) uses nothing of the crate and only `main.rs` uses it.
A cut moves lines and removes none, and needs a row in the crate limits.

**Kept, with the reason.**
- The jail of the shell tool, and the gate command and tool server running without it: decided, ONE_MIND §3.9.
- A second reader of streamed replies beside om-ple's: stated on purpose in the code.
- `kit::apply_killed_midway`: the seam of a crash test.
- A usage function per command: each prints its own text.

**Open questions for the owner.**
1. `om_memory::Memory::withdraw` takes entries back by their receipt and no command calls it. Add a command (some 60 lines, to be paid for),
   or leave withdrawing to a library caller?
2. Is one of the two cuts above wanted, or does the limit move with the next feature?

**Read so far.** Whole or nearly whole: shell, http, wire, stream, port, tree, workspace, memory, work_recall, mcp_http, work_tool, work_run.
In part: meter, dispatch, govern, kit, gate, acp, handback, main, journal, record_lines, past_runs, steps, slice_command, turns_file,
task_set, step_command. Not read: arms, aggregate, call_command, campaign (but for its float), code_command, context_command, coord_run,
coord_sources, dispatch/plan, dispatch/again, enrol, kit_pack, kit_trial, regulate, slice_plan, work_core, clock,
and the tests but for two heads. This report does not cover what was not read.
