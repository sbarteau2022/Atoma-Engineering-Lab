# om-report: SITREP

Crate-by-crate audit, set I. Written on `f79a6b8e`, before any fix. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file. Predictions: `evidence/crate-audit/om-report/PREREG.txt`.

**Goal.** Compile a closed run or dispatch into a report folder, check one byte for byte, list the reports of a folder, and add up a server's step times.
**Dependents.** The `om-report` program, started by `om-loop` at close; `om-harness-model` tests.
**Compatibility.** The report's files (om-task), the command line and its exit codes, the index's lines.
**Trust boundary.** The run folder, the server record and the report folder may all be edited or planted in.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| RPT-1 | medium | `index` says every ungoverned report is governed: a clean report of one run lists as `governed ? reviews=0 integrated=no` | `decisions` is then `{"absent": ...}`, which is an object |
| RPT-2 | medium | `check`, `index`, `times` and `--prices` open by name with no look at the kind: a pipe at `index.html`, `task.json`, `SHA256SUMS`, `agents/loop.json`, `prices.txt` or `times.log` holds the command (still running at 5 s). `check` holds a report whose file was replaced by a link to equal bytes | `std::fs::read`, where `om_harness::open_to_read` exists |
| RPT-3 | low | An edited `task.json` puts a line into the index table: a `merge` with a line break gives `other.report<TAB>holds sums=deadbeef` | a text from the report is printed as it is |
| RPT-4 | low | An edited report is listed as `needs-record` instead of `does-not-hold` once any agent log holds a string `seal_body`, though it was compiled with no server record | the mark is read from the file that is being judged |
| RPT-5 | low | An argument that is not UTF-8 panics (`env::args`, exit 101), for example a run under such a folder | `args` and not `args_os` |
| RPT-6 | low | A write that fails part of the way leaves the part report, with `SHA256SUMS` already written (it sorts first), and the next compile refuses `--out holds something already`. Seen with a file size limit | files are written straight into `--out` |
| RPT-7 | low | A times log whose memory frame of a plan stands before its step panics a debug build (`ledger.rs:137`); with huge stage readings release prints `covered 2655162874949197824.0%` | unchecked subtraction and sum of readings |
| RPT-8 | low | A `NAME.report` that is a link or a file is left out of the index with no line, though the module says nothing is left out | only directories are listed |

**The writer near `lib.rs` 290.** `om_private::write_new_own` differs from the hand-written one in two ways that matter: it syncs the file and its directory, so a report that was said compiled survives a power cut, and it removes the file whose write failed. Neither removes the files written before (RPT-6). Use it, and write `SHA256SUMS` last.

**Checked and holds.** The same bytes in another folder, time zone and locale. `check` refuses a missing, changed, swapped or added file, an added empty folder and `agents` replaced by a link. `--out` inside the record, by a link too, is refused. A dispatch still running and a run with no head are refused. `check` holds a report to its own `prices.txt`: a report compiled again with another list passes, by design. Floats only in the `times` table, and they decide nothing; they stay, because the committed tables were printed with them.

**Open for the owner.** None.

**After the fixes** (`evidence/crate-audit/om-report/RESULTS.txt`): RPT-1 to RPT-8 fixed. A fix round put the table's floating point formulas back, and on the joined head a pipe at `times.log`, `energy.log`, `plan.bin` or `loop.head` is refused and holds nothing.
