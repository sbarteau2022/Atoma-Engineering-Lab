# om-task: SITREP

Crate-by-crate audit, set I. Written on `f79a6b8e`, before any fix. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (the graph it was read from does not hold `prices`, `summary` and other newer names; those were followed with `git grep`).
Predictions: `evidence/crate-audit/om-task/PREREG.txt`.

**Goal.** A finished task as its report says it: a log for each agent, `task.json` with a summary and a verdict, one page, the prices and the digest listing, as a function of closed, verified records. What cannot be had is absent with its reason.
**Dependents.** om-report, om-ple, om-seal; om-harness-model in its tests only (it starts the `om-report` program).
**Compatibility.** The bytes of `agents/NAME.json`, `task.json`, `index.html`, `prices.txt` and `SHA256SUMS`. `om-report check` and `om-ple replay` compile again and compare byte for byte.
**Trust boundary.** A run folder may be edited, cut or planted in by someone who can write it. The chain is verified against its head; `run.txt`, the energy log and the price list have no key. A price list is written by a person.

| Id | Severity | Finding and proof | Root cause |
|---|---|---|---|
| TSK-1 | high | A task whose merge was refused can be `passed`. A task read from a recorded coordinated dispatch, with `merge` set to `refused`, compiles to `"merge": "refused"` and `"verdict": "passed"`. A real dispatch whose base moved records `refused`, and its summary does not read it | `summary::verdict` reads the agents only |
| TSK-2 | medium | The page of a priced report says `Cost: no dated price list is kept yet.` Seen on `compile --prices`, whose `task.json` holds `pico_usd` 171 | a fixed sentence from before ENERGY-1 |
| TSK-3 | medium | Cost is written though the endpoint reported cached input: one reply of two reports 100 cached tokens, the list has no cached price, and the cost is 32000 with every token priced as input. The module says such a run's cost is absent | the summed count is absent when one reply lacks it, and absent is priced as none |
| TSK-4 | medium | Compiling grows with the square of the decisions: recorded rows repeated to 3,500 decisions take 12 ms, 28,000 take 0.67 s, 70,000 take 13.8 s (release). `om-loop` waits for `om-report` with no limit | `Recorded::when` searches the inputs from the start for each decision |
| TSK-5 | medium | `energy.log` is not held to `run.txt`: a log replaced by another of the same plan (head differs from `energy_head`) is accepted and gives 7 µJ; a deleted log reads as `the run kept no energy log` | only `times_head` is compared |
| TSK-6 | low | A times log with `unix_ms` near the largest number panics a debug build (`agent.rs:417`, add with overflow) and in release writes `started_unix` 0. The same shape in `summary` and `page::facts` | unchecked sums of readings |
| TSK-7 | low | A price list with `read 2099-13-99` and `source https://` is accepted and printed as `price_read`. `om_prereg::check_date` already holds month and day | the date is checked for its digits only |
| TSK-8 | low | `run::times_beside` does not look at what `times.log` is: a pipe there holds `om-report compile` (still running at 5 s), a link to `/dev/zero` is read until memory ends. The open is in `om-times` | no one reader for run files; `transcript` has its own look and then opens by name |

**Checked and holds.** No float. Costs and sums are checked integers; a negative or fractional price, a model priced twice and an unknown key are refused. Names are escaped: names with markup, script, attribute breaks and `javascript:` text give one script and no element in Chromium, the filter works, no console message, one request (the file). Bidirectional and hidden characters do pass through `esc`, but every producer limits names to ASCII (`om-harness-model` slices and reviewers, `om-ple` packets). The same record in another folder, time zone and locale gives the same bytes. A run with no answered call says its tokens are absent and why.

**Is each part in the right place.** `json.rs` is the only writer of members in a given order with an `absent` form: `om-json` has the string writer it already uses, and no value writer; moving it would save nothing, as `om-ple` uses it from here. The page is the only HTML made in Rust (`om-calc` escapes XML for a workbook; `om-ares` serves a built app). The two things taken from `om-harness-model` are the governed record's types and `meter::read_model_name`; both belong there.
**Second copies.** The three lines that make `SHA256SUMS` are in `om-ple::receipts` too. The words of a down message (`0x11 => nudge` and on) are in `om-report::word` and in `om-telemetry::project`. The transcript's look at a file's kind is a weaker copy of `om_harness::open_to_read`.
**Public and not used outside.** `agent::{Doing, Span, Ending, ENDINGS, ending, rank, first_piece, gaps, tool_name}`, `prices::{dollars, cost_json, Counts, Price, Thinking}`, `Task::summary`. Unused style rules in `page.css`: `.band`, `details`, `summary`.

**Bytes that a fix changes.** TSK-1 (`task.json` of a task with a refused merge), TSK-2 and any style rule removed (`index.html`, every report), TSK-3 (cost absent where a number stood). A report made before then fails `om-report check` with the new build, and an `om-ple` receipt fails `replay` on its `report/` files. No compiled report is committed in this repository.

**Open for the owner.** Whether the page should also show the summary (cost, energy, verdict), which only `task.json` has.

**After the fixes** (`evidence/crate-audit/om-task/RESULTS.txt`): TSK-1 to TSK-8 fixed; the page shows the summary; reports are version 2, and the verdict covers a dispatch's merge and its governed record. On the joined head no pipe in a run or dispatch folder that was tried holds the compile. The second copy of the lines that make `SHA256SUMS` is gone (`om_task::sums`). The down-message words are still in two places: one source would make `om-report` a new dependent of `om-telemetry`.
