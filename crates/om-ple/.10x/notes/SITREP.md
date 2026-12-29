# om-ple: SITREP

Written 2026-12-29 on `10cad24f`. Decisions and results go into ONE_MIND §3.3.2; this note is the working brief.
Call graph: `graph.txt` beside this file (made from `bf1cc8ba`, so it lacks what was merged since; grep before trusting it).
Predictions: `evidence/crate-audit/om-ple/PREREG.txt`.

**Goal.** The entry for the engineering competition: a server the evaluator speaks to, one agent loop per task with its tools in the task's container, a brigade of subagents under rules, checks at `finish`, a blind second route, and receipts that replay.
**Dependents.** No other crate. `scripts/ple/` and the entry's `serve.py` run the program.
**Compatibility.** The evaluator's wire protocol, the record folder and receipts formats (`om-ple facts v1`, `receipt v1`), `om-ple replay`, the `OM_PLE_*` settings.
**Trust boundary.** Everything the model writes (paths, commands, packet names, formulas) and everything a task document holds is untrusted. The key of the model endpoint must not reach a tool, a log or a subagent. The evaluator's frames are trusted and bounded.

Before any change: the crate's tests pass (68 in the library, 21 brigade, 24 server with 1 ignored).

| Id | Severity | Finding and proof | Root cause | Packet |
|---|---|---|---|---|
| OPL-1 | medium | What a document reader prints is read whole, with no bound. A table file of 101 KiB made 191 MiB of output and grew the harness by 590 MiB. The output grows as rows times header length, so a larger file inside the time limit would end the harness. The module says a file that breaks the reader breaks only the call: not so | `documents.rs` reads `out.json`, `err.txt` and the pictures with `fs::read` | P1 |
| OPL-2 | medium | When the endpoint's error body repeats the key, the key is sent to the log. A stand-in endpoint answering 401 with the key in its words: the line came to the evaluator's log as written. The record on disk did not hold it | `model.rs` logs the first 2000 characters of the body and takes nothing out | P1 |
| OPL-3 | medium | The second route is compared from the first answer's side only. A value only the second gave is not said: `{"a":1}` against `{"a":1,"b":2,"c":3}` gives 1 agrees, 0 differ, 0 alone; an empty first answer agrees "with 0 of the 0 values" | `compare` walks the first's names only | P1 |
| OPL-4 | low | Thinking blocks sent in pieces are joined at a cost that grows with the square: 20,000 pieces took 2.7 s where the same as plain text took 57 ms (release build) | `join_blocks` copies the whole text at every piece | P1 |
| OPL-5 | low | A reply costs about 28 times its size while it is read (4 MiB of nested lists: 111 MiB). At the bound of 48 MiB that is about 1.3 GiB (reckoned, not run) | the bound is on bytes, the cost is per value | keep, see below |
| OPL-6 | low | `edit_file` names the line before the right one when the old text begins a line: changing the third line says "near line 2" | lines before the match are counted, not the line of the match | P1 |
| OPL-7 | low | A rule whose refusals are used up is waived again at every later `finish`: the log and the board got "finish is taken with … missing or empty" twice in one run, and the receipt lists what the board holds | nothing remembers that it was waived | P1 |
| OPL-8 | low | `facts.json`, `board.jsonl`, `plan.bin` and the receipts are made readable by every account (0644, folders 0755), and `plan.bin` holds the task's words. The store, the chain and the times log are private | plain `std::fs` where `om-private` is used for the rest | P1 |
| OPL-9 | low | The files closed to other accounts for the second route are opened again only when the harness drops its guard. A harness that is killed, or whose time for commands has passed, leaves them closed (by construction, not run) | the old modes are held in memory alone | keep, see below |
| OPL-10 | low | CI runs 2 of the 16 classes of the readers' tests (`Ifc`, `Broken`). Data, Xlsx, Csv, Eml, Numbers, Cli, DevTaskForms, Units, Statements and Claims pass with no library installed and run nowhere. Docx, Tables, Pdf and Dxf need libraries; Dxf was not run here (no `ezdxf`) | the CI line names two classes | orchestrator |

**Also seen, not findings.** All 21 brigade tests pass as an account that is not root, so on such a runner the walled arm of the blind check is never exercised. `session.rs` sets socket time limits itself where `om_hosted::http1` forgives the refusal macOS gives on an ended connection: not shown, there is no Mac here. Every brigade test takes the lock on `/tmp/om-ple-brigade.lock`, so the shared workspaces of the signers cannot meet in two runs of one account (read, not run); the lock file of another account would make the tests fail. A failed `second_route` call uses up no refusal: refusals are counted at `finish` alone.

**Kept, and why.**
- OPL-5: the endpoint is the evaluator's, a real reply is a few MiB, and a lower bound could refuse a reply that is taken today.
- OPL-9: opening the files again after a kill needs the modes kept on disk and a second program; the task is over by then.
- Only JSON deliverables are compared with the second route (said in the module); `formats` checks signatures and not whole files (said there).
- Copies of code that lives elsewhere: `egress.rs` has its own URL reading (`om_hosted::endpoint::Endpoint::parse`), dialing, TLS setup and TLS stream (`om_hosted::http`), with proxy support the other lacks; `mcp.rs` is its own MCP client over HTTP (`om-harness-mcp` and `om-harness-model` have one); `stream.rs` assembles replies beside `om_harness_model::stream` (kept apart on purpose, ONE_MIND §8.4, the stream reader); `deliverables::quoted` is the usual shell quoting, as in `om-server`. The response reader and the event splitter are already shared. None is proposed for merging here: each needs a change in another crate's public surface.
- Nothing to delete: every public item is used inside the crate, the program, the tests or `scripts/ple/`.

**Math.** Givens and the second route compare with `om_calc::Rat`; no float decides anything found here.

**Open questions for the owner.**
1. OPL-1: a bound of 32 MiB on a reader's output, with the call refused beyond it and the model told to read the file in parts. Is a real document known that needs more?
2. OPL-3: the names only the second gave would be added to what the lead is told and to the final answer. No record format changes.
