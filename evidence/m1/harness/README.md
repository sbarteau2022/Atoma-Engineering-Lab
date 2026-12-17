# The agent loop on our own server and a real model (packet A-1)

Provenance: ours, 2026-12-17, on the owner's M1 (macOS, 8 GB). Consumers: the A-1 row of ONE_MIND.md §8.4, hole H-HARNESS-01, `crates/om-harness-model/tests/suite/recorded_runs.rs`. R15 (independent review) is owed.

`om-loop-record` (the loop of `om-harness`, the client of `om-harness-model`) against `om-server --engine mlx` with Qwen3.5-0.8B at 4 bit, temperature 0. Nothing here is timed.

| Folder | Task | What happened |
|---|---|---|
| `three-step/` | `three-step.task.txt` | Three shell calls, one a turn, each exit code 0 (the file written, 3 lines counted, the lines sorted), then `finish` alone. 4 turns. |
| `finish-beside/` | `finish-beside.task.txt` | The model put `shell` and `finish` in one reply. The whole turn was refused and nothing ran (`tool_calls: 0`, no `sibling.txt`). Told so, it called `finish` alone. |
| `no-executor/` | `three-step.task.txt`, the same plan digest | With `--no-executor` the first call was refused at the gate. Then `finish`. |

## The gates of §3.6 on the real model

| Gate | Result |
|---|---|
| G-HAR-1 | Held in `no-executor/`: one call, `ExecutorNotAttached`, no pass recorded. |
| G-HAR-2 | Held: each run replays from its plan, log and store to the same chain, and the tests check the decisions and the outputs' digests. |
| G-HAR-3 | Held in `finish-beside/`. |
| G-HAR-4 | In part. The files of a run are enough to rebuild it: replay needs the replies and tool outputs and makes the requests and the summary again, byte for byte; a changed file is refused. The export as one file a third party checks is packet E-3 and is not built. The loop writes no memory, so no memory write was tested. |
| G-HAR-5 | **Not run.** There is no self-improvement change to revert until packet A-6. |

## Read this before trusting a `finish`

In `finish-beside/` and `no-executor/` the model's summary says it made a file. It made none. A `finish` is recorded as the model's claim (`FinishClaim`, no pass receipt), and these runs had no verifier. This says the loop keeps such a claim apart from a fact; it does not say how often this model is right. Three chosen tasks are no measure of the model.

Two other things seen: with the shorter tool descriptions of `tests/suite/real_endpoint.rs` the model called `finish` at once and did no work (that test accepts any recorded outcome); and one reply, to a hand-made request outside these runs, gave a parameter twice, so its call was not read and the reply went out as text with `om.tool_calls.refused`.

## Files

- In each run folder: what `om-loop-record` writes (its module docs say what each file is), and `work/` where the shell ran.
- `confine.sb`: the macOS sandbox profile the recorder ran under. The recorder gives the model a real shell; under the profile it can write only in the run's folder, read nothing under `/Users`, and reach only the server's port. Checked by trying each before the runs.
- `server.log`, `server-run-verified.txt`: the server's lines, and `verify-run` on its record of all 15 requests of that start: 704 plans run again on a fresh engine, the same decisions. The record itself (1.4 MB) is not committed.
- `planted-faults.sh`, `.txt`: seven faults in the tool path, one at a time, and the tests that saw them.

The rendering of tools is checked apart, against the checkpoint's own template: `evidence/intake/tokenizer/tool-parity/`.

## `om-loop/`: the command with its own defaults (2026-12-17)

`om-loop` is the former `om-loop-record`. One run of `three-step.task.txt` on each model against `om-server --engine mlx`, given only the endpoint, the model name, the output folder and a token ceiling, under `confine.sb`. The command read the window (8,192) from `GET /v1/models` and asked temperature 0. Both runs made three shell calls and then `finish`, and replay to the same chain. `server.log` holds the server's closing lines with the commit on top. `planted.txt`: three faults put back one at a time, and the tests that saw them.
