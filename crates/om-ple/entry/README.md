# Atoma Lab PLE harness

This is the standalone Physical-Engineering's Last Exam entry. The evaluator runs
`install.sh` to build the locked Rust workspace and document readers. It starts
`serve.py` for each task. The Python launcher replaces itself with the Rust
`om-ple` server. The model and worker settings are in `submission.yaml`.

## Reproduce

Use [Google's PLE kit](https://github.com/google-research/ple) with its Docker,
dataset and model proxy prerequisites. Run these commands from the kit checkout
with this repository beside it at `../entry`. Keep credentials outside the entry.

```sh
uv run python -m kit validate ../entry
uv run python -m kit artifacts ../entry
uv run python -m kit check ../entry --cancel-test
```

To run the public development tasks again, use a separate working copy and
`uv run python eval/run.py ../entry`. This consumes model calls and writes
`artifacts/`. Commit the complete export alongside the harness that produced it.
Use `uv run python eval/run.py --artifacts ../entry` to grade existing outputs
with the kit's grader configuration. A successful build alone says nothing
about task scores or competition placement.

## Delivery checks and local experiments

Call preflight after creating a usable ZIP. In the task container Python 3
reads members through their CRCs and checks selected formats without
extracting files. It scans folders named with a trailing slash. For explicit
inventories use a heading like the following, with one member per line.

```text
Required members of `design.zip`:
- `result.json`
- `basis.csv`
```

The lead can recover a missing or structurally broken tracked ZIP at finish
from a matching task-local checkpoint. Checkpoints share 32 MiB. Inspection
is bounded to 4096 entries, 48 MiB per file, 128 MiB cumulative and three
nested archive levels. Unavailable or incomplete inspections cannot authorize
rollback. Recovery requires time left and a working evaluator connection.
A readable revision can still contain the wrong engineering values.

STEP checks cover exchange-file structure. Binary STL checks cover length,
facet count and finite coordinates. ASCII STL has a basic marker check.
Geometry and tolerances require a task-specific check and a suitable kernel.

The entry starts solo. Three is the ceiling for parallel engineering packages.

* `OM_PLE_ADAPTIVE=true` unlocks delegation when the latest lead prompt
  reaches 75% of the window remaining after reserving one output (reserve
  capped at half the window), with at least 600 working seconds left.
  A large prompt allows the lead to split separable work. The lead can still
  finish alone. Child usage and cumulative spend do not trigger expansion.
  The lead initially sees survey and SITREP. Filing a named `$given`
  check can unlock the independent reader without starting engineering.
  Team controls appear while a reader is running. The generic calculator
  reminder runs at most once in adaptive solo mode and stops in the last
  five minutes. Unresolved scalar checks close as partial after bounded
  retries and are recorded in the receipt.
  Once an engineer starts, integration and whole-result sign-off stay active.
  This threshold is a heuristic. Set false for the fixed team comparison.
  Set `OM_PLE_SUBAGENTS=0` for no engineering packages.
* `OM_PLE_VERIFIED_RESET=true` selects a compact harness report at 80% of
  the context window. It checks the goal, gate verdicts and attempts before
  work resumes. Three wrong readbacks end the run. The lead is prompted
  to retrieve the current board and workers to read their scoped reports.
  The next step is a proposal. Engineering correctness still requires checks.
  The entry defaults to false for message archive and recall.
* `OM_PLE_BLIND_CHECK=true` requests a separate solution when time allows.
  Automatic comparison covers JSON and, with readers installed, CSV, Excel
  and supported archive members. Without readers, explicitly listed JSON
  members of ZIP files are still compared. Shared mistakes and differences within the numeric
  tolerance can pass. This setting can increase cost.
* `OM_PLE_TASK_TOKENS` stops new model requests once reported input plus
  output reaches this task-wide threshold. Concurrent requests and missing
  usage can overshoot. Set a billing limit at the provider before paid runs.
