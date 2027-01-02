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

## Engineering library

`install.sh` turns `crates/om-ple/library/passages.jsonl.z` into a Qdrant Edge
search index under `/opt/harness/library`. The lead and its engineers search it
by words with the `library` tool. It holds pages of public United States
government manuals (named with edition, address and SHA-256 in `sources.json`)
and short practice notes written here (`practice.txt`). Copyrighted codes such
as ASCE 7, the NEC, AISC and ASHRAE are not in it, and no passage that carries
another owner's notice. It holds no text, value or answer of a task. The notes
and the advice on registers were written with the titles of the public dev tasks
in view, and after two runs on two of them: results on the dev set say less for
it than results on tasks nobody here has seen. A search is by BM25 with a walk
to the passages beside the best ones; `@ADDRESS` reads on from a passage.
Every answer says that the task's own documents govern. If the library cannot be
opened, the tool says so and the run goes on. `scripts/ple/library_build.py`
makes the passages again from the documents.

The lead files the hard constraints of a task with the `constraints` tool while
it reads. A script looks for each quote in its document and refuses one that is
not there; it cannot tell that a constraint is missing or does not apply. The
list, and the givens of a filed report, are shown again with the pointer that
takes the place of archived messages, so they outlive a shortened history.
Each given a lead enters in `calc` while it works alone names its document and
quotes it, and no line may read it before a script found the words there. One
that no file holds says so, and is named before the finish.
Preflight and the first finishes name those not settled.

Preflight also reads requirements registers and names rows that another reader
could not match with their source. That is advice on form: it cannot tell
whether a row is right or one is missing.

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

## Checking a decision against the delivery

After drafting, the lead can file a complete `sitrep` with an `evidence` list.
Each item links a requirement to an excerpt of an actual deliverable.
For example, a report with a requirement named R1 can include this item.

```json
{
  "requirement": "R1",
  "target": "design.zip!report.docx",
  "quote": "Peak current 420 A",
  "status": "unmet",
  "rule": "peak <= $capacity A",
  "given": "capacity"
}
```

Here `peak` is a rechecked calc formula and `capacity` is a certified given
whose source can be read again. A 400 A limit makes this an accurate report
of a failed constraint. Omit the optional rule for nonnumeric decisions.
An excerpt alone establishes that the quoted text appears. It does not
establish that the decision is justified.

Once the list is used, cover every requirement. Refile the whole report
after changes. Use a tracked path, `archive.zip!member`, `final` for the
finish summary or `mcp:SERVER/TOOL` for an application readback. Only the
latest successful lead response on each server is available, up to 128 KiB.
Read the record after saving it. A successful call alone cannot prove that
the change persisted. Preflight defers final excerpts to finish. The gate
reports unresolved checks as partial after bounded retries.

The lead traces unit-bearing values in extractable Word, PDF, PowerPoint,
Markdown and plain text, including direct ZIP members. Inspect images,
missing spreadsheet formula results and unsupported formats separately.

With `OM_PLE_RISK_REVIEW=true`, an adaptive solo lead can request
`second_route` for conflicting sources, disputed givens, or unresolved,
unmet or numerical delivery claims. This requires a tracked deliverable,
at least 15 working minutes and available budget. The optional review is
capped at 15 minutes and can consume additional tokens. The separate
`OM_PLE_BLIND_CHECK` mode requires a second solution when time permits.

## Trying a design revision

Use `engineering_verify` with `example:feeder` or `example:cooling` for a
synthetic input template. Replace its inputs, sources, assumptions, checks
and independent estimates. Pass the resulting `ple-scenario/1` JSON file
path to the same tool. Review any fail or review verdict. A pass covers only
the model and limits declared in the case.

For a tracked ZIP, the lead can use `candidate` with `minimize` or
`maximize`, its path and a rechecked objective line quoted in a member's
evidence rule. This requires all declared evidence to be met and no open
questions. Subsequent saves require strict improvement on the same rule
and direction. Structural preflight cannot displace this copy. Use
`restore` explicitly to replace a readable revision. Recheck the files,
sources, calculations and signatures after restoring. Only the ZIP bytes
are restored. Retaining a candidate does not prove global feasibility.
