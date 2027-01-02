# PLE offline checks

## Solo and delegated work

The entry starts with one lead. The worker count sets a ceiling for each engineering batch. When the latest lead prompt reaches three quarters of the usable window and at least 600 working seconds remain, the next tool response can invite delegation. Usable space reserves one maximum output, capped at half the configured window. It is never later than 97 percent of the point at which the history is shortened. With Gemini's defaults (a 302,144-token context, 64,000 of them kept for one reply) this gives 172,383 input tokens.

The lead should keep a small or tightly coupled remainder. A large prompt permits a handoff, and the lead decides whether a separable package merits it. Once the first engineer starts, checks for package integration and whole-result signatures remain in force. Previously completed solo files still go to final review. Child usage, cumulative tokens, a ZIP name and the number of requested files cannot trigger expansion. The separate blind route remains an explicit option and is off in the entry.

The threshold is an engineering hypothesis. Early history compaction or absent prompt counts can leave a difficult task solo. A large irrelevant input can unlock delegation prematurely. Compare rust-solo, rust-adaptive and rust-team on the same tasks and provider limits. Measure score, calls, wall time, retry rate, missing work and the actual number of agents. A scripted endpoint exercises control flow only.

## Automatic task intake and graph recall

Before the lead's first model request, the harness indexes the objective,
requested files, first 200 opening paths and first 64 numbered or numeric
lines of the brief. Those lines preserve original words and units. They
remain unverified. The lead must still survey the sources and certify givens
where the task requires it. Survey results link to matching source paths,
verbatim brief sentences and givens naming the claim. Open points and failed
attempts come from the current SITREP. The graph is rebuilt on each query.

The lead sees a snapshot capped at 2,400 bytes plus a truncation notice.
Python parsing uses the existing isolated AST reader with a five-second
execution limit, up to 200 eligible paths, 64,000 bytes of quoted path
arguments and 1 MB per file. A missing inventory or an empty snapshot cannot
establish that the project contains no code. Use `graph(of="code")` for a
fresh view after edits. Other languages receive no automatic call analysis.

The container reads Python as data. The Rust index links typed definitions,
imports, calls and literal paths. Each refresh checks path and content hashes,
reuses unchanged facts and relinks the current inventory when it changes.
A child starts with its own cache. The index accepts up to 4 MiB of facts.
When the compressed reply exceeds the task output limit, the reader sends
whole file records with a partial coverage warning. Another query may fit
more records as cached files shrink to references. A file too large for one
reply can remain missing. Check the source before relying on any absence.

Use `graph(of="code", about="impact:limit")` for static callers or qualify
the symbol with the displayed path using `impact:PATH:limit`. Start at a
literal input with `impact:file:loads.csv`. The walk follows callers and
matches literal writes to readers across up to 64 symbols. Equal paths
assume a shared working directory. Dynamic dispatch, aliases, computed
paths and execution order can all change the result. These are candidates
for review. They cannot certify an output or replace rerunning a check.

To time seven local round trips per variant with the baseline commit in
Git history, run `cargo test --locked -p om-ple --lib code_index_round_trip -- --ignored --nocapture`.
This compares the previous reader, a cold index and a repeat lookup on
the CAD audit and scenario sources. It requires no model or credentials.

Use `graph(of="context", about="brief-L2")` for the second line if indexed.
A `%id` selects a content revision and an `@tile` groups nodes by kind and
outgoing relation types using the shared three-bit face codec. These groups
carry no confidence or geometric distance. Unknown addresses return no hit.
Names precede BM25 over visible names and text. Up to five text seeds start
a bidirectional walk capped at four hops and 40 nodes. The common objective
does not connect unrelated packages. Beyond one hop, use the displayed id
to request full details. The independent reader and second route have no
graph access. No external index or cross-task memory is loaded.

## R22 engineering continuity

The lead owns the master report. A package depends on the requirements it
checks, the givens it uses, and integrated work it names. A reader observes
a quantity independently. A signature applies to specific work and evidence.

Three falsifiable checks before a paid trial

* Keep the amount constant and change its source twice. Each change must
  retire old readings and return dependent work through every downstream
  package. Independent work must keep its signature.
* Force context recovery. A wrong goal must block work. An exact goal and
  matching attempt and gate history must allow the lead to recover the board.
* Give two workers overlapping inputs and outputs in either order. Scheduling
  must refuse the stale copy before dispatch. Shared read-only inputs must pass.

The entry and local Rust benchmark arms default to archive and recall.
Pass `--verified-reset` to baseline.py for the stricter comparison. Three
unsuccessful readbacks can end that run.
Compare the same provider, task, window and worker policy. Check
`rust_verified_reset` in results.json and keep both records.

## Reproduce without paid inference

From the lab root, with the locked Rust dependencies cached and CadQuery 2.7.0 available to python3, run the following.

```sh
bash scripts/ple/rehearse.sh /path/to/new-output
cargo test --locked --offline -p om-ple --lib
cargo test --locked --offline -p om-ple --test brigade adaptive_context_pressure
python3 -I -B scripts/ple/traps.py make /path/to/new-traps
python3 -I -B scripts/ple/traps.py score /path/to/new-traps --each
```

The shell script builds the server and timing reader, runs the local scripted CAD task, replays its record, compares the artifacts with their digests, checks each agent's timings and runs four negative controls. It exits with an error before packaging if an observation fails. The STEP, STL, SVG, generator and dimensions are extracted from the recovered ZIP. The final SITREP.md, calculation workbook and HTML trace are in record/receipts. The original task record is retained locally. Keep real records private because they may contain task data.

For an existing trusted task, retain records using OM_PLE_RECORDS before starting the local server. Supply one task record and the corresponding delivered folder, with paths relative to the original working directory. The binary directory must contain om-ple and examples/run_times.

```sh
python3 -I -B scripts/ple/observe.py RECORD HANDED --bin target/debug > observability.json
```

`scripts/ple/baseline.py` does this by itself after each of its own harness's runs, before anything is graded, and leaves `observability.json` beside the run. The entry as evaluated compiles its receipts and writes them to the log, and then removes the record.

Inspect each agent’s `post_tool_cache` for first requests following tool execution.
Retries are excluded. Missing provider counts appear under `absent`. If no
paired usage is reported, hit and token totals are null. Cache marks alone
cannot establish savings. Compare with provider billing.

Review nonzero exits. Recovered finish refusals remain visible. Rejected tool calls, missing timing chains, waived rules, unrechecked calculations and replay errors require inspection. This script runs outside the evaluator. Its report and the synthetic record are separate from the official dev export.

## Library boundaries

The standalone entry includes om-calc, om-harness, om-telemetry and the reader sources. Its reader environment is hash-pinned in crates/om-ple/readers/requirements.txt. The bare host, reader environment and evaluator task container can have three different sets of libraries. Run scripts/ple/libraries.py under each local interpreter to compare them.

The CAD rehearsal uses CadQuery with OpenCascade to generate and reopen a solid. Its nine through holes, bounding box, volume and edge clearance are checked. An equal-volume part with a shifted bolt pattern must fail. The synthetic plate has no vendor interface approval, load rating, material certification or fabrication tolerances. The portable entry can screen STEP framing and STL damage without that kernel. It cannot guarantee STEP geometry or mesh topology in an arbitrary task world.

Use the kit on a provisioned evaluation host for official artifacts. The offline exercise supplies no competition score.

## Clearance trial

This synthetic regression measures whether the first finish decision agrees
with a separate drawing check. Run it from the repository root with a new
directory. Use a local Cargo target or set CARGO_TARGET_DIR.

```sh
cargo build --locked --offline -p om-ple -p om-telemetry --bins --example run_times
export OM_PLE_MICRO=/path/to/new-output
cargo test --locked --offline -p om-ple --lib clearance_micro_trial -- --ignored
python3 -B scripts/ple/clearance_score.py "$OM_PLE_MICRO" --bin "${CARGO_TARGET_DIR:-target}/debug" > clearance-results.json
```

The endpoint scripts a drawing revision, checks a formula in calc and reports
82,000 prompt tokens in a 100,000 token window. The lead retrieves SITREP after
archiving or resetting. The challenged reset also attempts a wrong readback and
an early write. The fixture saves the first submission before asking to finish.
After a refusal it supplies a correct repair. The grader reads side and rim from
the released CSV and checks the dimension, unit, citation and Boolean decision.

Count one point per valid first submission accepted or invalid one refused.
The ten cases include three valid controls above, below and at the threshold.
The seven faults are a missing file, malformed JSON, an unsupported value,
a superseded result, wrong units, a stale citation and an inverted decision.
Three further probes check 12 mm, 13 mm and a different field's 18 mm value.
Keep these probes outside the score. Each arm sees the same cases. Do not
pool arms as independent observations. A clean replay verifies the execution
record. It cannot establish that an engineering decision is correct.

On the cloud run against 3b152a14, each arm scored 6/10, accepting all three
valid controls and stopping the first three faults. All 39 records replayed.
The challenged runs refused the premature write in 13/13 trials. The 12 mm
and 18 mm probes got through and 13 mm was refused. The timing audit flagged
every reset arm. In the trace, restate has no elapsed duration in the agent
report and a zero in run_times. Inspect the problems list separately from
the score. Synthetic usage and scripted repairs give no model quality or
cost estimate.

### Scalar delivery check

The lead can declare a single JSON result in a SITREP requirement. For
example, `mass <- load <= 3.5 kg` binds the numeric field `mass` to the
rechecked calc formula `load`. Its output also needs `unit`, `source` and a
Boolean `accepted`. The short form `mass <= 3.5 kg` applies when the task
names all four fields. It selects the same-named formula or, absent that,
the sole formula with compatible units. Resolve ambiguity explicitly.

Each primary input must cite a document represented by a matching SITREP
given in the formula. Each contributing document needs such a given. Matching givens are compared with the workbook
and go through the existing source reader, including its limits on images
and incomplete text. Use exact quantities representable as JSON numbers.
The declared unit must match exactly. Preflight reports conflicts.
Finish rechecks the current files on every attempt. After three scalar
refusals (one with under five minutes left), a remaining failure closes
as partial once other gates allow closure. The loop can finish, but PLE
records a waiver and marks the result unverified. Inspect the receipt. Other formats and
free-form requirements retain their existing checks. A wrong or missing
requirement, an incorrect formula and an incorrect independent recheck can
still defeat this protection.

The follow-up cloud run against the same drawings and first submissions
scored 10/10 in each arm, with 3/3 valid controls accepted and 7/7 faults
refused. All three extra probes were refused in every arm. All 39 runs
replayed. Relative to the baseline, each arm used 12 additional scripted
calls to repair the four newly detected faults. No inference cost or
competition score follows from the scripted call count.

The observer now counts untimed readback events separately. It checks the
turn, call index, disposition and zero placeholder against the report.
The challenged runs still require review for the two intentional refusals.

## Candidate limits in the PLE survey

The lead's existing `survey` call extracts candidate limits while the
readers have each source open. Contradicted claims appear first. The
response previews up to six limits. Query `graph(of="context", about="limit-2")`
for a candidate's original line, quotation, location, source and proposed
comparison. Ordinals belong to one survey. Use the content id to check
that the same evidence still exists after a fresh survey.

In SITREP, optional `limit_reviews` rows carry a survey `key` (L-…),
`because` and `status`. Use `linked` with an existing `requirement` ID,
or `open` or `excluded` without an ID. Preflight reports coverage.
Resurveying drops reviews whose evidence changed, even at the same value.
Links are advisory. They never satisfy a scalar check.

Check which revision and conditions apply. For a governing limit, file
a quoted given, have it independently certified and reference its name in
a requirement. Extraction alone never changes acceptance, creates a
given or supplies a blind reader with an answer.

The scan considers reader text lines up to 512 characters. It retains
up to 16 candidates per document and 96 overall. It handles explicit
comparisons, selected phrases, inclusive ranges and absolute tolerances
with recognized units. Check tables, images, split clauses, ratios,
conditional rules and percentage tolerances manually. Missing candidates
give no assurance that the design meets all requirements.

Run `python3 -IB crates/om-ple/readers/tests/test_limits.py` and
`cargo test --offline --locked -p om-ple --lib candidate_bounds` to
check wording, bounded extraction, source lookup and replacement.

## Executable acceptance checks

Declare one expression per SITREP requirement in its `check` field. Keep
the spaces between tokens. The examples below are independent requirements.

```text
fit.json::gap <- clearance == 0.30 +/- 0.05 mm
fit.json::gap <- clearance >= $minimum mm
shipping.json::mass <- load between 3.1 3.5 kg
```

The first rule includes both 0.25 and 0.35 mm. The second adds a lower
bound from the certified SITREP given named `minimum`. Its unit must be mm.
The gate rereads its quoted file or brief. Assigning either rule to a
package carries the referenced givens of that rule into the package.
Revising their evidence returns dependent work. Literal bounds are the
lead's declarations and receive no automatic source certification.

The lead names a rechecked calc formula after the arrow. Use `<`, `<=`,
`>`, `>=`, `==`, inclusive `between`, or equality with absolute tolerance
(`±` and `+/-`). Arithmetic uses exact rationals. A tolerance controls the
decision only. The JSON number must still equal the workbook result in
the declared unit. Each flat JSON file shares one `unit`, one `source` field for formula inputs and one Boolean `accepted` across its fields.
Set it true exactly when all applicable limits pass. A correctly reported
out-of-range measurement can therefore have a valid delivery with
`accepted` false. Use this schema only when the requested output allows it.

For one document, `source` is a single path string. For multiple documents,
use an array with each exact path once, in any order, only if the task
permits this. Preserve any stricter output schema the task requires.

A single JSON deliverable may omit the filename prefix. For ambiguous
basenames use the requested relative path. The checker reads only paths
already in the delivery inventory. Free-form checks still require review.
Run `cargo test --locked --offline -p om-ple --lib -- quantity:: referenced_threshold`
for boundary, provenance, multi-file and package invalidation tests.

## Claude handoff — independent CAD acceptance tests

Work on branch `claude/ple-cad-audit` in a separate worktree from main.
Own only new files under `scripts/ple/cad_audit/`. Leave the Rust harness,
existing scripts, entry, dependencies, CI, shared docs and competition data
untouched. Use synthetic inputs and local tools. No keys, paid calls, uploads
or merges. Commit the branch and return its SHA, run command and findings.
Codex owns integration into the live gates.

1. **Generate a controlled drawing and reference parts.** Start with the
   plate exercise from `scripts/ple/rehearse.sh`. Make fresh synthetic
   STEP and STL parts with known dimensions, through holes, a blind pocket
   and an asymmetric feature. Specify axes, datum, units and tolerances
   in a machine-readable drawing. Include a valid near-boundary part.
2. **Measure the delivered geometry independently.** Reopen STEP with OCP
   and inspect the mesh separately. Derive bounding dimensions, solid count,
   volume, hole diameters, centres and depth from actual geometry. Document
   tessellation error and unit assumptions. Keep expected measurements
   independent of the generator. Never run submitted code or trust its JSON.
3. **Try to fool the checker.** Include an unchanged correct report beside a
   wrong part, swapped axes, inch/mm scale, mirrored hole pattern, partial
   bore, missing hole, extra body, off-by-one tolerance increment, open mesh,
   stale STL beside correct STEP, corrupt files and missing files. Add
   positive controls for alternate face ordering and mesh densities.
4. **Expose an offline CLI.** From the repo root run
   `python3 -B scripts/ple/cad_audit/run.py --self-test --out NEW_DIR`.
   Also support `--drawing FILE --step FILE --stl FILE --out NEW_DIR`.
   Write `result.json` with status (pass, fail or review), measured values,
   units, allowed ranges, evidence, reason codes, runtime and dependency
   versions. Unsupported or indeterminate measurements must produce review.
   Bound parsing time and memory for corrupt inputs. Keep output outside git.
5. **Report measured coverage.** Provide one row per case with expected and
   observed verdict, false accepts, false rejects, reviews and runtime. The
   self-test exits nonzero on any unexpected verdict. Re-run twice and check
   deterministic verdicts. Document all unmeasured geometry and dependency
   gaps. Do not weaken thresholds to make a fixture pass.

Start with one good plate and one wrong hole that preserves the bounding
box. Get that pair working end to end before expanding the matrix.

## Independent pre-submission review

Use the released drawing from the task. Keep it and the scenario basis outside
the writer's control. Confirm the governing revision, units, events and loads
against the original documents first. A self-consistent case can still model
the wrong design. The two reviewers are independent. Neither extracts frame
properties from a STEP file.

Run the relevant checks locally on the final files before submission. Supply
either the three CAD arguments, the scenario argument, or both.

```sh
python3 -IB scripts/ple/pre_submit.py --drawing issued.json --step part.step \
  --stl part.stl --case case.json --out /tmp/ple-final-review
```

Only exit 0 qualifies for the checks requested. Exit 1 means a measured
failure, 3 requires review and 2 indicates incorrect use. The outer report
indexes each detailed result and checks its input hashes again before
returning pass. Keep the reviewed files unchanged. Run again after edits.
Use a new directory outside the repository for each run.

The supported CAD family is a single plate with the features documented
in [cad_audit](cad_audit/README.md). Unsupported axes require review.
The [scenario solver](scenarios/README.md) covers specified physical models.
Its estimate tolerance is dimensionless. Passing these checks does not
establish code compliance or certify a design.

### Blind delivery rehearsal

Use a clean local workspace with CadQuery and OCP. The first command creates
the fixtures and checks all verdicts twice. The second runs the PLE adapter
with a scripted localhost endpoint and invokes the offline reviewers through
its shell tool. No submission is sent.

```sh
out=$(mktemp -d)
python3 -B scripts/ple/cad_audit/run.py --self-test --out "$out/parts"
python3 -B scripts/ple/scenarios/run.py --self-test --out "$out/systems"
OM_PLE_CAD_CASES="$out/parts/cases" OM_PLE_BLIND="$out/blind" \
  cargo test --offline --locked -p om-ple --lib blind_delivery_review -- --ignored
cat "$out/blind/scores.json"
```

The reviewer sees neutral filenames and a vendor report claiming pass.
The scorer keeps the original case names and expected outcomes outside the
task. It checks both the machine result and the final answer. The script
already knows which drawing supersedes the draft. This tests judgment of
submitted artifacts, not a model's ability to select sources, generate a
design or discover the checks. The checker is local to rehearsal. It is
not installed in the competition entry.
