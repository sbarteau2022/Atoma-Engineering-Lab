# PLE offline checks

## Solo and delegated work

The entry starts with one lead. The worker count sets a ceiling for each engineering batch. When the latest lead prompt reaches three quarters of the usable window and at least 600 working seconds remain, the next tool response can invite delegation. Usable space reserves one maximum output, capped at half the configured window. For the rehearsal this gives 172,608 input tokens in a 262,144-token context.

The lead should keep a small or tightly coupled remainder. A large prompt permits a handoff, and the lead decides whether a separable package merits it. Once the first engineer starts, checks for package integration and whole-result signatures remain in force. Previously completed solo files still go to final review. Child usage, cumulative tokens, a ZIP name and the number of requested files cannot trigger expansion. The separate blind route remains an explicit option and is off in the entry.

The threshold is an engineering hypothesis. Early history compaction or absent prompt counts can leave a difficult task solo. A large irrelevant input can unlock delegation prematurely. Compare rust-solo, rust-adaptive and rust-team on the same tasks and provider limits. Measure score, calls, wall time, retry rate, missing work and the actual number of agents. A scripted endpoint exercises control flow only.

## Reproduce without paid inference

From the lab root, with the locked Rust dependencies cached and CadQuery 2.7.0 available to python3, run the following.

```sh
bash scripts/ple/rehearse.sh /path/to/new-output
cargo test --locked --offline -p om-ple --test brigade adaptive_context_pressure
python3 -I -B scripts/ple/traps.py make /path/to/new-traps
python3 -I -B scripts/ple/traps.py score /path/to/new-traps --each
```

The shell script builds the server and timing reader, runs the local scripted CAD task, replays its record, compares the artifacts with their digests, checks each agent's timings and runs three negative controls. It exits with an error before packaging if an observation fails. The STEP, STL, SVG, generator and dimensions are extracted from the recovered ZIP. The calculation workbook and HTML trace are in record/receipts. The original task record is retained locally. Keep real records private because they may contain task data.

For an existing trusted task, retain records using OM_PLE_RECORDS before starting the local server. Supply one task record and the corresponding delivered folder, with paths relative to the original working directory. The binary directory must contain om-ple and examples/run_times.

```sh
python3 -I -B scripts/ple/observe.py RECORD HANDED --bin target/debug > observability.json
```

Review nonzero exits. Recovered finish refusals remain visible. Rejected tool calls, missing timing chains, waived rules, unrechecked calculations and replay errors require inspection. This script runs outside the evaluator. Its report and the synthetic record are separate from the official dev export.

## Library boundaries

The standalone entry includes om-calc, om-harness, om-telemetry and the reader sources. Its reader environment is hash-pinned in crates/om-ple/readers/requirements.txt. The bare host, reader environment and evaluator task container can have three different sets of libraries. Run scripts/ple/libraries.py under each local interpreter to compare them.

The CAD rehearsal uses CadQuery with OpenCascade to generate and reopen a solid. Its nine through holes, bounding box, volume and edge clearance are checked. An equal-volume part with a shifted bolt pattern must fail. The synthetic plate has no vendor interface approval, load rating, material certification or fabrication tolerances. The portable entry can screen STEP framing and STL damage without that kernel. It cannot guarantee STEP geometry or mesh topology in an arbitrary task world.

Use the kit on a provisioned evaluation host for official artifacts. The offline exercise supplies no competition score.
