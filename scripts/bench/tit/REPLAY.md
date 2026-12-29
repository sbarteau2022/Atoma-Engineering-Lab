# Executable trajectory replay

The [earlier experiment](DREAM.md) predicted tool names. This experiment
tests a narrower engineering outcome. Can a short sequence of edit operations
factor duplicate Rust helpers while preserving the existing integration tests?
The proposals come from a constrained grammar and the pinned Rust source.
The neural model does not generate Rust. No recorded command, shell argument,
historical solution patch or APPLIED label is used to synthesize edits.

## Reproduce

The runner needs Linux with Bubblewrap and unprivileged user namespaces,
a C/C++ toolchain, Git with SHA-256 support, Rust and Python 3.12. The observed
run used rustc 1.101.0. Run from scripts/bench/tit in a clone that contains
the corpus-c3 pin. A shallow clone may need the explicit fetch below.
Populate the registry before offline execution.

```bash
set -eu
pin=02a8182567969589f8188b31750d435e963c3b63ad630f9b95a9c24089bfef5a
git cat-file -e "$pin^{commit}" || git fetch --depth=1 origin "$pin"
python3 -m pip install -r requirements.txt -r requirements-replay.txt
python3 -m unittest discover -v
work=$(mktemp -d)
# Fetch against the pinned workspace, outside the offline chamber.
python3 -c 'from chamber import snapshot; from pathlib import Path; import sys; snapshot(Path(sys.argv[1]))' "$work/pin"
cargo fetch --locked --manifest-path "$work/pin/Cargo.toml"
python3 refactor.py "$work/trials"
python3 consolidate.py "$work/trials"
```

For a short test append `--crates om-intel om-discover` to the refactor.py
command. Check missing_crates in outcomes.json before comparing runs.
The runner refuses an existing output directory. It never edits the user's
checkout. Disk space is needed for Cargo artifacts and temporary copies.

## What is executed

* Read only deduplication task headers under the integration-test directories.
  Of 34 tasks, s076 requires MLX and s007 has no shareable body in this
  grammar. The two strategies attempt 32 and 29 tasks respectively.
* Parse top-level functions with Tree-sitter. The include strategy extracts
  byte-identical definitions into a shared file and includes it in place.
  The module strategy combines path-based module declarations, access to
  the parent scope and a local import or public re-export. It can share a
  body across different visibilities. Distinct definitions stay separate.
  The verifier reconstructs each edit from the original bytes and rejects
  unaccounted changes, single-use extractions and omitted duplicates.
* Run an unedited baseline first. Each strategy gets a fresh copy of the
  pinned source. All proposed edits within a crate run together. The test
  process sees read-only source, toolchain, system binaries and Cargo registry,
  a separate network namespace with loopback, a temporary home and a writable
  build cache shared across trials. The environment is cleared. This assumes
  trusted pinned build scripts and tests. It is unsuitable for arbitrary
  hostile programs. The initial run used git archive for six crates. The
  freeze baseline required Git metadata, so it and the reproduction runner
  use a standalone shallow clone. The freeze crate skips a historical ledger
  check in shallow clones. Two endpoint tests are ignored by the model suite.
* Require the same passing test names per binary, including expected panics.
  Reconcile names with Cargo totals. Record warning output. Inject a distinct
  panic at the entry to each extracted helper and rerun with no fail-fast.
  Count only runtime panic messages at the intended file, excluding compiler
  source excerpts. Mutations run together. An earlier panic may hide another,
  so absence of a marker is inconclusive.
* To earn credit, the entire candidate must pass without compiler warnings
  and every extracted body for that task must produce a marker. The gate
  is intentionally conservative. These checks give evidence of execution,
  far short of proving semantic equivalence or production readiness.

## How replay changes future choices

[The outcome record](outcomes.json) includes patch digests, attempted task
IDs, observed markers, warnings and per-crate comparisons. Consolidation
rechecks patch digests and recomputes test results from the logs. It gives
each source crate one vote. For each strategy, the vote is the fraction of
the union of attempted tasks in that crate that earned credit. Add one
success and one failure to smooth the average. A tie abstains.

Each fold holds out a whole crate. Before examining its outcomes, rank the
two strategies using the other crates. Remove each contributing crate in
turn and flag a winner that changes. Duplicating an outcome or submitting
only one strategy is rejected. These are offline estimates. A future edit
must still pass the verifier and its own tests.

The follow-up on om-harness-model used compiler diagnostics to remove only
an unused generated parent import. It reran both the ordinary and mutation
tests. This repair was chosen after seeing the diagnostic and is excluded
from the paired comparison. It is an example of revising a trajectory when
the audit finds a concrete problem.

## Results

Each strategy preserved all 719 baseline passes across seven crates. These
are the same tests repeated on different edits. Passing them does not imply
that every extracted function was reached.

| Crate | Baseline passes | Module tasks credited | Include tasks credited |
| --- | ---: | ---: | ---: |
| om-discover | 21 | 1 | 1 |
| om-drive | 22 | 6 | 0 |
| om-freeze | 103 | 1 | 0 |
| om-harness | 362 | 3 | 2 |
| om-harness-model | 107 | 0 | 0 |
| om-intel | 50 | 2 | 0 |
| om-server | 54 | 0 | 2 |
| Total | 719 | 13 | 5 |

The module arm triggered 22 of 37 distinct panic markers. Include triggered
20 of 34. In particular, unused imports and doc comments can survive a
successful test run. Repairing the unused import in the model suite kept
all 107 passes, eliminated compiler warnings and qualified three tasks
(s029, s071, s089). Six of sixteen generated bodies in that suite emitted
their markers. The rest remain unconfirmed.

Every leave-one-crate-out ranking preferred module, even after dropping
one more contributor. Its realized yield was higher on four crates, equal
on two and lower on om-server. This ranking therefore did no better than
always selecting module. It is a prior for which approach to test first,
not permission to apply an edit automatically. No generated refactor was
merged into the active source tree.
