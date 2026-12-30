# When recombination displaces a correct repair

**Keep geometric retrieval and leave dream proposals in shadow evaluation.**
In this experiment geometry matched replay with 56.14% fewer online candidate
distance checks. Dreaming displaced five correct repairs and rescued none.
The paired difference was −5 percentage points with an approximate 95%
whole-crate bootstrap interval of −8.7 to −1.2 points (5,000 draws, 17
evaluation crates). The interval reflects this sample and this fixed bank.

## Frozen comparison

The [protocol](PLAN.md) and scorer were committed at bdffa17 before scoring.
We took one predicate per real Rust file, with 100 solved demonstrations from
18 crates and 100 synthetic repairs from 17 other crates at 5f69188. Each
repair restores two to four comparison operators. All policies see the same
logical skeleton, numeric cue and three diagonal probes. They enumerate
compatible plans and submit up to three guesses without feedback. The
100 targets produced only 48 distinct public prompts. Repetition matters
when interpreting differences between policies.

| Policy | Solved / 100 | First try | Attempts | Distance checks | State bytes | Unseen plans solved | New joins |
|---|---:|---:|---:|---:|---:|---:|---:|
| No memory | 71 | 60 | 172 | 0 | 0 | 6 | 0 |
| Euclidean replay | 74 | 60 | 173 | 10,000 | 14,582 | 2 | 0 |
| Geometry | 74 | 60 | 173 | 4,386 | 14,582 | 2 | 0 |
| Geometry + dream | 69 | 60 | 175 | 4,386 | 16,164 | 2 | 0 |
| Splicing alone with geometry | 69 | 59 | 176 | 4,386 | 14,582 | 2 | 0 |
| Trust alone with geometry | 73 | 59 | 172 | 4,386 | 16,164 | 2 | 0 |
| Euclidean + dream | 71 | 63 | 170 | 10,000 | 16,164 | 5 | 3 |
| Shuffled plans + geometric splicing | 73 | 58 | 178 | 4,386 | 14,582 | 6 | 6 |

Geometry gained nine cases and lost six against no memory. Its interval
against no memory spans zero (−3.9 to +10.5 points). On the 23 cases with
answers absent from the bank, even the cold prior beat geometric recall.
Three successful geometric dream splices already existed elsewhere in
memory. The shuffled control preserves length and frequency and uses
uniform trust. Its six genuinely new joins show why novelty alone makes
a poor promotion criterion.

Attempts count guesses through first success or exhaustion. The verifier
checks all proposed plans in a batch. State measures serialized examples
and weights. Distance counts exclude index construction, traversal,
enumeration, scoring, verification and offline work. No latency, resident
memory or energy saving is established. Offline replay took 100 lookups,
3,860 candidate checks and 1,000 individual neighbor deletions. Keeping
the neighbor helped in 21 deletions and hurt in 23. Five learning cases
were reconstructed by a splice absent from the local neighbors.

## Failure audit and exploratory follow-up

The splice-only arm lost the same five tasks. Trust alone retained all five.
Tasks 20, 93 and 96 needed the same pair `(>, ==)`. The fragment bonus
raised an existing whole plan into the shortlist and displaced the answer.
For task 80 in om-regulator, a new local splice `(==, <=)` displaced
`(>=, <=)`. On task 99, two local splices crowded out `(<=, <=)`.
A provenance check limited to newly joined plans would miss the first
three failures. Audit every change to the shortlist.

With trust fixed, we removed each source crate in turn and retrieved ten
neighbors again. Geometry solved 72–75 and dream solved 67–71. Reordering
the same bank with 32 seeds changed 14–27 dream shortlists per run.
Geometry solved 74–76 and dream solved 68–73. Dream lost the paired
comparison in all 50 variations. These are correlated sensitivity checks
on the original tasks. Removal tests retrieval dependence only, since
the retained weights still reflect the full learning set.

The [exploratory promotion check](../repair_gate.py) reads only frozen
demonstrations, discards global weights and relearns trust inside each
outer training fold. Promotion requires positive net wins after dropping
the largest positive crate contribution. It rejected dream with six wins,
eight losses and 86 ties. We designed this rule after seeing the main
result. It needs a fresh prospective test. No production routing changed.

Next, give dream a separate verification budget and record which baseline
candidate each proposal would displace. Require independent evidence of
an improvement before spending a live slot. Test on new multi-step
repairs with executable regression tests and measure total verification cost.

## Verification and reproduction

The pinned workspace passed Cargo checks across all targets. Each accepted
repair restored the original file byte for byte. The verifier compiled
abstract predicates in offline Rust and compared every independent
trichotomy assignment with Python. The primary evaluation covered 136
distinct pattern and plan pairs. This tests synthetic restoration on real
source. It does not build every mutant, reproduce application semantics,
or measure autonomous learning on open-ended coding tasks.

Use a full clone with the pinned history, Python 3.12, Linux with bubblewrap
and user namespaces, rustup and the Cargo registry cache. From the repo root run

```bash
python3 -m pip install tree-sitter==0.25.2 tree-sitter-rust==0.24.0
cargo check --workspace --all-targets --locked --jobs 2
cargo build --locked -p om-reuse
cd scripts/bench/tit
out=$(mktemp -d)/study
python3 repair_study.py "$out"
python3 repair_stress.py "$out"
python3 repair_gate.py "$out/frozen.json" > "$out/gate.json"
python3 -m unittest test_repair_study
for f in summary.json results.csv sensitivity.csv gate.json
do
  diff -u "repair_study/$f" "$out/$f"
done
```

[Summary and digests](summary.json) · [Per-task scores](results.csv) ·
[Perturbations](sensitivity.csv) · [Promotion folds](gate.json)
