# What the dream audit earned

**Keep the first three choices fixed. Spend additional live slots on ordinary
replay. Run counterexample search offline.** The promotion rule rejected
recombination on validation. The most useful discoveries were four holes in
the Rust tests. No serving policy changed.

## Prospective replay

[Protocol](PLAN.md) at 98555cb with execution amendments through f3381de.
The source is pinned to 5f69188. The policy sees three features of a
function with two hidden integer comparisons. They count zero literals,
member access in left operands, and whether both left operands are equal.
A vote ranks whole pairs. A speculative pair takes its first and second
operators from different memories. Distinct supporting crate pairs add
weight. The shared first three slots cannot be replaced. The gate requires
a net win after removing the strongest contributing validation crate.

| Split | Candidates | Unusable baseline | No trace | Failed qualification | Qualified | First three | Ordinary six | Dream six |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Learning | 18 | 0 | 5 | 3 | 10 | — | — | — |
| Validation | 11 | 1 | 2 | 1 | 7 | 3 | 6 | 3 |
| Held out | 24 | 9 | 9 | 2 | 4 | 3 | 3 | 3 |

The unmodified om-ple egress tests and an om-harness-model shell test
failed in isolation. om-sched exceeded 60 seconds. These exclusions and
traces may differ on another host. Each included library passed its full
baseline before and after instrumentation with matching names. Each
candidate ran the union of tests traced to either edit. A qualifying
reference had to pass, with each individual inversion causing failure.
Exact operator restoration was required. Five of 57 other validation
plans and three of 33 other held-out plans passed those tests too.

The validation losses occurred once each in om-coord, om-calc and om-drive.
Only om-torus and om-gate supplied qualifying evaluation tasks. Four
tasks cannot establish a general performance advantage. The ten-neighbor
Rust lookup returned the entire ten-item bank, so geometry had no selection
power here. No vote was unanimous. No correct novel splice was found.
The persisted 912-byte compact state contains the bank and the validation
decision. The 184 switched runs took about 69 seconds excluding compilation,
baseline runs and tracing. The data measure synthetic repairs within real
functions. The study leaves autonomous multi-step development untested.

## Counterexample search

We then ran the 36 possible pairs on every retained learning function
against its full instrumented library suite. These 360 runs took about
103 seconds. **All ten memories admitted alternatives.** Of 350 alternative
pairs, 36 passed. Some are equivalent, for example unsigned nonzero and
positive comparisons. A passing alternative alone cannot establish a bug.

Three new tests and an extended policy test rejected seven alternatives
when we replayed the 34 passing pairs from the two affected libraries.
All seven original pairs in those libraries still passed. The checks cover

* Normalizing a positive fraction below one in the fixed-point logarithm
* Zero information gain for zero variance with a nonempty draft
* Refusing a zero cap without changing governor state
* Refusing negative rho even if the policy also rejects zero

These were defects in deliberately mutated versions. We changed tests only.
The additions are isolated in commits 0101f07 and 884aa18.

## Does TIT find ambiguous memories sooner?

We reused [the repository's P-10 J1 sampler](../../../verify/tit_role.py)
over the measured alternatives, with 32 offsets per arm. The metric is
distinct memories for which a sampled alternative passed. The rates set
expected probe counts. Actual counts differ slightly and are recorded in
[sampling.json](sampling.json). This is an offline simulation.

| Sampling rate | Golden, original order | Hash, original order | Golden, all orders | Hash, all orders | Best mean over orders |
|---|---:|---:|---:|---:|---|
| 1/4 | 6.91 | 6.00 | 6.47 | 6.14 | Scrambled van der Corput 6.56 |
| 1/8 | 4.19 | 3.38 | 4.03 | 3.61 | Every eighth 4.12 |
| 1/16 | 2.31 | 1.94 | 2.14 | 2.10 | Every sixteenth 2.23 |

Golden led the original ordering at all rates. We then permuted the six
operator labels in both slots together in all 720 ways. Golden had the
strictly highest mean in 253, 207 and 107 orders respectively. The
ordering sensitivity argues against choosing it from the original run.
The permutations reuse the same observations. They provide no independent
replications. Sampling was exploratory and had no influence on promotion.

## Reproduction

Use Linux with bubblewrap, rustup, cached Cargo dependencies, a full Git
history and Python 3.12. From the repository root run

```bash
cargo build --locked -p om-reuse
cd scripts/bench/tit
python3 -m pip install -r requirements-replay.txt numpy==2.3.5
out=$(mktemp -d)/study
python3 shadow_replay.py "$out"
python3 shadow_memory.py "$out"
python3 shadow_report.py "$out"
python3 shadow_challenge.py "$out"
python3 shadow_order.py "$out"
python3 shadow_regression.py "$out"
python3 -m unittest test_shadow
```

[Promotion](decision.json) · [Evaluation](outcome.json) ·
[Run accounting](verification.json) · [Order sensitivity](order.json) ·
[Regression replay](regression.json)
