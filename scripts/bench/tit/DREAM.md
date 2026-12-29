# Recombination and confidence audits

This is an offline experiment. A prediction consists of three tool names. It
cannot invoke tools, propose their arguments, or update a live agent. The Rust
routing study below is separate. No trajectory score enters the neural model.

## Reproduce both experiments

Use Python 3.12 with the dependencies in requirements.txt. From this directory,
choose a fresh output path. These measurements used CPU PyTorch 2.8.0 on the
source tree at 137746d plus this change. No downloads are needed after setup.

```bash
set -eu
out=$(mktemp -d)/run
python3 -m unittest discover -v
python3 marginal.py "$out"
for seed in 17 29 41 53 67; do
  python3 marginal.py "$out" --seed "$seed"
done
python3 audit.py "$out"
python3 dream.py "$out"
python3 report.py "$out"
```

For trajectory work alone, run dream.py with an output directory. The JSON
records each speculative path, its source sessions at every step, any replay
witnesses, and the crate removals and counterexamples for high-confidence
recalls. The CSV contains each held-out decision. No commands from the archive
are executed. The two checked-in summary CSVs contain the aggregate results.

## What can be trusted after sleep?

The first 48 corpus-c3 sessions supply memory. The next 24 challenge it.
The final 24 score frozen policies. These are session IDs, not a claim
about chronology. This exploratory reuse of historical data is separate
from the original corpus protocols. Windows overlap within sessions.
The same crate can occur in different splits.

State is task family plus the last four exact tool names. Each session has one
vote per state, divided among its observed continuations. Confidence is the
winning share of votes. A single source can score 100%. APPLIED.txt supplies
a deliberately weak quality proxy. Clean application gets 1, manual merge
0.75, drift 0.5 and failed checks 0. These weights are assumptions. Both
check failures occur after the initial bank. The final session outcomes are
never used in recall. The corpus cannot establish a reliable quality classifier
or behavioral correctness from these labels.

The dream pass follows a beam of up to 32 three-step paths through matching
states. Each transition requires an actual witness. A proposal must be absent
from direct recall and have no single session witnessing all its edges.
Its search score is a product of transition shares. Simulation earns zero
votes. Only a distinct replay session can supply evidence. Replay uses
recorded trajectories, without executing arbitrary archived shell commands.

For every winner with at least 75% of the votes, remove each source crate
in turn and look for contrary continuations in the challenge set. The
challenge policy adds evidence once for vulnerable states. Dream also
admits independently witnessed proposals elsewhere. Robust abstains on
any loss of support, flipped winner or contrary evidence, and below 75%.

* 52 of 60 confident states lost all support under one crate removal.
  None switched winners. Ten had counterexamples, possibly overlapping.
* Confidence alone got 23 of 53 attempted predictions right. The veto got
  15 of 17 right, covering only 17 of 710 windows. All 15 hits were shell
  triples. Treating this as reliable agent competence would be a mistake.
* Of 271 novel proposals, eight had replay witnesses. The search contained
  the true target in 17 final windows. Its highest-scoring alternative hit
  five. No confirmed proposal became a top prediction.
* Dream got 305 of 710 exact matches. Observing all 72 prior sessions
  directly got 314. Always predicting three shell calls got 362.
  Excluding those 362 targets, dream got 29 of 348 and direct pooling got 28.

The following exploratory slot policies were designed after examining
top-one results. They need fresh data. Each list holds at most three paths.
The CSV columns search3, backoff3 and spare3 describe hypothetical alternatives
to the corresponding row's top3 list. They do not change its trusted winner.

| Starting from dream | All 710 | Excluding shell triples, 348 |
| --- | ---: | ---: |
| Observed top three | 484 | 142 |
| Reserve slot three for a proposal when available | 458 | 115 |
| Use a proposal only in an empty slot | 487 | 144 |
| Fill slot three from a two-tool suffix | 496 | 139 |

Keep speculative paths separate from trusted recall. The next useful test
would replay candidate plans in an isolated, resettable task with independent
checks of the final repository state. Recalling tool names cannot measure
that outcome.

## Marginal value of depth

The original gate already regresses shallow minus deep cross-entropy.
marginal.py uses the same paired forward pass to train independent nonlinear
heads on detached features from the last token after block one, the four highest shallow log
probabilities and entropy. Value predicts realized gain. Rank weights each
pairwise preference by the cost of reversing it. Distill learns the expected
gain under the deep predictive distribution. Shuffle permutes gain labels
within each minibatch for a ranking control. The auxiliary heads do not
change the backbone optimizer, gradients or random stream. A separate
seed-17 retraining with the original fit function matched every backbone tensor.

The tokenizer and backbone see 40 files. Eight separate files fit the ridge
baseline and score percentiles. The pilot uses 24 other files from eight
held-out crates. After selecting value on the pilot, the unchanged checkpoints
were scored on 25 files from five additional crates outside all three groups.
Replication uses the first five eligible sorted files per crate, centered
4 KiB samples, and 256 predictions per file. Pilot files have 128 predictions.
The generated data.json SHA-256 was
`500815e013b746b649d42cb7a59edc2a46b4c226f8eafa4d2c8941858ccf22a8`.
Replication reads the checkout directly, so use the same source snapshot.

All learned scores share a scheduler. It knows the fixed window length,
compares each score's calibration percentile with remaining demand, enforces
the integer prefix cap, and fills the exact quota by the deadline. It never
sees future scores. This changes the original open-ended scheduling assumption.
Eager spends immediately, periodic distributes calls evenly, and the
label-aware oracle is an offline bound. Paired audit scoring executes both
exits. A separate physically sparse replay checks the value policy on the
first file of each phase and seed at 60%. Tests count block invocations.

At a 60% deep-call budget, replication used 2.793 blocks per token, 30.18%
below full depth. Value scored 4.17946 nats/token, ridge 4.18198, the original
gate 4.18544, periodic 4.19331 and full depth 4.15013. Lower is better.
Value beat the gate on loss for all five seeds and all five crate averages.
It beat ridge on only three of five crate averages. Accuracy was 14.11%
versus 14.14% for the original gate. The five seeds reuse the same files.
These are descriptive comparisons. Counts exclude heads, training, calibration
and offline replay costs. They do not demonstrate runtime or energy savings.
