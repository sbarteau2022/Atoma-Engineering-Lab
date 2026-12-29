# TIT adaptive depth and nested memory pilot

A CPU experiment for Atoma. Each event predicts the next recorded tool
class. The network gets the preceding 12 tool IDs with left padding. It
never sees tool arguments, results, prompt text or the target before exit.
A single pass trains three small backbones from scratch. Six additional
policies reuse those checkpoints. No served model or scheduler is changed.

## Run locally

Use Python 3.12 and PyTorch. The recorded environment used PyTorch
2.16.0+cpu on Linux. Other builds, including Apple Silicon, may produce
small floating-point differences. From this directory run

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
bash check.sh
```

In the standalone bundle this runs the unit suite, replays all nine arms
for seed 17 and summarizes all three original seeds. In the repository
this extracts tools.json if absent and trains a development run. Extraction
reads only the two local corpus archives. It never executes their contents.
Use the standalone bundle without applying the patch, or use the patch in
a clean Atoma checkout based on 63cf4f1 with git am. The bundle includes
the data needed to rerun even without the repository.

For a fresh development run, use a new output directory each time.

```bash
python3 run.py tools.json development-new --seed 17
python3 replay.py tools.json development-new --passes 3
python3 controls.py tools.json
```

To reproduce the evaluation use the following commands. These sessions
have already been inspected for this pilot. Use new sessions for confirmation.

```bash
for seed in 17 29 41; do
  python3 run.py tools.json "test-new-$seed" --seed "$seed" --test
done
python3 summarize.py test-new-*/report.json
python3 controls.py tools.json --test
```

Replay loads weights on CPU with weights_only=True, checks the dataset
digest and compares every non-timing session aggregate exactly against
the original report. Different hardware or PyTorch versions may require
a fresh local training run. Exact aggregate agreement does not prove all
logits or trajectories were identical.

## Data and scope

For c2 and c3 separately, s001–064 train, s065–080 develop, s081–096
evaluate. These are session-ID splits, not a claim of wall-clock order.
The two corpora are pooled in training. Training uses 3,204 transitions,
development 762, and evaluation 698. One session is a sequence of
assistant call IDs deduplicated across request histories in first-observed
order. A final tool call absent from subsequent requests is unobservable.
The fixed classes are file_read, seam_walk, yield_turn, shell, symbol_read,
and other. Predictions are teacher-forced. Outcomes are recorded behavior,
not evidence that using the predicted tool would solve the task.

## Computation policy

Four pre-normalized attention blocks, four heads, width 48, six epochs
of AdamW on the same batches per seed. Both exits share a readout. A
detached linear router estimates the reduction in next-tool log loss
from taking the remaining three blocks. It is trained on paired losses
from both exits. All arms execute the first block. At inference the tail
runs only if estimated gain exceeds --price (0.01 nats by default) and
the budget permits it. The fixed controls bypass that decision.

After event i the adaptive policy may have spent at most
i + floor(3 × i × fraction) block calls, including counterfactuals.
The default fraction is 0.6. The limit is enforced by the runner outside
the network and resets each session. This is a block allowance. It does
not bound memory traffic, CPU time, temperature or joules. All blocks
process a complete 12-token window. Training always computes both exits.

| Arm | Description |
|---|---|
| A | RoPE, no memory, full depth |
| B | Same weights as A, learned exit |
| shallow | Same weights as A, always one block |
| periodic | Same weights, B's deep-pass count spread evenly within each session |
| C | RoPE, three memory tiers, learned exit |
| C_credit | Same as C plus paid counterfactual updates |
| D_phase | TPPE, three memory tiers, learned exit |
| sham | D_phase with paid probes, feedback discarded |
| D | D_phase with paid probes and credit updates |

Periodic knows B's final quota and session length. It is an offline
comparison only. A shares B's auxiliary training losses. It is not an
independently optimized dense baseline. TPPE uses the zero-drive recurrence
and radial gain from scripts/verify/tppe_swap.py with window-local positions.
It changes positional rotation, not the regulator's clock.

## Memory and intervention

Each tier tracks a decaying histogram of observed next tools under a
one-, two- or three-tool suffix. Their base half-lives are 6, 64 and 1,024
events. The shortest tier clears on session changes. The others survive
within the current corpus and split. All tiers start empty at evaluation.
Each holds at most 16 keys and evicts the lowest surviving mass on overflow.
The middle tier weights unexpected transitions by clipped surprise. A
trained projection adds the three readouts to the last input embedding.

Every fourth event, subject to budget and an occupied rotating tier, D
and C_credit run another prediction at the same depth with that readout
zeroed. The difference in observed log loss updates a bounded moving
average for the active key. Positive credit lengthens retention and
amplifies read strength. No update changes the current prediction. Sham
pays for probes but drops their credit. Subsequent decisions can diverge.
These are local interventions on one readout, not full future branches,
causal proof of task usefulness or online backbone training. The trainable
projection learns with base decay. The credit rule itself is hand specified.

## Interpretation

Compare D with sham to isolate feedback, D_phase with C for position,
C with B for memory, and B with periodic and shallow for routing. Report
loss as well as accuracy, matched work and both corpora. The check script
counts actual block calls using forward hooks in tests. Device energy is
deliberately null. End-to-end time includes the Python memory controller
and probe work, excludes training and warmup, and is noisy on shared CPUs.
Do not equate fewer blocks with lower energy, verified agent success, safety
or alignment. Preserve the independent task verifier for any live trial.

## First pilot results

Three seeds (17, 29, 41) on the same 698 transitions over 32 evaluation
sessions. Means across seeds, with all probe blocks charged. Lower log loss
is better. These are exploratory measurements. Repeated seeds do not
triple the size of the test set.

| Arm | Accuracy | Nats | Blocks per prediction |
|---|---:|---:|---:|
| A | 71.49% | 0.72618 | 4.000 |
| B | 71.63% | 0.73125 | 2.246 |
| shallow | 71.97% | 0.73210 | 1.000 |
| periodic | 71.54% | 0.72817 | 2.246 |
| C | 71.92% | 0.71345 | 2.291 |
| C_credit | 71.92% | 0.71284 | 2.485 |
| D_phase | 72.78% | 0.71375 | 2.304 |
| sham | 72.73% | 0.71419 | 2.473 |
| D | 72.73% | 0.71412 | 2.476 |

The per-corpus first-order baseline got 504 of 698 right (72.21%).
D_phase gained 5.84 percentage points over A on read-only tasks and lost
0.46 points on refactoring. The full D arm tied sham on accuracy for each
seed. We have no clear evidence that learning from removals pays here.
The one-block control is competitive and the learned router did not beat
periodic on loss. No promotion to the served path. The next test should
use new sessions and verified tool outcomes where a choice can change
future observations. The first training timings overlap other workloads
and must not be used for speed claims.

See [dream replay and marginal routing](DREAM.md) for the offline confidence audit, replication and results.

See [executable replay](REPLAY.md) for pinned Rust refactor trials and [tiled recall](../../../evidence/mem/well-probe/README.md) for the geometric index and held-out prefix benchmark.

## Does dreaming improve repair?

The [crate-disjoint repair study](repair_study/README.md) compares eight
policies on 100 demonstrations and 100 held-out Rust predicates, including
a source removal audit and a learning-only promotion decision.

The [two-edit shadow experiment](shadow/README.md) keeps awake recall
fixed, compares two uses of the same extra budget and uses P-10 to sample
counterexamples. Its exhaustive audit led to four Rust regression checks.
