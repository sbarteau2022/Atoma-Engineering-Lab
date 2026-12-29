# Atoma TIT on a cloud CPU

This follow-up to the tool-class pilot predicts byte-pair tokens from
Atoma Rust source. The bundle includes encoded samples, tokenizer merges,
trained state dictionaries, the nine policy measurements for each seed,
and an offline comparison with a label-aware routing oracle. No external
services or paid jobs are started by the experiment.

## Quick start

In an isolated Python 3.12 environment with PyTorch installed, open the
bundle directory and run the following. Fresh runs require new output
directories. The reference used Linux x86-64 and PyTorch 2.16.0+cpu.

```bash
python3 -m unittest discover -v
python3 cloud_report.py seed17 seed29 seed41
python3 regret.py seed17 seed29 seed41
python3 cloud.py repeat17 --data seed17/rust.json --replay seed17
```

Replay compares all non-timing per-file aggregates exactly. A different
CPU or PyTorch build may change the floating-point results. Rerun training
with the local runtime if needed. To train a new model from scratch use

```bash
python3 cloud.py seed77 --data seed17/rust.json --seed 77 --passes 3
```

For a repository checkout, apply the included Git patch on base 63cf4f1,
then run the following from scripts/bench/tit. The first command collects
samples from the local source tree. Source changes may change that split.

```bash
python3 cloud.py seed17
python3 cloud.py seed29 --seed 29 --data seed17/rust.json
python3 cloud.py seed41 --seed 41 --data seed17/rust.json
```

## Protocol

A fixed random draw (90) selects 48 training files and two evaluation
files each from om-code, om-harness, om-reuse and om-sched. No training
file comes from those four crates. Files must be at least 4 KiB. A
4 KiB byte window is sampled per file. Learn 128 merges on the first
768 bytes of each training window only, starting with 256 byte IDs.
The model sees 256 next-token examples per training file and 128 per
evaluation file. Every target is followed by its true observation.
The task includes whitespace, punctuation, strings and comments. Crate
separation does not remove all common boilerplate.

Use three epochs and the same 12-token window, network, block budget
and policies described in README.md. Memory resets at evaluation and
between held-out crates. Only the shortest memory resets between the
two files of one held-out crate. Active memory and credit are transient.
Training treats the 48 files as a single stream of sessions with short
memory reset per file. The 384-class head is trained from scratch. No
tool-prediction checkpoints or text model weights are imported.

For each seed the benchmark warms each policy, then times its evaluation
on one PyTorch CPU thread. The arm order is shuffled. Each CPU cost uses
process time including memory reads, updates, probe inference and the
Python loop, excluding training, the warmup and the preliminary B quota
calculation. The summary uses the first pass of each seed. The periodic
control has advance knowledge of B's final depth quota per file and file
length. Additional passes check repeatability. CPU time can vary with
processor load. There is no physical energy reading.

The regret analysis applies only to B, which has no external memory.
It evaluates both exits for each recorded prefix after the experiment.
Given B's deep-call count per file, choose the best possible positions
for deep inference under the same cumulative cap. At each step, keep
the largest loss reductions that fit the current prefix limit, removing
the minimum whenever that limit is exceeded. This is exact for nested
prefix constraints and equal-cost extra passes. The unit tests include
comparison to exhaustive enumeration. Gains are measured in nats.
The oracle uses the target and is an optimistic ceiling, never a usable
routing rule. Its extra work is outside reported deployment costs.

This does not evaluate compilability, correctness of generated patches,
energy savings or alignment. It changes no live inference or agent path.

## First Rust pilot

Three training seeds (17, 29, 41), the same eight evaluation files and
1,024 unique prediction positions. Each network has 168,673 parameters
including modules unused in some arms. The table reports seed means.

| Policy | Accuracy | Nats per token | Blocks per token |
|---|---:|---:|---:|
| A, full depth | 14.00% | 4.1544 | 4.000 |
| B, learned depth | 13.18% | 4.1801 | 2.781 |
| Periodic, same quota as B | 13.77% | 4.1856 | 2.781 |
| One block | 12.21% | 4.2342 | 1.000 |
| C, nested RoPE | 13.35% | 4.1686 | 2.781 |
| C with credit | 13.44% | 4.1708 | 2.786 |
| D_phase, nested TPPE | 13.93% | 4.1744 | 2.781 |
| Sham audit | 13.80% | 4.1787 | 2.786 |
| D, TPPE with credit | 13.80% | 4.1787 | 2.786 |
| Training bigram | 14.65% | — | — |

The most frequent training successor for the last token, with a unigram
fallback, won on accuracy. Among the transformers A had lowest loss.
D and sham had identical aggregate accuracy. D averaged only 16.7 probes
per 1,024 predictions. This provides little evidence about persistent
memory on longer tasks.

B used 608 deep calls per seed. Relative to always stopping after one
block, B gained 0.0541 nats per token and periodic gained 0.0486. The
label-aware best allocation gained 0.2328 at that same quota. The learned
router captured 23.3% of this hindsight gain. The remainder includes
unpredictable outcomes. This does not show an online policy can recover
the gap. Extra depth reduced loss on 56.7% of all positions.

Keep this offline. A follow-up should test routing signals against an
equal-budget schedule on new repositories before changing production.
