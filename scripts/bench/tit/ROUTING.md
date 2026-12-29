# Predicting the benefit of deeper inference

Run from scripts/bench/tit in an Atoma checkout with Python 3.12 and
PyTorch installed. This is an offline experiment. No production model,
scheduler, or policy changes when the command runs.

```bash
python3 -m unittest discover -v
python3 router.py /tmp/tit-route17
python3 router.py /tmp/tit-route29 --seed 29 --data /tmp/tit-route17/rust.json
python3 router.py /tmp/tit-route41 --seed 41 --data /tmp/tit-route17/rust.json
```

Use fresh output directories. Each contains the tokenized split, the trained
base state dictionary, and router.json with coefficients, per-file depth
choices, and summary metrics. The output is a local run artifact.

Use the same Rust sample as CLOUD.md. Train the RoPE backbone on 40 of
the original 48 training files. Reserve the other eight for calibration.
On each calibration prefix, run both exits and fit a ridge regression
to shallow loss minus deep loss. Features are the original gate, shallow
entropy, top log probability and top-two logit margin. No deep logits or
targets are available to the router at inference. A positive predicted
gain above the price permits a deep call only within the prefix budget.

Compare each policy to periodic placement with its own exact per-file
quota. This offline comparator knows sequence length and realized quota.
The router has neither. Compare lower loss and higher accuracy at equal
block counts. Calibration work, feature computation, CPU time and energy
are outside these counts. The Rust test files have already been used in
the earlier pilot. These exploratory measurements cannot establish
generalization or deployment readiness.
