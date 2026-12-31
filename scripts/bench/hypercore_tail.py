"""Attribute the recorded M1 step intervals, preserving each p99 step's own components.

From repo root, with the Rust workspace built:
cargo run --offline --locked -p om-drive --example hypercore_trace -- evidence/times/step-ledger/m1-*/*bit/runs/r*/streams-{4,8} > /tmp/steps.csv
python3 -IB scripts/bench/hypercore_tail.py /tmp/steps.csv
Provenance: written in this repository for HyperCore, 2026-12-31.
"""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean
import sys


def load(source):
    groups = defaultdict(list)
    for row in csv.DictReader(source):
        machine, model, _, repetition, stream = Path(row.pop("run")).parts[-5:]
        width = int(stream.removeprefix("streams-"))
        sample = {k: int(v) for k, v in row.items()}
        if sample["streams"] != width:
            continue
        key = machine, model, repetition, width
        if groups[key] and sample["plan"] <= groups[key][-1]["plan"]:
            raise ValueError(f"duplicate or unordered plan in {key}")
        groups[key].append(sample)
    expected = {(m, b, r, w) for m in ("m1-hosted", "m1-local")
                for b in ("4bit", "8bit") for r in ("r1", "r2", "r3") for w in (4, 8)}
    if groups.keys() != expected or any(len(g) != 157 for g in groups.values()):
        raise ValueError("expected all 24 full-width cells of PR-STEP-LEDGER-M1")
    return groups


def summary(groups, out):
    fields = ("gap", "planned", "submit", "wait", "record", "prev_apply", "prev_journal", "other")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["machine", "model", "run", "width", "steps", "p99_plan",
                     *("p99_step_" + k + "_ms" for k in fields),
                     *("mean_" + k + "_ms" for k in fields),
                     "mean_ms_per_token", "ms_per_token_skip_2", "ms_per_token_skip_16"])
    for (machine, model, run, width), samples in sorted(groups.items()):
        # om-report uses the lower order statistic. Keep arrival order
        # for the boundary sensitivity checks, independent of gap size.
        ordered = sorted(samples, key=lambda s: s["gap"])
        tail = ordered[(len(samples) - 1) * 99 // 100]
        writer.writerow([machine, model, run, width, len(samples), tail["plan"],
                         *(tail[k] / 1e6 for k in fields),
                         *(mean(x[k] for x in samples) / 1e6 for k in fields),
                         *(mean(x["gap"] for x in samples[skip:]) / width / 1e6 for skip in (0, 2, 16))])


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        summary(load(f), sys.stdout)
