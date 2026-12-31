"""Compare engine and delivery clocks at four and eight streams in PR-STEP-LEDGER-M1.

Run from any directory with python3 -IB scripts/bench/hypercore_width.py.
These are recorded runs, not online control decisions or hardware counters.
Provenance: written in this repository for HyperCore, 2026-12-31.
"""
import csv
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2] / "evidence/times/step-ledger"


def read(path):
    """Only compare full-width decode steps of the same arm and repetition."""
    rows = {}
    run = width = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("=="):
            match = re.fullmatch(r"== run (\d+), (\d+) streams", line)
            if not match:
                raise ValueError(f"{path}: unknown run header {line!r}")
            run, width = map(int, match.groups())
        if "|" not in line or not line.split()[0].isdigit():
            continue
        step, engine = (side.split() for side in line.split("|"))
        if width not in (4, 8) or int(step[0]) != width:
            continue
        key = (run, width)
        if key in rows or int(step[1]) <= 0:
            raise ValueError(f"{path}: duplicate or empty cell {key}")
        # Mean microseconds per completed token and p99 step gap in microseconds.
        values = (float(engine[1]) / width, float(step[2]) / width, float(step[4]))
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError(f"{path}: invalid clock at {key}")
        rows[key] = values
    expected = {(run, width) for run in (1, 2, 3) for width in (4, 8)}
    if rows.keys() != expected:
        raise ValueError(f"{path}: unexpected or missing cells {rows.keys() ^ expected}")
    return rows


def comparisons():
    for machine in ("m1-hosted", "m1-local"):
        for bits in ("4bit", "8bit"):
            rows = read(ROOT / machine / bits / "ledger.txt")
            for run in (1, 2, 3):
                four, eight = rows[run, 4], rows[run, 8]
                ratios = [b / a for a, b in zip(four, eight)]
                yield machine, bits, run, *ratios


if __name__ == "__main__":
    pairs = list(comparisons())
    writer = csv.writer(sys.stdout)
    writer.writerow(["machine", "weights", "run", "executor_per_token_8_over_4",
                     "step_gap_per_token_8_over_4", "p99_step_gap_8_over_4"])
    writer.writerows(pairs)
