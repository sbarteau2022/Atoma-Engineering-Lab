"""Paired acceptance check for the HyperCore writer experiment.
Provenance: written in this repository for the autonomous writer handoff.
"""
import csv
import math
import statistics
import sys

METRICS = ("tokens_s", "handoff_ms", "gap_p99_ms", "ttft_p99_ms", "peak_bytes")
HEADER = ["bits", "width", "pair", "arm", *METRICS]


def check(source):
    reader = csv.DictReader(source)
    if reader.fieldnames != HEADER:
        raise ValueError(f"expected {HEADER}")
    data = {}
    for row in reader:
        key = tuple(row[k] for k in HEADER[:4])
        if key in data or None in row:
            raise ValueError(f"duplicate or malformed row {reader.line_num}")
        values = [float(row[k]) for k in METRICS]
        if not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"invalid measurement {reader.line_num}")
        data[key] = values
    expected = {(b, w, str(i), a) for b in ("4", "8") for w in ("4", "8")
                for i in range(1, 13) for a in ("base", "candidate")}
    if set(data) != expected:
        raise ValueError("expected exactly 12 matched pairs per precision and width")
    passed = True
    for b in ("4", "8"):
        for w in ("4", "8"):
            pairs = []
            for i in range(1, 13):
                base, candidate = (data[b, w, str(i), a] for a in ("base", "candidate"))
                pairs.append([y / x for x, y in zip(base, candidate)])
            ratios = list(map(statistics.median, zip(*pairs)))
            speed, handoff, gap, ttft, memory = ratios
            wins = sum(p[0] > 1 for p in pairs)
            ok = gap <= 1 and ttft <= 1 and memory <= 1.05
            if w == "8":
                ok &= speed >= 1.05 and handoff <= 0.80 and wins >= 10
            else:
                ok &= speed >= 0.98
            print(b, w, dict(zip(METRICS, ratios)), "wins", wins, "PASS" if ok else "FAIL")
            passed &= ok
    return passed


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        sys.exit(0 if check(f) else 1)
