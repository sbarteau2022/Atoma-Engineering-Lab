"""Reads one paged_gap sitting (packet J-3). Diagnostic only: prints, decides nothing.

Provenance: written in this repository for packet J-3, 2026-12-17, from scripts/bench/paged_r2.py
(unchanged). Consumer: scripts/bench/paged_gap.sh, whose summary.txt is this output.

Per (ctx, arm): medians over 30 rounds of wall and GPU time; ratio of medians over B (wall) and
over C (GPU), each with a paired bootstrap interval over rounds (10,000 resamples, seed
20261217, percentile, 97.5 percent), as in the PR-PAGED-3 readers.

Usage: paged_gap.py <raw_samples.csv>
"""
import csv
import random
import statistics
import sys
from collections import defaultdict

ARMS = ["R2_adj", "G1", "G2", "G3", "C", "B"]
ROUNDS = list(range(30))
LO, HI = 124, 9874

rows = defaultdict(dict)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        rows[int(r["ctx"]), r["arm"]][int(r["round"])] = (float(r["wall_us"]), float(r["gpu_us"]))
CTXS = sorted({c for c, _ in rows})
for ctx in CTXS:
    for a in ARMS:
        if sorted(rows[ctx, a]) != ROUNDS:
            raise SystemExit("refused: ctx=%d arm=%s does not have rounds 0..29" % (ctx, a))


def med(ctx, a, col):
    return statistics.median(rows[ctx, a][k][col] for k in ROUNDS)


def interval(ctx, a, b, col):
    rng = random.Random(20261217)
    x, y = rows[ctx, a], rows[ctx, b]
    out = []
    for _ in range(10000):
        s = [rng.choice(ROUNDS) for _ in ROUNDS]
        out.append(statistics.median(x[k][col] for k in s) / statistics.median(y[k][col] for k in s))
    out.sort()
    return out[LO], out[HI]


for ctx in CTXS:
    print("ctx=%d  medians of 30 rounds, us: B wall %.1f gpu %.1f; C wall %.1f gpu %.1f" % (
        ctx, med(ctx, "B", 0), med(ctx, "B", 1), med(ctx, "C", 0), med(ctx, "C", 1)))
    print("  %-8s %8s %8s %8s %19s %8s %19s" % ("arm", "wall", "gpu", "wall/B", "97.5% over B", "gpu/C", "97.5% over C"))
    for a in ARMS[:-1]:
        lb, ub = interval(ctx, a, "B", 0)
        lc, uc = interval(ctx, a, "C", 1)
        print("  %-8s %8.1f %8.1f %8.3f   %7.3f to %7.3f %8.3f   %7.3f to %7.3f" % (
            a, med(ctx, a, 0), med(ctx, a, 1), med(ctx, a, 0) / med(ctx, "B", 0), lb, ub,
            med(ctx, a, 1) / med(ctx, "C", 1), lc, uc))
