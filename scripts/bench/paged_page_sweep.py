"""Reads one paged_page_sweep sitting (PR-PAGED-3, R1 family). Prints; decides only what the
block's knee and Pass lines say, nothing else.

Provenance: written in this repository for the PR-PAGED-3 R1 page-size sweep, 2026-12-17.
Consumer: scripts/bench/paged_page_sweep.sh, whose summary.txt is this output.

Per (ctx, arm): medians over 30 rounds of wall and GPU time; ratio of medians over B (wall) and
over C (GPU), each with a paired bootstrap interval over rounds (10,000 resamples, seed
20261217, percentile, 97.5 percent: the R1 family's share of the block's split).
Knee: the smallest P whose upper bound over C is <= 1.02 at 8,192 and 32,768 in both layouts.
Pass (R1): an upper bound over B <= 1.10 at 8,192 and 32,768 in both layouts, for one P.

Usage: paged_page_sweep.py <raw_samples.csv>
"""
import csv
import random
import statistics
import sys
from collections import defaultdict

PS = [16, 32, 64, 128, 256, 512, 1024]
LAYOUTS = ("adj", "scat")
ARMS = [f"R1_{p}_{k}" for p in PS for k in LAYOUTS] + ["C", "B"]
ROUNDS = list(range(30))
LO, HI = 124, 9874  # 97.5 percent of 10,000, percentile method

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


up_c, up_b = {}, {}
for ctx in CTXS:
    print("ctx=%d  medians of 30 rounds, us: B wall %.1f gpu %.1f; C wall %.1f gpu %.1f" % (
        ctx, med(ctx, "B", 0), med(ctx, "B", 1), med(ctx, "C", 0), med(ctx, "C", 1)))
    print("  %-14s %8s %8s %8s %19s %8s %19s" % ("arm", "wall", "gpu", "wall/B", "97.5% over B", "gpu/C", "97.5% over C"))
    for a in ARMS[:-1]:
        lb, ub = interval(ctx, a, "B", 0)
        lc, uc = interval(ctx, a, "C", 1)
        up_b[ctx, a], up_c[ctx, a] = ub, uc
        print("  %-14s %8.1f %8.1f %8.3f   %7.3f to %7.3f %8.3f   %7.3f to %7.3f" % (
            a, med(ctx, a, 0), med(ctx, a, 1), med(ctx, a, 0) / med(ctx, "B", 0), lb, ub,
            med(ctx, a, 1) / med(ctx, "C", 1), lc, uc))

cells = [(c, k) for c in (8192, 32768) for k in LAYOUTS]
if not all(c in CTXS for c, _ in cells):
    raise SystemExit("refused: the sitting lacks 8,192 or 32,768")
knee = next((p for p in PS if all(up_c[c, f"R1_{p}_{k}"] <= 1.02 for c, k in cells)), None)
print("knee (smallest P, upper bound over C <= 1.02 at 8,192 and 32,768, both layouts): %s" % (knee or "none"))
passing = [p for p in PS if all(up_b[c, f"R1_{p}_{k}"] <= 1.10 for c, k in cells)]
print("Pass line, R1 (upper bound over B <= 1.10 at 8,192 and 32,768, both layouts): %s" % (
    ", ".join("R1(%d)" % p for p in passing) if passing else "no P passes"))
if passing:
    best = min(passing, key=lambda p: med(32768, f"R1_{p}_scat", 0) / med(32768, "B", 0))
    print("  lowest median ratio over B at 32,768 scattered among those: R1(%d)" % best)
