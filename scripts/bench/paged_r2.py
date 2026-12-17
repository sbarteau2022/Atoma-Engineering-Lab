"""Reads one paged_r2 sitting (PR-PAGED-3, R2 family). Prints; decides only what the block's
Pass and Kill lines say for R2, nothing else.

Provenance: written in this repository for PR-PAGED-3 arm R2, 2026-12-17, from
scripts/bench/paged_page_sweep.py (unchanged). Consumer: scripts/bench/paged_r2.sh, whose
summary.txt is this output.

Per (ctx, arm): medians over 30 rounds of wall and GPU time; ratio of medians over B (wall) and
over C (GPU), each with a paired bootstrap interval over rounds (10,000 resamples, seed
20261217, percentile, 97.5 percent: the R2 family's share of the block's split).
Pass (R2): an upper bound over B <= 1.10 at 8,192 and 32,768 in both layouts.
Kill side (R2's half): a lower bound over B above 1.10 in any of those four cells. The block's
kill needs R1's half too; R-038 recorded no R1 pass, and this reader prints R2's half only.
A (the shipped kernel) is printed for reference and decides nothing.

Usage: paged_r2.py <raw_samples.csv>
"""
import csv
import random
import statistics
import sys
from collections import defaultdict

LAYOUTS = ("adj", "scat")
ARMS = ["A_adj", "A_scat", "R2_adj", "R2_scat", "C", "B"]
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


up_c, up_b, lo_b = {}, {}, {}
for ctx in CTXS:
    print("ctx=%d  medians of 30 rounds, us: B wall %.1f gpu %.1f; C wall %.1f gpu %.1f" % (
        ctx, med(ctx, "B", 0), med(ctx, "B", 1), med(ctx, "C", 0), med(ctx, "C", 1)))
    print("  %-14s %8s %8s %8s %19s %8s %19s" % ("arm", "wall", "gpu", "wall/B", "97.5% over B", "gpu/C", "97.5% over C"))
    for a in ARMS[:-1]:
        lb, ub = interval(ctx, a, "B", 0)
        lc, uc = interval(ctx, a, "C", 1)
        up_b[ctx, a], up_c[ctx, a], lo_b[ctx, a] = ub, uc, lb
        print("  %-14s %8.1f %8.1f %8.3f   %7.3f to %7.3f %8.3f   %7.3f to %7.3f" % (
            a, med(ctx, a, 0), med(ctx, a, 1), med(ctx, a, 0) / med(ctx, "B", 0), lb, ub,
            med(ctx, a, 1) / med(ctx, "C", 1), lc, uc))

cells = [(c, k) for c in (8192, 32768) for k in LAYOUTS]
if not all(c in CTXS for c, _ in cells):
    raise SystemExit("refused: the sitting lacks 8,192 or 32,768")
print("Pass line, R2 (upper bound over B <= 1.10 at 8,192 and 32,768, both layouts): %s" % (
    "R2 passes" if all(up_b[c, f"R2_{k}"] <= 1.10 for c, k in cells) else "R2 does not pass"))
print("Kill side, R2 (lower bound over B > 1.10 in any of those cells): %s" % (
    "yes" if any(lo_b[c, f"R2_{k}"] > 1.10 for c, k in cells) else "no"))
