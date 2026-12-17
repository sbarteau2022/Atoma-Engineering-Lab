"""Reads one paged_w sitting (PR-PAGED-5, frozen 2026-12-17). Prints; decides only what the block's
Pass and Kill lines say.

Provenance: written in this repository for PR-PAGED-5 arm W, 2026-12-17, from
scripts/bench/paged_r2.py (unchanged). Consumer: scripts/bench/paged_w.sh, whose summary.txt is
this output.

Per (ctx, arm): medians over 30 rounds of wall and GPU time; ratio of medians over B (wall) and
over C (GPU), each with a paired bootstrap interval over rounds (10,000 resamples, seed
20261217, percentile, 95 percent: one family, one deciding arm).
Pass: W(64)'s upper bound over B <= 1.10 at 8,192 and 32,768 in both layouts.
Kill: W(64)'s lower bound over B above 1.10 in any of those four cells. Anything else is
inconclusive. W(16), A and W64_read_* (W's read without its write, F3) are printed for reference
and decide nothing. postcheck.csv beside the samples (F2) marks a context void if any arm differed
from B after its timed rounds; a void decision context makes the verdict void.

Usage: paged_w.py <raw_samples.csv>
"""
import csv
import random
import statistics
import sys
from collections import defaultdict

LAYOUTS = ("adj", "scat")
ARMS = ["A_adj", "A_scat", "W16_adj", "W16_scat", "W64_adj", "W64_read_adj", "W64_scat", "W64_read_scat", "C", "B"]
ROUNDS = list(range(30))
LO, HI = 249, 9749  # 95 percent of 10,000, percentile method

rows = defaultdict(dict)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        rows[int(r["ctx"]), r["arm"]][int(r["round"])] = (float(r["wall_us"]), float(r["gpu_us"]))
CTXS = sorted({c for c, _ in rows})
import os
VOID = set()
with open(os.path.join(os.path.dirname(os.path.abspath(sys.argv[1])), "postcheck.csv")) as f:
    pc = {int(r["ctx"]): r["postcheck"] for r in csv.DictReader(f)}
for ctx in CTXS:
    if ctx not in pc:
        raise SystemExit("refused: postcheck.csv has no line for ctx=%d" % ctx)
    if pc[ctx] != "ok":
        VOID.add(ctx)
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
    print("  %-14s %8s %8s %8s %19s %8s %19s" % ("arm", "wall", "gpu", "wall/B", "95% over B", "gpu/C", "95% over C"))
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
passes = all(up_b[c, f"W64_{k}"] <= 1.10 for c, k in cells)
kills = any(lo_b[c, f"W64_{k}"] > 1.10 for c, k in cells)
print("Pass line, W(64) (upper bound over B <= 1.10 at 8,192 and 32,768, both layouts): %s" % (
    "W passes" if passes else "W does not pass"))
print("Kill line, W(64) (lower bound over B > 1.10 in any of those cells): %s" % ("yes" if kills else "no"))
for ctx in sorted(VOID):
    print("ctx=%d VOID: an arm differed from B after the timed rounds (postcheck.csv)" % ctx)
if any(c in VOID for c, _ in cells):
    print("Verdict: void (a decision context failed the after-timing parity check)")
else:
    print("Verdict: %s" % ("pass" if passes else "kill" if kills else "inconclusive"))
for ctx in CTXS:
    for k in LAYOUTS:
        w, r = med(ctx, f"W64_{k}", 1), med(ctx, f"W64_read_{k}", 1)
        print("write share ctx=%d %s: W64 gpu %.1f, read only %.1f, difference %.1f us (%.1f%% of W64)" % (
            ctx, k, w, r, w - r, 100.0 * (w - r) / w))
