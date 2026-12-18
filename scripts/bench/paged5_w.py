"""Reads one paged5_w sitting (PR-PAGED-5, ONE_MIND.md section 6, frozen 2026-12-17). Prints; decides
only what the block's correctness, Pass and Kill lines say, nothing else.

Provenance: written in this repository, 2026-12-18, for PR-PAGED-5, from scripts/bench/paged_r2.py (the
statistic unchanged but for the interval, which the block sets at 95 percent: one family, one deciding
arm). Consumer: scripts/bench/paged5_w.sh, whose summary.txt is this output. Test:
scripts/bench/tests/test_paged5_w.sh.

Reads <sitting dir>/harness.log and raw_samples.csv, and prints swap.txt when it is there.
1. Correctness first. A PARITY-FAIL, POOL-FAIL or REPEAT-FAIL line in the log is the block's PARITY-FAIL:
   the sitting has no timing result and nothing else is read. A planted fault that was not refused, a
   harness that stopped, or a log that lacks any check the harness makes before timing (PARITY-OK for
   every arm, POOL-OK, REPEAT-OK and both FAULT-REFUSED lines for every W arm, at every context; and
   after the timed rounds PARITY-AFTER-OK for every arm and POOL-AFTER-OK for every W arm, review
   paged-w-R15 F2) is no result either.
2. Per (ctx, arm): medians over 30 rounds of wall and GPU time; ratio of medians over B (wall) and over C
   (GPU), each with a paired bootstrap interval over rounds (10,000 resamples, seed 20261217, percentile,
   95 percent).
3. The write's share of W's step (diagnostic): 1 - median(Wread) / median(W), same P and layout.
4. Pass: W64's upper bound over B is at most 1.10 at 8,192 and at 32,768 in both layouts.
   Kill: W64's lower bound over B is above 1.10 in any of those four cells. Anything else is inconclusive.

Usage: paged5_w.py <sitting dir>
Exit 0: a verdict (PASS, KILL or INCONCLUSIVE). Exit 1: PARITY-FAIL, or no result.
"""
import csv
import os
import random
import re
import statistics
import sys
from collections import defaultdict

CTXS = [4096, 8192, 16384, 32768]
LAYOUTS = ("adj", "scat")
PS = (16, 64)
W_ARMS = ["W%d_%s" % (p, k) for p in PS for k in LAYOUTS]
READ_ARMS = ["Wread%d_%s" % (p, k) for p in PS for k in LAYOUTS]
ARMS = W_ARMS + READ_ARMS + ["A_adj", "A_scat", "C", "B"]
FAULTS = ("wrong_slot", "table_one_page_short")
ROUNDS = list(range(30))
SEED = 20261217
RESAMPLES = 10000
LO, HI = 249, 9749  # 2.5th and 97.5th percentiles of 10,000 sorted resamples: 95 percent
BOUND = 1.10
DECIDING = [(c, "W64_" + k) for c in (8192, 32768) for k in LAYOUTS]


def no_result(why, verdict="NO RESULT"):
    print(why)
    print("verdict: %s. The sitting has no timing result." % verdict)
    sys.exit(1)


def main(sitting):
    log_path = os.path.join(sitting, "harness.log")
    if not os.path.exists(log_path):
        no_result("refused: %s has no harness.log" % sitting)
    with open(log_path) as f:
        log = f.read().splitlines()

    swap_path = os.path.join(sitting, "swap.txt")
    if os.path.exists(swap_path):
        with open(swap_path) as f:
            for line in f.read().splitlines():
                print("swap record: " + line)

    failed = [l for l in log if re.match(r"(PARITY|POOL|REPEAT)-FAIL\b", l)]
    if failed:
        for l in failed:
            print(l)
        no_result("A differing byte before timing (PR-PAGED-5, correctness).", "PARITY-FAIL")
    unrefused = [l for l in log if l.startswith("FAULT-NOT-REFUSED")]
    if unrefused:
        for l in unrefused:
            print(l)
        no_result("A planted fault was not refused by name before launch.")
    errors = [l for l in log if l.startswith("HARNESS-ERROR")]
    if errors or "DONE" not in log:
        for l in errors:
            print(l)
        no_result("INCOMPLETE: the harness did not finish (last line: %r)." % (log[-1] if log else ""))

    seen = set()
    for l in log:
        m = re.match(r"(PARITY-OK|POOL-OK|REPEAT-OK|TIMED|PARITY-AFTER-OK|POOL-AFTER-OK) ctx=(\d+)(?: arm=(\S+))?", l)
        if m:
            seen.add((m.group(1), int(m.group(2)), m.group(3)))
        m = re.match(r"FAULT-REFUSED ctx=(\d+) arm=(\S+) fault=(\S+) ", l)
        if m:
            seen.add(("FAULT-REFUSED", int(m.group(1)), m.group(2) + "/" + m.group(3)))
    want = set()
    for ctx in CTXS:
        want |= {("PARITY-OK", ctx, a) for a in ARMS}
        want |= {(k, ctx, a) for k in ("POOL-OK", "REPEAT-OK") for a in W_ARMS}
        want |= {("FAULT-REFUSED", ctx, a + "/" + f) for a in W_ARMS for f in FAULTS}
        want.add(("TIMED", ctx, None))
        want |= {("PARITY-AFTER-OK", ctx, a) for a in ARMS}
        want |= {("POOL-AFTER-OK", ctx, a) for a in W_ARMS}
    missing = sorted(want - seen, key=str)
    if missing:
        no_result("refused: the log lacks %d of the harness's checks, first %s" % (len(missing), missing[0]))
    print("harness checks: %d of %d present (before timing: parity with B for %d arms, pool and repeat for %d W "
          "arms, %d planted faults refused by name; after timing: parity and pool again; at %d contexts)" % (
              len(want), len(want), len(ARMS), len(W_ARMS), len(FAULTS), len(CTXS)))

    rows = defaultdict(dict)
    csv_path = os.path.join(sitting, "raw_samples.csv")
    if not os.path.exists(csv_path):
        no_result("refused: %s has no raw_samples.csv" % sitting)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            ctx, arm, rnd = int(r["ctx"]), r["arm"], int(r["round"])
            if ctx not in CTXS or arm not in ARMS:
                no_result("refused: a row for ctx=%d arm=%s, which the block does not have" % (ctx, arm))
            if rnd in rows[ctx, arm]:
                no_result("refused: ctx=%d arm=%s round %d appears twice" % (ctx, arm, rnd))
            rows[ctx, arm][rnd] = (float(r["wall_us"]), float(r["gpu_us"]))
    for ctx in CTXS:
        for a in ARMS:
            if sorted(rows[ctx, a]) != ROUNDS:
                no_result("refused: ctx=%d arm=%s does not have rounds 0..29" % (ctx, a))

    def med(ctx, a, col):
        return statistics.median(rows[ctx, a][k][col] for k in ROUNDS)

    def interval(ctx, a, b, col):
        rng = random.Random(SEED)
        x, y = rows[ctx, a], rows[ctx, b]
        out = []
        for _ in range(RESAMPLES):
            s = [rng.choice(ROUNDS) for _ in ROUNDS]
            out.append(statistics.median(x[k][col] for k in s) / statistics.median(y[k][col] for k in s))
        out.sort()
        return out[LO], out[HI]

    over_b = {}
    for ctx in CTXS:
        print("ctx=%d  medians of 30 rounds, us: B wall %.1f gpu %.1f; C wall %.1f gpu %.1f" % (
            ctx, med(ctx, "B", 0), med(ctx, "B", 1), med(ctx, "C", 0), med(ctx, "C", 1)))
        print("  %-14s %8s %8s %8s %19s %8s %19s" % ("arm", "wall", "gpu", "wall/B", "95% over B", "gpu/C", "95% over C"))
        for a in ARMS[:-1]:
            lb, ub = interval(ctx, a, "B", 0)
            lc, uc = interval(ctx, a, "C", 1)
            over_b[ctx, a] = (lb, ub)
            print("  %-14s %8.1f %8.1f %8.3f   %7.3f to %7.3f %8.3f   %7.3f to %7.3f" % (
                a, med(ctx, a, 0), med(ctx, a, 1), med(ctx, a, 0) / med(ctx, "B", 0), lb, ub,
                med(ctx, a, 1) / med(ctx, "C", 1), lc, uc))

    print("the write's share of W's step, 1 - median(Wread) / median(W) (diagnostic, decides nothing):")
    for ctx in CTXS:
        print("  ctx=%d  " % ctx + "  ".join(
            "W%d_%s wall %.3f gpu %.3f" % (p, k, 1 - med(ctx, "Wread%d_%s" % (p, k), 0) / med(ctx, "W%d_%s" % (p, k), 0),
                                         1 - med(ctx, "Wread%d_%s" % (p, k), 1) / med(ctx, "W%d_%s" % (p, k), 1))
            for p in PS for k in LAYOUTS))

    print("orchestrator's prediction, W64 GPU time over C (medians): adjacent at most 1.05, scattered 1.05 to 1.15")
    for c in (8192, 32768):
        print("  ctx=%d  adj %.3f  scat %.3f" % (
            c, med(c, "W64_adj", 1) / med(c, "C", 1), med(c, "W64_scat", 1) / med(c, "C", 1)))

    print("deciding cells, W64 over B on wall time, 95 percent interval:")
    for c, a in DECIDING:
        lb, ub = over_b[c, a]
        print("  ctx=%d %-9s %.3f  [%.3f, %.3f]" % (c, a, med(c, a, 0) / med(c, "B", 0), lb, ub))
    if all(over_b[c, a][1] <= BOUND for c, a in DECIDING):
        print("verdict: PASS. W(64)'s upper bound over B is at most 1.10 in all four cells.")
    elif any(over_b[c, a][0] > BOUND for c, a in DECIDING):
        print("verdict: KILL. W(64)'s lower bound over B is above 1.10 in at least one of the four cells.")
    else:
        print("verdict: INCONCLUSIVE. Neither the Pass line nor the Kill line holds; nothing is registered.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: paged5_w.py <sitting dir>")
        sys.exit(2)
    main(sys.argv[1])
