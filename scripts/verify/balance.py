#!/usr/bin/env python3
"""The arithmetic and the verdict of trial BALANCE-1 (ONE_MIND.md §3.7.17).

Usage: balance.py math
       balance.py read RUN.txt [RUN.txt ...]
`math` checks the section's statements H-1 to H-5 in float64. `read` takes what scripts/bench/balance.sh
wrote, one file per cell, and applies the lines written in the section before the run; it decides from
the printed intervals and from nothing else.

Provenance: written in this repository, 2026-12-26.
"""

import math
import re
import sys

LEAKS = (1 / 2048, 1 / 512, 1 / 128, 1 / 32, 1 / 8)
PREMIUM = 0.05  # percent: a loss whose whole interval is under this is a premium, not a loss
FROM_PRINT = ("never", "served", "suffix", "ucb-kind", "hedge")


def gain(q):
    """The holding paper's best leak for q = (drift / noise)^2, both per outcome (its §3.1)."""
    p = (q + math.sqrt(q * q + 4 * q)) / 2
    return p / (p + 1)


def errors(leak, q):
    """(drift missed, noise let in), in units of the noise's variance, once in and out balance."""
    below = leak * (2 - leak)
    return (1 - leak) ** 2 * q / below, leak ** 2 / below


def check_math():
    for leak in LEAKS:
        mass = square = 0.0
        for _ in range(int(40 / leak)):
            mass = (1 - leak) * mass + 1
            square = (1 - leak) ** 2 * square + 1
        assert abs(mass * leak - 1) < 1e-9
        assert abs(square * leak * (2 - leak) - 1) < 1e-9
        apart = mass / math.sqrt(square)
        assert abs(apart - math.sqrt((2 - leak) / leak)) < 1e-6 * apart
        print("H-1 leak 1/%-4d holds %6.1f outcomes; a mean of 1/10 of the spread stands %.1f standard errors "
              "from zero" % (round(1 / leak), mass, apart / 10))
    for leak in LEAKS:
        p = leak / (1 - leak)
        q = p * p / (p + 1)
        assert abs(gain(q) - leak) < 1e-9
        drift, noise = errors(leak, q)
        assert abs(drift / noise - (1 - leak)) < 1e-9
        for other in (leak * 0.99, leak * 1.01):
            assert sum(errors(other, q)) > drift + noise
        slow = sum(errors(leak / 4, q)) / (drift + noise)
        need = 9 * ((q + 2) / q) ** 2
        print("H-2 best leak 1/%-4d at drift/noise %.5f: drift missed is %.4f of noise let in; a leak four times "
              "too small has %.2f times the error" % (round(1 / leak), math.sqrt(q), drift / noise, slow))
        print("H-3 the paper's estimator passes its own floor at this leak after %.3g outcomes" % need)
    print("H-4 a belief with an outflow and no inflow, after 1000 chances passed over, from 90 right in 100:")
    for leak in (0.005, 0.02):
        a, b = 91.0, 11.0
        for _ in range(1000):
            a, b = 1 + (1 - leak) * (a - 1), 1 + (1 - leak) * (b - 1)
        print("    fade %.3f: mean %.3f, evidence held %.2f of 100" % (leak, a / (a + b), a + b - 2))
        assert abs(a / (a + b) - 0.5) < 0.12
    print("H-5 a kind that was always wrong (-1.16 steps a draft of 3) turns always right (+1.84):")
    for leak in LEAKS:
        mass, saved, n = 1 / leak, -1.16 / leak, 0
        while saved <= 0:
            mass, saved, n = (1 - leak) * mass + 1, (1 - leak) * saved + 1.84, n + 1
        assert n == math.ceil(math.log(1.84 / 3) / math.log(1 - leak))
        print("    leak 1/%-4d drafts again after %d chances, whatever came before" % (round(1 / leak), n))
    for before in (100, 21209):
        n = math.floor(1.16 * before / 1.84) + 1
        print("    no leak   drafts again after %d chances, if %d came before" % (n, before))


def read(paths):
    cells = {}
    for path in paths:
        text = open(path, encoding="utf-8").read()
        cell = re.search(r"^CELL (\S+)$", text, re.M)[1]
        assert cell not in cells, "cell %s twice" % cell
        cells[cell] = {
            m[1]: tuple(float(x) for x in m.groups()[1:])
            for m in re.finditer(r"^CMP balance vs (\S+) ([+-][\d.]+)% \[([+-][\d.]+)%, ([+-][\d.]+)%\]$", text, re.M)
        }
    names = sorted(cells)
    print("cells: " + ", ".join(names))
    assert len(names) == 4, "the lines are for four cells"

    def says(cell, arm):
        _, lo, hi = cells[cell][arm]
        return "WIN" if hi < 0 else "LOSS" if lo > PREMIUM else "TIE"

    def row(arm):
        out = [says(c, arm) for c in names]
        print("  balance vs %-10s " % arm + "  ".join(
            "%s %+.3f [%+.3f, %+.3f] %s" % ((c,) + cells[c][arm] + (o,)) for c, o in zip(names, out)))
        return out

    def line(name, what, arms, need):
        """PASS with `need` wins of four and no loss for every arm; KILLED on a loss anywhere."""
        rows = [row(a) for a in arms]
        verdict = ("KILLED" if any("LOSS" in r for r in rows)
                   else "PASS" if all(r.count("WIN") >= need for r in rows) else "NOT SHOWN")
        print("%s %s: %s" % (name, what, verdict))

    line("B1", "the whole, against the rules in print and today's", FROM_PRINT, 4)
    line("B2", "evidence flows in on every chance, against LAW-1's law", ("law",), 4)
    line("B2b", "the same, against the law without its fade", ("frozen",), 2)
    line("B3", "the leak, against none", ("still",), 2)
    line("B3b", "the leak measured, against one constant", ("steady",), 2)
    line("B4", "one pool a kind, against one pool", ("one",), 4)
    line("B5", "against the best learner in print given the same kinds and evidence", ("hedge-kind",), 2)
    row("best-table")
    price = [cells[c]["best-table"][2] for c in names]
    print("B6 the price of learning while serving: %s" % ("PASS" if max(price) < 0.5 else "KILLED"))
    for arm in ("least", "table"):
        row(arm)


def main():
    if sys.argv[1:] == ["math"]:
        check_math()
    elif len(sys.argv) > 2 and sys.argv[1] == "read":
        read(sys.argv[2:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
