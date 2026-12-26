#!/usr/bin/env python3
"""The arithmetic and the verdict of trial LAW-1 (ONE_MIND.md §3.7.16).

Usage: draft_law.py math
       draft_law.py read RUN.txt [RUN.txt ...]
`math` checks the section's statements L-1, L-2 and L-4 with the cost table and the constants of the runner
(scripts/bench/update_rule_diag/src/law.rs), in float64. `read` takes what scripts/bench/draft_law.sh
wrote, one file per cell, and applies the kill lines written in the section before the run; it decides
from the printed intervals and from nothing else.

Provenance: written in this repository, 2026-12-26.
"""

import math
import re
import sys

T = {0: 1.0, 1: 1.63, 3: 2.16}  # R-042, M1, 8 bit, context 512; 7 and 15 cannot pay there
MENUS = ((0, 1), (0, 3, 1))
LEAK, VALVE = 0.005, 0.02
CELLS = 400
XS = [(i + 0.5) / CELLS for i in range(CELLS)]
EN = {l: [sum(x ** k for k in range(1, l + 1)) for x in XS] for l in T}


def tokens(l, a, b):
    """E[N_l] under Beta(a, b)."""
    total, reach = 0.0, 1.0
    for k in range(l):
        reach *= (a + k) / (a + b + k)
        total += reach
    return total


def saved(l, a, b):
    return tokens(l, a, b) - (T[l] - 1)


def best(menu, a, b):
    return max(saved(l, a, b) for l in menu)


def taught(menu, l, a, b):
    """E[best after the draft's outcome] - best now, in steps per later chance."""
    after, reach = 0.0, 1.0
    for n in range(l):
        s = a + b + n
        after += reach * b / s * best(menu, a + n, b + 1)
        reach *= (a + n) / s
    return after + reach * best(menu, a + l, b) - best(menu, a, b)


def choice(menu, a, b, leak):
    score = {l: saved(l, a, b) + taught(menu, l, a, b) / leak for l in menu}
    return max(menu, key=lambda l: score[l])


def fade(a, leak):
    return 1 + (1 - leak) * (a - 1)


def waits(menu, a, b, leak):
    n = 0
    while choice(menu, a, b, leak) == 0:
        a, b, n = fade(a, leak), fade(b, leak), n + 1
        assert n < 100_000
    return n


def weights(a, b):
    w = [math.exp((a - 1) * math.log(x) + (b - 1) * math.log(1 - x)) for x in XS]
    s = sum(w)
    return [x / s for x in w]


def ratio_taught(menu, l, a, b):
    """PR-REG-VOI-1's dV before its clamp at zero."""
    def regret(a, b):
        w = weights(a, b)
        tok = {m: 1 + sum(p * n for p, n in zip(w, EN[m])) for m in menu}
        pick = min(menu, key=lambda m: T[m] / tok[m])
        return sum(p * (T[pick] / (1 + EN[pick][i]) - min(T[m] / (1 + EN[m][i]) for m in menu))
                   for i, p in enumerate(w)), tok[pick]
    now, tok = regret(a, b)
    w, later = weights(a, b), 0.0
    for n in range(l + 1):
        p = sum(q * x ** n * ((1 - x) if n < l else 1) for q, x in zip(w, XS))
        later += p * regret(a + n, b + (n < l))[0]
    return (now - later) * tok


def kappa(gaps):
    """Mean wait from a random moment to the next look, times the look rate."""
    return sum(g * g for g in gaps) / len(gaps) / 2 / (sum(gaps) / len(gaps)) ** 2


def check_math():
    grid = (1, 1.5, 2, 4, 8, 16, 32, 51)
    print("L-1: what a draft teaches, over 64 beliefs a menu")
    for menu in MENUS:
        new = min((taught(menu, l, a, b), l, a, b) for l in menu[1:] for a in grid for b in grid)
        old = min((ratio_taught(menu, l, a, b), l, a, b) for l in menu[1:] for a in grid for b in grid)
        assert new[0] > -1e-12
        print("  menu %-9s least value: linear %.1e; the ratio form of PR-REG-VOI-1 %.1e (length %d, Beta(%g, %g))"
              % ((menu, new[0]) + old))
        print("    at the prior Beta(1, 1): linear %s; ratio %s; steps saved now %s" % tuple(
            {l: round(f(l), 4) for l in menu[1:]} for f in (
                lambda l: taught(menu, l, 1, 1), lambda l: ratio_taught(menu, l, 1, 1), lambda l: saved(l, 1, 1))))
    print("L-2: a kind whose drafts all fail")
    for leak in (LEAK, VALVE):
        for menu in MENUS:
            assert choice(menu, 1, 1, leak), "the rule drafts at the prior"
            a, b, fails = 1.0, 1.0, 0
            while choice(menu, a, b, leak):
                a, b, fails = fade(a, leak), fade(b, leak) + 1, fails + 1
            first, worst = waits(menu, a, b, leak), waits(menu, 1.0, 1 + 1 / leak, leak)
            a, b, looks, cost = 1.0, 1.0, 0, 0.0
            for _ in range(20_000):
                l = choice(menu, a, b, leak)
                a, b = fade(a, leak), fade(b, leak) + (l > 0)
                looks, cost = looks + (l > 0), cost + T[l] - 1
            print("  leak %.3f menu %-9s passed over after %d failures, looked at again %d chances later; from the"
                  " strongest failing belief %d; failing for ever costs %.4f steps a chance (%d looks in 20,000)"
                  % (leak, menu, fails, first, worst, cost / 20_000, looks))
    print("L-4: mean wait to the next look, in units of 1/rate (equal gaps 1/2, a coin 1 - r/2)")
    phi = (math.sqrt(5) - 1) / 2
    worst = (0.0, 0.0)
    for r in [k / 1000 for k in range(5, 500)]:
        hits = [n for n in range(int(4000 / r)) if (n * phi) % 1 < r]
        k = kappa([y - x for x, y in zip(hits, hits[1:])])
        worst = max(worst, (k, r))
        if r in (0.01, 0.05, 0.08, 0.2):
            print("  rate %.3f golden %.4f coin %.4f   least cost of watching, golden over coin %.3f"
                  % (r, k, 1 - r / 2, math.sqrt(k / (1 - r / 2))))
    print("  golden's worst over rates 0.005 to 0.499: %.4f at rate %.3f" % worst)
    print("  equal gaps over a coin at small rates: %.3f" % math.sqrt(0.5))


LINE = re.compile(r"^CMP (\S+) vs (\S+) ([+-][\d.]+)% \[([+-][\d.]+)%, ([+-][\d.]+)%\]$")


def read(paths):
    cells = {}
    for path in paths:
        got = {}
        with open(path, encoding="utf-8") as f:
            text = f.read()
        name = re.search(r"^CELL (\S+)$", text, re.M)[1]
        for line in text.splitlines():
            m = LINE.match(line)
            if m:
                got[m[1], m[2]] = tuple(float(x) for x in m.groups()[2:])
        cells[name] = got
    assert sorted(cells) == ["c2-fixed", "c2-grow", "c3-fixed", "c3-grow"], sorted(cells)
    grow = ["c2-grow", "c3-grow"]

    def says(cell, x, y):
        _, lo, hi = cells[cell][x, y]
        return "win" if hi < 0 else "loss" if lo > 0 else "tie"

    def row(x, y):
        out = {c: says(c, x, y) for c in sorted(cells)}
        print("  %-7s vs %-9s %s" % (x, y, "   ".join(
            "%s %s %+.3f [%+.3f, %+.3f]" % ((c, out[c]) + cells[c][x, y]) for c in sorted(cells))))
        return out

    def every(out, *ok):
        return all(v in ok for v in out.values())

    print("A1, the law against published and present rules")
    rows = [row("law", y) for y in ("never", "served", "select", "curve", "suffix", "ucb", "nightjar")]
    print("A1:", "PASS" if all(every(o, "win") for o in rows)
          else "KILLED as the default" if any("loss" in o.values() for o in rows) else "NOT SHOWN")
    print("A2, holding: the belief is named by what is held")
    one = row("law", "one")
    print("A2:", "PASS" if every(one, "win") else "KILLED" if "loss" in one.values() else "NOT SHOWN")
    print("A3, holding: a belief that is passed over leaks")
    frozen = row("law", "frozen")
    print("A3:", "KILLED" if "loss" in frozen.values() else
          "PASS" if all(frozen[c] == "win" for c in grow) else "NOT SHOWN")
    row("law", "step")
    row("law", "session")
    print("A4, free energy: information priced in steps")
    bandit, nats = row("law", "ucb-kind"), row("valve", "nats")
    row("valve", "ratio"), row("law", "valve")
    print("A4:", "KILLED" if "loss" in list(bandit.values()) + list(nats.values()) else
          "PASS" if every(bandit, "win") and all(nats[c] == "win" for c in grow) else "NOT SHOWN")
    print("A5, TIT: when to look")
    coin, belief = row("golden", "coin"), row("law", "golden")
    row("golden", "even"), row("law", "even"), row("law", "coin")
    print("A5a, golden beats a coin:", "PASS" if every(coin, "win") else
          "KILLED" if "loss" in coin.values() else "NOT SHOWN")
    print("A5b, a job for golden inside this loop:", "NONE, the belief times its looks better"
          if all(belief[c] == "win" for c in grow) and "loss" not in belief.values() else
          "YES, golden times them better" if all(belief[c] == "loss" for c in grow) and "win" not in belief.values()
          else "A STAND-IN, not told apart from the belief's own timing")
    print("A6, the price of learning while serving")
    row("law", "table")
    print("A6:", "PASS" if all(cells[c]["law", "table"][2] < 0.5 for c in cells) else "FAIL")


if __name__ == "__main__":
    if sys.argv[1:] == ["math"]:
        check_math()
    elif len(sys.argv) > 2 and sys.argv[1] == "read":
        read(sys.argv[2:])
    else:
        sys.exit(__doc__)
