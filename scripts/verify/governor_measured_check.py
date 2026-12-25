#!/usr/bin/env python3
"""The acting governor's measured prices from separate code, and its choice for tasks it has not seen.

Provenance: written in this repository for packet GOV-ACT (ONE_MIND.md §8.4.57), 2026-12-25.

Reads the past-runs file (version 3) and check.txt of scripts/bench/governor_measured.sh.
1. Prices every trigger again with its own code and refuses unless each cost and choice of check.txt comes out the same.
2. Leaves one task out at a time: the governor learns from the other four pairs, and the held-out pair says what its
   choice and the paper's would have cost there. The file's runs are pairs of one task, one kept and one early.
Usage: governor_measured_check.py PAST_RUNS CHECK
"""
import re
import sys

WINDOW, OUTPUT, REPORT, PARTS = 131072, 32768, 131072 * 50 // 1000, 1_000_000


def read(path):
    lines = open(path, encoding="ascii").read().splitlines()
    if lines[0] != "om-past-runs 3":
        sys.exit("governor_measured_check: not a version 3 file")
    runs = []
    for line in lines[2:]:
        f = line.split()
        if f[0] == "run":
            runs.append((None if f[4] == "none" else int(f[4]), f[5] == "accepted", []))
        else:
            runs[-1][2].append(tuple(map(int, f)))
    return runs


def paper(turns, trigger, price):
    """Cost in thousandths of a token and resets, had the run reset past `trigger`; its turns as given."""
    base, resets, dropped = turns[0][0], 0, 0
    held = cached = base
    total = 1000 * base
    for (p0, c0, _), (p1, _, again) in zip(turns, turns[1:]):
        used, held = held + c0, held + max(0, p1 - p0)
        if used + OUTPUT > trigger and used >= 2 * dropped:
            resets, dropped = resets + 1, used
            total += price * base + 1000 * REPORT
            cached = base + REPORT
            held = cached + min(again, max(0, held - base))
        hit = min(cached, held)
        total += price * hit + 1000 * (held - hit)
        cached = held
    return total, resets


def as_run(turns, price):
    total, before = 0, 0
    for p, _, _ in turns:
        hit = min(p, turns[0][0] if p < before else before)
        total, before = total + price * hit + 1000 * (p - hit), p
    return total


def near(triggers, ran):
    """The option a lower trigger that was run stands for: the nearest (the first of equals) within half
    the step down to it, or None."""
    i = min(range(1, len(triggers)), key=lambda i: abs(triggers[i] - ran))
    return triggers[i] if abs(triggers[i] - ran) * 2 <= triggers[i - 1] - triggers[i] else None


def prices(runs, triggers, price):
    kept = [r for r in runs if r[0] is None or r[0] >= triggers[0]]
    early = [r for r in runs if r not in kept]
    of_kept, of_early = sum(r[1] for r in kept), sum(r[1] for r in early)

    def mean(trigger):
        c = [paper(r[2], trigger, price) for r in kept]
        return sum(x for x, _ in c) // of_kept, sum(n for _, n in c) * PARTS // of_kept

    cost, own = (sum(as_run(r[2], price) for r in x) // n for x, n in ((early, of_early), (kept, of_kept)))
    at = [mean(r[0]) for r in early]
    said, resets = sum(c for c, _ in at) // len(at), sum(n for _, n in at) // len(at)
    plan, base = mean(triggers[0])
    off, span = cost - own - (said - plan), resets - base
    if span <= 0:
        sys.exit("governor_measured_check: the lower triggers measure no reset")
    out = []
    for t in triggers:
        c, n = mean(t)
        more = min(n - base, span) if off < 0 else n - base
        charge = abs(off * more) // span * (1 if off * more >= 0 else -1)
        out.append(max(0, own + c - plan + charge) // 1000)
    # A trigger no accepted run had is a guess: never cheaper than the best one that was run.
    ran = {triggers[0]} | {near(triggers, r[0]) for r in early if r[1]}
    best = min(p for t, p in zip(triggers, out) if t in ran)
    out = [p if t in ran else max(p, best + 1) for t, p in zip(triggers, out)]
    return out, [mean(t)[0] // 1000 for t in triggers]


def main():
    runs = read(sys.argv[1])
    for block in open(sys.argv[2], encoding="ascii").read().split("== a cached token at ")[1:]:
        price = int(block.split()[0])
        rows = [tuple(map(int, r)) for r in re.findall(r"^trigger_permille=(\d+) tokens=(\d+) cost=(\d+) on_paper=(\d+)$", block, re.M)]
        triggers = [r[1] for r in rows]
        mine, plain = prices(runs, triggers, price)
        if len(rows) != 16 or (mine, plain) != ([r[2] for r in rows], [r[3] for r in rows]):
            sys.exit(f"governor_measured_check: at {price} permille this script finds {mine} and {plain}")
        chosen = rows[mine.index(min(mine))][0]
        if f"chosen_permille={chosen}\n" not in block:
            sys.exit(f"governor_measured_check: at {price} permille this script chooses {chosen}")
        keeps, spent, passed = 0, [0, 0], [0, 0]
        for i in range(0, len(runs), 2):
            pair = {r[0] >= triggers[0]: r for r in runs[i : i + 2]}
            if len(pair) != 2:
                sys.exit(f"governor_measured_check: runs {i} and {i + 1} are not one of each kind")
            learned, _ = prices(runs[:i] + runs[i + 2 :], triggers, price)
            pick = triggers[learned.index(min(learned))]
            keep = pick == triggers[0]
            if not keep and pick != near(triggers, pair[False][0]):
                sys.exit(f"governor_measured_check: pair {i // 2} was not run at the choice {pick}")
            keeps += keep
            for j, side in enumerate((keep, not keep)):
                spent[j] += as_run(pair[side][2], price)
                passed[j] += pair[side][1]
        n = len(runs) // 2
        print(
            f"cached at {price} permille: same as om-loop, chooses {chosen}. One task left out at a time: it keeps the plan's "
            f"trigger for {keeps} of {n}. The held-out runs under its choices cost {spent[0] * 1000 // spent[1]} permille of the "
            f"others in all, and {passed[0]} were accepted against {passed[1]}"
        )


if __name__ == "__main__":
    main()
