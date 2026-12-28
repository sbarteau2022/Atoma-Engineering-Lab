#!/usr/bin/env python3
"""Reads the runs of packet DRAFT-M1 (evidence/metal4/draft-m1/PREREG.txt).

Usage: draft_read.py --prices RECORD     the table of the counted rule from a record of `parity verify-time`: a pass of
                                         each width and the step after a pass, medians over the three contexts, in
                                         hundredths of a single step; a width no number of right tokens pays for is out
       draft_read.py WIDTH DIR           DIR/<arm>-r<round>.jsonl, arms off, lookup, counted and mlxlm; the pass lines
Rates count the tokens after a reply's first one, over the time from the first to the last.

Provenance: written in this repository for packet DRAFT-M1 (ONE_MIND.md section 3.7.21), 2026-12-28.
"""

import json
import os
import statistics
import sys

ARMS, KINDS = ("off", "lookup", "counted", "mlxlm"), ("agent", "code", "math", "chat")
ROUNDS, PROMPTS, SWAY = (1, 2, 3), 16, 1.15


def prices(path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import spec_s1_read as s1

    _, solo, passes, rounds, _ = s1.read(path)
    timed, table, after = range(1, rounds + 1), {}, []
    step = {p: statistics.median(solo["verify", p, r, i] for r in timed for i in range(1, s1.SOLO_STEPS))
            for p in s1.CONTEXTS}
    for m in s1.WIDTHS:
        cells = [[statistics.median(passes[p, r, m, "full"][k] for r in timed) / step[p] for p in s1.CONTEXTS]
                 for k in (0, 1)]
        table[m] = round(100 * statistics.median(cells[0]))
        after += cells[1]
    after = min(max(round(100 * (statistics.median(after) - 1)), 0), 99)
    pays = [f"{m - 1}={max(c, 100)}" for m, c in sorted(table.items(), reverse=True) if c < 100 * m]
    return ",".join([*pays, f"after={after}"])


def rate(runs, kind=None):
    runs = [r for r in runs if kind is None or KINDS[r["prompt"] % 4] == kind]
    return 1e9 * sum(len(r["tokens"]) - 1 for r in runs) / sum(r["at_ns"][-1] - r["at_ns"][0] for r in runs)


def read(width, folder):
    runs, sums = {}, {}
    for arm in ARMS:
        for r in ROUNDS:
            with open(f"{folder}/{arm}-r{r}.jsonl", encoding="ascii") as f:
                lines = [json.loads(line) for line in f]
            runs[arm, r] = [x for x in lines if "prompt" in x]
            sums[arm] = next((x for x in lines if "passes" in x), None)
            if [x["prompt"] for x in runs[arm, r]] != list(range(PROMPTS)) or not all(x["tokens"] for x in runs[arm, r]):
                sys.exit(f"draft_read: {arm} round {r} does not hold {PROMPTS} replies")
    said = [x["tokens"] for x in runs["off", 1]]
    print(f"{width}: {sum(map(len, said))} tokens in {PROMPTS} replies")
    print("arm      tokens a second, by round       over off, by round    first token ms   tokens a step")
    over = {}
    for arm in ARMS:
        rates = [rate(runs[arm, r]) for r in ROUNDS]
        over[arm] = [a / rate(runs["off", r]) for a, r in zip(rates, ROUNDS)]
        first = statistics.median(x["at_ns"][0] / 1e6 for r in ROUNDS for x in runs[arm, r])
        drafts = sums[arm] or {"passes": 0, "drafted": 0, "accepted": 0}
        # Each pass gave its right drafts beside the token of its own step.
        decoded = sum(len(x["tokens"]) - 1 for x in runs[arm, 1])
        steps = decoded - drafts["accepted"]
        print(f"{arm:8}" + "".join(f"{x:9.2f}" for x in rates) + "    " + "".join(f"{x:7.3f}" for x in over[arm])
              + f"{first:14.1f}{decoded / steps:16.3f}   {drafts['passes']} passes, {drafts['accepted']} of {drafts['drafted']} drafts right")
    print("over off by kind, median round: " + "; ".join(
        f"{arm} " + " ".join(f"{k} {statistics.median(rate(runs[arm, r], k) / rate(runs['off', r], k) for r in ROUNDS):.3f}"
                             for k in KINDS) for arm in ARMS[1:]))
    same = {arm: sum(x["tokens"] == t for r in ROUNDS for x, t in zip(runs[arm, r], said)) for arm in ARMS}
    whole = PROMPTS * len(ROUNDS)
    print(f"replies equal to round 1 of off: {', '.join(f'{a} {n} of {whole}' for a, n in same.items())}")
    offs = [rate(runs["off", r]) for r in ROUNDS]
    steady = max(offs) / min(offs) <= SWAY
    middle = {arm: statistics.median(over[arm]) for arm in ARMS}

    def line(name, holds, text, timed=True):
        verdict = "NOT JUDGED, off swayed" if timed and not steady else "HOLDS" if holds else "FAILS"
        print(f"{name} {verdict}: {text}")

    print()
    line("L1", all(same[a] == whole for a in ("off", "lookup", "counted")), "drafting changes no token of any reply", False)
    if width == "8bit":
        line("L2", middle["counted"] >= 1.10 and min(over["counted"]) > 1,
             f"the counted rule is at least 1.10 times as fast as no drafting ({middle['counted']:.3f}) and faster in every round")
        line("L3", middle["counted"] >= middle["lookup"], f"and no slower than copying ({middle['lookup']:.3f})")
    else:
        line("L4", middle["counted"] >= 0.98, f"the counted rule costs at most 2 percent where a pass is dear ({middle['counted']:.3f})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(prices(sys.argv[2])) if sys.argv[1] == "--prices" else read(*sys.argv[1:])
