#!/usr/bin/env python3
"""Reads the runs of packets DRAFT-M1 and DRAFT-ON (evidence/metal4/draft-m1/PREREG.txt, draft-on/PREREG-3.txt; the first
two timings of DRAFT-ON are read by this file at commits b32f7822 and 0bca62fe).

Usage: draft_read.py --prices RECORD     the table of the counted rule from a record of `parity verify-time`: a pass of
                                         each width and the step after a pass, medians over the three contexts, in
                                         hundredths of a single step; a width no number of right tokens pays for is out
       draft_read.py WIDTH DIR           DIR/<arm>-r<round>.jsonl, arms off, lookup, counted and mlxlm; the pass lines
       draft_read.py turns WIDTH DIR     DIR/<streams>/ours-r<round>.jsonl, where off, the default and off again took
                                         turns; the pass lines of DRAFT-ON's third timing
Rates count the tokens after a reply's first one, over the time from the first to the last. Of several streams at once:
all the tokens after the first of any, over the time from it to the last of any.

Provenance: written in this repository for packets DRAFT-M1 and DRAFT-ON (ONE_MIND.md sections 3.7.21 and 3.7.23),
2026-12-28.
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


def spent(runs, streams, kind=None):
    """Seconds from the first token of each group to its last, summed; of one stream, of the prompts of one kind."""
    time = 0
    for first in range(0, PROMPTS, streams):
        if kind is None or KINDS[first % 4] == kind:
            at = [x["at_ns"] for x in runs[first:first + streams]]
            time += max(a[-1] for a in at) - min(a[0] for a in at)
    return time / 1e9


def turns(width, folder):
    """The pass lines V1 to V5 of PREREG-3.txt."""
    same, stated, middle = True, [], {}
    for n, rounds in ((1, range(1, 4)), (4, range(1, 6))) if width == "8bit" else ((1, range(1, 4)),):
        runs = {}
        for r in rounds:
            with open(f"{folder}/{n}/ours-r{r}.jsonl", encoding="ascii") as f:
                lines = [json.loads(line) for line in f]
            for lane in range(3):
                runs[lane, r] = [x for x in lines if x["lane"] == lane and "prompt" in x]
                if [x["prompt"] for x in runs[lane, r]] != list(range(PROMPTS)) or not all(x["tokens"] for x in runs[lane, r]):
                    sys.exit(f"draft_read: {n} streams, round {r} does not hold {PROMPTS} replies")
            opens = [x for x in lines if "open_ns" in x]
            drafts = next(x for x in lines if x["lane"] == 1 and "passes" in x)
            stated.append(opens[1]["draft"])
            print(f"{n} at once, round {r}: opened in " + ", ".join(f"{x['open_ns'] / 1e9:.2f}" for x in opens)
                  + f" s; stated {stated[-1]}: {opens[1]['source']}; {drafts['passes']} passes, {drafts['accepted']} of {drafts['drafted']} drafts right")
        said = [x["tokens"] for x in runs[0, 1]]
        same &= all(x["tokens"] == t for run in runs.values() for x, t in zip(run, said))
        tokens = sum(map(len, said)) - PROMPTS // n
        print(f"{width}, {n} at once: {sum(map(len, said))} tokens; tokens a second, by round")
        for i, name in enumerate(("off", "default", "off again")):
            print(f"  {name:10}" + "".join(f"{tokens / spent(runs[i, r], n):8.2f}" for r in rounds))
        print("speed over the mean of both offs, and of off over off again, by round; the middle")
        for kind in (None, *KINDS) if n == 1 else (None,):
            time = {(i, r): spent(runs[i, r], n, kind) for i in range(3) for r in rounds}
            over = [(time[0, r] + time[2, r]) / 2 / time[1, r] for r in rounds]
            own = [time[2, r] / time[0, r] for r in rounds]
            middle[n, kind] = statistics.median(over), abs(statistics.median(own) - 1), min(over)
            print(f"  {kind or 'all':6}" + "".join(f"{x:7.3f}" for x in over) + f"  {statistics.median(over):.3f}    |"
                  + "".join(f"{x:7.3f}" for x in own) + f"  {statistics.median(own):.3f}")
        print()

    def line(name, holds, text):
        print(f"{name} {'HOLDS' if holds else 'FAILS'}: {text}")

    def timed(name, bar, text, n, every=0):
        speed, noise, least = middle[n, None]
        verdict = "HOLDS" if speed - noise >= bar and least > every else "FAILS" if speed + noise < bar or least <= every else "NOT SHOWN"
        print(f"{name} {verdict}: {text} ({speed:.3f}, off against itself {noise:.3f})")

    line("V1", same, "the default changes no token of any reply")
    if width == "8bit":
        timed("V2", 0.98, "four at once: at most 2 percent slower", 4)
        timed("V3", 1.10, "one stream: at least 1.10 times as fast, and faster in every round", 1, 1)
        line("V4", all(x.startswith("counted ") for x in stated), "every opening is with the lane")
    else:
        line("V4", all(x == "off" for x in stated), "every opening is without the lane")
        timed("V5", 0.98, "one stream: at most 2 percent slower", 1)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "turns":
        turns(*sys.argv[2:])
    elif len(sys.argv) != 3:
        sys.exit(__doc__)
    else:
        print(prices(sys.argv[2])) if sys.argv[1] == "--prices" else read(*sys.argv[1:])
