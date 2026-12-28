#!/usr/bin/env python3
"""Reads the runs of packets DRAFT-M1 and DRAFT-ON (evidence/metal4/draft-m1/PREREG.txt, draft-on/PREREG-2.txt; the first
runs of DRAFT-ON are read by this file at commit b32f7822).

Usage: draft_read.py --prices RECORD     the table of the counted rule from a record of `parity verify-time`: a pass of
                                         each width and the step after a pass, medians over the three contexts, in
                                         hundredths of a single step; a width no number of right tokens pays for is out
       draft_read.py WIDTH DIR           DIR/<arm>-r<round>.jsonl, arms off, lookup, counted and mlxlm; the pass lines
       draft_read.py turns WIDTH DIR     DIR/<streams>/ours-r<round>.jsonl, where off, the default and off again took
                                         turns, and mlxlm-r<round>.jsonl; the pass lines of DRAFT-ON's second timing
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
    """The pass lines T1 to T6 of PREREG-2.txt."""
    same, opened, ratio, self_ratio = {}, {}, {}, {}
    for n, rounds in ((1, range(1, 8)), (4, range(1, 4))):
        runs, opens = {}, {}
        for r in rounds:
            for arm in ("ours", "mlxlm") if r <= 3 else ("ours",):
                with open(f"{folder}/{n}/{arm}-r{r}.jsonl", encoding="ascii") as f:
                    lines = [json.loads(line) for line in f]
                for lane in range(3) if arm == "ours" else (3,):
                    mine = [x for x in lines if x.get("lane", 3) == lane]
                    runs[lane, r] = [x for x in mine if "prompt" in x]
                    if [x["prompt"] for x in runs[lane, r]] != list(range(PROMPTS)) or not all(x["tokens"] for x in runs[lane, r]):
                        sys.exit(f"draft_read: {n} streams, {arm} round {r} does not hold {PROMPTS} replies")
                    if arm == "ours":
                        opens[lane, r] = mine[0]
                if arm == "ours":
                    s = next(x for x in lines if x.get("lane") == 1 and "passes" in x)
                    print(f"{n} at once, round {r}: opened in " + ", ".join(f"{opens[i, r]['open_ns'] / 1e9:.2f}" for i in range(3))
                          + f" s; stated {opens[1, r]['draft']}; {s['passes']} passes, {s['accepted']} of {s['drafted']} drafts right")
        said = [x["tokens"] for x in runs[0, 1]]
        same[n] = all(x["tokens"] == t for i in range(3) for r in rounds for x, t in zip(runs[i, r], said))
        opened[n] = statistics.median((opens[1, r]["open_ns"] - opens[2, r]["open_ns"]) / 1e9 for r in rounds)
        tokens = sum(map(len, said)) - PROMPTS // n
        print(f"{width}, {n} at once: {sum(map(len, said))} tokens; mlx-lm gives the tokens of off in "
              f"{sum(x['tokens'] == t for x, t in zip(runs[3, 1], said))} of {PROMPTS} replies")
        print("tokens a second, by round")
        for i, name in enumerate(("off", "counted", "off again", "mlx-lm")):
            held = [r for r in rounds if (i, r) in runs]
            print(f"  {name:10}" + "".join(f"{tokens / spent(runs[i, r], n):8.2f}" for r in held))
        print("speed over the mean of both offs, and of off over off again, by round; the middle")
        for kind in (None, *KINDS) if n == 1 else (None,):
            time = {(i, r): spent(runs[i, r], n, kind) for i in range(3) for r in rounds}
            over = [(time[0, r] + time[2, r]) / 2 / time[1, r] for r in rounds]
            own = [time[2, r] / time[0, r] for r in rounds]
            ratio[n, kind], self_ratio[n, kind] = (statistics.median(over), min(over)), statistics.median(own)
            print(f"  {kind or 'all':6}" + "".join(f"{x:7.3f}" for x in over) + f"  {ratio[n, kind][0]:.3f}    |"
                  + "".join(f"{x:7.3f}" for x in own) + f"  {self_ratio[n, kind]:.3f}")
        if n == 1:
            # What ranking costs: the replies no right draft shortened.
            plain = [p for p in range(PROMPTS) if all(runs[1, r][p]["steps"] >= runs[0, r][p]["steps"] for r in rounds)]
            gone = [[runs[i, r][p]["at_ns"][-1] - runs[i, r][p]["at_ns"][0] for p in plain] for r in rounds for i in range(3)]
            if plain:
                whole = [sum(x) for x in gone]
                print(f"  on the {len(plain)} replies no draft shortened: " + "".join(
                    f"{(whole[k] + whole[k + 2]) / 2 / whole[k + 1]:7.3f}" for k in range(0, len(whole), 3)))
        print()

    def timed(name, bar, text, key, also=True):
        (middle, _), own = ratio[key], abs(self_ratio[key] - 1)
        verdict = "HOLDS" if middle - own >= bar and also else "FAILS" if middle + own < bar or not also else "NOT SHOWN"
        print(f"{name} {verdict}: {text} ({middle:.3f}, off against itself {own:.3f})")

    print(f"T1 {'HOLDS' if same[1] and same[4] else 'FAILS'}: the default changes no token of any reply, one stream or four")
    if width == "8bit":
        timed("T2", 1.10, "one stream: at least 1.10 times as fast, and faster in every round", (1, None), ratio[1, None][1] > 1)
    else:
        timed("T3", 1, "one stream: no slower", (1, None))
    for kind in KINDS:
        timed("T4", 0.98, f"one stream, {kind}: at most 2 percent slower", (1, kind))
    timed("T5", 0.98, "four streams: at most 2 percent slower", (4, None))
    print(f"T6 {'HOLDS' if max(opened.values()) <= 5 else 'FAILS'}: opening takes at most 5 seconds more ({max(opened.values()):.2f})")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "turns":
        turns(*sys.argv[2:])
    elif len(sys.argv) != 3:
        sys.exit(__doc__)
    else:
        print(prices(sys.argv[2])) if sys.argv[1] == "--prices" else read(*sys.argv[1:])
