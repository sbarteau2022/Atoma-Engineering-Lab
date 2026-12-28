#!/usr/bin/env python3
"""Reads the runs of packets DRAFT-M1 and DRAFT-ON (evidence/metal4/draft-m1/PREREG.txt, draft-on/PREREG.txt).

Usage: draft_read.py --prices RECORD     the table of the counted rule from a record of `parity verify-time`: a pass of
                                         each width and the step after a pass, medians over the three contexts, in
                                         hundredths of a single step; a width no number of right tokens pays for is out
       draft_read.py WIDTH DIR           DIR/<arm>-r<round>.jsonl, arms off, lookup, counted and mlxlm; the pass lines
       draft_read.py default WIDTH DIR   DIR/<streams>/<arm>-r<round>.jsonl, arms off, counted (the default) and mlxlm,
                                         one stream and four; the pass lines of DRAFT-ON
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


def together(runs, streams):
    tokens = time = 0
    for first in range(0, PROMPTS, streams):
        at = [x["at_ns"] for x in runs[first:first + streams]]
        tokens += sum(map(len, at)) - 1
        time += max(a[-1] for a in at) - min(a[0] for a in at)
    return 1e9 * tokens / time


def default(width, folder):
    """The pass lines O1 to O6."""
    arms, same, middle, least, steady, kinds, opened = ("off", "counted", "mlxlm"), {}, {}, {}, {}, {}, {}
    for n in (1, 4):
        runs, sums, opens = {}, {}, {}
        for arm in arms:
            for r in ROUNDS:
                with open(f"{folder}/{n}/{arm}-r{r}.jsonl", encoding="ascii") as f:
                    lines = [json.loads(line) for line in f]
                runs[arm, r] = [x for x in lines if "prompt" in x]
                opens[arm, r] = next((x for x in lines if "open_ns" in x), None)
                sums[arm, r] = next((x for x in lines if "passes" in x), None)
                if [x["prompt"] for x in runs[arm, r]] != list(range(PROMPTS)) or not all(x["tokens"] for x in runs[arm, r]):
                    sys.exit(f"draft_read: {n} streams, {arm} round {r} does not hold {PROMPTS} replies")
        said = [x["tokens"] for x in runs["off", 1]]
        if n == 1:
            alone = said
        rates = {arm: [together(runs[arm, r], n) for r in ROUNDS] for arm in arms}
        print(f"{width}, {n} at once: {sum(map(len, said))} tokens in {PROMPTS} replies")
        print("arm      tokens a second, by round       over off, by round    first token ms")
        for arm in arms:
            over = [a / b for a, b in zip(rates[arm], rates["off"])]
            first = statistics.median(x["at_ns"][0] / 1e6 for r in ROUNDS for x in runs[arm, r])
            print(f"{arm:8}" + "".join(f"{x:9.2f}" for x in rates[arm]) + "    " + "".join(f"{x:7.3f}" for x in over) + f"{first:14.1f}")
            if arm == "counted":
                middle[n], least[n] = statistics.median(over), min(over)
        steady[n] = max(rates["off"]) / min(rates["off"]) <= SWAY
        same[n] = all(x["tokens"] == t for a in arms[:2] for r in ROUNDS for x, t in zip(runs[a, r], said))
        print(f"replies of mlxlm equal to off: {sum(x['tokens'] == t for x, t in zip(runs['mlxlm', 1], said))} of {PROMPTS}; "
              f"of off alone and {n} at once: {sum(a == b for a, b in zip(alone, said))} of {PROMPTS}")
        for r in ROUNDS:
            s = sums["counted", r]
            print(f"round {r}: opened in {opens['off', r]['open_ns'] / 1e9:.2f} s off and {opens['counted', r]['open_ns'] / 1e9:.2f} s "
                  f"counted, which stated {opens['counted', r]['draft']}; {s['passes']} passes, {s['accepted']} of {s['drafted']} drafts right")
        opened[n] = statistics.median((opens["counted", r]["open_ns"] - opens["off", r]["open_ns"]) / 1e9 for r in ROUNDS)
        if n == 1:
            kinds = {k: statistics.median(rate(runs["counted", r], k) / rate(runs["off", r], k) for r in ROUNDS) for k in KINDS}
            print("counted over off by kind, median round: " + " ".join(f"{k} {v:.3f}" for k, v in kinds.items()))
        print()

    def line(name, holds, text, judged=True):
        print(f"{name} {'HOLDS' if holds else 'FAILS'}: {text}" if judged else f"{name} NOT JUDGED, off swayed: {text}")

    line("O1", same[1] and same[4], "the default changes no token of any reply, one stream or four")
    if width == "8bit":
        line("O2", middle[1] >= 1.10 and least[1] > 1, f"one stream: at least 1.10 times as fast ({middle[1]:.3f}) and faster in every round", steady[1])
    else:
        line("O3", middle[1] > 1, f"one stream: faster ({middle[1]:.3f})", steady[1])
    line("O4", min(kinds.values()) >= 0.98, f"no kind of prompt loses more than 2 percent (least {min(kinds.values()):.3f})", steady[1])
    line("O5", middle[4] >= 0.98, f"four streams: at most 2 percent slower ({middle[4]:.3f})", steady[4])
    line("O6", max(opened.values()) <= 5, f"opening takes at most 5 seconds more ({max(opened.values()):.2f})")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "default":
        default(*sys.argv[2:])
    elif len(sys.argv) != 3:
        sys.exit(__doc__)
    else:
        print(prices(sys.argv[2])) if sys.argv[1] == "--prices" else read(*sys.argv[1:])
