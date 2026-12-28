#!/usr/bin/env python3
"""The rule `ours-line` on the engine's own schedule, and what it does at every chance, for the served copy to match.

Usage: schedule.py PRICES any|priced REPLIES.npz[,REPLIES.npz...] OUT

The replay of LEFTOVERS-1 charges a pass that leaves the queued steps, but lets it start at once. The engine cannot:
behind a plain step the next one is running already. So a draft that is worth it there waits one step: the queued step
runs, none is queued behind it, and the rule is asked again. With `any` a line is drafted whole when no priced length
fits it (LEFTOVERS-1); with `priced` only lengths that have a price are drafted, as the MLX executor wants them.
OUT holds little-endian u32: the number of requests; of each its prompt and reply length, its prompt, 64 ids and 64
odds a reply token; then of each chance the line's length, the line, the tokens drafted and whether the step held.
Prints tokens a pass and tokens a step. No model runs and nothing is timed.

Provenance: written in this repository for packet SPEC-D8 (ONE_MIND.md section 3.7.21), 2026-12-28.
"""

import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as r  # noqa: E402


class Served(r.Prices):
    whole = True

    def choose(self, paths):
        if not self.whole:
            fits = max(n for n in self.of if n <= len(paths) + 1)
            del paths[fits - 1:], paths.odds[fits - 1:]
        return super().choose(paths)


def main(prices, lengths, files, out):
    arm, t, table = r.make("ours-line", True), r.Text(), Served(prices)
    table.whole = lengths == "any"
    requests = [q for f in files.split(",") for q in r.load(f)]
    data, chances, passes, tokens, steps = [len(requests)], [], 0, 0, 0.0
    for prompt, top, lp in requests:
        data += [len(prompt), len(top), *prompt]
        data += np.concatenate([np.array(top), np.array(lp)], 1).ravel().tolist()
        t.open(prompt)
        t.take(top[0])
        i, open_, queued = 1, collections.deque(), False
        while i < len(top):
            line = arm.draft(t, top[i - 1], lp[i - 1], table.most)
            whole = list(line[-1]) if line else []
            table.single = queued
            n = table.choose(line)
            hold = n > 1 and queued
            rows = 1 if hold else n
            chances += [len(whole), *whole, rows - 1, int(hold)]
            cost = table.of[table.rows(rows)] + (table.after if rows == 1 and not queued else 0)
            queued = rows == 1 and not hold and table.after > 0
            truth, took = [row[0] for row in top[i:i + r.DEEP + 1]], 1
            while took < rows and took < len(truth) and whole[took - 1] == truth[took - 1]:
                took += 1
            open_.append((i + len(truth), truth, arm.made))
            for row in top[i:i + took]:
                t.take(row)
            table.tokens, table.steps = table.tokens + took, table.steps + cost
            i, passes, tokens, steps = i + took, passes + 1, tokens + took, steps + cost
            while open_ and open_[0][0] <= i:
                arm.learn(*open_.popleft()[1:])
        t.close()
    np.array(data + chances, "<u4").tofile(out)
    print(f"requests={len(requests)} tokens={tokens} tokens_a_pass={tokens / passes:.3f} tokens_a_step={tokens / steps:.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[2] not in ("any", "priced"):
        sys.exit(__doc__)
    main(*sys.argv[1:])
