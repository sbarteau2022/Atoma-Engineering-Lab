#!/usr/bin/env python3
"""After the reading of LEFTOVERS-1, exploratory: is the next token foretold where nothing repeats, and do replies loop?

Usage: guess.py FIT.npz[,FIT.npz...] READ.npz
Goes through every place of the READ replies, one token at a time and with no passes, from the counts and the history
that the FIT requests leave. Prints how often the next token is the one `copy` offers, the first `ours` offers and among
its first three: over all places, then over those where no run of two or more tokens before the place was seen earlier
in the request. Then the share of each reply that ends a run of 16 tokens the reply already held, largest first.

Provenance: written in this repository for trial LEFTOVERS-1 (ONE_MIND.md section 3.7.20), 2026-12-28.
"""

import sys

import replay


def walk(ours, copy, text, requests):
    count = [[0] * 4, [0] * 4]
    for prompt, top, lp in requests:
        text.open(prompt)
        text.take(top[0])
        for i in range(1, len(top)):
            new = text.own.longest(text.text[-replay.ORDER:])[0] < 2
            right = top[i][0]
            ours.draft(text, top[i - 1], lp[i - 1], 2)
            offers = [token for _, token, _ in ours.made[0][1]]
            line = copy.draft(text, None, None, 2)
            hits = 1, line[:1] == [(right,)], offers[:1] == [right], right in offers[:3]
            for row in count[:1 + new]:
                for j, hit in enumerate(hits):
                    row[j] += hit
            ours.learn([right], ours.made)
            text.take(top[i])
        text.close()
    return count


def loops(top):
    said, seen, again = [row[0] for row in top], set(), 0
    for i in range(16, len(said) + 1):
        run = tuple(said[i - 16:i])
        again += run in seen
        seen.add(run)
    return again / len(said)


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ours, copy, text = replay.make("ours", False), replay.make("copy", False), replay.Text()
    for path in sys.argv[1].split(","):
        walk(ours, copy, text, replay.load(path))
    requests = replay.load(sys.argv[2])
    kind = sys.argv[2].rsplit("/", 1)[-1][:-4]
    for name, (n, line, first, three) in zip(("all", "nothing repeats"), walk(ours, copy, text, requests)):
        print("%-10s %-15s places %5d copy %.3f ours %.3f ours_in_three %.3f" % (
            kind, name, n, line / n, first / n, three / n))
    print("%-10s loops %s" % (kind, " ".join("%.2f" % x for x in sorted(map(loops, (r[1] for r in requests)))[:-7:-1])))


if __name__ == "__main__":
    main()
