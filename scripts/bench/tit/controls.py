# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Cheap baselines. Fit separate first-order tables per corpus on s001-064."""

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

VOCAB = ("other", "file_read", "seam_walk", "yield_turn", "shell", "symbol_read")


def score(data, test):
    results = {}
    for c in ("c2", "c3"):
        seqs = [[x if x in VOCAB else "other" for x in s] for s in data[c]["sessions"]]
        history = Counter((x, y) for s in seqs[:64] for x, y in itertools.pairwise(s))
        freq = Counter(y for s in seqs[:64] for y in s[1:])
        majority = max(VOCAB, key=lambda x: freq[x])
        pairs = [
            (x, y)
            for s in (seqs[80:] if test else seqs[64:80])
            for x, y in itertools.pairwise(s)
        ]
        results[c] = {
            "count": len(pairs),
            "majority": sum(y == majority for x, y in pairs),
            "repeat": sum(y == x for x, y in pairs),
            "markov": sum(
                y == max(VOCAB, key=lambda z: history[x, z]) for x, y in pairs
            ),
            "nll": sum(
                math.log(
                    (sum(history[x, z] for z in VOCAB) + len(VOCAB))
                    / (history[x, y] + 1)
                )
                for x, y in pairs
            ),
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    print(json.dumps(score(json.loads(args.data.read_text()), args.test), indent=2))
