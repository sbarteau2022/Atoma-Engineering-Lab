# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Hold the measured alternatives fixed and stress all 720 operator orders."""

import itertools
import sys
from pathlib import Path

import numpy as np

from repair_tasks import OPS
from shadow_challenge import sampler
from shadow_memory import read
from shadow_replay import save


def grid(rows):
    ids = list(dict.fromkeys(r["id"] for r in rows))
    perms = list(itertools.permutations(OPS))
    index = {i: {tuple(r["plan"]): r for r in rows if r["id"] == i} for i in ids}
    if (
        any(
            len(v) != 36 or sum(r["exact"] for r in v.values()) != 1
            for v in index.values()
        )
        or len(rows) != len(ids) * 36
    ):
        raise ValueError("incomplete challenge matrix")
    return np.asarray(
        [
            [
                [
                    v[p]["green"]
                    for p in itertools.product(order, repeat=2)
                    if not v[p]["exact"]
                ]
                for v in index.values()
            ]
            for order in perms
        ]
    )


def stress(rows):
    role = sampler()
    events = grid(rows)
    n = events.shape[1]
    result = {}
    for m in (4, 8, 16):
        counts = {}
        for arm in role.ARMS1[:5]:
            masks = np.array(
                [role.keeps(arm, n * 35, m, k) for k in range(32)]
            ).reshape(32, n, 35)
            counts[arm] = np.array(
                [(events & mask).any(axis=2).sum(axis=1) for mask in masks]
            ).mean(axis=0)
        others = np.maximum.reduce([v for k, v in counts.items() if k != "golden"])
        result[m] = {
            "orders": len(events),
            "means": {k: float(v.mean()) for k, v in counts.items()},
            "golden_strict_best": int((counts["golden"] > others).sum()),
            "golden_beats_hash": int((counts["golden"] > counts["hash"]).sum()),
        }
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    save(root, "order", stress(read(root, "challenges")))
