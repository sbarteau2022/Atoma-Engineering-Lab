# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Compare same-split training runs. Timing includes model and controller work."""

import json
import sys
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import mean


def report(paths):
    docs = [json.loads((path / "report.json").read_text()) for path in paths]
    if not docs or len({doc["data"] for doc in docs}) != 1:
        raise ValueError("expected same-split reports")
    if len({d["args"]["seed"] for d in docs}) != len(docs):
        raise ValueError("duplicate seeds")
    for key in ("epochs", "width", "fraction", "price", "audit_every"):
        if len({d["args"][key] for d in docs}) != 1:
            raise ValueError(f"unmatched setting {key}")
    print(
        "arm,accuracy_percent,nats,blocks_per_token,block_reduction_percent,cpu_us_per_token,mean_probes"
    )
    for name in sorted(docs[0]["runs"][0]):
        rows = [d["runs"][0][name] for d in docs]

        def metric(key, rows=rows):
            return mean(r["metrics"][key] for r in rows)

        cpu = mean(r["cpu_ns"] / r["metrics"]["n"] / 1000 for r in rows)
        print(
            f"{name},{100 * metric('accuracy'):.3f},{metric('nats'):.6f},{metric('blocks'):.3f},"
            f"{metric('block_saving') * 100:.2f},{cpu:.1f},{metric('audits'):.1f}"
        )
    data = json.loads((paths[0] / "rust.json").read_bytes())
    counts = Counter(t for row in data["train"] for t in row["tokens"][1:])
    transitions = {}
    for row in data["train"]:
        for x, y in pairwise(row["tokens"]):
            transitions.setdefault(x, Counter())[y] += 1
    pairs = [pair for row in data["test"] for pair in pairwise(row["tokens"])]
    hits = sum(
        (transitions.get(x) or counts).most_common(1)[0][0] == y for x, y in pairs
    )
    print(f"bigram,{100 * hits / len(pairs):.3f},,,,,")


if __name__ == "__main__":
    report([Path(p) for p in sys.argv[1:]])
