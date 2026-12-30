# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Aggregate paired sessions and seeds. Fail closed on mixed inputs or unmatched controls."""

import json
import sys
from pathlib import Path
from statistics import mean


def aggregate(reports):
    if not reports:
        raise ValueError("no reports")
    seeds = set()
    stats = {}
    for report in reports:
        if report["sha256"] != reports[0]["sha256"]:
            raise ValueError("different input data")
        for k in ("epochs", "test", "fraction", "price", "width", "audit_every"):
            if report["args"][k] != reports[0]["args"][k]:
                raise ValueError(f"different {k}")
        seed = report["args"]["seed"]
        if seed in seeds:
            raise ValueError("repeated seed")
        seeds.add(seed)
        rows = report["rows"]
        expected = [
            (r["corpus"], r["sid"], r["count"]) for r in rows if r["arm"] == "A"
        ]
        if len(expected) != 32 or len(set(expected)) != 32:
            raise ValueError("missing sessions")
        for arm in report["summary"]:
            a = [r for r in rows if r["arm"] == arm]
            if [(r["corpus"], r["sid"], r["count"]) for r in a] != expected:
                raise ValueError("unpaired sessions")
            if arm == "periodic" and [r["blocks"] for r in a] != [
                r["blocks"] for r in rows if r["arm"] == "B"
            ]:
                raise ValueError("unmatched periodic quota")
            for group in ("both", "c2", "c3"):
                g = [r for r in a if group == "both" or r["corpus"] == group]
                n = sum(r["count"] for r in g)
                metrics = {
                    k: sum(r[k] for r in g) / n
                    for k in ("correct", "nll", "blocks", "ns")
                }
                stats.setdefault((group, arm), []).append(metrics)
    if any(len(v) != len(seeds) for v in stats.values()):
        raise ValueError("unmatched arms")
    return stats


if __name__ == "__main__":
    records = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
    results = aggregate(records)
    print("group,arm,accuracy_pct,nats,blocks_per_event,block_saving_pct,us_per_event")
    for (group, arm), metrics in sorted(results.items()):
        acc, nll, blocks, ns = [
            mean(row[k] for row in metrics) for k in ("correct", "nll", "blocks", "ns")
        ]
        print(
            f"{group},{arm},{100 * acc:.3f},{nll:.6f},{blocks:.3f},{100 * (1 - blocks / 4):.2f},{ns / 1000:.2f}"
        )
