# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Aggregate matched routing and recall rows without pooling unlike budgets."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def groups(root, name, keys):
    result = defaultdict(list)
    with (root / name).open() as f:
        for row in csv.DictReader(f):
            result[tuple(row[k] for k in keys)].append(row)
    return sorted(result.items())


def summarize(root):
    with (root / "routing-summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "phase",
                "percent",
                "policy",
                "nats",
                "accuracy",
                "blocks_per_token",
                "full_nats",
                "shallow_nats",
            ]
        )
        for key, rows in groups(root, "audit.csv", ("phase", "percent", "policy")):
            blocks = {int(x["blocks"]) / int(x["tokens"]) for x in rows}
            if len(blocks) != 1:
                raise ValueError("mixed budgets")

            def avg(field, rows=rows):
                return round(mean(float(x[field]) for x in rows), 7)

            w.writerow(
                [
                    *key,
                    avg("nats"),
                    avg("accuracy"),
                    blocks.pop(),
                    avg("full"),
                    avg("shallow"),
                ]
            )
    with (root / "dream-summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        fields = [
            "covered",
            "correct",
            "top3",
            "search3",
            "backoff3",
            "spare3",
            "alternative_hit",
            "proposed_target",
        ]
        w.writerow(["policy", "subset", "windows", *fields])
        for key, rows in groups(root, "recall.csv", ("policy",)):
            for subset in ["all", "except_shell_triples"]:
                selected = [r for r in rows if subset == "all" or int(r["nontrivial"])]
                w.writerow(
                    [
                        *key,
                        subset,
                        len(selected),
                        *[sum(int(x[k]) for x in selected) for k in fields],
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summarize(parser.parse_args().root)
