# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Exploratory promotion decision. Read only the learning bank."""

import json
import sys
from pathlib import Path

from repair_study import Memory, Prompt, neighbors, rank, sleep


def decide(folds):
    # A single productive crate must not be able to reverse the decision.
    margins = [f["wins"] - f["losses"] for f in folds]
    return len(margins) >= 2 and sum(margins) > max(0, max(margins))


def partitions(bank):
    if len({m.source for m in bank}) != len(bank):
        raise ValueError("duplicate source")
    for crate in sorted({m.crate for m in bank}):
        train = [m for m in bank if m.crate != crate]
        held = [m for m in bank if m.crate == crate]
        yield crate, train, held


def assess(bank):
    folds = []
    for crate, train, held in partitions(bank):
        # Relearn trust inside each outer fold. Global weights would leak.
        weights, _, _ = sleep(train)
        hits = neighbors(train, [m.prompt for m in held], True)
        margins = []
        for m, (ids, _, _) in zip(held, hits, strict=True):
            records = [train[i] for i in ids]
            base, _ = rank(m.prompt, records, {}, False)
            dream, _ = rank(m.prompt, records, weights, True)
            margins.append(int(m.plan in dream) - int(m.plan in base))
        folds.append(
            {
                "crate": crate,
                "wins": margins.count(1),
                "losses": margins.count(-1),
                "ties": margins.count(0),
            }
        )
    return {"promote": decide(folds), "folds": folds}


if __name__ == "__main__":
    raw = json.loads(Path(sys.argv[1]).read_bytes())["memory"]
    bank = []
    for r in raw:
        p = r["prompt"]
        bank.append(
            Memory(
                Prompt(p["pattern"], tuple(p["probes"]), tuple(p["point"])),
                tuple(r["plan"]),
                r["crate"],
                r["source"],
            )
        )
    print(json.dumps(assess(bank), indent=2))
