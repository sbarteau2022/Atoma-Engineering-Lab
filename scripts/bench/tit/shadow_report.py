# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Independent replay check for a saved shadow experiment."""

import sys
from collections import Counter
from pathlib import Path

from repair_tasks import packed
from shadow_lab import SPLITS
from shadow_memory import certified, consolidate, predict, read, recall
from shadow_replay import save, summary


def verify(root):
    state = consolidate(root)
    if state != read(root, "memory"):
        raise ValueError("changed memory")
    tasks = read(root, "tasks")
    baselines = read(root, "baseline")
    if len({t["masked"] for t in tasks}) != len(tasks):
        raise ValueError("duplicate task")
    report = {
        "state_bytes": len(packed(state)),
        "bank_size": len(state["bank"]),
        "policy": state["extra"],
    }
    for stage, crates in SPLITS.items():
        rows = read(root, stage + "-scores")
        targets = [t for t in tasks if t["crate"][3:] in crates]
        runs = [r for s in rows for r in s["runs"]]
        counts = Counter(
            s.get("excluded", "qualified" if s["eligible"] else "challenge")
            for s in rows
        )
        report[stage] = {
            "exclusions_and_passes": dict(counts),
            "runs": len(runs),
            "seconds": round(sum(r["seconds"] for r in runs), 3),
            "timeouts": sum(r["outcome"] == "timeout" for r in runs),
        }
        if stage != "learn":
            points = [t["point"] for t in targets]
            proposals = predict(state["bank"], points)
            saved = read(root, stage + "-predictions")
            if packed(
                {t["id"]: p for t, p in zip(targets, proposals, strict=True)}
            ) != packed(saved):
                raise ValueError("proposal drift")
            selected = recall(state, points)
        hits = 0
        for i, (t, s) in enumerate(zip(targets, rows, strict=True)):
            if t["id"] != s["id"] or t["crate"] != s["crate"]:
                raise ValueError("misaligned task")
            if s.get("excluded"):
                if s["eligible"] or s["runs"]:
                    raise ValueError("credited exclusion")
                continue
            valid = certified(t, s)
            if not s["tests"] or not set(s["tests"]) <= {
                n for n, ignored in baselines[t["crate"]] if not ignored
            }:
                raise ValueError("unmatched test")
            if stage == "learn":
                continue
            p = proposals[i]
            ans = tuple(t["answer"])
            tried = {tuple(r["plan"]): r["outcome"] for r in s["runs"]}
            for k in ("awake", "ordinary", "dream"):
                plans = set(p["awake"] + p[k])
                if (
                    len(plans) != (3 if k == "awake" else 6)
                    or not plans <= tried.keys()
                    or s[k] != (ans in plans)
                ):
                    raise ValueError("missing evidence or incorrect hit")
            hits += int(valid and ans in selected[i]["awake"] + selected[i]["extra"])
        if stage == "test" and read(root, "outcome") != {
            **summary(rows),
            "selected": hits,
        }:
            raise ValueError("selection drift")
    save(root, "verification", report)
    return report


if __name__ == "__main__":
    print(verify(Path(sys.argv[1])))
