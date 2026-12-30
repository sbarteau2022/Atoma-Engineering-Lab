# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Post-hoc perturbations of frozen recall. No refitting or test feedback."""

import csv
import json
import random
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from repair_study import BUDGET, freeze, neighbors, prompt, rank
from repair_tasks import mine, packed, signature, verify_rust


def perturb(bank):
    yield "original", bank
    for crate in sorted({m.crate for m in bank}):
        yield "drop-" + crate, [m for m in bank if m.crate != crate]
    for seed in range(32):
        copy = list(bank)
        random.Random(seed).shuffle(copy)
        yield f"order-{seed}", copy


def check_choices(p, records, choices, origins):
    if not 0 < len(choices) <= BUDGET or len(set(choices)) != len(choices):
        raise ValueError("invalid attempt budget")
    by_id = {m.source: m.plan for m in records}
    for plan in choices:
        if len(plan) != p.pattern.count("?") or signature(p.pattern, plan) != p.probes:
            raise ValueError("public test failure")
    for plan, (a, b, k) in origins.items():
        if (
            a == b
            or not 0 < k < len(plan)
            or plan not in choices
            or plan in by_id.values()
            or by_id[a][:k] + by_id[b][k - len(plan) :] != plan
        ):
            raise ValueError("invalid splice")


def main(path):
    train, test = mine()
    bank, weights, _, _ = freeze(train)
    if (
        packed({"memory": [asdict(m) for m in bank], "weights": weights})
        != (path / "frozen.json").read_bytes()
    ):
        raise ValueError("different bank")
    prompts = [prompt(t) for t in test]
    saved = {
        (r["task"], r["arm"]): r
        for r in json.loads((path / "predictions.json").read_bytes())
    }
    runs = {}
    cases = {(t.pattern, t.answer) for t in test}
    for label, subset in perturb(bank):
        hits = neighbors(subset, prompts, True)
        arms = defaultdict(list)
        for i, (p, (ids, _, _)) in enumerate(zip(prompts, hits, strict=True)):
            records = [subset[j] for j in ids]
            for arm in ("geometry", "audit_only", "splice_only", "dream"):
                choices, origins = rank(
                    p,
                    records,
                    weights if arm in ("audit_only", "dream") else {},
                    arm in ("splice_only", "dream"),
                )
                check_choices(p, records, choices, origins)
                if label == "original":
                    row = saved[i, arm]
                    if row["ids"] != ids or packed(row["proposals"]) != packed(
                        [{"plan": c, "splice": origins.get(c)} for c in choices]
                    ):
                        raise ValueError("prediction mismatch")
                cases.update((p.pattern, c) for c in choices)
                arms[arm].append(choices)
        runs[label] = arms
    with TemporaryDirectory() as tmp:
        truth = verify_rust(sorted(cases), Path(tmp))
    groups = defaultdict(Counter)
    for p, t in zip(prompts, test, strict=True):
        groups[p][t.answer] += 1
    print(
        "distinct prompts",
        len(groups),
        "hindsight top-3 ceiling",
        sum(v for g in groups.values() for _, v in g.most_common(BUDGET)),
    )
    with (path / "sensitivity.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "variation",
                "arm",
                "solved",
                "wins_vs_geometry",
                "losses_vs_geometry",
                "changed_lists",
                "gained_vs_original",
                "lost_vs_original",
            ]
        )
        baseline = {}
        for label, arms in runs.items():
            solved = {}
            for arm, lists in arms.items():
                hits = set()
                for i, (t, plans) in enumerate(zip(test, lists, strict=True)):
                    for c in plans:
                        exact = t.restore(c) == t.original
                        if exact != (truth[t.pattern, c] == truth[t.pattern, t.answer]):
                            raise ValueError("verifier mismatch")
                        if exact:
                            hits.add(i)
                solved[arm] = hits
                baseline.setdefault(arm, hits)
                changed = sum(
                    a != b for a, b in zip(lists, runs["original"][arm], strict=True)
                )
                w.writerow(
                    [
                        label,
                        arm,
                        len(hits),
                        len(hits - solved["geometry"]),
                        len(solved["geometry"] - hits),
                        changed,
                        len(hits - baseline[arm]),
                        len(baseline[arm] - hits),
                    ]
                )
            if label == "original":
                for i in sorted(solved["geometry"] - solved["dream"]):
                    t = test[i]
                    print(
                        i,
                        t.path,
                        t.line,
                        t.answer,
                        arms["dream"][i],
                        i in solved["audit_only"],
                        i in solved["splice_only"],
                    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
