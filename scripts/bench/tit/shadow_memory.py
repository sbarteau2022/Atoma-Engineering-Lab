# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Consolidate verified demonstrations and replay the frozen budget policy."""

import argparse
import json
from pathlib import Path

from repair_gate import decide
from repair_study import BINARY
from shadow_lab import SPLITS
from shadow_replay import challenge, rank, summary
from tiled_recall import query


def read(root, name):
    return json.loads((root / f"{name}.json").read_text())


def certified(task, score):
    if task["id"] != score["id"] or task["crate"] != score["crate"]:
        raise ValueError("source mismatch")
    answer = tuple(task["answer"])
    outcomes = {tuple(r["plan"]): r["outcome"] for r in score["runs"]}
    if len(outcomes) != len(score["runs"]) or outcomes.get(answer) != "passed":
        raise ValueError("conflicting or missing reference evidence")
    if not set(challenge(answer)) <= outcomes.keys():
        raise ValueError("missing challenge")
    valid = all(outcomes[p] == "failed" for p in challenge(answer))
    if score["eligible"] != valid:
        raise ValueError("inconsistent eligibility")
    return valid


def predict(bank, points):
    if len(bank) < 2 or len({m["id"] for m in bank}) != len(bank):
        raise ValueError("invalid memory bank")
    if len(bank) >= 10:
        results = query(BINARY, [m["point"] for m in bank], points)
    else:
        results = [(list(range(len(bank))), 0, False) for _ in points]
    if len(results) != len(points) or any(
        len(ids) != min(len(bank), 10) for ids, _, _ in results
    ):
        raise ValueError("invalid recall")
    return [rank(bank, ids) | {"checks": checks} for ids, checks, _ in results]


def consolidate(root):
    # No evaluation outcomes or prompts enter the persisted state.
    tasks = read(root, "tasks")
    bank = []
    gate = []
    for stage in ("learn", "gate"):
        expected = [
            t for t in tasks if t["crate"] in {"om-" + c for c in SPLITS[stage]}
        ]
        scores = read(root, stage + "-scores")
        if stage == "gate":
            predictions = predict(bank, [t["point"] for t in expected])
        for i, (t, s) in enumerate(zip(expected, scores, strict=True)):
            if s.get("excluded") and not s["eligible"] and not s["runs"]:
                if stage == "gate":
                    gate.append(s)
                continue
            eligible = certified(t, s)
            if stage == "learn":
                if eligible:
                    bank.append({k: t[k] for k in ["id", "crate", "point", "answer"]})
                continue
            p = predictions[i]
            answer = tuple(t["answer"])
            for arm in ("ordinary", "dream"):
                if s[arm] != (answer in p["awake"] + p[arm]):
                    raise ValueError("unreproducible gate score")
            gate.append(s)
    folds = summary(gate)["folds"]
    promote = decide(folds)
    if (
        read(root, "decision") != {**summary(gate), "promote": promote}
        or read(root, "bank") != bank
    ):
        raise ValueError("frozen state mismatch")
    return {"bank": bank, "folds": folds, "extra": "dream" if promote else "ordinary"}


def recall(state, points):
    if state["extra"] != ("dream" if decide(state["folds"]) else "ordinary"):
        raise ValueError("unauthorized budget change")
    rows = predict(state["bank"], points)
    return [{"awake": r["awake"], "extra": r[state["extra"]]} for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    state = consolidate(args.root)
    (args.root / "memory.json").write_text(json.dumps(state, indent=2) + "\n")
