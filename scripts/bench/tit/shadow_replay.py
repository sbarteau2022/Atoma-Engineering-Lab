# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""A fixed awake prefix, separate speculative slots and validation-only promotion."""

import itertools
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from repair_gate import decide
from repair_study import BINARY
from repair_tasks import OPS, PIN, ROOT
from shadow_lab import INVERT, SPLITS, baseline, build, execute, instrument
from tiled_recall import query

ALL = list(itertools.product(OPS, repeat=2))


def rank(bank, ids):
    if len(ids) != len(set(ids)) or any(i < 0 or i >= len(bank) for i in ids):
        raise ValueError("bad neighbors")
    local = [bank[i] for i in ids]
    votes = Counter(tuple(r["answer"]) for r in local)
    prior = Counter(tuple(r["answer"]) for r in bank)
    order = sorted(ALL, key=lambda p: (-votes[p], -prior[p]))
    awake = order[:3]
    support = defaultdict(set)
    origins = {}
    for a, b in itertools.permutations(local, 2):
        if a["id"] == b["id"]:
            continue
        p = (a["answer"][0], b["answer"][1])
        if p in awake or votes[p]:
            continue
        support[p].add((a["crate"], b["crate"]))
        origins.setdefault(p, (a["id"], b["id"]))
    bonus = sorted(order[3:], key=lambda p: -len(support[p]))[:3]
    return {
        "awake": awake,
        "ordinary": order[3:6],
        "dream": bonus,
        "sources": [origins.get(p) for p in bonus],
        "unanimous": votes[awake[0]] == len(ids),
        "neighbors": [r["id"] for r in local],
    }


def flag(i, plan):
    return f"{i}:" + "".join(str(OPS.index(o)) for o in plan)


def challenge(answer):
    a, b = answer
    return [(INVERT[a], b), (a, INVERT[b])]


def save(root, name, value):
    (root / (name + ".json")).write_text(json.dumps(value, indent=2) + "\n")


def check_run(key, result, names, expected):
    if result in ("passed", "failed") and names != expected:
        raise ValueError("test drift")
    if result not in ("passed", "failed", "timeout"):
        raise ValueError(f"invalid transcript for {key}")


def audit(root, binary, expected, t, plans):
    evidence = {}
    for p in dict.fromkeys(plans):
        key = flag(t["id"], p)
        result, names, secs = execute(
            root, binary, key, subset=[n for n, _ in expected]
        )
        check_run(key, result, names, expected)
        evidence[p] = (result, secs)
    return evidence


def stage(root, part, tasks, bank, baselines):
    crates = ["om-" + s for s in SPLITS[part]]
    rows = [t for t in tasks if t["crate"] in crates]
    proposals = {}
    if part != "learn":
        if len(bank) < 2:
            raise ValueError("insufficient audited sources")
        hits = (
            query(BINARY, [r["point"] for r in bank], [t["point"] for t in rows])
            if len(bank) >= 10
            else [(list(range(len(bank))), 0, False) for _ in rows]
        )
        for t, (ids, checks, _) in zip(rows, hits, strict=True):
            if len(ids) != min(10, len(bank)):
                raise ValueError("wrong neighbor count")
            proposals[t["id"]] = rank(bank, ids) | {"checks": checks}
        save(root, part + "-predictions", proposals)
    scores = []
    for crate in crates:
        if not baselines[crate]:
            scores.extend(
                {
                    "id": t["id"],
                    "crate": crate,
                    "eligible": False,
                    "excluded": "baseline",
                    "runs": [],
                }
                for t in rows
                if t["crate"] == crate
            )
            continue
        binary = build(root, crate)
        baseline_names = [tuple(pair) for pair in baselines[crate]]
        coverage = {}
        status, names, _ = execute(root, binary, trace=coverage)
        if status != "passed" or names != baseline_names:
            raise ValueError("baseline drift " + crate)
        for t in rows:
            if t["crate"] != crate:
                continue
            reached = coverage.get(t["id"], set())
            expected = [
                (n, ignored)
                for n, ignored in baseline_names
                if n in reached and not ignored
            ]
            if len(expected) != len(reached):
                raise ValueError("unmatched test marker")
            if not reached:
                scores.append(
                    {
                        "id": t["id"],
                        "crate": crate,
                        "eligible": False,
                        "excluded": "no trace",
                        "runs": [],
                    }
                )
                continue
            answer = tuple(t["answer"])
            probes = challenge(answer)
            rec = proposals.get(t["id"], {})
            trials = [answer, *probes]
            for k in ("awake", "ordinary", "dream"):
                trials.extend(rec.get(k, []))
            evidence = audit(root, binary, expected, t, trials)
            if evidence[answer][0] != "passed":
                raise ValueError("reference failed")
            eligible = all(evidence[p][0] == "failed" for p in probes)
            score = {
                "id": t["id"],
                "crate": crate,
                "eligible": eligible,
                "tests": sorted(reached),
                "runs": [
                    {"plan": p, "outcome": v, "seconds": s}
                    for p, (v, s) in evidence.items()
                ],
            }
            if rec:
                for arm in ("awake", "ordinary", "dream"):
                    score[arm] = answer in rec["awake"] + rec[arm]
                score["unanimous"] = rec["unanimous"]
                score["wrong_first"] = answer != rec["awake"][0]
                score["wrong_green"] = sum(
                    p != answer and evidence[p][0] == "passed" for p in set(trials[3:])
                )
                score["wrong_tried"] = len(set(trials[3:]) - {answer})
                score["joined"] = any(
                    p == answer and origin is not None
                    for p, origin in zip(rec["dream"], rec["sources"], strict=True)
                )
                score["novel"] = score["joined"] and all(
                    tuple(m["answer"]) != answer for m in bank
                )
            scores.append(score)
            save(root, part + "-scores", scores)
        print(part, crate, len(scores), sum(r["eligible"] for r in scores), flush=True)
    save(root, part + "-scores", scores)
    return scores


def summary(scores):
    eligible = [s for s in scores if s["eligible"]]
    folds = []
    for c in sorted({s["crate"] for s in scores}):
        margins = [
            int(s["dream"]) - int(s["ordinary"]) for s in eligible if s["crate"] == c
        ]
        folds.append(
            {
                "crate": c,
                "wins": margins.count(1),
                "losses": margins.count(-1),
                "ties": margins.count(0),
            }
        )
    return {
        "total": len(scores),
        "eligible": len(eligible),
        "folds": folds,
        "unanimous_errors": sum(s["unanimous"] and s["wrong_first"] for s in eligible),
        **{
            k: sum(s[k] for s in eligible)
            for k in [
                "awake",
                "ordinary",
                "dream",
                "joined",
                "novel",
                "wrong_green",
                "wrong_tried",
                "unanimous",
            ]
        },
    }


def replay(root, tasks):
    baselines = json.loads((root / "baseline.json").read_text())
    learning = stage(root, "learn", tasks, [], baselines)
    bank = [
        {k: tasks[s["id"]][k] for k in ["id", "crate", "point", "answer"]}
        for s in learning
        if s["eligible"]
    ]
    save(root, "bank", bank)
    gate = summary(stage(root, "gate", tasks, bank, baselines))
    gate["promote"] = decide(gate["folds"])
    save(root, "decision", gate)
    print("decision", gate, flush=True)
    test = summary(stage(root, "test", tasks, bank, baselines))
    test["selected"] = test["dream" if gate["promote"] else "ordinary"]
    save(root, "outcome", test)
    print(test)


def main(root):
    root.mkdir()
    (root / "repo").mkdir()
    (root / "build").mkdir()
    with subprocess.Popen(
        ["git", "archive", PIN], cwd=ROOT, stdout=subprocess.PIPE
    ) as proc:
        subprocess.run(
            ["tar", "-x", "-C", root / "repo"], stdin=proc.stdout, check=True
        )
        if proc.wait():
            raise RuntimeError("archive failed")
    baseline(root)
    replay(root, instrument(root))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
