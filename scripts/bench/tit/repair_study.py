# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Frozen four-arm transfer experiment on Atoma Rust predicates."""

import argparse
import csv
import itertools
import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from repair_tasks import OPS, PIN, ROOT, digest, mine, packed, signature, verify_rust
from tiled_recall import query

BUDGET = 3
BINARY = ROOT / "target/debug/om-reuse"
ARMS = (
    "cold",
    "replay",
    "geometry",
    "dream",
    "splice_only",
    "audit_only",
    "flat_dream",
    "shuffled",
)


@dataclass(frozen=True)
class Prompt:
    pattern: str
    probes: tuple
    point: tuple


@dataclass(frozen=True)
class Memory:
    prompt: Prompt
    plan: tuple
    crate: str
    source: str


def prompt(task):
    n = len(task.spans)
    signs = signature(task.pattern, task.answer)
    # The only solver inputs are structure, three public unit tests, and
    # a numeric-operand cue. No file, offsets or unmasked text are passed.
    numeric = sum(bool(re.search(r"\d", s)) for s in task.masked) / len(task.masked)
    x = 2 * task.pattern.count("&&") / (n - 1) + numeric
    y = sum(w * v for w, v in zip((1, 2, 1), signs, strict=True))
    return Prompt(task.pattern, signs, (x, y, 2.0 ** (n - 2)))


def static(plan):
    return (
        len(set(plan)),
        sum(a != b for a, b in itertools.pairwise(plan)),
        tuple(OPS.index(op) for op in plan),
    )


@cache
def menu(pattern, probes):
    plans = itertools.product(OPS, repeat=pattern.count("?"))
    return tuple(
        sorted((p for p in plans if signature(pattern, p) == probes), key=static)
    )


def neighbors(bank, prompts, geometric):
    points = [m.prompt.point for m in bank]
    queries = [p.point for p in prompts]
    if geometric:
        result = query(BINARY, points, queries)
        if len(result) != len(prompts) or any(
            len(set(ids)) != 10 or any(i < 0 or i >= len(bank) for i in ids)
            for ids, _, _ in result
        ):
            raise ValueError("malformed Rust retrieval")
        return result
    return [
        (
            sorted(range(len(bank)), key=lambda i: math.dist(points[i], p))[:10],
            len(bank),
            False,
        )
        for p in queries
    ]


def splices(records, n):
    # Only join prefixes and suffixes from different source files.
    out = {}
    for a, b in itertools.permutations(records, 2):
        if a.source == b.source:
            continue
        for cut in range(1, n):
            if len(a.plan) >= cut and len(b.plan) >= n - cut:
                out.setdefault(
                    a.plan[:cut] + b.plan[cut - n :], (a.source, b.source, cut)
                )
    return out


def rank(prompt, records, trust, splice):
    allowed = menu(prompt.pattern, prompt.probes)
    n = prompt.pattern.count("?")
    whole = Counter()
    parts = [Counter() for _ in range(n)]
    for mem in records:
        weight = trust.get(mem.source, 1.0)
        whole[mem.plan] += weight
        for i in range(min(n, len(mem.plan))):
            parts[i][mem.plan[i]] += weight
            parts[-i - 1][mem.plan[-i - 1]] += weight
    joined = splices(records, n) if splice else {}

    def score(p):
        bonus = 0
        if p in joined:
            bonus = sum(parts[i][op] for i, op in enumerate(p)) / (2 * n)
        return whole[p] + bonus

    # Stable ties preserve exactly the same cold prior in all policies.
    choices = sorted(allowed, key=score, reverse=True)[:BUDGET]
    return choices, {p: joined[p] for p in choices if p in joined and p not in whole}


def sleep(bank):
    # Do not use the held crate's own observations to retrieve candidates.
    # Replay only in the learning bank, counting both hits and contradictions.
    stats = defaultdict(Counter)
    offline = Counter()
    confirmed = set()
    for held in sorted({m.crate for m in bank}):
        sources = [m for m in bank if m.crate != held]
        cases = [m for m in bank if m.crate == held]
        hits = neighbors(sources, [m.prompt for m in cases], True)
        for case, (ids, checked, _) in zip(cases, hits, strict=True):
            records = [sources[i] for i in ids]
            offline["lookups"] += 1
            offline["candidate_checks"] += checked
            proposals, origins = rank(case.prompt, records, {}, True)
            offline["speculative_proposals"] += len(origins)
            if case.plan in origins:
                confirmed.add((case.source, case.plan))
            for i, mem in enumerate(records):
                if len(mem.plan) == len(case.plan):
                    stats[mem.source]["trials"] += 1
                    stats[mem.source]["hits"] += int(mem.plan == case.plan)
                # Counterfactual deletion, with no replacement neighbour.
                without, _ = rank(case.prompt, records[:i] + records[i + 1 :], {}, True)
                gain = int(case.plan in proposals) - int(case.plan in without)
                stats[mem.source]["marginal"] += gain
                offline["deletions"] += 1
                offline["helpful"] += int(gain > 0)
                offline["harmful"] += int(gain < 0)
    offline["reconstructed_cases"] = len(confirmed)
    weights = {}
    for mem in bank:
        s = stats[mem.source]
        reliability = (s["hits"] + 1) / (s["trials"] + 2)
        weights[mem.source] = round(
            2 * reliability * 2 ** max(-2, min(2, s["marginal"])), 8
        )
    return weights, dict(offline), dict(stats)


def freeze(train):
    bank = [
        Memory(prompt(t), t.answer, t.crate, f"m{i:03}") for i, t in enumerate(train)
    ]
    weights, offline, stats = sleep(bank)
    return bank, weights, offline, stats


def propose(bank, weights, prompts):
    flat = neighbors(bank, prompts, False)
    well = neighbors(bank, prompts, True)
    # A control preserves the length and frequency of whole trajectories.
    scrambled = list(bank)
    rng = random.Random(17)
    for n in range(2, 5):
        indices = [i for i, m in enumerate(bank) if len(m.plan) == n]
        plans = [bank[i].plan for i in indices]
        rng.shuffle(plans)
        for i, p in zip(indices, plans, strict=True):
            m = bank[i]
            scrambled[i] = Memory(m.prompt, p, m.crate, m.source)
    for i, p in enumerate(prompts):
        for arm in ARMS:
            ids, checked, changed = (flat if arm in ("replay", "flat_dream") else well)[
                i
            ]
            if arm == "cold":
                ids, checked, changed = [], 0, False
            source = scrambled if arm == "shuffled" else bank
            records = [source[j] for j in ids]
            trust = weights if arm in ("dream", "audit_only", "flat_dream") else {}
            splice = arm in ("dream", "splice_only", "flat_dream", "shuffled")
            choices, origins = rank(p, records, trust, splice)
            yield {
                "task": i,
                "arm": arm,
                "ids": ids,
                "checked": checked,
                "order_changed": changed,
                "proposals": [
                    {"plan": plan, "splice": origins.get(plan)} for plan in choices
                ],
            }


def paired(rows, arm, base):
    groups = defaultdict(list)
    for task in sorted({r["task"] for r in rows}):
        pair = {r["arm"]: r for r in rows if r["task"] == task}
        groups[pair[arm]["crate"]].append(pair[arm]["solved"] - pair[base]["solved"])
    rng = random.Random(17)
    diffs = [d for v in groups.values() for d in v]
    means = sorted(
        statistics.mean(
            d for v in rng.choices(list(groups.values()), k=len(groups)) for d in v
        )
        for _ in range(5000)
    )
    return {
        "wins": diffs.count(1),
        "losses": diffs.count(-1),
        "ties": diffs.count(0),
        "delta": statistics.mean(diffs),
        "bootstrap": [means[125], means[4874]],
    }


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    train, test = mine()
    if {t.crate for t in train} & {t.crate for t in test} or len(
        {t.masked for t in train + test}
    ) != 200:
        raise ValueError("contamination")
    manifest = {
        "pin": PIN,
        "learn": [t.manifest() for t in train],
        "test": [t.manifest() for t in test],
    }
    (out / "split.json").write_bytes(packed(manifest))
    with TemporaryDirectory() as tmp:
        # Verify demonstrations before the first replay.
        reference = verify_rust(
            sorted({(t.pattern, t.answer) for t in train}), Path(tmp)
        )
        for t in train:
            if (
                t.restore(t.answer) != t.original
                or (t.pattern, t.answer) not in reference
            ):
                raise ValueError("invalid demonstration")
    bank, weights, offline, stats = freeze(train)
    frozen = packed({"memory": [asdict(m) for m in bank], "weights": weights})
    (out / "frozen.json").write_bytes(frozen)
    (out / "audit.json").write_bytes(packed(stats))
    predictions = list(propose(bank, weights, [prompt(t) for t in test]))
    (out / "predictions.json").write_bytes(packed(predictions))
    # Only now expose full evaluation answers to the scorer.
    cases = {(t.pattern, t.answer) for t in test}
    for row in predictions:
        for attempt in row["proposals"]:
            cases.add((test[row["task"]].pattern, attempt["plan"]))
    with TemporaryDirectory() as tmp:
        truth = verify_rust(sorted(cases), Path(tmp))
    learned = {m.plan for m in bank}
    rows = []
    for row in predictions:
        i = row["task"]
        t = test[i]
        hit = novel = joined = 0
        for j, attempt in enumerate(row["proposals"], 1):
            plan = attempt["plan"]
            exact = t.restore(plan) == t.original
            if exact != (truth[t.pattern, plan] == truth[t.pattern, t.answer]):
                raise ValueError("semantic/byte verifier disagreement")
            if exact:
                hit = j
                novel = int(plan not in learned)
                joined = int(attempt["splice"] is not None)
                break
        rows.append(
            {
                "task": i,
                "crate": t.crate,
                "arity": len(t.answer),
                "arm": row["arm"],
                "solved": int(hit > 0),
                "first": int(hit == 1),
                "attempts": hit or len(row["proposals"]),
                "checks": row["checked"],
                "order_changed": int(row["order_changed"]),
                "novel": novel,
                "joined": joined,
                "new_join": novel * joined,
            }
        )
    with (out / "results.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "split": digest(packed(manifest)),
        "frozen": digest(frozen),
        "offline": offline,
        "prediction_digest": digest(packed(predictions)),
        "rust_cases": len(cases),
        "learning_crates": len({t.crate for t in train}),
        "test_crates": len({t.crate for t in test}),
        "unseen_plans": sum(t.answer not in learned for t in test),
        "arms": {},
    }
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        results = {
            k: sum(r[k] for r in subset)
            for k in (
                "solved",
                "first",
                "attempts",
                "checks",
                "order_changed",
                "novel",
                "joined",
                "new_join",
            )
        }
        results["bytes"] = (
            0
            if arm == "cold"
            else (
                len(frozen)
                if arm in ("dream", "flat_dream", "audit_only")
                else len(packed({"memory": [asdict(m) for m in bank]}))
            )
        )
        results["vs_cold"] = paired(rows, arm, "cold")
        summary["arms"][arm] = results
    summary["dream_vs_geometry"] = paired(rows, "dream", "geometry")
    summary["dream_vs_replay"] = paired(rows, "dream", "replay")
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
