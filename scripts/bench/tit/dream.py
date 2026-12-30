# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Offline, tool names only. Recombine observed paths and challenge confident recalls."""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from extract import ROOT, extract

HORIZON = 3
CONTEXT = 4
HIGH = 0.75
# A retained diff is weak evidence. Drift says nothing about quality.
QUALITY = {
    "applied": 1.0,
    "merged": 0.75,
    "left-out-checks": 0.0,
    "left-out-drift": 0.5,
    "taken-out-drift": 0.5,
}


@dataclass(frozen=True)
class Episode:
    sid: str
    task: str
    crate: str
    status: str
    tools: tuple


def episodes():
    root = ROOT / "evidence/mem/corpus-c3"
    calls = extract(root / "sessions.tar.xz")
    rows = []
    for line in (root / "APPLIED.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        sid, status, task, crate, *_ = line.split()
        if sid != f"s{len(rows) + 1:03}" or status not in QUALITY:
            raise ValueError("invalid session status")
        rows.append(Episode(sid, task, crate, status, tuple(calls[len(rows)])))
    if len(rows) != 96:
        raise ValueError("missing sessions")
    return rows


def windows(ep, horizon=HORIZON):
    for i in range(CONTEXT, len(ep.tools) - horizon + 1):
        yield (ep.task, ep.tools[i - CONTEXT : i]), ep.tools[i : i + horizon]


def observe(rows, horizon=HORIZON, weighted=True):
    # Each session has at most one vote per state, even in long repeated loops.
    table = defaultdict(Counter)
    witnesses = defaultdict(set)
    for ep in rows:
        weight = QUALITY[ep.status] if weighted else 1.0
        if not weight:
            continue
        local = defaultdict(Counter)
        for key, path in windows(ep, horizon):
            local[key][path] += 1
        for key, hist in local.items():
            for path, count in hist.items():
                table[key][path] += weight * count / hist.total()
                witnesses[key, path].add(ep.sid)
    return table, witnesses


def compose(start, edges, sources):
    # Search only witnessed edges at identical task and suffix states.
    frontier = [((), 1.0, ())]
    task, context = start
    for _ in range(HORIZON):
        new = []
        for path, mass, trace in frontier:
            key = (task, (context + path)[-CONTEXT:])
            hist = edges.get(key, {})
            for event, count in hist.items():
                new.append(
                    (
                        path + event,
                        mass * count / hist.total(),
                        trace + (sources[key, event],),
                    )
                )
        frontier = sorted(new, key=lambda item: (-item[1], item[0]))[:32]
    # No single source can supply every edge of these paths.
    return {
        p: (prob, trace) for p, prob, trace in frontier if not set.intersection(*trace)
    }


def winner(hist):
    if not hist:
        return None, 0.0
    path = min(hist, key=lambda p: (-hist[p], p))
    return path, hist[path] / hist.total()


def sleep(bank, challenge):
    ids = [e.sid for e in bank + challenge]
    if len(set(ids)) != len(ids):
        raise ValueError("session reused")
    recall, _ = observe(bank)
    edges, sources = observe(bank, 1)
    replay, witness = observe(challenge)
    # Remove each entire source crate in turn to expose single-source dependence.
    omissions = {
        c: observe([e for e in bank if e.crate != c])[0]
        for c in sorted({e.crate for e in bank})
    }
    proposals = {}
    findings = []
    guarded = {}
    combined = {}
    for key in sorted(edges):
        base = recall.get(key, Counter())
        best, confidence = winner(base)
        high = confidence >= HIGH
        failures = {
            c: winner(t.get(key))[0]
            for c, t in omissions.items()
            if high and winner(t.get(key))[0] != best
        }
        fragile = bool(failures)
        evidence = replay.get(key, Counter())
        counterexamples = [
            (path, sorted(witness[key, path])) for path in evidence if path != best
        ]
        contradicted = high and bool(counterexamples)
        # Counterexamples reduce trust. Positive repetitions never mint extra votes.
        risk = fragile or contradicted
        guarded[key] = base.copy()
        if risk:
            guarded[key].update(evidence)
        combined[key] = guarded[key].copy()
        for path, (mass, trace) in compose(key, edges, sources).items():
            if path in base:
                continue
            support = witness.get((key, path), set())
            proposals[key, path] = (mass, trace, support)
            # No credit from simulation. Only independent replay counts, once.
            if support and not risk:
                combined[key][path] = evidence[path]
        if high:
            findings.append((key, best, confidence, failures, counterexamples))
    return recall, guarded, combined, proposals, findings


def benchmark(rows):
    if len({ep.sid for ep in rows}) != len(rows) or len(rows) != 96:
        raise ValueError("expected disjoint sessions")
    bank, challenge, test = rows[:48], rows[48:72], rows[72:]
    recall, guarded, combined, proposals, findings = sleep(bank, challenge)
    statuses = [ep.status for ep in bank]
    random.Random(17).shuffle(statuses)
    shuffled = [
        replace(ep, status=status) for ep, status in zip(bank, statuses, strict=True)
    ]
    policies = {
        "plain": observe(bank, weighted=False)[0],
        "quality": recall,
        "permuted": observe(shuffled)[0],
        "challenge": guarded,
        "dream": combined,
        "all_observed": observe(bank + challenge)[0],
    }
    # Compare confidence-only recall with vetoing unstable or contradicted paths.
    policies["confident"] = {k: recall[k] for k, *_ in findings}
    policies["robust"] = {
        k: recall[k]
        for k, _, _, removed, counters in findings
        if not removed and not counters
    }
    # One speculative slot replaces the third observed choice. It is never
    # treated as trusted. Compare an equally sized suffix backoff list.
    alternatives = defaultdict(Counter)
    for (key, path), (mass, _, _) in proposals.items():
        alternatives[key][path] = mass
    backoff = defaultdict(Counter)
    for (task, state), hist in recall.items():
        backoff[task, state[-2:]].update(hist)
    results = []
    for ep in test:
        for i, (key, target) in enumerate(windows(ep)):
            for name, table in policies.items():
                hist = table.get(key, Counter())
                path, conf = winner(hist)
                top = sorted(hist, key=lambda p: (-hist[p], p))[:3]
                speculative = top[:2]
                alt = winner(alternatives.get(key))[0]
                if alt is not None:
                    speculative = speculative + [alt]
                else:
                    speculative = top
                spare = top.copy()
                if len(spare) < 3 and alt is not None and alt not in spare:
                    spare.append(alt)
                shorter = backoff[key[0], key[1][-2:]]
                baseline = (
                    top[:2]
                    + [
                        x
                        for x in sorted(shorter, key=lambda p: (-shorter[p], p))
                        if x not in top[:2]
                    ][:1]
                )
                results.append(
                    [
                        ep.sid,
                        i,
                        name,
                        int(target != ("shell",) * HORIZON),
                        int(path is not None),
                        int(path == target),
                        conf,
                        int((key, path) in proposals),
                        int(target in top),
                        int(target in top and (key, target) in proposals),
                        int((key, target) in proposals),
                        int(target in speculative),
                        int(target in baseline),
                        int(target == alt),
                        int(target in spare),
                    ]
                )
    return results, proposals, findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    rows = episodes()
    results, proposals, findings = benchmark(rows)
    with (args.out / "recall.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "session",
                "step",
                "policy",
                "nontrivial",
                "covered",
                "correct",
                "confidence",
                "novel",
                "top3",
                "novel_hit3",
                "proposed_target",
                "search3",
                "backoff3",
                "alternative_hit",
                "spare3",
            ]
        )
        w.writerows(results)
    evidence = {
        "proposals": [
            {
                "state": k,
                "path": p,
                "search_score": m,
                "edge_sessions": [sorted(s) for s in t],
                "confirmed_by": sorted(support),
            }
            for (k, p), (m, t, support) in proposals.items()
        ],
        "challenges": [
            {
                "state": k,
                "path": p,
                "confidence": c,
                "removed_crate_predictions": u,
                "counterexamples": x,
            }
            for k, p, c, u, x in findings
        ],
    }
    (args.out / "dream.json").write_text(json.dumps(evidence, indent=2) + "\n")
