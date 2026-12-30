# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Query the Rust well index with tool prefixes. No target enters the index."""

import argparse
import csv
import json
import math
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from dream import CONTEXT, HORIZON, QUALITY, episodes, observe, windows, winner
from extract import ROOT


def point(prefix):
    # Recency-weighted shell and read activity on the sheet. The octave
    # contracts as the amount of known trajectory history increases.
    x = y = 0.0
    for event in prefix[-12:]:
        x = (x + int(event == "shell")) / 2
        y = (y + int(event == "file_read")) / 2
    return [x, y, 1 / math.sqrt(len(prefix))]


def records(rows):
    for ep in rows:
        for i, (key, path) in enumerate(windows(ep), CONTEXT):
            yield ep, i, key, path, point(ep.tools[:i])


def query(binary, bank, test):
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / "prefix.json"
        f.write_text(json.dumps([bank, test], allow_nan=False))
        out = subprocess.check_output(
            [binary, "well-probe", "--recall", f], timeout=120
        )
        return json.loads(out)


def vote(neighbors, weighted):
    # A long repetitive session cannot cast more than one vote.
    seen = set()
    counts = Counter()
    for ep, _, _, path, _ in neighbors:
        if ep.sid in seen:
            continue
        seen.add(ep.sid)
        counts[path] += QUALITY[ep.status] if weighted else 1
    return winner(counts)[0] if counts.total() else None


def evaluate(rows, binary):
    if len(rows) != 96 or len({e.sid for e in rows}) != 96:
        raise ValueError("need 96 unique sessions")
    past, future = rows[:72], rows[72:]
    hist, _ = observe(past)
    suffix = defaultdict(Counter)
    for (task, prefix), counts in hist.items():
        for size in (1, 2, 3):
            suffix[task, prefix[-size:]].update(counts)
    for task in sorted({e.task for e in future}):
        bank = list(
            records([ep for ep in past if ep.task == task and QUALITY[ep.status] > 0])
        )
        test = list(records([ep for ep in future if ep.task == task]))
        hits = query(binary, [r[-1] for r in bank], [r[-1] for r in test])
        for (ep, i, key, target, _), (ids, checked, changed) in zip(
            test, hits, strict=True
        ):
            if len(set(ids)) != 10 or any(j < 0 or j >= len(bank) for j in ids):
                raise ValueError("invalid retrieval")
            neighbors = [bank[j] for j in ids]
            direct = winner(hist.get(key))[0]
            shorter = next(
                (
                    winner(suffix[task, key[1][-size:]])[0]
                    for size in (3, 2, 1)
                    if (task, key[1][-size:]) in suffix
                ),
                None,
            )
            tiled = vote(neighbors, True)
            plain = vote(neighbors, False)
            yield [
                task,
                ep.sid,
                i,
                len(bank),
                checked,
                int(changed),
                int(target != ("shell",) * HORIZON),
                int(direct is None),
                int(direct == target),
                int(tiled == target),
                int(plain == target),
                int((direct or tiled) == target),
                int((direct or shorter) == target),
                int((direct or ("shell",) * HORIZON) == target),
            ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/debug/om-reuse")
    args = parser.parse_args()
    data = list(evaluate(episodes(), args.binary.resolve()))
    with args.out.open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "session",
                "step",
                "pool",
                "checked",
                "order_changed",
                "nontrivial",
                "miss",
                "exact",
                "tiled",
                "unweighted",
                "fallback",
                "suffix_fallback",
                "shell_fallback",
            ]
        )
        writer.writerows(data)
