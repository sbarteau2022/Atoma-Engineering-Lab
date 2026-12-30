# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Replay trained checkpoints. Alternate evaluation order, check original counters."""

import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch

from run import ARMS, DEPTH, Model, V, data_split, evaluate, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--passes", type=int, default=3)
    cli = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    report = json.loads((cli.run / "report.json").read_text())
    args = SimpleNamespace(**report["args"])
    raw = cli.data.read_bytes()
    if hashlib.sha256(raw).hexdigest() != report["sha256"]:
        raise ValueError("data mismatch")
    sessions = (
        data_split(json.loads(raw), 80, 96)
        if args.test
        else data_split(json.loads(raw), 64, 80)
    )
    models = {}
    for name, kind, *_ in ARMS:
        source = report["weights"][name]
        if source not in models:
            model = Model(V, kind, args.width, DEPTH)
            model.load_state_dict(
                torch.load(
                    cli.run / (source + ".pt"), map_location="cpu", weights_only=True
                )
            )
            models[source] = model.eval()
    expected = {(r["arm"], r["corpus"], r["sid"]): r for r in report["rows"]}
    quotas = {
        (r["corpus"], r["sid"]): (r["blocks"] - r["count"]) // (DEPTH - 1)
        for r in report["rows"]
        if r["arm"] == "B"
    }
    order = list(ARMS)
    rng = random.Random(args.seed)
    if cli.passes < 1:
        parser.error("--passes must be positive")
    for rep in range(cli.passes):
        rng.shuffle(order)
        for arm in order:
            name = arm[0]
            model = models[report["weights"][name]]
            evaluate(model, sessions[:1], arm, args, quotas)
            rows = evaluate(model, sessions, arm, args, quotas)
            for row in rows:
                ref = expected[name, row["corpus"], row["sid"]]
                for field in row:
                    if field != "ns" and row[field] != ref[field]:
                        raise RuntimeError(
                            f"replay diverged: {name} {row['corpus']} {row['sid']} {field}"
                        )
            print(json.dumps(dict(repeat=rep, arm=name, **summary(rows))), flush=True)


if __name__ == "__main__":
    main()
