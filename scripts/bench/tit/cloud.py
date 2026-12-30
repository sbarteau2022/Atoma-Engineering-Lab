# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Atoma Rust next-token pilot. All input is local. No service credentials."""

import argparse
import hashlib
import json
import platform
import random
import time
from collections import Counter
from itertools import pairwise
from pathlib import Path

import torch

from run import ARMS, DEPTH, Model, evaluate, fit, summary, tensor_data

ROOT = (Path(__file__).resolve().parent / "../../..").resolve()
VOCAB = 384
HOLDOUT = ("om-code", "om-harness", "om-reuse", "om-sched")


def digest(b):
    return hashlib.sha256(b).hexdigest()


def merge(xs, pair, token):
    out = []
    i = 0
    while i < len(xs):
        if i + 1 < len(xs) and (xs[i], xs[i + 1]) == pair:
            out.append(token)
            i += 2
        else:
            out.append(xs[i])
            i += 1
    return out


def encode(xs, merges):
    for idx, pair in enumerate(merges, 256):
        xs = merge(xs, tuple(pair), idx)
    return xs


def prepare(*, holdout=HOLDOUT, per_crate=2, calibration=0):
    rng = random.Random(90)
    pool = [
        p
        for p in sorted((ROOT / "crates").glob("*/src/**/*.rs"))
        if p.stat().st_size >= 4096
    ]

    def crate(p):
        return p.relative_to(ROOT).parts[1]

    def sample(paths, size):
        rows = {}
        for p in rng.sample(paths, size):
            raw = p.read_bytes()
            offset = rng.randrange(len(raw) - 4096 + 1)
            rows[str(p.relative_to(ROOT))] = (offset, raw[offset : offset + 4096])
        return rows

    train = sample([p for p in pool if crate(p) not in holdout], 48)
    test = {}
    for name in holdout:
        test.update(sample([p for p in pool if crate(p) == name], per_crate))
    # Learn merges on training bytes alone. Never join separate files.
    if not 0 <= calibration < len(train):
        raise ValueError("invalid calibration size")
    fit_rows = list(train.values())[: len(train) - calibration]
    seq = [list(b[:768]) for _, b in fit_rows]
    merges = []
    for idx in range(256, VOCAB):
        counts = Counter(pair for xs in seq for pair in pairwise(xs))
        best = max(counts, key=lambda pair: (counts[pair], pair))
        merges.append(best)
        seq = [merge(xs, best, idx) for xs in seq]

    def pack(files, n):
        out = []
        for path, (offset, b) in files.items():
            ids = encode(list(b), merges)[: n + 1]
            if len(ids) != n + 1:
                raise ValueError("short sample")
            out.append(
                {"path": path, "offset": offset, "sha256": digest(b), "tokens": ids}
            )
        return out

    return {"merges": merges, "train": pack(train, 256), "test": pack(test, 128)}


def split(data, holdout=HOLDOUT):
    a, b = set(), set()
    sets = []
    for name, crates in (("train", a), ("test", b)):
        rows = []
        for sid, row in enumerate(data[name], 1):
            group = row["path"].split("/")[1]
            crates.add(group)
            ids = row["tokens"]
            if not ids or not all(type(i) is int and 0 <= i < VOCAB for i in ids):
                raise ValueError("invalid token")
            rows.append(("train" if name == "train" else group, sid, ids))
        sets.append(rows)
    if a & b or b != set(holdout):
        raise ValueError("invalid crate split")
    return sets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--fraction", type=float, default=0.6)
    parser.add_argument("--price", type=float, default=0.01)
    parser.add_argument("--audit-every", type=int, default=4)
    parser.add_argument("--passes", type=int, default=1)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if (
        args.passes < 1
        or not 0 <= args.fraction <= 1
        or args.audit_every < 1
        or args.epochs < 1
    ):
        parser.error("invalid settings")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = json.loads(args.data.read_bytes()) if args.data else prepare()
    raw = json.dumps(data, sort_keys=True).encode()
    (args.out / "rust.json").write_bytes(raw)
    train, test = split(data)
    print("data", digest(raw), len(train), len(test), flush=True)
    if args.replay:
        old = json.loads((args.replay / "report.json").read_text())
        if old["data"] != digest(raw):
            raise ValueError("different corpus")
        for field in ("seed", "width", "fraction", "price", "audit_every", "epochs"):
            setattr(args, field, old["args"][field])
    else:
        samples = tensor_data(train, VOCAB)
    nets = {}
    for name, kind, memory in [
        ("base", "rope", False),
        ("nested", "rope", True),
        ("phase", "tppe", True),
    ]:
        start = time.perf_counter()
        if args.replay:
            net = Model(VOCAB, kind, args.width, DEPTH)
            net.load_state_dict(
                torch.load(
                    args.replay / (name + ".pt"), map_location="cpu", weights_only=True
                )
            )
        else:
            net = fit(kind, memory, args, samples, VOCAB)
            torch.save(net.state_dict(), args.out / (name + ".pt"))
        nets[kind, memory] = net.eval()
        print(name, "ready", round(time.perf_counter() - start, 2), flush=True)
    quotas = {}
    all_rows = []
    rng = random.Random(args.seed)

    def trial(arm):
        name, kind, memory, _, _ = arm
        net = nets[kind, memory]
        evaluate(net, test[:1], arm, args, quotas)
        start = time.process_time_ns()
        rows = evaluate(net, test, arm, args, quotas)
        cpu = time.process_time_ns() - start
        if name == "B":
            for r in rows:
                quotas[r["corpus"], r["sid"]] = (r["blocks"] - r["count"]) // (
                    DEPTH - 1
                )
        if name == "periodic":
            assert all(
                r["blocks"] == r["count"] + 3 * quotas[r["corpus"], r["sid"]]
                for r in rows
            )
        return {"rows": rows, "cpu_ns": cpu, "metrics": summary(rows)}

    trial(ARMS[1])
    for repeat in range(args.passes):
        order = list(ARMS)
        rng.shuffle(order)
        group = {}
        for arm in order:
            name = arm[0]
            group[name] = trial(arm)
            if args.replay or repeat:
                ref = (old["runs"] if args.replay else all_rows)[0][name]["rows"]
                for r, s in zip(group[name]["rows"], ref, strict=True):
                    if any(r[k] != s[k] for k in r if k != "ns"):
                        raise RuntimeError(f"non-timing divergence in {name}")
            print(name, group[name]["metrics"], flush=True)
        all_rows.append(group)
    report = {
        "args": vars(args),
        "data": digest(raw),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "parameters": sum(p.numel() for p in net.parameters()),
        "joules": None,
        "runs": all_rows,
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
