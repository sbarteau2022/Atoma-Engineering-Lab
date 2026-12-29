# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Matched prefix budgets. Offline paired scoring plus a physically sparse replay."""

import argparse
import csv
import json
import math
from bisect import bisect_left
from pathlib import Path

import torch
import torch.nn.functional as F

from cloud import DEPTH, ROOT, VOCAB, Model, digest, encode
from marginal import SEEDS, WIDTH, heads, inputs, validate
from model import WINDOW
from regret import oracle
from router import calibrate, features, training_rows

BUDGETS = (25, 40, 60, 80)


class Budget:
    """Scheduled fixed-length windows, with no borrowing from future steps."""

    def __init__(self, n, percent):
        if n < 1 or type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError("invalid budget")
        self.n = n
        self.percent = percent
        self.quota = n * percent // 100
        self.used = self.step = 0

    def take(self, percentile):
        if self.step >= self.n or not 0 <= percentile <= 1:
            raise ValueError("invalid step or percentile")
        left = self.quota - self.used
        remaining = self.n - self.step
        self.step += 1
        # At the deadline take every remaining slot. Earlier, reserve
        # capacity for high scores using only calibration ranks and time.
        yes = self.used < self.step * self.percent // 100 and (
            left == remaining or percentile > 1 - left / remaining
        )
        self.used += int(yes)
        return yes


def select(scores, reference, percent):
    budget = Budget(len(scores), percent)
    return [
        i
        for i, x in enumerate(scores)
        if budget.take(bisect_left(reference, x) / len(reference))
    ]


def signals(last, early, gate, aux, coeff):
    z = inputs(last, early)
    scores = {name: head(z).flatten() for name, head in aux.items()}
    scores.update(
        gate=gate,
        ridge=features(early, gate).double() @ coeff[0] + coeff[1],
        entropy=z[:, -1],
        inverse=-scores["rank"],
    )
    if not all(torch.isfinite(x).all() for x in scores.values()):
        raise ValueError("nonfinite scores")
    return {k: v.tolist() for k, v in scores.items()}


@torch.inference_mode()
def replay(net, head, ids, reference, percent):
    """Actual sparse execution of a single policy. No counterfactual pass."""
    budget = Budget(len(ids) - 1, percent)
    selected = []
    loss = 0.0
    for i in range(len(ids) - 1):
        x = torch.tensor([([VOCAB] * WINDOW + ids[: i + 1])[-WINDOW:]])
        h, early, _ = net.first(x, None)
        score = head(inputs(h[:, -1], early)).item()
        if budget.take(bisect_left(reference, score) / len(reference)):
            selected.append(i)
            early = net.tail(h)
        loss -= early.log_softmax(-1)[0, ids[i + 1]].item()
    return selected, loss


def load(root, seed, raw):
    state = torch.load(root / f"{seed}.pt", weights_only=True, map_location="cpu")
    if state["data"] != digest(raw) or state["seed"] != seed:
        raise ValueError("checkpoint mismatch")
    net = Model(VOCAB, "rope", WIDTH)
    aux = heads()
    net.load_state_dict(state["net"])
    aux.load_state_dict(state["aux"])
    return net.eval(), aux.eval()


@torch.inference_mode()
def evaluate(root, seed, raw, confirmation=None):
    net, aux = load(root, seed, raw)
    _, cal, test = validate(json.loads(raw))
    if confirmation is not None:
        test = confirmation
    coeff = calibrate(net, cal)
    x, _, _ = training_rows(cal)
    h, early, g = net.first(x, None)
    refs = {k: sorted(v) for k, v in signals(h[:, -1], early, g, aux, coeff).items()}
    for crate, sid, ids in test:
        x, _, y = training_rows([(crate, sid, ids)])
        h, early, g = net.first(x, None)
        scores = signals(h[:, -1], early, g, aux, coeff)
        deep = net.tail(h)
        a, b = [F.cross_entropy(z, y, reduction="none").double() for z in (early, deep)]
        gain = (a - b).tolist()
        n = len(y)
        for pct in BUDGETS:
            quota = n * pct // 100
            choices = {k: select(v, refs[k], pct) for k, v in scores.items()}
            choices["periodic"] = [
                i for i in range(n) if (i + 1) * quota // n > i * quota // n
            ]
            choices["eager"] = [
                i for i in range(n) if (i + 1) * pct // 100 > i * pct // 100
            ]
            choices["oracle"] = sorted(oracle(gain, quota, pct / 100))
            if sid == 1 and pct == 60:
                actual, loss = replay(net, aux["value"], ids, refs["value"], pct)
                if actual != choices["value"] or not math.isclose(
                    loss, a.sum().item() - sum(gain[i] for i in actual), abs_tol=1e-4
                ):
                    raise RuntimeError("sparse replay mismatch")
            for policy, pos in choices.items():
                if len(pos) != quota or any(
                    (i + 1) * pct // 100 < j for j, i in enumerate(pos, 1)
                ):
                    raise RuntimeError("invalid allocation")
                mask = torch.zeros(n, dtype=torch.bool)
                mask[pos] = True
                pred = torch.where(mask, deep.argmax(1), early.argmax(1))
                yield [
                    seed,
                    crate,
                    sid,
                    pct,
                    policy,
                    n,
                    n + (DEPTH - 1) * quota,
                    torch.where(mask, b, a).mean().item(),
                    (pred == y).double().mean().item(),
                    a.mean().item(),
                    b.mean().item(),
                    len(set(pos) - set(choices["eager"])),
                ]


def replication(data):
    # Additional crates excluded from all previous stages on this snapshot.
    names = ("om-task", "om-harness-mcp", "om-frontier", "om-jail", "om-telemetry")
    used = data["train"] + data["test"]
    if set(names) & {r["path"].split("/")[1] for r in used}:
        raise ValueError("replication overlaps development")
    seen = {r["sha256"] for r in used}
    result = []
    for name in names:
        paths = sorted(
            p
            for p in (ROOT / "crates" / name / "src").rglob("*.rs")
            if p.stat().st_size >= 4096
        )
        for path in paths[:5]:
            raw = path.read_bytes()
            start = (len(raw) - 4096) // 2
            sample = raw[start : start + 4096]
            if digest(sample) in seen:
                raise ValueError("duplicate replication sample")
            seen.add(digest(sample))
            ids = encode(sample, data["merges"])[:257]
            if len(ids) != 257:
                raise ValueError("short replication sample")
            result.append((name, len(result) + 1, ids))
    if len(result) != 25:
        raise ValueError("replication corpus changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = (args.root / "data.json").read_bytes()
    extra = replication(json.loads(raw))
    rows = [
        [phase, *row]
        for phase, test in (("pilot", None), ("replication", extra))
        for seed in SEEDS
        for row in evaluate(args.root, seed, raw, test)
    ]
    with (args.root / "audit.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "phase",
                "seed",
                "crate",
                "file",
                "percent",
                "policy",
                "tokens",
                "blocks",
                "nats",
                "accuracy",
                "shallow",
                "full",
                "changes_from_eager",
            ]
        )
        writer.writerows(rows)
