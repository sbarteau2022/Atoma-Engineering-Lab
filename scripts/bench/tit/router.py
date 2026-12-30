# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Train an exit policy on measured marginal loss reductions, offline only."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from cloud import DEPTH, VOCAB, digest, prepare, split
from model import WINDOW
from run import fit


def training_rows(sessions):
    xs, ys = [], []
    for _, _, ids in sessions:
        for i in range(1, len(ids)):
            xs.append(([VOCAB] * WINDOW + ids[:i])[-WINDOW:])
            ys.append(ids[i])
    return torch.tensor(xs), None, torch.tensor(ys)


def features(logits, gate):
    logp = logits.log_softmax(-1)
    entropy = -(logp.exp() * logp).sum(-1)
    first, second = logp.topk(2).values.unbind(-1)
    return torch.stack((gate, entropy, first, first - second), dim=1)


@torch.inference_mode()
def calibrate(net, sessions):
    """Labels used only on calibration files. Fit regularized expected gain."""
    x, _, y = training_rows(sessions)
    rows, gains = [], []
    for batch, target in zip(x.split(128), y.split(128), strict=True):
        h, early, gate = net.first(batch, None)
        deep = net.tail(h)
        rows.append(features(early, gate))
        gains.append(
            F.cross_entropy(early, target, reduction="none")
            - F.cross_entropy(deep, target, reduction="none")
        )
    a, b = torch.cat(rows).double(), torch.cat(gains).double()
    mu, scale = a.mean(0), a.std(0).clamp_min(1e-6)
    z = (a - mu) / scale
    w = torch.linalg.solve(z.T @ z + 10 * torch.eye(z.size(1)), z.T @ (b - b.mean()))
    return w / scale, b.mean() - mu @ (w / scale)


def admit(step, used, score, price, fraction):
    """No labels, future quota, deep outputs or sequence length are available."""
    return score > price and (used + 1) * (DEPTH - 1) <= math.floor(
        step * (DEPTH - 1) * fraction
    )


@torch.inference_mode()
def evaluate_route(net, ids, mode, coeff, price, fraction, quota=None):
    n = len(ids) - 1
    loss = correct = used = 0
    selected = []
    for step in range(1, n + 1):
        x = torch.tensor([([VOCAB] * WINDOW + ids[:step])[-WINDOW:]])
        h, logits, gate = net.first(x, None)
        if mode == "periodic":
            deep = step * quota // n > (step - 1) * quota // n
        elif mode in ("gate", "calibrated"):
            score = (
                gate
                if mode == "gate"
                else features(logits, gate).double() @ coeff[0] + coeff[1]
            )
            deep = admit(step, used, score.item(), price, fraction)
        elif mode in ("full", "shallow"):
            deep = mode == "full"
        else:
            raise ValueError("unknown policy")
        if deep:
            logits = net.tail(h)
            used += 1
            selected.append(step)
        if mode != "full" and used * (DEPTH - 1) > math.floor(
            step * (DEPTH - 1) * fraction
        ):
            raise RuntimeError("budget exceeded")
        y = ids[step]
        correct += int(logits.argmax(-1).item() == y)
        loss -= logits.log_softmax(-1)[0, y].item()
    if mode == "periodic" and used != quota:
        raise RuntimeError("unmatched quota")
    return {
        "positions": selected,
        "count": n,
        "correct": correct,
        "loss": loss,
        "blocks": n + used * (DEPTH - 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--fraction", type=float, default=0.6)
    parser.add_argument("--price", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1 or not math.isfinite(args.price) or args.epochs < 1:
        parser.error("invalid settings")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = json.loads(args.data.read_bytes()) if args.data else prepare()
    raw = json.dumps(data, sort_keys=True).encode()
    (args.out / "rust.json").write_bytes(raw)
    train, test = split(data)
    if len(train) != 48 or len({row["path"] for row in data["train"]}) != 48:
        raise ValueError("expected 48 distinct training files")
    net = fit("rope", False, args, training_rows(train[:40]), VOCAB)
    coeff = calibrate(net, train[40:])
    torch.save(net.state_dict(), args.out / "base.pt")
    rows = []
    for corpus, sid, ids in test:
        results = {}
        for mode in ("full", "shallow", "gate", "calibrated"):
            results[mode] = evaluate_route(
                net, ids, mode, coeff, args.price, args.fraction
            )
            if mode in ("gate", "calibrated"):
                quota = len(results[mode]["positions"])
                results[mode + "_periodic"] = evaluate_route(
                    net, ids, "periodic", coeff, args.price, args.fraction, quota
                )
        rows.append({"crate": corpus, "sid": sid, "results": results})
    summary = {}
    for mode in rows[0]["results"]:
        entries = [r["results"][mode] for r in rows]
        n = sum(e["count"] for e in entries)
        summary[mode] = {
            k: sum(e[k] for e in entries) / n for k in ("correct", "loss", "blocks")
        }
    report = {
        "args": vars(args),
        "data": digest(raw),
        "weights": coeff[0].tolist(),
        "intercept": coeff[1].item(),
        "rows": rows,
        "summary": summary,
    }
    (args.out / "router.json").write_text(
        json.dumps(report, default=str, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
