# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Offline label-aware upper bound for B. Never feeds the router or training."""

import argparse
import heapq
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from cloud import DEPTH, VOCAB, Model, digest, split
from model import WINDOW


def oracle(gains, quota, fraction):
    # Feasible sets obey nested prefix limits. Keep the highest gains seen
    # under each limit. An earlier rejection cannot become feasible later.
    heap = []
    for i, gain in enumerate(gains, 1):
        heapq.heappush(heap, (gain, i - 1))
        cap = min(quota, math.floor(i * (DEPTH - 1) * fraction) // (DEPTH - 1))
        if len(heap) > cap:
            heapq.heappop(heap)
    if len(heap) != quota:
        raise ValueError("infeasible quota")
    return {i for _, i in heap}


@torch.inference_mode()
def analyze(root):
    report = json.loads((root / "report.json").read_text())
    raw = (root / "rust.json").read_bytes()
    if digest(raw) != report["data"]:
        raise ValueError("wrong corpus")
    _, sessions = split(json.loads(raw))
    config = report["args"]
    net = Model(VOCAB, "rope", config["width"], DEPTH)
    net.load_state_dict(
        torch.load(root / "base.pt", map_location="cpu", weights_only=True)
    )
    net.eval()
    totals = {
        "events": 0,
        "deep_calls": 0,
        "deep_helped": 0,
        "deep_helped_when_selected": 0,
        "shallow_loss": 0.0,
        "learned_gain": 0.0,
        "periodic_gain": 0.0,
        "oracle_gain": 0.0,
    }
    for (_, _, ids), row in zip(sessions, report["runs"][0]["B"]["rows"], strict=True):
        gains = []
        shallow = 0.0
        chosen = set()
        for i in range(1, len(ids)):
            x = torch.tensor([([VOCAB] * WINDOW + ids[:i])[-WINDOW:]])
            state, early, gate = net.first(x, None)
            if float(gate[0]) > config["price"] and (len(chosen) + 1) * (
                DEPTH - 1
            ) <= math.floor(i * (DEPTH - 1) * config["fraction"]):
                chosen.add(i - 1)
            late = net.tail(state)
            y = torch.tensor([ids[i]])
            loss = float(F.cross_entropy(early, y))
            shallow += loss
            gains.append(loss - float(F.cross_entropy(late, y)))
        n = len(gains)
        q = len(chosen)
        if n + q * (DEPTH - 1) != row["blocks"]:
            raise ValueError("route count mismatch")
        periodic = {i for i in range(n) if (i + 1) * q // n > i * q // n}
        best = oracle(gains, q, config["fraction"])
        totals["events"] += n
        totals["deep_calls"] += q
        totals["deep_helped"] += sum(g > 0 for g in gains)
        totals["deep_helped_when_selected"] += sum(gains[i] > 0 for i in chosen)
        totals["shallow_loss"] += shallow
        for field, route in [
            ("learned_gain", chosen),
            ("periodic_gain", periodic),
            ("oracle_gain", best),
        ]:
            gain = sum(gains[i] for i in route)
            if field == "learned_gain" and abs(shallow - gain - row["nll"]) > 1e-4:
                raise ValueError("replayed loss mismatch")
            totals[field] += gain
    totals["seed"] = config["seed"]
    totals["regret_nats_per_token"] = (
        totals["oracle_gain"] - totals["learned_gain"]
    ) / totals["events"]
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps([analyze(path) for path in args.folders], indent=2))
