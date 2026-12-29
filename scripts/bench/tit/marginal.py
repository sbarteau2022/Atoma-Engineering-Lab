# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Online auxiliary training on paired exits, with independent optimizer and RNG."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cloud import VOCAB, Model, digest, prepare, split
from router import training_rows

HOLDOUT = (
    "om-freeze",
    "om-intel",
    "om-ir",
    "om-transduce",
    "om-contract",
    "om-engine-ir",
    "om-report",
    "om-private",
)
SEEDS = (17, 29, 41, 53, 67)
WIDTH = 48
HEADS = ("value", "rank", "distill", "shuffle")


def corpus():
    data = prepare(holdout=HOLDOUT, per_crate=3, calibration=8)
    validate(data)
    return data


def validate(data):
    train, test = split(data, HOLDOUT)
    rows = data["train"] + data["test"]
    if len(train) != 48 or any(
        sum(c == name for c, _, _ in test) != 3 for name in HOLDOUT
    ):
        raise ValueError("unexpected split size")
    for key in ("path", "sha256", "tokens"):
        if len({tuple(r[key]) for r in rows}) != len(rows):
            raise ValueError("duplicate sample")
    if any(len(ids) != 257 for _, _, ids in train) or any(
        len(ids) != 129 for _, _, ids in test
    ):
        raise ValueError("unexpected token count")
    return train[:40], train[40:], test


def inputs(last, logits):
    p = logits.detach().log_softmax(-1)
    entropy = -(p.exp() * p).sum(-1, keepdim=True)
    return torch.cat(
        (F.layer_norm(last.detach(), (last.size(-1),)), p.topk(4).values, entropy), 1
    )


def heads():
    return nn.ModuleDict(
        {
            k: nn.Sequential(nn.Linear(WIDTH + 5, 32), nn.SiLU(), nn.Linear(32, 1))
            for k in HEADS
        }
    )


def rank_loss(score, gain):
    # Each random minibatch supplies all unordered pairs. A wrong ordering
    # costs the observed regret of swapping the two depth decisions.
    delta = gain[:, None] - gain
    margin = score[:, None] - score
    return (delta.abs() * F.softplus(-delta.sign() * margin)).mean()


def train(data, seed, epochs=3):
    fit, _, _ = validate(data)
    x, _, y = training_rows(fit)
    torch.manual_seed(seed)
    net = Model(VOCAB, "rope", WIDTH)
    with torch.random.fork_rng():
        aux = heads()
    rng = torch.Generator().manual_seed(seed + 1000)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    policy = torch.optim.AdamW(aux.parameters(), lr=0.002)
    for _ in range(epochs):
        for b in torch.randperm(len(x)).split(128):
            loss, last, early, deep, gain = net.paired(x[b], None, y[b])
            z = inputs(last, early)
            pred = {k: m(z).flatten() for k, m in aux.items()}
            # Expected shallow minus deep loss under the deep predictive distribution.
            kl = F.kl_div(
                early.log_softmax(-1), deep.softmax(-1), reduction="none"
            ).sum(1)
            shuffled = gain[torch.randperm(len(b), generator=rng)]
            objective = (
                F.mse_loss(pred["value"], gain)
                + rank_loss(pred["rank"], gain)
                + F.mse_loss(pred["distill"], kl)
                + rank_loss(pred["shuffle"], shuffled)
            )
            opt.zero_grad()
            policy.zero_grad()
            (loss + objective).backward()
            for module in (net, *aux.values()):
                nn.utils.clip_grad_norm_(
                    module.parameters(), 1.0, error_if_nonfinite=True
                )
            opt.step()
            policy.step()
    return net.eval(), aux.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = args.out / "data.json"
    if args.seed is None:
        args.out.mkdir(parents=True, exist_ok=False)
        path.write_text(json.dumps(corpus(), sort_keys=True))
    else:
        raw = path.read_bytes()
        net, aux = train(json.loads(raw), args.seed)
        torch.save(
            {
                "net": net.state_dict(),
                "aux": aux.state_dict(),
                "seed": args.seed,
                "data": digest(raw),
            },
            args.out / f"{args.seed}.pt",
        )
