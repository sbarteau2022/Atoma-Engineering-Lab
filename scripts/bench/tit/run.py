# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Offline TIT pilot. Single-stream CPU timing, no model downloads or live actions."""

import argparse
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch

from model import TIERS, WINDOW, Memory, Model

# Fixed before fitting. Class 0 captures names outside the common vocabulary.
VOCAB = ("other", "file_read", "seam_walk", "yield_turn", "shell", "symbol_read")
V = len(VOCAB)
DEPTH = 4
ARMS = (
    ("A", "rope", False, False, False),
    ("B", "rope", False, True, False),
    ("shallow", "rope", False, True, False),
    ("periodic", "rope", False, True, False),
    ("C", "rope", True, True, False),
    ("C_credit", "rope", True, True, True),
    ("D_phase", "tppe", True, True, False),
    ("sham", "tppe", True, True, True),
    ("D", "tppe", True, True, True),
)


def data_split(data, start, end):
    result = []
    for corpus in ("c2", "c3"):
        sessions = data[corpus]["sessions"]
        if len(sessions) != 96 or not all(len(s) >= 2 for s in sessions):
            raise ValueError("expected 96 nontrivial sessions per corpus")
        for i in range(start, end):
            ids = [VOCAB.index(x) if x in VOCAB else 0 for x in sessions[i]]
            result.append((corpus, i + 1, ids))
    return result


def examples(sessions, vocab=V):
    table = Memory(vocab)
    for corpus, sid, ids in sessions:
        if sid == 1:
            table = Memory(vocab)
        table.reset_session()
        for i in range(1, len(ids)):
            x = ([vocab] * WINDOW + ids[:i])[-WINDOW:]
            yield x, table.read(x), ids[i]
            table.observe(x, ids[i])


def fit(kind, use_memory, args, train, vocab=V):
    torch.manual_seed(args.seed)
    net = Model(vocab, kind, args.width, DEPTH)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    tokens, memory, labels = train
    for _ in range(args.epochs):
        for batch in torch.randperm(len(tokens)).split(128):
            loss = net(
                tokens[batch], memory[batch] if use_memory else None, labels[batch]
            )
            if not torch.isfinite(loss):
                raise ValueError("non-finite training loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    return net.eval()


def tensor_data(sessions, vocab=V):
    xs, mem, ys = zip(*examples(sessions, vocab))
    return torch.tensor(xs), torch.stack(mem), torch.tensor(ys)


def nll(logits, y):
    return -float(logits.log_softmax(-1)[0, y])


@torch.inference_mode()
def evaluate(net, sessions, arm, args, quotas=None):
    vocab = net.embedding.num_embeddings - 1
    name, _, use_memory, adaptive, credit = arm
    results = []
    last = None
    for corpus, sid, ids in sessions:
        if last != corpus:
            table = Memory(vocab)
            last = corpus
        table.reset_session()
        before = table.evicted
        steps = len(ids) - 1
        # Prefix cap. The regulator can never borrow from future events.
        extra = audits = audit_work = correct = 0
        loss = credit_sum = 0.0
        clock = time.perf_counter_ns()
        for i in range(1, steps + 1):
            prefix = ([vocab] * WINDOW + ids[:i])[-WINDOW:]
            x = torch.tensor([prefix])
            m = table.read(prefix)[None] if use_memory else None
            h, early, gate = net.first(x, m)
            allowance = math.floor(i * (DEPTH - 1) * args.fraction)
            deep = not adaptive or (
                float(gate[0]) > args.price and extra + DEPTH - 1 <= allowance
            )
            if name == "shallow":
                deep = False
            elif name == "periodic":
                # Offline comparator only. Spread B's per-session quota evenly.
                q = quotas[corpus, sid]
                deep = i * q // steps > (i - 1) * q // steps
            out = net.tail(h) if deep else early
            depth = DEPTH if deep else 1
            extra += depth - 1
            prediction = int(out.argmax(-1))
            y = ids[i]  # outcome becomes available only after choosing and predicting
            observed = nll(out, y)
            correct += int(prediction == y)
            loss += observed
            if credit and i % args.audit_every == 0 and extra + depth <= allowance:
                tier = (i // args.audit_every + sid) % TIERS
                if bool(m[0, tier].any()):
                    alt = m.clone()
                    alt[0, tier].zero_()
                    state, logits, _ = net.first(x, alt)
                    if deep:
                        logits = net.tail(state)
                    delta = nll(logits, y) - observed
                    if name != "sham":
                        table.credit(prefix, tier, delta)
                    credit_sum += delta
                    audits += 1
                    extra += depth
                    audit_work += depth
            if use_memory:
                table.observe(prefix, y)
            if adaptive and extra > allowance:
                raise RuntimeError("regulator exceeded prefix budget")
        elapsed = time.perf_counter_ns() - clock
        results.append(
            {
                "arm": name,
                "corpus": corpus,
                "sid": sid,
                "count": steps,
                "correct": correct,
                "nll": loss,
                "blocks": steps + extra,
                "audit_blocks": audit_work,
                "audits": audits,
                "credit_sum": credit_sum,
                "evictions": table.evicted - before,
                "ns": elapsed,
            }
        )
    return results


def summary(rows):
    def total(field):
        return sum(r[field] for r in rows)

    n = total("count")
    return {
        "n": n,
        "accuracy": total("correct") / n,
        "nats": total("nll") / n,
        "blocks": total("blocks") / n,
        "block_saving": 1 - total("blocks") / (DEPTH * n),
        "audits": total("audits"),
        "audit_blocks": total("audit_blocks"),
        "evictions": total("evictions"),
        "us": total("ns") / n / 1000,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--width", type=int, default=48)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fraction", type=float, default=0.6)
    parser.add_argument("--price", type=float, default=0.01)
    parser.add_argument("--audit-every", type=int, default=4)
    parser.add_argument(
        "--test", action="store_true", help="unlock s081-096 instead of dev"
    )
    args = parser.parse_args()
    if (
        not 0 <= args.fraction <= 1
        or args.epochs < 1
        or args.audit_every < 1
        or not math.isfinite(args.price)
    ):
        parser.error("invalid compute or training configuration")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw = args.data.read_bytes()
    data = json.loads(raw)
    dev = data_split(data, 80, 96) if args.test else data_split(data, 64, 80)
    args.out.mkdir(parents=True, exist_ok=False)
    train = tensor_data(data_split(data, 0, 64))
    quotas = {}
    nets = {}
    rows = []
    counts = {}
    for arm in ARMS:
        name, kind, memory, _, _ = arm
        key = kind, memory
        if key not in nets:
            net = fit(kind, memory, args, train)
            nets[key] = net
            torch.save(net.state_dict(), args.out / (name + ".pt"))
            counts[name] = sum(p.numel() for p in net.parameters())
        net = nets[key]
        evaluate(net, dev[:1], arm, args, quotas)  # throwaway warmup
        segment = evaluate(net, dev, arm, args, quotas)
        if name == "B":
            quotas = {
                (r["corpus"], r["sid"]): (r["blocks"] - r["count"]) // (DEPTH - 1)
                for r in segment
            }
        rows.extend(segment)
        print(name, summary(segment), flush=True)
    report = {
        "args": vars(args),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "parameters": counts,
        "weights": {
            "A": "A",
            "B": "A",
            "shallow": "A",
            "periodic": "A",
            "C": "C",
            "C_credit": "C",
            "D_phase": "D_phase",
            "sham": "D_phase",
            "D": "D_phase",
        },
        "physical_joules": None,
        "rows": rows,
        "summary": {
            arm[0]: summary([r for r in rows if r["arm"] == arm[0]]) for arm in ARMS
        },
    }
    (args.out / "report.json").write_text(
        json.dumps(report, indent=2, default=str, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
