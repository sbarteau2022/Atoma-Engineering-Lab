# Provenance: written in this repository for the offline TIT experiments (ONE_MIND.md §8.4.52).
"""Trainable causal transformer with a physically skippable tail."""

import math

import torch
import torch.nn.functional as F
from torch import nn

WINDOW = 12
TIERS = 3


def rotation(n, dim, kind):
    # Same half split, frequencies and zero-drive recurrence as verify/tppe_swap.py.
    if dim % 2 or kind not in ("rope", "tppe"):
        raise ValueError("expected even head dimension and rope or tppe")
    half = dim // 2
    fast = slow = 0.0
    table = []
    for p in range(n):
        if kind == "rope":
            angles = [p * 10000.0 ** (-2 * i / dim) for i in range(half)]
            gain = 1.0
        else:
            w = (fast + slow) / math.tau
            gain = 1 + 0.05 * math.tanh(0.005 * (0.35 * w + 0.65 * math.log1p(w)))
            angles = [
                (fast if i % 2 == 0 else slow)
                * 10000.0 ** (-(i // 2) / ((half + 1) // 2))
                for i in range(half)
            ]
            delta = math.sin(fast - 2 * slow)
            fast, slow = fast + 0.1 - 0.3 * delta, slow + 0.05 + 0.15 * delta
        table.append([[gain * math.cos(a), gain * math.sin(a)] for a in angles])
    return torch.tensor(table).unbind(-1)


class Block(nn.Module):
    def __init__(self, d, kind):
        super().__init__()
        self.head = d // 4
        c, s = rotation(WINDOW, self.head, kind)
        self.register_buffer("c", c)
        self.register_buffer("s", s)
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d * 3))
        self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)
        )

    def rotate(self, x):
        a, b = x.chunk(2, -1)
        return torch.cat((a * self.c - b * self.s, b * self.c + a * self.s), -1)

    def forward(self, h):
        batch, n, d = h.shape
        q, k, v = self.qkv(h).view(batch, n, 3, 4, self.head).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(
            self.rotate(q), self.rotate(k), v, is_causal=True
        )
        h = h + self.proj(x.transpose(1, 2).reshape(batch, n, d))
        return h + self.ff(h)


class Model(nn.Module):
    def __init__(self, vocab, kind, width=48, depth=4):
        super().__init__()
        if width % 8 or depth < 2:
            raise ValueError("width multiple of 8, depth >= 2")
        self.embedding = nn.Embedding(vocab + 1, width)
        self.blocks = nn.ModuleList(Block(width, kind) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))
        self.route = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.read = nn.Linear(TIERS * vocab, width, bias=False)

    def first(self, tokens, memory):
        h = self.embedding(tokens)
        if memory is not None:
            h = torch.cat(
                (h[:, :-1], h[:, -1:] + self.read(memory.flatten(1))[:, None]), 1
            )
        h = self.blocks[0](h)
        last = h[:, -1]
        return h, self.out(last), self.route(last.detach()).squeeze(-1)

    def tail(self, h):
        for block in self.blocks[1:]:
            h = block(h)
        return self.out(h[:, -1])

    def paired(self, tokens, memory, target):
        h, shallow, gate = self.first(tokens, memory)
        deep = self.tail(h)
        early_loss = F.cross_entropy(shallow, target, reduction="none")
        late_loss = F.cross_entropy(deep, target, reduction="none")
        # Predict the observed gain from finishing rather than stopping.
        gain = (early_loss - late_loss).detach()
        loss = late_loss.mean() + 0.5 * early_loss.mean() + F.mse_loss(gate, gain)
        return loss, h[:, -1].detach(), shallow.detach(), deep.detach(), gain

    def forward(self, tokens, memory, target):
        return self.paired(tokens, memory, target)[0]


class Memory:
    """One bounded transition table per timescale. Entries contain observed labels."""

    def __init__(self, vocab, cap=16):
        self.vocab, self.cap = vocab, cap
        self.rows = [{} for _ in range(TIERS)]
        self.value = [{} for _ in range(TIERS)]
        self.tick = self.evicted = 0

    def reset_session(self):
        self.rows[0].clear()
        self.value[0].clear()

    def key(self, prefix, tier):
        return tuple(prefix[-(1, 2, 3)[tier] :])

    def decay(self, age, tier, key):
        utility = self.value[tier].get(key, 0.0)
        return 2 ** (-age / ((6, 64, 1024)[tier] * 2**utility))

    def read(self, prefix):
        result = []
        for tier, rows in enumerate(self.rows):
            key = self.key(prefix, tier)
            utility = self.value[tier].get(key, 0.0)
            if key in rows:
                counts, stamp = rows[key]
                a = counts * self.decay(self.tick - stamp, tier, key)
                result.append(a / (1 + a.sum()) * 2**utility)
            else:
                result.append(torch.zeros(self.vocab))
        return torch.stack(result)

    def credit(self, prefix, tier, delta):
        key = self.key(prefix, tier)
        if key in self.rows[tier]:
            values = self.value[tier]
            values[key] = max(-1.0, min(1.0, 0.8 * values.get(key, 0.0) + 0.2 * delta))

    def observe(self, prefix, y):
        self.tick += 1
        for tier, rows in enumerate(self.rows):
            key = self.key(prefix, tier)
            if key not in rows and len(rows) >= self.cap:
                # Evict lowest surviving mass, breaking ties by key.
                def priority(k, rows=rows, tier=tier):
                    a, t = rows[k]
                    return float(a.sum()) * self.decay(self.tick - t, tier, k), k

                victim = min(rows, key=priority)
                del rows[victim]
                self.value[tier].pop(victim, None)
                self.evicted += 1
            counts, stamp = rows.get(key, (torch.zeros(self.vocab), self.tick))
            counts = counts * self.decay(self.tick - stamp, tier, key)
            # The middle tier gives more weight to locally surprising transitions.
            prob = float((counts[y] + 1) / (counts.sum() + self.vocab))
            counts[y] += min(4.0, -math.log(prob) + 1) if tier == 1 else 1.0
            rows[key] = counts, self.tick
