"""Which MLX operation gives a row other bits in a batch than alone (packet RES on CUDA, ONE_MIND.md 8.4.25).
Provenance: written in this repository, 2026-12-22. Consumer: scripts/kaggle/kaggle0.py, KAGGLE0_MODE=rowops.

Run 2 of packet RES on a T4 found that a pass of several sequences leaves other state bits than the same sequences
one a pass. Such a pass shares MLX's own operations between its rows. This runs mlx-lm's Qwen3.5 on N real passages at
once and, at every shared operation of a decode step, computes each row alone from the same inputs and compares bits.
Usage: python3 row_ops.py <checkpoint folder> <text file>"""
import collections
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm import load
from mlx_lm.models import cache, qwen3_5

PROMPT, STEPS, WIDTHS = 48, 12, (2, 3, 4)
seen = collections.defaultdict(lambda: [0, 0, 0, 0.0])  # calls, rows that differ, values that differ, largest gap
state = {"n": 0}


def arrays(y):
    return list(y) if isinstance(y, (tuple, list)) else [y]


def watch(owner, name, label):
    once = getattr(owner, name)

    def call(*a, **k):
        y = once(*a, **k)
        n = state["n"]
        if n == 0:
            return y
        state["n"] = 0  # what this operation is made of is not looked at again
        for r in range(n):
            def row(v):
                return v[r : r + 1] if isinstance(v, mx.array) and v.ndim > 1 and v.shape[0] == n else v
            alone = once(*[row(v) for v in a], **{q: row(v) for q, v in k.items()})
            for o, (b, c) in enumerate(zip(arrays(y), arrays(alone))):
                s = seen[label + (f" output {o}" if isinstance(y, (tuple, list)) else ""), n, str(b.dtype)]
                b = b[r : r + 1]
                bits = {2: mx.uint16, 4: mx.uint32}[b.dtype.size]
                off = int(mx.sum(mx.view(mx.contiguous(b), bits) != mx.view(mx.contiguous(c), bits)).item())
                s[0] += 1
                if off:
                    s[1] += 1
                    s[2] += off
                    s[3] = max(s[3], float(mx.max(mx.abs(b.astype(mx.float32) - c.astype(mx.float32))).item()))
        state["n"] = n
        return y

    setattr(owner, name, call)


watch(nn.Conv1d, "__call__", "conv1d")
watch(mx.fast, "rms_norm", "rms_norm")
watch(mx.fast, "rope", "rope")
watch(mx.fast, "scaled_dot_product_attention", "attention")
watch(mx, "quantized_matmul", "quantized_matmul")
watch(qwen3_5, "gated_delta_update", "gated_delta_update")

model, tokenizer = load(sys.argv[1])
ids = tokenizer.encode(open(sys.argv[2]).read()[:40000])
print("mlx", mx.__version__, mx.default_device(), "checkpoint", sys.argv[1].rstrip("/").rsplit("/", 1)[-1])
for n in WIDTHS:
    kv = cache.make_prompt_cache(model)
    x = mx.array([ids[i * 700 : i * 700 + PROMPT] for i in range(n)])
    for _ in range(STEPS):
        state["n"] = n if x.shape[1] == 1 else 0
        logits = model(x, cache=kv)
        x = mx.argmax(logits[:, -1:], axis=-1)
        mx.eval(x)
print(f"{'operation':32} {'rows':>4} {'type':18} {'compared':>8} {'differ':>7} {'values':>9} {'largest gap':>12}")
for (label, n, kind), (calls, rows, values, gap) in sorted(seen.items()):
    print(f"{label:32} {n:4} {kind:18} {calls:8} {rows:7} {values:9} {gap:12.3g}")
