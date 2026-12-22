"""mlx_lm.server with one part of the model's step computed twice (probe SHARE, ONE_MIND.md 8.4.28).
Provenance: written in this repository, 2026-12-22. Consumer: scripts/bench/rows_share.sh.

In a decode step the part RT_SHARE names is computed a second time and the step waits for that result too; nothing reads it, so the
reply keeps its text. The parts are those of scripts/bench/rows_share.patch, which does the same to om-server.
Usage: RT_SHARE=<part> python -I rows_share_mlxlm.py <arguments of mlx_lm.server>"""
import os
import signal
import sys

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import qwen3_5

PARTS = ("none", "all", "matrices", "head", "attention", "recurrence", "rotation", "convolution")
PART = os.environ.get("RT_SHARE", "none")
if PART not in PARTS:
    raise SystemExit(f"refused: RT_SHARE={PART}, not one of {PARTS}")
again, count, decode = [], [0], [False]


def twice(owner, name, part):
    once = getattr(owner, name)

    def call(*a, **k):
        y = once(*a, **k)
        if decode[0] and PART in (part, "all"):
            z = once(*a, **k)
            again.extend(z if isinstance(z, (tuple, list)) else [z])
            count[0] += 1
        return y

    setattr(owner, name, call)


twice(nn.QuantizedLinear, "__call__", "matrices")
twice(nn.QuantizedEmbedding, "as_linear", "head")
twice(mx.fast, "scaled_dot_product_attention", "attention")
twice(mx.fast, "rope", "rotation")
twice(nn.Conv1d, "__call__", "convolution")
twice(qwen3_5, "gated_delta_update", "recurrence")
model_call = qwen3_5.TextModel.__call__


def step(self, inputs, *a, **k):
    again.clear()
    decode[0] = inputs.shape[1] == 1  # a prompt's chunk is left alone: its spare results would take gigabytes
    y = model_call(self, inputs, *a, **k)
    if again:
        y = mx.depends(y, list(again))
        again.clear()
    return y


qwen3_5.TextModel.__call__ = step


def end(*_):
    print(f"RT_SHARE part={PART} computed_again={count[0]}", file=sys.stderr, flush=True)
    os._exit(0)  # the server's generation thread would keep the process alive


if __name__ == "__main__":
    from mlx_lm.server import main

    signal.signal(signal.SIGTERM, end)
    main()
