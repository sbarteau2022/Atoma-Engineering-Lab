"""mlx-lm's own greedy decode of a given prompt, with the time of each token (packet K-11, first step).
Provenance: written in this repository for batch V3, 2026-12-15. Consumer: scripts/bench/bus_share.sh.
Prints what `parity decode` prints: ready, then "step <j> <start ns> <end ns> <token>", then done.
Usage: python -I -B bus_share_mlxlm.py <checkpoint dir> <ids.u32> <prompt tokens> <new tokens>"""
import sys
import time

import mlx.core as mx
import numpy as np
from mlx_lm.generate import generate_step
from mlx_lm.utils import load

ckpt, ids, prompt, new = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
model, _ = load(ckpt)
tokens = np.fromfile(ids, dtype="<u4")[:prompt]
assert len(tokens) == prompt
now = lambda: time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)
steps = []
gen = generate_step(mx.array(tokens), model, max_tokens=new + 1, prefill_step_size=512)
next(gen)
print("ready", flush=True)
t = now()
for j, (token, _) in enumerate(gen):
    e = now()
    steps.append((j, t, e, int(token)))
    t = e
assert len(steps) == new
for s in steps:
    print("step %d %d %d %d" % s)
print("done")
