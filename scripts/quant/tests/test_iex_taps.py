"""The taps of iex_run.py's order map change nothing: one pass with them gives the logits it gives without them.

Provenance: written in this repository (2026-12-17) for PR-IEX-1 step 4. Consumer: iex_step4_dev.sh.

Usage: <python with mlx> -I -B test_iex_taps.py <X16|A4s> <checkpoint> <pack dir> <PR-MLX-3 case file> <development file> <case>
"""
import importlib.util
import os
import sys

import mlx.core as mx
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("iex_run", os.path.join(HERE, "..", "iex_run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

arm, ckpt, pack, judged, dev, case = sys.argv[1:7]
ids = dict(run.reference.iex_cases(judged, dev)[1])[case]
model, _ = run.build(arm, ckpt, pack)


def logits(size):
    cache, rows = run.make_prompt_cache(model), []
    for i in range(0, len(ids), size):
        if probe is not None:
            probe.start(i)
        rows.append(np.array(model(mx.array([ids[i:i + size]]), cache=cache)[0]))
    return np.concatenate(rows).tobytes()


probe = None
plain = [logits(n) for n in (1, len(ids))]
use = run.tap(model)
store = run.Store(len(ids))
tapped = []
for n in (1, len(ids)):
    probe = run.Probe(len(ids), store, n == 1)
    use(probe)
    tapped.append(logits(n))
store.close()
ok = plain == tapped
print("%s %s %s: %d rows, token by token and in one pass, the same logits with and without the taps"
      % ("ok   " if ok else "FAIL ", arm, case, len(ids)))
sys.exit(not ok)
