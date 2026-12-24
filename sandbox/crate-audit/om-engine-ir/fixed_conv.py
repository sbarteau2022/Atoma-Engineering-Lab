"""The price of a convolution that never depends on the batch, on a Kaggle T4 (E3 of
evidence/crate-audit/om-engine-ir/PREREG.txt).

Provenance: written in this repository, 2026-12-24. Consumer: a private Kaggle script kernel (GPU T4, internet on); the
text is ONE_MIND.md of commit d05a15fb. Everything it finds is printed, since the console log is what comes back.
"""
import statistics
import subprocess
import sys
import time
import urllib.request

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlx[cuda12]==0.32.5", "mlx-lm==0.32.2"], check=True)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.models import cache  # noqa: E402

TEXT = "https://raw.githubusercontent.com/sbarteau2022/atoma-engineering-lab/d05a15fb/ONE_MIND.md"
PROMPT, STEPS, ROUNDS, WIDTHS = 64, 100, 5, (1, 2, 4, 8)
stock = nn.Conv1d.__call__
used = {"fixed": 0}


@mx.compile
def ordered(a, b, c, d, w):
    return ((a * w[0] + b * w[1]) + c * w[2]) + d * w[3]


def fixed(self, x):
    kernel = self.weight.shape[1]
    assert kernel == 4 and self.weight.shape[2] == 1 and "bias" not in self and self.padding == 0, self
    used["fixed"] += 1
    n = x.shape[1] - 3
    return ordered(x[:, :n], x[:, 1 : n + 1], x[:, 2 : n + 2], x[:, 3 : n + 3], self.weight[:, :, 0].T)


def decode(ids):
    """Logits of each fed token, and the time of each step."""
    kv = cache.make_prompt_cache(model)
    mx.eval(model(ids[:, :PROMPT], cache=kv))
    mx.eval([c.state for c in kv])
    logits, times = [], []
    for at in range(PROMPT, PROMPT + STEPS):
        t = time.perf_counter()
        y = model(ids[:, at : at + 1], cache=kv)[:, -1]
        mx.eval(y)
        times.append(time.perf_counter() - t)
        logits.append(y)
    return mx.stack(logits, 1), times


model, tokenizer = load("mlx-community/Qwen3.5-0.8B-8bit")
print("mlx", mx.__version__, mx.default_device())
ids = tokenizer.encode(urllib.request.urlopen(TEXT).read().decode()[:60000])
rows = mx.array([ids[i * 700 : i * 700 + PROMPT + STEPS] for i in range(max(WIDTHS))])
arms = {"stock": stock, "fixed": fixed}

# The two forms are the same sum: they agree to rounding on a real decode.
got = {}
for arm, call in arms.items():
    nn.Conv1d.__call__ = call
    got[arm] = decode(rows[:1])[0]
gap = mx.max(mx.abs(got["stock"].astype(mx.float32) - got["fixed"].astype(mx.float32))).item()
print(f"largest gap between the two forms, one row: {gap:.4g} (logits up to {mx.max(mx.abs(got['stock'])).item():.4g})")
assert used["fixed"] == 18 * (STEPS + 1), used

print("\narm    width  rows differing in any bit from the row alone  steps that differ  largest gap")
for arm, call in arms.items():
    nn.Conv1d.__call__ = call
    alone = [decode(rows[r : r + 1])[0] for r in range(max(WIDTHS))]
    for n in WIDTHS:
        y, _ = decode(rows[:n])
        off = [mx.any(y[r] != alone[r][0], axis=-1) for r in range(n)]
        steps = [int(mx.sum(o).item()) for o in off]
        big = max(mx.max(mx.abs(y[r].astype(mx.float32) - alone[r][0].astype(mx.float32))).item() for r in range(n))
        print(f"{arm:6} {n:5}  {sum(s > 0 for s in steps)} of {n}   {sum(steps)} of {n * STEPS}   {big:.4g}", flush=True)

times = {(a, n): [] for a in arms for n in WIDTHS}
for k in range(ROUNDS + 1):
    for n in WIDTHS:
        for arm in list(arms)[:: 1 if k % 2 else -1]:
            nn.Conv1d.__call__ = arms[arm]
            t = statistics.median(decode(rows[:n])[1])
            if k:
                times[arm, n].append(t)
print("\nwidth  stock ms  fixed ms  fixed over stock (each round)")
for n in WIDTHS:
    s, f = times["stock", n], times["fixed", n]
    each = " ".join(f"{b / a:.3f}" for a, b in zip(s, f))
    print(f"{n:5}  {1e3 * statistics.median(s):.3f}  {1e3 * statistics.median(f):.3f}  "
          f"{statistics.median(f) / statistics.median(s):.3f}  ({each})")
print("DONE")
