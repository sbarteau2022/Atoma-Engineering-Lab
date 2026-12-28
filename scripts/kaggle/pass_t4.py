"""What a pass that checks M tokens costs beside a single step, on a T4, in mlx-lm (ONE_MIND.md section 3.7.20).

Provenance: written in this repository, 2026-12-28. Consumer: a private Kaggle script kernel (GPU T4, internet on);
`pass_t4.py local MODEL_DIR` tries it on this machine. Prints everything it finds.

Our own verify pass is Metal only (rt_mlx_model_executor.cpp refuses the verify arm without the row kernel), so this is
the price of the standard pass on this card, not of ours. `free` is a step as mlx-lm serves it: the next one is queued
before this one's token is read. A pass that checks a draft cannot be queued ahead, because the draft hangs on the token,
so every `M` below is read before the next starts. The attention cache is trimmed and the recurrent state put back after
every pass, untimed: a server that rejects tokens also has to keep the state after each row, which is not priced here.
"""
import statistics
import subprocess
import sys
import time

LOCAL = "local" in sys.argv
if not LOCAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlx[cuda12]==0.32.5",
                    "nvidia-cuda-runtime-cu12==12.9.*", "mlx-lm==0.32.2"], check=True)
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.models.cache import KVCache, make_prompt_cache  # noqa: E402

ROUNDS, WIDTHS, CONTEXTS = (1, (1, 2), (4,)) if LOCAL else (25, (1, 2, 3, 4, 5, 6, 7, 8), (512, 2048))
MODELS = [sys.argv[2]] if LOCAL else ["mlx-community/Qwen3.5-0.8B-8bit", "mlx-community/Qwen3.5-0.8B-4bit"]
TEXT = "A pass reads the last token and the drafted ones, and keeps the longest run that agrees with the model. "
print("PASS mlx", mx.__version__, mx.default_device())


def ms(start):
    return 1e3 * (time.perf_counter() - start)


for name in MODELS:
    model, tok = load(name)
    text = tok.encode(TEXT * 200)
    for context in CONTEXTS:
        cache = make_prompt_cache(model)
        for at in range(0, context, 256):
            mx.eval(model(mx.array(text[at:min(at + 256, context)])[None], cache=cache)[:, -1:], [c.state for c in cache])
        other = [None if isinstance(c, KVCache) else list(c.cache) for c in cache]

        def go(m):
            return mx.argmax(model(mx.array(text[context:context + m])[None], cache=cache), axis=-1)

        def back(m):
            for c, kept in zip(cache, other):
                if kept is None:
                    c.trim(m)
                else:
                    c.cache = list(kept)

        took, ids = {m: [] for m in WIDTHS}, {}
        for r in range(ROUNDS + 1):
            for m in WIDTHS[r % len(WIDTHS):] + WIDTHS[:r % len(WIDTHS)]:
                start = time.perf_counter()
                out = go(m)
                mx.eval(out, [c.state for c in cache])
                end = ms(start)
                assert ids.setdefault(m, out.tolist()) == out.tolist(), f"{m} rows: other ids than before"
                if r:
                    took[m].append(end)
                back(m)
        free, y = [], go(1)
        steps = ROUNDS + 3
        mx.async_eval(y)
        for r in range(steps):
            start = time.perf_counter()
            y2 = mx.argmax(model(y, cache=cache), axis=-1)
            mx.async_eval(y2)
            y.item()
            y = y2
            if r > 2:
                free.append(ms(start))
        free = statistics.median(free)
        print(f"PASS {name} context {context}: free step {free:.2f} ms")
        for m in WIDTHS:
            t = statistics.median(took[m])
            print(f"PASS {name} context {context} rows {m}: {t:.2f} ms = {t / free:.3f} free steps, "
                  f"first ids agree with one row {ids[m][0][0] == ids[1][0][0]}", flush=True)
