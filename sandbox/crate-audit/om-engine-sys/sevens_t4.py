"""MLX's quantized matrix product on a T4, whole and in pieces of seven rows (ESY-11 of
evidence/crate-audit/om-engine-sys/PREREG-FIX.txt).

Provenance: written in this repository, 2026-12-24, from mlx v0.32.5 backend/cuda/quantized/quantized.cpp (which kernel
is chosen when). Consumer: a private Kaggle script kernel (GPU T4, internet on). Prints everything it finds.
"""
import statistics
import subprocess
import sys
import time

if "local" not in sys.argv:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlx[cuda12]==0.32.5", "nvidia-cuda-runtime-cu12==12.9.*"],
                   check=True)
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)

import mlx.core as mx  # noqa: E402

REPS = 2 if "local" in sys.argv else 25
SHAPES = {"head": (248320, 1024), "mlp up": (3584, 1024), "mlp down": (1024, 3584), "qkv": (6144, 1024)}
print("SEVENS mlx", mx.__version__, mx.default_device())


def product(x, w):
    return mx.quantized_matmul(x, *w, transpose=True, group_size=64, bits=8)


def pieces(x, w, n):
    rows = x.reshape(-1, 1, x.shape[-1])
    y = mx.concatenate([product(rows[i : i + n], w) for i in range(0, rows.shape[0], n)])
    return y.reshape(*x.shape[:-1], y.shape[-1])


def ms(f):
    mx.eval(f())
    out = []
    for _ in range(REPS):
        t = time.perf_counter()
        mx.eval(f())
        out.append(1e3 * (time.perf_counter() - t))
    return statistics.median(out)


for name, (outs, ins) in SHAPES.items():
    mx.random.seed(1)
    w = mx.quantize(mx.random.normal((outs, ins)).astype(mx.bfloat16) * 0.02, group_size=64, bits=8)
    mx.eval(w)
    for m in (1, 4, 7, 8, 16, 32, 64, 256, 512):
        if name == "head" and m > 16:
            break  # the engine asks the head for one position a sequence
        for what, shape in (("rows", (m, 1, ins)), ("positions", (1, m, ins))):
            x = mx.random.normal(shape).astype(mx.bfloat16)
            mx.eval(x)
            alone = mx.concatenate([product(r[None, None], w) for r in x.reshape(-1, ins)]).reshape(*shape[:-1], outs)
            same = [bool(mx.array_equal(y, alone)) for y in (product(x, w), pieces(x, w, 7))]
            print(f"SEVENS {name} {m} {what}: whole {ms(lambda: product(x, w)):.3f} ms, sevens "
                  f"{ms(lambda: pieces(x, w, 7)):.3f} ms, equal to each row alone: whole {same[0]}, sevens {same[1]}", flush=True)
