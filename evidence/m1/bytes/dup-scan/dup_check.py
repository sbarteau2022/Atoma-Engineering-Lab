"""K-10: checks dup_scan.py against MLX's own dequantize, and counts repeats inside the packed codes.

Provenance: written for this repository, 2026-12-16, packet K-10 (ONE_MIND.md 8.4.7). Consumer: run.sh beside it.
Usage: python -I -B dup_check.py <dup_scan.py> <checkpoint dir> <label> <out dir>
Runs the scan (whose summary it prints), then adds the CHECK and EXTRA lines.
"""
import runpy
import sys

import mlx.core as mx
import numpy as np

sys.argv = sys.argv[1:]
g = runpy.run_path(sys.argv[0])
t = mx.load(g["path"])
bits, group = g["bits"], g["group"]
packed = [k for k in g["names"] if k.endswith(".weight") and k[:-7] + ".scales" in t]


def codes(k):
    return np.frombuffer(g["raw"](k).tobytes(), np.uint8)


bad = 0
for k in packed:
    b = k[:-7]
    ref = np.array(mx.dequantize(t[k], t[b + ".scales"].astype(mx.float32), t[b + ".biases"].astype(mx.float32),
                                 group_size=group, bits=bits))
    bad += not np.allclose(ref, g["matrix"](b), rtol=1e-5, atol=1e-6)
print("CHECK dequantized matrices unlike mx.dequantize: %d of %d" % (bad, len(packed)))
for what in ("row", "group"):
    total = distinct = size = 0
    for k in packed:
        w = codes(k)
        step = w.size // t[k].shape[0] if what == "row" else group * bits // 8
        v = w.reshape(-1, step)
        u = np.unique(v.view("V%d" % step)).size
        total, distinct, size = total + len(v), distinct + u, size + (len(v) - u) * step
    print("EXTRA repeated code %ss within a tensor: %d of %d, %d bytes" % (what, total - distinct, total, size))
floor = stored = 0
for k in packed:
    w = codes(k)
    c = np.bincount(w, minlength=256)
    if bits == 4:
        c = c.reshape(16, 16)
        c = c.sum(0) + c.sum(1)
    p = c[c > 0] / c.sum()
    floor, stored = floor - (p * np.log2(p)).sum() * c.sum(), stored + w.size * 8
print("EXTRA order-0 entropy of the codes, per tensor: %.4f of their stored size" % (floor / stored))
