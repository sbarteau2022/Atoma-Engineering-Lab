"""Do the rows of MLX's matrix-tile product keep their bits at every width? (PR-TILE-M1, evidence/metal4/tile-m1/PREREG.txt)
Provenance: written in this repository, 2026-12-26. Consumer: scripts/bench/step_inproc.sh tile.

One matrix of every shape of the checkpoint, its own weights. Eight rows x of a fixed seed. A row's answer in a full tile
of 8 is the reference. The same row is then asked for in every place of the tile, with zeros beside it, and with other
neighbours. It is also asked for alone, which is MLX's vector kernel: there other bits are expected, and counted.
Then the one-launch times of 1, 4 and 8 rows, for reading beside the step only (ONE_MIND.md 8.4.27).
Usage: python3 rows_tile_bits.py <checkpoint folder>"""
import json
import statistics
import sys
import time

import mlx.core as mx

quant = json.load(open(sys.argv[1] + "/config.json"))["quantization"]
weights = mx.load(sys.argv[1] + "/model.safetensors")
seen, bad = set(), 0


def product(m, x):
    y = mx.quantized_matmul(x, *m, transpose=True, group_size=quant["group_size"], bits=quant["bits"])
    mx.eval(y)
    return y


def differ(a, b):
    return int(mx.sum(a.view(mx.uint16) != b.view(mx.uint16)).item())


for name in sorted(weights):
    base = name.removesuffix(".scales")
    if base == name or "vision" in name or weights[name].ndim != 2:
        continue
    m = (weights[base + ".weight"], weights[name], weights[base + ".biases"])
    out, cols = m[0].shape[0], m[1].shape[1] * quant["group_size"]
    if (out, cols) in seen:
        continue
    seen.add((out, cols))
    mx.random.seed(20261226)
    x = mx.random.normal((8, cols)).astype(mx.bfloat16)
    other = mx.random.normal((8, cols)).astype(mx.bfloat16)
    mx.eval(x, other)
    full = product(m, x)
    place = zeros = neighbours = alone = 0
    for r in range(8):
        turned = product(m, mx.concatenate([x[8 - r:], x[:8 - r]]))
        place += differ(turned, mx.concatenate([full[8 - r:], full[:8 - r]]))
        lone = mx.concatenate([x[r:r + 1], mx.zeros((7, cols), mx.bfloat16)])
        zeros += differ(product(m, lone)[:1], full[r:r + 1])
        beside = mx.concatenate([other[:r], x[r:r + 1], other[r + 1:]])
        neighbours += differ(product(m, beside)[r:r + 1], full[r:r + 1])
        alone += differ(product(m, x[r:r + 1]), full[r:r + 1])
    fewer = sum(differ(product(m, x[:n]), full[:n]) for n in range(3, 8))
    ms = {}
    for n in (1, 4, 8) * 3:
        t = []
        for _ in range(20):
            s = time.perf_counter_ns()
            product(m, x[:n])
            t.append((time.perf_counter_ns() - s) / 1e6)
        ms.setdefault(n, []).append(statistics.median(t))
    bad += place + zeros + neighbours
    print(f"{out}x{cols} {quant['bits']}-bit {base}: values that differ from the full tile's: place {place}, zeros beside "
          f"{zeros}, other neighbours {neighbours}, 3 to 7 rows {fewer}, alone {alone} of {8 * out}; one launch, ms: "
          + ", ".join(f"{n} rows {min(v):.3f}" for n, v in ms.items()), flush=True)
print(f"place, zeros and neighbours together: {bad} values differ")
