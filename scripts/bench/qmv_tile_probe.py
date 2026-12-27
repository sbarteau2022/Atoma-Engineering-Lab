"""Is the GPU's matrix instruction a chain of fused multiply-adds, do the tile and lone kernels of native/rt/rt_qmv_tile.h
give one row the same bits, and what does a launch of each take? (PR-QMV-TILE, evidence/metal4/qmv-tile/PREREG.txt)
Provenance: written in this repository, 2026-12-27. Consumer: .github/workflows/metal-qmv-tile.yml. Usage: python3 qmv_tile_probe.py"""
import itertools
import re
import statistics
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

RT = Path(__file__).resolve().parents[2] / "native/rt"


def body(header, name):
    return re.search(name + r'\(\) \{\s*return R"METAL\((.*?)\)METAL"', (RT / header).read_text(), re.S)[1]


print("device", mx.device_info())
# 1. The instruction. D = A B + C for many random blocks, then every order of the eight steps, on the CPU.
n = 64
order = mx.fast.metal_kernel(name="mma_order", input_names=["a", "b", "c"], output_names=["d"], source="""
  const uint lane = thread_index_in_simdgroup, qid = lane / 4;
  const uint fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  const uint at = threadgroup_position_in_grid.x * 64 + fm * 8 + fn;
  simdgroup_matrix<float, 8, 8> A, B, C, D;
  reinterpret_cast<thread float2&>(A.thread_elements()) = float2(a[at], a[at + 1]);
  reinterpret_cast<thread float2&>(B.thread_elements()) = float2(b[at], b[at + 1]);
  reinterpret_cast<thread float2&>(C.thread_elements()) = float2(c[at], c[at + 1]);
  simdgroup_multiply_accumulate(D, A, B, C);
  const float2 v = reinterpret_cast<thread float2&>(D.thread_elements());
  d[at] = v.x; d[at + 1] = v.y;""")
rng = np.random.default_rng(20261227)
a, b, c = (rng.standard_normal((n, 8, 8)).astype(np.float32) for _ in range(3))
d = np.array(order(inputs=[mx.array(v) for v in (a, b, c)], grid=(32 * n, 1, 1), threadgroup=(32, 1, 1),
                   output_shapes=[(n, 8, 8)], output_dtypes=[mx.float32])[0])
prod = a.astype(np.float64)[:, :, None, :] * b.astype(np.float64).transpose(0, 2, 1)[:, None, :, :]  # exact in float64


def chain(perm, start, fused, k):
    acc = np.zeros_like(c[:k]) if start == "zero" else c[:k].copy()
    for j in perm:
        p = prod[:k, :, :, j] if fused else prod[:k, :, :, j].astype(np.float32).astype(np.float64)
        acc = (acc.astype(np.float64) + p).astype(np.float32)
    return (acc.astype(np.float64) + c[:k]).astype(np.float32) if start == "zero" else acc


for start, fused in itertools.product(("C", "zero"), (True, False)):
    found = [p for p in itertools.permutations(range(8)) if np.mean(chain(p, start, fused, 1) != d[:1]) < 0.02]
    said = [(p, int((chain(p, start, fused, n) != d).sum())) for p in found[:4]]
    first = int((chain(range(8), start, fused, n) != d).sum())
    print(f"order: from {start}, {'fused' if fused else 'rounded product'}: in turn, {first} of {d.size} differ; orders that fit: {len(found)} {said}", flush=True)

LONE = ("lone", "lone8", "held", "held8")
# 2. The two kernels, and 3. the launches.
kernels = {name: mx.fast.metal_kernel(name=name, input_names=["w", "scales", "biases", "x"], output_names=["y"], source=src)
           for name, src in {"rows": body("rt_qmv_rows.h", "rt_qmv_rows_body"), "tile": body("rt_qmv_tile.h", "rt_qmv_tile_body"),
                             **dict.fromkeys(LONE, body("rt_qmv_tile.h", "rt_qmv_lone_body"))}.items()}


def launch(arm, m, x, bits):
    rows, cols = x.shape
    out = m[0].shape[0]
    if arm == "mlx":
        return mx.quantized_matmul(x, *m, transpose=True, group_size=64, bits=bits)
    t = [("T", mx.bfloat16), ("BITS", bits), ("COLS", cols), ("OUT", out), ("ROWS", rows)]
    if arm == "rows":
        blocks = min((rows + 3) // 4, 4)
        grid, group, t = (32, out // 4, blocks), (32, 2, blocks), t + [("RB", 4), ("GROUP_BLOCKS", blocks)]
    elif arm == "tile":
        tn = 4 if out % 32 == 0 else 2 if out % 16 == 0 else 1
        grid, group, t = (32 * (out // (8 * tn)), 4, (rows + 7) // 8), (32, 4, 1), t + [("TN", tn)]
    else:
        per = 8 if arm.endswith("8") else 4
        grid, group = (32 * ((out + 8 * per - 1) // (8 * per)), 1, rows), (32, 1, 1)
        t = t + [("HELD", arm.startswith("held")), ("R", per)]
    return kernels[arm](inputs=[*m, x], grid=grid, threadgroup=group, template=t, output_shapes=[(rows, out)], output_dtypes=[mx.bfloat16])[0]


def differ(p, q):
    return int(mx.sum(p.view(mx.uint16) != q.view(mx.uint16)).item())


bad = 0
for bits in (4, 8):
    for out, cols in ((248320, 1024), (3584, 1024), (1024, 3584), (6144, 1024), (1024, 2048), (2048, 1024), (4096, 1024), (512, 1024), (16, 1024)):
        mx.random.seed(out + cols + bits)
        m = (mx.array(rng.integers(0, 2**32, (out, cols * bits // 32), np.uint32)),
             (mx.random.normal((out, cols // 64)) * 0.01).astype(mx.bfloat16), (mx.random.normal((out, cols // 64)) * 0.08).astype(mx.bfloat16))
        x = mx.random.normal((33, cols)).astype(mx.bfloat16)
        mx.eval(m, x)
        alone = mx.concatenate([launch("lone", m, x[r:r + 1], bits) for r in range(33)])
        wrong = {f"tile {r}": differ(launch("tile", m, x[:r], bits), alone[:r]) for r in (1, 2, 3, 7, 8, 9, 16, 33)}
        wrong |= {arm + " 5": differ(launch(arm, m, x[:5], bits), alone[:5]) for arm in LONE}
        bad += sum(wrong.values())
        # Against the exact answer, and MLX's one-row kernel against it, as a check that both compute the product.
        w = mx.dequantize(*m, group_size=64, bits=bits)[:512].astype(mx.float32)
        exact = np.array(x[:1].astype(mx.float32)).astype(np.float64) @ np.array(w).astype(np.float64).T
        rms = [float(np.sqrt(np.mean((np.array(v[:1, :512].astype(mx.float32)) - exact) ** 2) / np.mean(exact**2))) for v in (alone, launch("mlx", m, x[:1], bits))]
        per = 4 if out > 200000 else 32
        ms = {}
        cells = [(arm, r) for r in (1, 2, 4, 8) for arm in ("mlx", "rows", "tile", *LONE) if not (arm in LONE and r > 1)]
        for turn in range(12):
            for arm, r in cells if turn % 2 else cells[::-1]:
                inputs = [x[i % 25:i % 25 + r] + 0 for i in range(per)]
                mx.eval(inputs)
                s = time.perf_counter_ns()
                mx.eval([launch(arm, m, v, bits) for v in inputs])
                if turn > 1:
                    ms.setdefault((arm, r), []).append((time.perf_counter_ns() - s) / 1e3 / per)
        print(f"{bits}-bit {out}x{cols}: values that differ {wrong}; error ours {rms[0]:.2e} mlx {rms[1]:.2e}")
        for r in (1, 2, 4, 8):
            print(f"    {r} rows, us a launch: " + ", ".join(f"{arm} {statistics.median(ms[arm, r]):.1f}" for arm in ("mlx", "rows", "tile", *LONE) if (arm, r) in ms), flush=True)
print(f"tile against lone, all shapes: {bad} values differ")
