"""What a pass of several tokens costs on a T4 when the weights are read once (packet ROWS-CUDA, ONE_MIND.md 3.7.22).

Provenance: written in this repository, 2026-12-28; the pass is timed as scripts/kaggle/pass_t4.py times it. Consumer: a
private Kaggle script kernel (GPU T4, internet on). Lines it is read against: evidence/kaggle/rows-t4/PREREG.txt.
  rows_t4.py pack > one.py      this file with native/rt/rt_cuda_rows.h inside, to run where the repository is not
  rows_t4.py local MODEL_DIR    this machine's processor: MLX's own operations in place of the kernels, to try the script
Three parts, all in mlx-lm with the kernels of rt_cuda_rows.h put in place of MLX's operations: the matrix products alone
(time, bits, error against exact sums), whole passes of 1 to 8 tokens, and which operation of a pass leaves other bits
than single steps do.
"""
import hashlib
import os
import re
import statistics
import subprocess
import sys
import time

HEADER = None  # `pack` puts the text of rt_cuda_rows.h here
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
if HEADER is None:
    HEADER = open(os.path.join(HERE, "../../native/rt/rt_cuda_rows.h")).read()
if sys.argv[1:] == ["pack"]:
    print(open(os.path.abspath(__file__)).read().replace("HEADER = None", "HEADER = " + repr(HEADER), 1), end="")
    sys.exit()
TEXTS = dict(re.findall(r'inline const char\* (\w+)\(\) \{\s*return R"CUDA\((.*?)\)CUDA"', HEADER, re.S))
LOCAL = "local" in sys.argv
if not LOCAL:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mlx[cuda12]==0.32.5",
                    "nvidia-cuda-runtime-cu12==12.9.*", "mlx-lm==0.32.2"], check=True)
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.max.sm,clocks.max.mem,ecc.mode.current,power.limit",
                          "--format=csv"], capture_output=True, text=True).stdout)

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.models import qwen3_5, qwen3_next  # noqa: E402
from mlx_lm.models.cache import KVCache, make_prompt_cache  # noqa: E402
from mlx_lm.models.gated_delta import compute_g  # noqa: E402

ROUNDS, REPEAT, WIDTHS, CONTEXT = (1, 1, (1, 2), 8) if LOCAL else (15, 7, (1, 2, 3, 4, 5, 6, 7, 8), 512)
SPLITS = [(16, 32), (16, 64), (32, 32), (32, 64)][:1 if LOCAL else 4]  # values a thread holds, sums a block makes at most
SHARED = 48 << 10  # bytes of shared memory a block may have
MODELS = [sys.argv[2]] if LOCAL else ["mlx-community/Qwen3.5-0.8B-8bit", "mlx-community/Qwen3.5-0.8B-4bit"]
TEXT = "A pass reads the last token and the drafted ones, and keeps the longest run that agrees with the model. "
KERNELS = {}
print("ROWS mlx", mx.__version__, mx.default_device(), "header", hashlib.sha256(HEADER.encode()).hexdigest()[:16])


def kernel(name, inputs, outputs):
    if name not in KERNELS:
        KERNELS[name] = mx.fast.cuda_kernel(name="rt_" + name, input_names=inputs, output_names=outputs,
                                            source=TEXTS[f"cuda_{name}_body"], header=TEXTS["cuda_rows_header"])
    return KERNELS[name]


def library(x, m):
    return mx.quantized_matmul(x, m["weight"], scales=m["scales"], biases=m["biases"], transpose=True,
                               group_size=m.group_size, bits=m.bits)


def qmv_rows(x, m, split):
    """x [rows, columns] times the module's matrix, every row with the bits it has alone."""
    if LOCAL:
        return mx.concatenate([library(x[r:r + 1], m) for r in range(x.shape[0])])
    values, sums = split
    (rows, columns), out = x.shape, m["weight"].shape[0]
    lanes, block = columns // values, 64
    while block * rows > sums or out % block or 4 * lanes * (block * rows | 1) > SHARED:
        block //= 2
    return kernel("qmv_rows", ["w", "scales", "biases", "x"], ["y"])(
        inputs=[m["weight"], m["scales"], m["biases"], x], output_shapes=[(rows, out)], output_dtypes=[mx.bfloat16],
        grid=(lanes * (out // block), 1, 1), threadgroup=(lanes, 1, 1),
        template=[("T", mx.bfloat16), ("BITS", m.bits), ("COLS", columns), ("ROWS", rows), ("V", values), ("B", block)])[0]


def gdn_rows(q, k, v, g, beta, state):
    """The recurrence over the tokens of q .. beta [1, T, ..]: outputs and the state after the last."""
    if LOCAL:
        return mx.fast.gated_delta_update(q, k, v, g, beta, state)
    (_, tokens, hk, dk), (hv, dv) = q.shape, v.shape[2:]
    y, after = kernel("gdn_rows", ["q", "k", "v", "g", "beta", "state"], ["y", "state_out"])(
        inputs=[q, k, v, g, beta, state], output_shapes=[(1, tokens, hv, dv), state.shape],
        output_dtypes=[mx.bfloat16, mx.float32], grid=(dv * 32, hv, 1), threadgroup=(256, 1, 1),
        template=[("OutT", mx.bfloat16), ("T", tokens), ("SKIP", 0), ("Hk", hk), ("Hv", hv), ("Dk", dk), ("Dv", dv)])
    return y, after


def conv_rows(line, taps):
    """line [1, K - 1 + T, C], taps [C, K, 1]: the T outputs of the depthwise convolution."""
    if LOCAL:
        return mx.conv1d(line, taps, groups=line.shape[2])
    _, length, channels = line.shape
    k = taps.shape[1]
    return kernel("conv_rows", ["line", "taps"], ["y"])(
        inputs=[line, taps], output_shapes=[(1, length - k + 1, channels)], output_dtypes=[mx.bfloat16],
        grid=(channels, 1, 1), threadgroup=(256, 1, 1),
        template=[("OutT", mx.bfloat16), ("T", length - k + 1), ("C", channels), ("K", k)])[0]


# ---- mlx-lm with some of its operations replaced
STOCK = (nn.QuantizedLinear.__call__, nn.QuantizedEmbedding.as_linear, qwen3_5.gated_delta_update, nn.Conv1d.__call__,
         qwen3_next.scaled_dot_product_attention)
SEEN = {}  # (outputs, columns) -> [module, times a step uses the shape, an input of it]


def product(m, x, split):
    if x.shape[-2] > 8 or x.shape[0] != 1:
        return library(x, m)
    return qmv_rows(x[0], m, split)[None]


def use(which, split=None):
    linear, head, gdn, conv, _ = STOCK
    if "products" in which:
        linear = head = lambda self, x: product(self, x, split)
    if "watch" in which:
        def linear(self, x):
            got = SEEN.setdefault((self["weight"].shape[0], x.shape[-1]), [self, 0, x[0]])
            got[1] += 1
            return library(x, self)
        head = linear
    if "recurrence" in which:
        def gdn(q, k, v, a, b, a_log, dt_bias, state=None, mask=None, **_):
            g, beta = compute_g(a_log, a, dt_bias), mx.sigmoid(b)
            if state is None or q.shape[1] > 8:
                return mx.fast.gated_delta_update(q, k, v, g, beta, state)
            return gdn_rows(q, k, v, g, beta, state)

        def conv(self, x):
            return conv_rows(x, self.weight) if x.shape[1] <= 11 else STOCK[3](self, x)
    nn.QuantizedLinear.__call__, nn.QuantizedEmbedding.as_linear = linear, head
    qwen3_5.gated_delta_update, nn.Conv1d.__call__ = gdn, conv


def ms(start):
    return 1e3 * (time.perf_counter() - start)


def each(make, copies):
    """Milliseconds of one of `copies` launches evaluated together, the median of REPEAT."""
    took = []
    for r in range(REPEAT + 1):
        start = time.perf_counter()
        mx.eval([make(i) for i in range(copies)])
        if r:
            took.append(ms(start) / copies)
        else:
            first = ms(start)
    return statistics.median(took), first


def bits(a):
    return np.array(mx.view(a, mx.uint16 if a.dtype == mx.bfloat16 else mx.uint32))


def exact(x, m, most=4096):
    """The product in float64 from the stored values, for the first `most` outputs."""
    w = np.array(m["weight"][:most])
    per = 32 // m.bits
    q = ((w[:, :, None] >> (np.arange(per, dtype=np.uint32) * m.bits)) & ((1 << m.bits) - 1)).reshape(len(w), -1)
    s, b = (np.repeat(np.array(m[n][:most].astype(mx.float32), dtype=np.float64), 64, axis=1) for n in ("scales", "biases"))
    return np.array(x.astype(mx.float32), dtype=np.float64) @ (s * q + b).T


def products(name):
    """The products of one step alone. Returns the split with the smallest sum at 4 rows."""
    ours, theirs, wrong = {}, {}, 0
    for (out, columns), (m, uses, x) in sorted(SEEN.items()):
        copies = 1 if LOCAL else 6 if out > 100000 else 40
        xs = [mx.contiguous(x * (1 + i / 64)) for i in range(copies)]
        mx.eval(xs)
        for rows in (r for r in WIDTHS if r < 8):
            theirs[out, columns, rows] = each(lambda i: library(xs[i][None, :rows], m), copies)[0]
        for split in SPLITS:
            alone = [bits(qmv_rows(x[r:r + 1], m, split))[0] for r in range(x.shape[0])]
            for rows in WIDTHS if split == SPLITS[0] else (1, 4, 8):
                y = bits(qmv_rows(x[:rows], m, split))
                z = bits(qmv_rows(x[8 - rows:], m, split)) if not LOCAL else y
                bad = sum(not np.array_equal(y[r], alone[r]) for r in range(rows))
                bad += 0 if LOCAL else sum(not np.array_equal(z[r], alone[8 - rows + r]) for r in range(rows))
                wrong += bad
                took, first = each(lambda i: qmv_rows(xs[i][:rows], m, split), copies)
                ours[split, out, columns, rows] = took
                print(f"PRODUCT {name} {out}x{columns} rows {rows} split {split}: {took:.4f} ms, MLX "
                      f"{theirs.get((out, columns, rows), float('nan')):.4f}, rows with other bits than alone {bad}")
            true = exact(x, m)
            near = [np.sqrt(np.mean((np.array(y[:, :4096].astype(mx.float32), dtype=np.float64) - true) ** 2))
                    for y in (qmv_rows(x, m, split), mx.concatenate([library(x[r:r + 1], m) for r in range(x.shape[0])]))]
            print(f"ERROR {name} {out}x{columns} split {split}: ours {near[0]:.4e} MLX {near[1]:.4e} ratio "
                  f"{near[0] / near[1]:.4f}", flush=True)
    sums = {}
    for split in SPLITS:
        for rows in WIDTHS if split == SPLITS[0] else (1, 4, 8):
            if rows in WIDTHS:
                sums[split, rows] = sum(SEEN[o, c][1] * t for (s, o, c, r), t in ours.items() if (s, r) == (split, rows))
        print(f"STEP {name} split {split}: products of a step, ms by rows",
              " ".join(f"{r}={t:.3f}" for (s, r), t in sums.items() if s == split))
    print(f"STEP {name} MLX: products of a step, ms by rows", " ".join(
        f"{rows}={sum(SEEN[o, c][1] * t for (o, c, r), t in theirs.items() if r == rows):.3f}" for rows in WIDTHS if rows < 8))
    best = min(SPLITS, key=lambda s: sums[s, WIDTHS[-1] if LOCAL else 4])
    print(f"STEP {name}: split chosen {best}, rows with other bits than alone, all products {wrong}", flush=True)
    return best


def fresh(model, text):
    cache = make_prompt_cache(model)
    for at in range(0, CONTEXT, 256):
        mx.eval(model(mx.array(text[at:min(at + 256, CONTEXT)])[None], cache=cache)[:, -1:], [c.state for c in cache])
    return cache, [None if isinstance(c, KVCache) else list(c.cache) for c in cache]


def back(cache, other, m):
    for c, kept in zip(cache, other):
        if kept is None:
            c.trim(m)
        else:
            c.cache = list(kept)


def passes(name, label, model, text):
    cache, other = fresh(model, text)

    def go(m):
        return mx.argmax(model(mx.array(text[CONTEXT:CONTEXT + m])[None], cache=cache), axis=-1)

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
            back(cache, other, m)
    free, y = [], go(1)
    mx.async_eval(y)
    for r in range(5 if LOCAL else 60):
        start = time.perf_counter()
        y2 = mx.argmax(model(y, cache=cache), axis=-1)
        mx.async_eval(y2)
        y.item()
        y = y2
        if r > 2:
            free.append(ms(start))
    free = statistics.median(free)
    print(f"PASS {name} {label}: free step {free:.2f} ms; by rows, ms and free steps",
          " ".join(f"{m}={statistics.median(took[m]):.2f}={statistics.median(took[m]) / free:.3f}" for m in WIDTHS),
          "first ids agree", all(ids[m][0][0] == ids[1][0][0] for m in WIDTHS), flush=True)


def differ(a, b):
    a, b = bits(mx.contiguous(a)), bits(mx.contiguous(b))
    return f"{int((a != b).sum())} of {a.size}"


def arrays(c):
    return [a for a in (c.state if isinstance(c, KVCache) else c.cache) if isinstance(a, mx.array)]


def tokens_alone(name, model, text, m=2 if LOCAL else 4):
    """A pass of m tokens against m single steps, then attention's call alone."""
    calls = []

    def watch(q, k, v, cache, scale, mask, **more):
        calls.append((q, k, v, scale))
        return STOCK[4](q, k, v, cache, scale=scale, mask=mask, **more)

    cache, other = fresh(model, text)
    qwen3_next.scaled_dot_product_attention = watch
    whole = model(mx.array(text[CONTEXT:CONTEXT + m])[None], cache=cache)
    qwen3_next.scaled_dot_product_attention = STOCK[4]
    after = [[mx.contiguous(a) for a in arrays(c)] for c in cache]
    mx.eval(whole, after, calls)
    back(cache, other, m)
    steps = []
    for i in range(m):
        steps.append(model(mx.array(text[CONTEXT + i:CONTEXT + i + 1])[None], cache=cache))
        mx.eval(steps[-1], [c.state for c in cache])
    print(f"TOKENS {name}: values with other bits, a pass of {m} against {m} steps: logits",
          differ(whole, mx.concatenate(steps, axis=1)))
    for li, (c, kept) in enumerate(zip(cache, after)):
        print(f"TOKENS {name} layer {li} {type(c).__name__}:", ", ".join(differ(a, b) for a, b in zip(kept, arrays(c))))
    q, k, v, scale = calls[0]
    n = k.shape[2] - m
    alone = mx.concatenate([mx.fast.scaled_dot_product_attention(q[:, :, i:i + 1], k[:, :, :n + i + 1], v[:, :, :n + i + 1],
                                                                 scale=scale) for i in range(m)], axis=2)
    seen = mx.arange(n + m)[None] <= mx.arange(n, n + m)[:, None]
    for label, mask in (("causal", "causal"), ("true or false", seen),
                        ("added", mx.where(seen, 0.0, -mx.inf).astype(q.dtype))):
        print(f"ATTENTION {name} mask {label}: values with other bits than a token alone",
              differ(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask), alone), flush=True)


for path in MODELS:
    name = os.path.basename(path.rstrip("/"))
    model, tok = load(path)
    text = tok.encode(TEXT * 200)
    use("watch")
    SEEN.clear()
    cache, _ = fresh(model, text)
    SEEN.clear()
    mx.eval(model(mx.array(text[CONTEXT:CONTEXT + 8])[None], cache=cache), [x for _, _, x in SEEN.values()])
    use("")
    start = time.perf_counter()
    best = products(name)
    print(f"STEP {name}: products took {time.perf_counter() - start:.0f} s")
    for label, which in (("mlx-lm", ""), ("our products", "products"),
                         ("our products, recurrence and convolution", "products recurrence")):
        use(which, best)
        passes(name, label, model, text)
    tokens_alone(name, model, text)
    use("")
