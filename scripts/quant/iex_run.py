"""The arms X16, X8, X16w and BFa of PR-IEX-1 (ONE_MIND.md section 6), property E1 through the model, and E2's order map.

Provenance: written in this repository (2026-12-17) from the frozen text of PR-IEX-1; the model is mlx-lm's, loaded by
sandbox/mlx-executor/parity/reference.py. Consumer: the reader of PR-IEX-1 (step 5), which takes every verdict. This
program gives none; what it prints about E2 is a summary of the digests it wrote.

  python -I -B iex_run.py arm  <X16|X8|X16w|BFa> <checkpoint> <pack dir> <PR-MLX-3 case file> <judged|development file> <G32 dir> <new out dir>
  python -I -B iex_run.py sums <X16|X8> ...the same... <case>
  python -I -B iex_run.py map  <X16|A4s> ...the same... <case> [<case> ...]       A4s: <checkpoint> is the 4-bit one
  python -I -B iex_run.py cpu  X16 ...the same... <case>

arm   the 33 logit rows of every case, from one float32 pass over case + G32's ids, the way G32's rows are taken.
sums  E1: that pass on one case, every integer linear call recorded (calls.txt, inputs.bin, sums.bin) for iex_e1_check.py,
      and the embedding's looked-up rows (`rows` lines), which are not a call. The record of X16w holds the digest of
      its float32 weight per matrix (`weight` lines) for iex_x16w_check.py.
map   E2: digests of every operation's input and output, per row, under each way; and the isolated test.
cpu   E2 between devices: token by token on the GPU against token by token on MLX's CPU stream.

The arms. Everything but the linear layers and the embedding is float32 and the same in all of them.
  X16, X8  y = (beta s) float32(S), S the exact integer sum (iex_linear.py); the embedding reads beta m c in float32.
  X16w     the same weights in float32, float32 activations, MLX's float32 product.
  BFa      the original weights in float32, INT8 activations q, y = s (q W^T) summed in float32.
  A4s      the 4-bit checkpoint as mlx-lm loads it, its floating tensors widened to float32.

E2. The way "token by token" feeds the case and then G32's 32 ids one at a time, and every operation's new input rows are
kept. In another way each operation runs twice: on what that way gives it (its digests are the first reading), and on the
kept rows of token by token in the same call, same shapes, mask and offset (the isolated test, the second reading). Rows
kept outside the call (the convolution's last three inputs, the gated-delta state, the cached K/V) are also token by
token's. Both readings compare with token by token's digests. Feeding token by token again is the control: its isolated
test must find nothing. An operation's input digest that differs while every earlier output agrees points to the
arithmetic between operations (residual sums, gates), which has no name of its own here.
"""
import hashlib
import importlib.util
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models import qwen3_5, qwen3_next
from mlx_lm.models.cache import ArraysCache, KVCache, make_prompt_cache

from iex_linear import ExactLinear, quantize

FED = 32
PIECE = 64
WIDTHS = (2, 4, 8, 16)
WIDTH = {"X16": 16, "X8": 8, "X16w": 16}
# om-weights-digest-v1 of the 4-bit checkpoint (ONE_MIND.md R-012, R-034).
A4_DIGEST = "b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469"
PACKED = "model.language_model."
# What an arm is, in every record of it (the engine thread's conditions of 2026-12-17).
SAYS = {
    "X16": "exact integer sums; embedding rows are beta m c in float32",
    "X8": "exact integer sums; embedding rows are beta m c in float32",
    "X16w": "the weights of X16 in float32, float32 activations and sums; embedding rows are beta m c in float32",
    "BFa": "y = s (q W^T), W the bf16 weights in float32, q the INT8 codes as float32, the sum in float32 in no fixed "
           "order, s applied after it; embedding rows are the bf16 rows in float32",
    "A4s": "not as served: float32 activations, stored scales, biases and norms widened to float32; for E2 only",
}


def stop(text):
    raise SystemExit("iex_run: " + text)


def module(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PARITY = os.path.normpath(os.path.join(HERE, "..", "..", "sandbox", "mlx-executor", "parity"))
reference = module(PARITY + "/reference.py")


def sha(a):
    return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).digest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


# ---------------------------------------------------------------- the arms

class IntLinear:
    """X16, X8: the exact integer layer on [1, rows, K]. The head's matrix is also the embedding."""

    def __init__(self, codes, mults, beta, width):
        self.exact = ExactLinear(codes, mults, beta, width)

    def __call__(self, x):
        return self.exact(x)

    as_linear = __call__

    def rows(self, ids):
        return self.exact.beta[ids][..., None] * self.exact.mc[ids].astype(mx.float32)


class FloatSumLinear:
    """BFa: INT8 activations, float32 weights, the sum in float32."""

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        q, s = quantize(x)
        return s * mx.matmul(q, self.weight.T)

    as_linear = __call__

    def rows(self, ids):
        return self.weight[ids]


class FloatLinear(FloatSumLinear):
    """X16w: the packed weights in float32, float32 activations."""

    def __call__(self, x):
        return mx.matmul(x, self.weight.T)

    as_linear = __call__


class Embedding:
    """The two uses of the tied matrix: rows by id, and the output head."""

    def __init__(self, layer):
        self.layer = layer

    def __call__(self, ids):
        return self.layer.rows(ids)

    def as_linear(self, x):
        return self.layer(x)


def places(model):
    """{tensor name in the packs: (owner, attribute)} of every linear layer and of the embedding."""
    text = model.language_model.model
    found = {PACKED + "embed_tokens.weight": (text, "embed_tokens")}
    for i, layer in enumerate(text.layers):
        for part in ("linear_attn", "self_attn", "mlp"):
            owner = getattr(layer, part, None)
            if owner is None:
                continue
            for name, child in owner.children().items():
                if isinstance(child, (nn.Linear, nn.QuantizedLinear)):
                    found["%slayers.%d.%s.%s.weight" % (PACKED, i, part, name)] = (owner, name)
    return found


def build(arm, ckpt, pack):
    """(model, the record's weight lines)."""
    if arm == "A4s":
        from mlx.utils import tree_map
        from mlx_lm import load

        digest = reference.load_weights_digest().weights_digest(ckpt)
        if digest != A4_DIGEST:
            stop("%s is not the 4-bit checkpoint (weights_digest=%s)" % (ckpt, digest))
        model, _ = load(ckpt)
        model.update(tree_map(lambda p: p.astype(mx.float32) if mx.issubdtype(p.dtype, mx.floating) else p,
                              model.parameters()))
        mx.eval(model.parameters())
        return model, ["weights_digest " + digest]
    digest = reference.load_weights_digest().weights_digest(ckpt)
    if digest != reference.IEX_DIGEST:
        stop("%s is not the original checkpoint (weights_digest=%s)" % (ckpt, digest))
    lines = ["weights_digest " + digest]
    model, _, _ = reference.iex_model(ckpt)
    where = places(model)
    packed = None
    if arm != "BFa":
        path = "%s/%s.safetensors" % (pack, "X8" if arm == "X8" else "X16")
        lines.append("pack_sha256 " + sha_file(path))
        packed = mx.load(path)
        names = {n.rsplit(".", 1)[0] for n in packed}
        if names != set(where):
            stop("the pack and the model's linear layers differ: %s" % sorted(names ^ set(where))[:3])
    for name, (owner, attribute) in where.items():
        if arm == "BFa":
            layer = FloatSumLinear(getattr(owner, attribute).weight)
        else:
            layer = IntLinear(*(np.array(packed.pop("%s.%s" % (name, p))) for p in ("codes", "mults", "beta")), WIDTH[arm])
            if arm == "X16w":
                weight = layer.exact.weight()
                mx.eval(weight)
                lines.append("weight %s sha256 %s" % (name, sha(np.asarray(weight)).hex()))   # iex_x16w_check.py
                layer = FloatLinear(weight)
        setattr(owner, attribute, Embedding(layer) if attribute == "embed_tokens" else layer)
        mx.clear_cache()
    left = [n for n, m in model.named_modules() if isinstance(m, (nn.Linear, nn.QuantizedLinear, nn.Embedding))]
    if left:
        stop("linear layers of the model that stayed as they were: %s" % left[:3])
    return model, lines


# ---------------------------------------------------------------- the cases and the fed ids

def ground(directory, kind, cases, cases_sha):
    """G32's 32 ids per case, from the G32 run of the same case file."""
    head, fed, name = {}, {}, None
    for line in open(directory + "/G32.txt", encoding="utf-8").read().splitlines():
        key, _, rest = line.partition(" ")
        if key == "case":
            name = rest
        elif key == "end":
            name = None
        elif name is None:
            head[key] = rest
        elif key == "fed32":
            fed[name] = [int(x) for x in rest.split()]
    if head.get("kind") != kind or head.get("cases_sha256") != cases_sha or head.get("arm") != "G32 activations float32":
        stop("%s is not a G32 run of this case file" % directory)
    if list(fed) != [n for n, _ in cases] or any(len(v) != FED for v in fed.values()):
        stop("the G32 run does not hold 32 ids for each case")
    return fed


def one_pass(model, ids, fed):
    """G32's way: the 33 rows from the case's last token on."""
    out = model(mx.array([ids + fed]))
    if out.dtype != mx.float32:
        stop("the pass returned %s" % out.dtype)
    rows = mx.contiguous(out[0, len(ids) - 1:, :])
    mx.eval(rows)
    return rows


# ---------------------------------------------------------------- E2

class Store:
    """The new input rows of every operation under token by token, on disk, and its digests."""

    def __init__(self, rows):
        self.rows = rows
        self.kept = tempfile.TemporaryDirectory(prefix="iex-map-")     # removed on any exit
        self.folder = self.kept.name
        self.args = {}
        self.states = {}

    def put(self, key, at, value):
        if key not in self.args:
            self.args[key] = np.lib.format.open_memmap("%s/%d.npy" % (self.folder, len(self.args)), mode="w+",
                                                       dtype=value.dtype, shape=(self.rows,) + value.shape[1:])
        self.args[key][at:at + len(value)] = value

    def get(self, key, a, b):
        return mx.array(np.array(self.args[key][a:b]))

    def close(self):
        self.args.clear()
        self.kept.cleanup()


class Probe:
    """Stands between the model and its operations. `store` is filled when recording and read otherwise."""

    def __init__(self, rows, store, record):
        self.store, self.record = store, record
        self.names, self.at, self.rows = [], 0, rows
        self.layer = ""
        self.seen = {}
        self.isolated = {}

    def start(self, at):
        """The next call of the model begins at this row."""
        self.at, self.step = at, 0

    def mark(self, table, name, at, value):
        if name not in table:
            table[name] = np.zeros((self.rows, 32), np.uint8)
        for j in range(len(value)):
            table[name][at + j] = np.frombuffer(sha(value[j]), np.uint8)

    def order(self, name):
        if name not in self.seen:
            self.names.append(name)

    def run(self, name, call, again, args, axes, axis, extra=None):
        """`args` are the operation's input arrays and `axes` their row axes; only the last rows of an array are new
        (the convolution's and the cache's older rows come first). `again(rows)` is the same call on other input."""
        out = call()
        state = None
        if isinstance(out, (tuple, list)):
            out, state = out
        mx.eval(out, *args, *([] if state is None else [state]))
        n = out.shape[axis]
        new = [np.asarray(mx.contiguous(mx.moveaxis(a, x, 0)[-n:])) for a, x in zip(args, axes)]
        self.order("in:" + name)
        joined = [b"".join(sha(v[j]) for v in new) for j in range(n)]
        if "in:" + name not in self.seen:
            self.seen["in:" + name] = np.zeros((self.rows, 32), np.uint8)
        for j in range(n):
            self.seen["in:" + name][self.at + j] = np.frombuffer(hashlib.sha256(joined[j]).digest(), np.uint8)
        if extra is not None:
            self.order(name + ":q")
            self.mark(self.seen, name + ":q", self.at, np.asarray(extra()))
        self.order(name)
        self.mark(self.seen, name, self.at, np.asarray(mx.contiguous(mx.moveaxis(out, axis, 0))))
        if state is not None:
            self.order(name + ":state")
            self.mark(self.seen, name + ":state", self.at + n - 1, np.asarray(state))
        if self.record:
            for k, v in enumerate(new):
                self.store.put((name, k), self.at, v)
            if state is not None:
                self.store.states[(name, self.at + n)] = np.array(state)
            return out if state is None else (out, state)
        other = again(lambda k, a, b: mx.moveaxis(self.store.get((name, k), a, b), 0, axes[k]), self.at, self.at + n)
        other_state = None
        if isinstance(other, (tuple, list)):
            other, other_state = other
        mx.eval(other)
        self.mark(self.isolated, name, self.at, np.asarray(mx.contiguous(mx.moveaxis(other, axis, 0))))
        if other_state is not None:
            self.mark(self.isolated, name + ":state", self.at + n - 1, np.asarray(other_state))
        return out if state is None else (out, state)


class Tap:
    """One module seen by the probe. `kind` says how its input splits into rows."""

    def __init__(self, probe, name, layer, kind):
        self.probe, self.name, self.layer, self.kind = probe, name, layer, kind

    def __call__(self, *args, **more):
        probe, layer, name = self.probe, self.layer, self.name
        probe.layer = name.split(".")[0]
        if self.kind == "rope":
            name = "%s.%d" % (name, probe.step % 2)     # queries, then keys
            probe.step += 1
            return probe.run(name, lambda: layer(*args, **more), lambda rows, a, b: layer(rows(0, a, b), offset=a),
                             args, [2], 2)
        if self.kind == "conv":
            def again(rows, a, b):
                old = rows(0, max(0, a - 3), b)
                if a < 3:
                    old = mx.concatenate([mx.zeros((1, 3 - a, old.shape[2]), old.dtype), old], axis=1)
                return layer(old)
            return probe.run(name, lambda: layer(*args), again, args, [1], 1)
        extra = None
        if isinstance(layer, (IntLinear, FloatSumLinear)) and not isinstance(layer, FloatLinear):
            extra = lambda: quantize(args[0])[0].astype(mx.int8)[0]
        return probe.run(name, lambda: layer(*args), lambda rows, a, b: layer(*(rows(k, a, b) for k in range(len(args)))),
                         args, [1] * len(args), 1, extra)


class TapEmbedding:
    def __init__(self, probe, layer):
        self.layer = layer
        self.lookup = Tap(probe, "embedding", layer, "rows")
        self.as_linear = Tap(probe, "logits", Head(layer), "rows")

    def __call__(self, ids):
        return self.lookup(ids)


class Head:
    def __init__(self, layer):
        self.layer = layer

    def __call__(self, x):
        return self.layer.as_linear(x)


def tap(model):
    """Put a tap on every module and function of the model that is an operation of E2. Returns a setter of the probe."""
    taps = []

    def on(owner, attribute, name, kind="rows"):
        t = Tap(None, name, getattr(owner, attribute), kind)
        setattr(owner, attribute, t)
        taps.append(t)

    text = model.language_model.model
    for i, layer in enumerate(text.layers):
        p = "%02d." % i
        on(layer, "input_layernorm", p + "input_norm")
        on(layer, "post_attention_layernorm", p + "post_norm")
        for part in ("gate_proj", "up_proj", "down_proj"):
            on(layer.mlp, part, p + part)
        if layer.is_linear:
            for part in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
                on(layer.linear_attn, part, p + part)
            on(layer.linear_attn, "conv1d", p + "conv1d", "conv")
            on(layer.linear_attn, "norm", p + "gated_norm")
        else:
            for part in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
                on(layer.self_attn, part, p + part)
            on(layer.self_attn, "rope", p + "rope", "rope")
    on(text, "norm", "final_norm")
    text.embed_tokens = TapEmbedding(None, text.embed_tokens)
    taps += [text.embed_tokens.lookup, text.embed_tokens.as_linear]
    current = {}
    plain = (qwen3_5.normalize_qk, qwen3_5.gated_delta_update, qwen3_next.scaled_dot_product_attention)

    def normalize(q, k, **more):
        # Two arrays come out; they are read as one, split again behind the probe.
        probe, width = current["probe"], q.shape[-1]

        def joined(a, b):
            return mx.concatenate(plain[0](a, b, **more), axis=-1)
        out = probe.run(probe.layer + ".qk_norm", lambda: joined(q, k),
                        lambda rows, a, b: joined(rows(0, a, b), rows(1, a, b)), [q, k], [1, 1], 1)
        return out[..., :width], out[..., width:]

    def delta(q, k, v, a, b, a_log, dt_bias, state=None, mask=None, **more):
        probe = current["probe"]
        name = probe.layer + ".gated_delta"

        def again(rows, start, end):
            old = mx.array(probe.store.states[(name, start)]) if start else None
            return plain[1](*(rows(i, start, end) for i in range(5)), a_log, dt_bias, old, mask, **more)
        return probe.run(name, lambda: plain[1](q, k, v, a, b, a_log, dt_bias, state, mask, **more), again,
                         [q, k, v, a, b], [1] * 5, 1)

    def attention(queries, keys, values, cache, scale, mask, **more):
        probe = current["probe"]
        return probe.run(probe.layer + ".attention",
                         lambda: plain[2](queries, keys, values, cache=cache, scale=scale, mask=mask, **more),
                         lambda rows, a, b: plain[2](rows(0, a, b), rows(1, 0, b), rows(2, 0, b), cache=cache, scale=scale,
                                                     mask=mask, **more),
                         [queries, keys, values], [2, 2, 2], 2)

    qwen3_5.normalize_qk, qwen3_5.gated_delta_update, qwen3_next.scaled_dot_product_attention = normalize, delta, attention

    def use(probe):
        current["probe"] = probe
        for t in taps:
            t.probe = probe
    return use


def copy_cache(cache):
    """The same state in new arrays; a K/V cache writes into its own."""
    out = []
    for c in cache:
        if isinstance(c, KVCache):
            n = KVCache()
            n.keys, n.values, n.offset = mx.array(np.array(c.keys)), mx.array(np.array(c.values)), c.offset
        elif isinstance(c, ArraysCache):
            n = ArraysCache(2)
            n[0], n[1] = (mx.array(np.array(c[i])) for i in (0, 1))
        else:
            stop("a cache of an unknown kind (%s)" % type(c).__name__)
        out.append(n)
    return out


def feed(model, probe, use, cache, ids, at, size):
    """ids in pieces of `size`, through the cache, from row `at` on."""
    use(probe)
    for i in range(0, len(ids), size):
        probe.start(at + i)
        mx.eval(model(mx.array([ids[i:i + size]]), cache=cache))
        mx.eval([c.state for c in cache])
        mx.clear_cache()


def differing(base, other, names, rows):
    """{operation: rows that differ} over the rows both ways hold."""
    out = {}
    for n in names:
        if n not in other:
            continue
        taken = other[n][rows].any(axis=1) & base[n][rows].any(axis=1)
        bad = int(((other[n][rows] != base[n][rows]).any(axis=1) & taken).sum())
        if bad:
            out[n] = (bad, int(taken.sum()))
    return out


def kinds(found):
    """The operations by kind, layers joined: 'conv1d 3/18 layers'."""
    by = {}
    for n in found:
        layer, _, kind = n.partition(".") if n[:2].isdigit() else ("", "", n)
        by.setdefault(kind, set()).add(layer)
    return ", ".join("%s (%d)" % (k, len(v)) for k, v in by.items()) or "none"


def save(path, table, names):
    np.concatenate([table[n][None] for n in names if n in table]).tofile(path)
    return sha_file(path)


def compare(lines, out, case, way, base, probe, rows):
    first = None
    if set(probe.names) != set(base.names):
        stop("the ways ran other operations: %s" % sorted(set(probe.names) ^ set(base.names))[:3])
    actual = differing(base.seen, probe.seen, base.names, rows)
    alone = differing(base.seen, probe.isolated, base.names, rows)
    first = next((n for n in base.names if n in actual), "none")
    names = [n for n in base.names if n in probe.isolated]
    lines.append("pair %s %s rows %d to %d" % (case, way, rows.start, rows.stop - 1))
    lines.append("  first_difference " + first)
    lines.append("  isolated " + kinds(alone))
    for n, (bad, taken) in alone.items():
        lines.append("  isolated_op %s %d of %d rows" % (n, bad, taken))
    lines.append("  actual_sha256 " + save("%s/%s-%s.actual" % (out, case, way), probe.seen, base.names))
    lines.append("  isolated_sha256 %s operations %d" % (save("%s/%s-%s.isolated" % (out, case, way), probe.isolated, names), len(names)))
    print("iex_run: %s %s: first difference %s; isolated: %s" % (case, way, first, kinds(alone)), flush=True)


def by_token(model, use, ids, fed, lines, out, name):
    """Token by token, recorded. Returns (probe, store, the cache after the case)."""
    store = Store(len(ids) + FED)
    base = Probe(store.rows, store, True)
    cache = make_prompt_cache(model)
    feed(model, base, use, cache, ids, 0, 1)
    after = copy_cache(cache)
    feed(model, base, use, cache, fed, len(ids), 1)
    lines.append("case %s ids %d" % (name, len(ids)))
    lines.append("  by_token_sha256 " + save("%s/%s-by-token.actual" % (out, name), base.seen, base.names))
    open("%s/%s-operations.txt" % (out, name), "w", encoding="utf-8").write("\n".join(base.names) + "\n")
    return base, store, after


def order_map(model, use, cases, fed, out):
    lines = []
    for name, ids in cases:
        n = len(ids)
        base, store, after = by_token(model, use, ids, fed[name], lines, out, name)
        prompt, generated = slice(0, n), slice(n, n + FED)
        for way, size in (("control", 1), ("one-pass", n), ("pieces-64", PIECE)):
            probe = Probe(store.rows, store, False)
            feed(model, probe, use, make_prompt_cache(model), ids, 0, size)
            compare(lines, out, name, way, base, probe, prompt)
        for m in (1,) + WIDTHS:
            probe = Probe(store.rows, store, False)
            feed(model, probe, use, copy_cache(after), fed[name], n, m)
            compare(lines, out, name, "M%d" % m, base, probe, generated)
        store.close()
    return lines


def devices(model, use, cases, fed, out):
    lines = []
    for name, ids in cases:
        base, store, _ = by_token(model, use, ids, fed[name], lines, out, name)
        mx.set_default_device(mx.cpu)
        probe = Probe(store.rows, store, False)
        feed(model, probe, use, make_prompt_cache(model), ids + fed[name], 0, 1)
        mx.set_default_device(mx.gpu)
        compare(lines, out, name, "cpu", base, probe, slice(0, len(ids) + FED))
        store.close()
    return lines


# ---------------------------------------------------------------- the runs

def arm_run(model, cases, fed, out, arm):
    lines = []
    for name, ids in cases:
        rows = one_pass(model, ids, fed[name])
        raw, as_np = reference.as_rows(rows, rows.shape[1])
        if not np.isfinite(as_np).all():
            stop("case %s: a logit is not finite" % name)
        open("%s/%s-%s.f32" % (out, arm, name), "wb").write(raw)
        lines += ["case " + name, "fed32 " + " ".join(map(str, fed[name])), "vocab %d" % rows.shape[1],
                  "rows_sha256 " + hashlib.sha256(raw).hexdigest(), "end"]
        del rows, raw, as_np
        mx.clear_cache()
        print("iex_run: %s %s written" % (arm, name), flush=True)
    return lines


def sums_run(model, name, ids, fed, out, arm, pack_sha):
    """E1's record, in the form iex_e1_check.py reads."""
    lines = ["PR-IEX-1 E1 run through the model", "arm %s activations int8" % arm, "weights_sha256 " + pack_sha,
             "mlx %s device %s" % (mx.__version__, mx.default_device())]
    inputs, sums = open(out + "/inputs.bin", "wb"), open(out + "/sums.bin", "wb")

    def recorder(tensor):
        def record(q, s, total, y):
            mx.eval(q, s, total, y)
            q, s, total, y = (np.ascontiguousarray(np.asarray(v[0])) for v in (q, s, total, y))
            lines.append("call %s %s rows %d cols %d at %d sums %s y %s sums_at %d" % (
                tensor, name, q.shape[0], q.shape[1], inputs.tell(), sha(total).hex(), sha(y).hex(), sums.tell()))
            for f, v in ((inputs, q), (inputs, s), (sums, total)):
                f.write(v.tobytes())
        return record

    text = model.language_model.model
    text.embed_tokens.layer.exact.record = recorder(PACKED + "embed_tokens.weight")
    looked_up = text.embed_tokens.layer.rows

    def rows(ids):                                      # the lookup is not a call: its rows are checked on their own
        out = looked_up(ids)
        mx.eval(out)
        flat = np.asarray(ids).reshape(-1)
        lines.append("rows %s %s ids %s y %s" % (PACKED + "embed_tokens.weight", name, ",".join(map(str, flat)),
                                                 sha(np.asarray(out)).hex()))
        return out
    text.embed_tokens.layer.rows = rows
    for i, layer in enumerate(text.layers):
        for part in ("linear_attn", "self_attn", "mlp"):
            owner = getattr(layer, part, None)      # a module without MLX children is an empty dict, so false
            for attribute, child in ({} if owner is None else vars(owner)).items():
                if isinstance(child, IntLinear):
                    child.exact.record = recorder("%slayers.%d.%s.%s.weight" % (PACKED, i, part, attribute))
    one_pass(model, ids, fed)
    inputs.close()
    sums.close()
    lines.append("inputs_sha256 " + sha_file(out + "/inputs.bin"))
    open(out + "/calls.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("iex_run: %s %s, %d calls recorded" % (arm, name, sum(x.startswith("call ") for x in lines)))


ARMS = {"arm": ("X16", "X8", "X16w", "BFa"), "sums": ("X16", "X8"), "map": ("X16", "A4s"), "cpu": ("X16",)}


def main():
    if len(sys.argv) < 9 or sys.argv[1] not in ARMS or sys.argv[2] not in ARMS[sys.argv[1]]:
        raise SystemExit(__doc__)
    mode, arm, ckpt, pack, judged_path, which, g32, out = sys.argv[1:9]
    wanted = sys.argv[9:]
    if (mode == "arm") != (not wanted) or (mode in ("sums", "cpu") and len(wanted) != 1):
        raise SystemExit(__doc__)
    kind, cases, cases_sha = reference.iex_cases(judged_path, which)
    fed = ground(g32, kind, cases, cases_sha)
    if wanted:
        by_name = dict(cases)
        missing = [c for c in wanted if c not in by_name]
        if missing:
            stop("no case %s" % missing[0])
        cases = [(c, by_name[c]) for c in wanted]
    os.makedirs(out)        # a folder that exists holds a run
    model, weights = build(arm, ckpt, pack)
    activations = "float32" if arm in ("X16w", "A4s") else "int8"
    if mode == "sums":
        sums_run(model, *cases[0], fed[cases[0][0]], out, arm, weights[1].split()[1])
        return
    if mode == "arm":
        body = arm_run(model, cases, fed, out, arm)
    else:
        body = (order_map if mode == "map" else devices)(model, tap(model), cases, fed, out)
    lib = os.path.join(os.path.dirname(mx.__file__), "lib")
    head = ["PR-IEX-1 " + mode, "kind " + kind, "arm %s activations %s" % (arm, activations), "says " + SAYS[arm]] + weights + [
        "cases_sha256 " + cases_sha, "g32_sha256 " + sha_file(g32 + "/G32.txt"), "mlx " + mx.__version__,
        "libmlx_sha256 " + sha_file(lib + "/libmlx.dylib"), "metallib_sha256 " + sha_file(lib + "/mlx.metallib"),
        "program_sha256 " + sha_file(os.path.abspath(__file__)), "linear_sha256 " + sha_file(HERE + "/iex_linear.py")]
    open("%s/%s-%s.txt" % (out, arm, mode), "w", encoding="utf-8").write("\n".join(head + body) + "\n")


if __name__ == "__main__":
    main()
