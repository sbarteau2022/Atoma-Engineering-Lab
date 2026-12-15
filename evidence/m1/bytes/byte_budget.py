"""The lossless byte budget of one decode step, part by part (packet K-10).

Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-15. Measurement
only: outside the model boundary, no engine code calls it. Consumer: byte_budget.sh, whose
<q>bit-budget.txt files are this output, and ONE_MIND 8.4.7 (K-10).

Every stored byte of the checkpoint falls in one part, or the script refuses. For each stream of
symbols: the closed form (the sum of -log2 of the model's own frequencies, no tables) and the coded
size (a real rANS encode, decoded again and compared, plus its frequency tables at 2 bytes a used
cell and one bit a possible cell of a used context). A saving is always the coded one. A stream
that does not shrink counts as stored raw.

Weight code models, each one table set shared by all 187 tensors:
  order0   the code alone (R-023's figure, which is reproduced to the byte or the script refuses)
  zero     given the group's zero point, round(-bias / scale)
  prev     given the previous code of the group
  zero+prev   given both, the previous code cut to its top half
  zero+spread given the zero point and the mean distance from it of the group's codes so far
These are bounds for those models. No script can show that no better model exists.
bf16 is split into exponent (8 bits) and sign with mantissa (8 bits); the second is also tried given
the exponent, so a whole-value model is covered. K/V exponents and signs are modelled per channel
(layer, K or V, head, dimension), the GAAC measure. float32 is split the same way, then two bytes.

Usage: python -I -B byte_budget.py <checkpoint dir> <bits> <weights_digest.py> <coder.dylib>
           <raw counts out .tsv> <name=pages file:tokens> ...
"""
import ctypes
import importlib.util
import os
import re
import sys
from collections import defaultdict

import mlx.core as mx
import numpy as np

R023 = {8: 721254868, 4: 347288864}
LAYERS_KV, HKV, DIM, PAGE_TOKENS = 6, 2, 256, 64
KV_PER_TOKEN = LAYERS_KV * 2 * HKV * DIM * 2
GROUP = 64
MODELS = {"order0": (0, False), "zero": (0, True), "prev": (1, False), "zero+prev": (2, True),
          "zero+spread": (3, True)}


class Coder:
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        self.lib.coder_round_trip.restype = ctypes.c_int64
        self.lib.coder_states.restype = ctypes.c_uint32

    @staticmethod
    def _args(sym, ext, zero, group, kind, bits):
        p = lambda a: None if a is None else a.ctypes.data_as(ctypes.c_void_p)
        if sym.dtype != np.uint8 or ext.dtype != np.uint16 or not sym.flags.c_contiguous:
            raise SystemExit("refused: a stream has another type")
        if len(ext) != -(-len(sym) // group):
            raise SystemExit("refused: one context per group is needed")
        return p(sym), ctypes.c_uint64(len(sym)), p(ext), p(zero), ctypes.c_uint64(group), kind, bits

    def new_counts(self, n_ext, kind, bits):
        return np.zeros(n_ext * self.lib.coder_states(kind, bits) << bits, dtype=np.uint64)

    def count(self, counts, *a):
        self.lib.coder_count(*self._args(*a), counts.ctypes.data_as(ctypes.c_void_p))

    def round_trip(self, counts, *a):
        bits = a[5]
        n = self.lib.coder_round_trip(*self._args(*a), counts.ctypes.data_as(ctypes.c_void_p),
                                      ctypes.c_uint64(len(counts) >> bits))
        if n < 0:
            raise SystemExit("refused: the round trip is not bit-identical (%d)" % n)
        return n


def closed_form(counts, bits):
    """Bits of the counted symbols under their own conditional frequencies, without tables."""
    c = counts.reshape(-1, 1 << bits).astype(np.float64)
    t = np.broadcast_to(c.sum(1, keepdims=True), c.shape)
    m = c > 0
    return float(-(c[m] * np.log2(c[m] / t[m])).sum())


def table_bytes(counts, bits):
    c = counts.reshape(-1, 1 << bits)
    return 2 * int((c > 0).sum()) + int(c.any(1).sum()) * (1 << bits) // 8


class Size:
    """stored, closed form and coded bytes of a part."""

    def __init__(self, stored=0, closed=0.0, coded=0):
        self.stored, self.closed, self.coded = stored, closed, coded

    def __iadd__(self, o):
        self.stored += o.stored
        self.closed += o.closed
        self.coded += o.coded
        return self

    def line(self, name):
        return "%-34s stored %11d  closed %11.0f (%6.2f%%)  coded %11d (%6.2f%%, saves %5.2f%%)" % (
            name, self.stored, self.closed, 100 * self.closed / self.stored, self.coded,
            100 * self.coded / self.stored, 100 * (1 - self.coded / self.stored))


def best_stream(coder, raw, site, sym, trials):
    """The smallest of raw storage and the trials (name, ext, n_ext, group, kind), tables included."""
    sym = np.ascontiguousarray(sym)
    won = ("raw", Size(len(sym), float(len(sym)), len(sym)))
    for name, ext, n_ext, group, kind in trials:
        a = (sym, ext, None, group, kind, 8)
        counts = coder.new_counts(n_ext, kind, 8)
        coder.count(counts, *a)
        closed = closed_form(counts, 8) / 8
        if closed + table_bytes(counts, 8) >= won[1].coded:
            continue
        coded = coder.round_trip(counts, *a) + table_bytes(counts, 8)
        if coded < won[1].coded:
            won = (name, Size(len(sym), closed, coded))
    hist = np.bincount(sym, minlength=256)
    raw.write("%s\t%s\t%d\t%s\n" % (site, won[0], len(sym), " ".join("%d:%d" % (i, c) for i, c in enumerate(hist) if c)))
    return won


def float_streams(coder, raw, site, bits16_or_32, channel=None, n_channels=0, length=0):
    """bf16 (u16) or float32 (u32) values in one run. With `channel`, values are [channel][length]."""
    v = bits16_or_32.ravel()
    wide = v.dtype == np.uint32
    top = (v >> 16).astype(np.uint16) if wide else v
    exp, rest = ((top >> 7) & 255).astype(np.uint8), (((top >> 8) & 128) | (top & 127)).astype(np.uint8)
    one, n = np.zeros(1, np.uint16), len(v)
    exp_trials = [("order0", one, 1, n, 0), ("prev", one, 1, n, 1)]
    rest_trials = [("order0", one, 1, n, 0), ("given-exponent", exp.astype(np.uint16), 256, 1, 0)]
    if channel is not None:
        exp_trials.append(("per-channel", channel, n_channels, length, 0))
        rest_trials.append(("per-channel", channel, n_channels, length, 0))
    streams = [("exponent", exp, exp_trials), ("sign+mantissa7", rest, rest_trials)]
    if wide:
        streams += [("mantissa-mid8", ((v >> 8) & 255).astype(np.uint8), [("order0", one, 1, n, 0)]),
                    ("mantissa-low8", (v & 255).astype(np.uint8), [("order0", one, 1, n, 0)])]
    total, said = Size(), []
    for name, sym, trials in streams:
        model, size = best_stream(coder, raw, site + "/" + name, sym, trials)
        total += size
        said.append("%s %.3f bits by %s" % (name, 8 * size.coded / size.stored, model))
    return total, "; ".join(said)


def codes_of(v, bits):
    b = np.array(v).view(np.uint8).ravel()
    if bits == 8:
        return b
    out = np.empty(2 * len(b), dtype=np.uint8)
    out[0::2], out[1::2] = b & 15, b >> 4
    return out


def as_bits(v):
    return np.array(v.view(mx.uint16 if v.dtype == mx.bfloat16 else mx.uint32))


def zero_points(scales, biases, bits):
    s, b = (np.array(x.astype(mx.float32)).astype(np.float64).ravel() for x in (scales, biases))
    if (s == 0).any():
        raise SystemExit("refused: a group has scale 0, so it has no zero point")
    return np.clip(np.rint(-b / s), 0, (1 << bits) - 1).astype(np.uint8)


def main(ckpt, bits, digest_py, dylib, raw_path, *captures):
    bits = int(bits)
    spec = importlib.util.spec_from_file_location("weights_digest", digest_py)
    wd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wd)
    files = [f for f in sorted(os.listdir(ckpt)) if f.endswith(".safetensors")]
    tensors = {}
    for f in files:
        tensors.update(mx.load(os.path.join(ckpt, f)))
    stored_all = sum(v.nbytes for v in tensors.values())
    coder = Coder(dylib)
    raw = open(raw_path, "w")
    raw.write("stream\tmodel kept\tsymbols\thistogram (symbol:count)\n")
    print("checkpoint %s  weights_digest %s" % (os.path.basename(ckpt.rstrip("/")), wd.weights_digest(ckpt)))
    print("mlx %s numpy %s  tensors %d  bytes %d" % (mx.__version__, np.__version__, len(tensors), stored_all))

    # 1. Weight codes.
    packed = sorted(n for n, v in tensors.items() if v.dtype == mx.uint32)
    if len(packed) != 187 or any(n.startswith("vision_tower.") for n in packed):
        raise SystemExit("refused: the packed tensors are not the 187 of R-023 (%d)" % len(packed))
    bins = min(64, 1 << bits)

    def streams():
        for n in packed:
            sym = codes_of(tensors[n], bits)
            stem = n[: -len("weight")]
            z = zero_points(tensors[stem + "scales"], tensors[stem + "biases"], bits)
            if len(z) * GROUP != len(sym):
                raise SystemExit("refused: %s has no scale per %d codes" % (n, GROUP))
            yield n, sym, z, (z.astype(np.uint16) * bins >> bits), np.zeros(len(z), np.uint16)

    counts = {m: coder.new_counts(bins if g else 1, k, bits) for m, (k, g) in MODELS.items()}
    n_codes = 0
    for _, sym, z, ext, none in streams():
        n_codes += len(sym)
        for m, (k, g) in MODELS.items():
            coder.count(counts[m], sym, ext if g else none, z, GROUP, k, bits)
    stored = n_codes * bits // 8
    closed = {m: closed_form(c, bits) / 8 for m, c in counts.items()}
    if round(closed["order0"]) != R023[bits]:
        raise SystemExit("refused: order 0 gives %.0f, R-023 says %d" % (closed["order0"], R023[bits]))
    print("\nweight codes: %d codes of %d bits; order 0 reproduces R-023 to the byte" % (n_codes, bits))
    coded = {m: table_bytes(c, bits) for m, c in counts.items()}
    for _, sym, z, ext, none in streams():
        for m, (k, g) in MODELS.items():
            coded[m] += coder.round_trip(counts[m], sym, ext if g else none, z, GROUP, k, bits)
    for m in MODELS:
        print("  " + Size(stored, closed[m], coded[m]).line(m))
        raw.write("codes\t%s\t%d\t%s\n" % (m, n_codes, "" if m != "order0" else " ".join(
            "%d:%d" % (i, c) for i, c in enumerate(counts[m]))))
    kept = min(coded, key=coded.get)
    parts = {"weight codes": Size(stored, closed[kept], coded[kept])}

    # 2. Every other tensor, by name with the layer number taken out.
    classes = defaultdict(list)
    for n in sorted(tensors):
        if tensors[n].dtype != mx.uint32:
            if tensors[n].dtype not in (mx.bfloat16, mx.float32):
                raise SystemExit("refused: %s is %s" % (n, tensors[n].dtype))
            classes[re.sub(r"\.\d+\.", ".N.", n)].append(n)
    group_of = lambda c: ("vision tower (not read by a text step)" if c.startswith("vision_tower.") else
                          "group scales and biases" if c.endswith((".scales", ".biases")) else "norms, conv, other floats")
    print("\nfloat tensors by class, best coded model per stream")
    for c in sorted(classes):
        size, said = float_streams(coder, raw, c, np.concatenate([as_bits(tensors[n]).ravel() for n in classes[c]]))
        parts.setdefault(group_of(c), Size())
        parts[group_of(c)] += size
        print("  " + size.line(c.replace("language_model.model.", ""))[:200] + "\n      " + said)
    if sum(p.stored for p in parts.values()) != stored_all:
        raise SystemExit("refused: the parts do not add up to the checkpoint")
    print("\ncheckpoint parts (they add up to its %d tensor bytes)" % stored_all)
    for name, p in parts.items():
        print("  " + p.line(name))
    tensors.clear()

    # 3. K/V pages and recurrent state of real runs.
    kv_ratio, state = {}, None
    print("\nK/V pages and recurrent state from runs of this repository's MLX executor")
    for cap in captures:
        name, rest = cap.split("=", 1)
        path, tokens = rest.rsplit(":", 1)
        tokens = int(tokens)
        if tokens % PAGE_TOKENS:
            raise SystemExit("refused: %s does not fill its last page" % name)
        data = np.fromfile(path, dtype=np.uint8)
        kv_bytes = tokens * KV_PER_TOKEN
        kv = data[:kv_bytes].view(np.uint16).reshape(-1, LAYERS_KV, 2, PAGE_TOKENS, HKV, DIM)
        total = Size()
        for plane, label in ((0, "K"), (1, "V")):
            x = kv[:, :, plane].transpose(1, 3, 4, 0, 2).reshape(-1, tokens)
            if not (x != 0).any(1).all():
                raise SystemExit("refused: %s %s has a channel that is all zero" % (name, label))
            size, said = float_streams(coder, raw, "%s/%s" % (name, label), np.ascontiguousarray(x),
                                       np.arange(len(x), dtype=np.uint16), len(x), tokens)
            print("  " + size.line("%s %s" % (name, label)) + "\n      " + said)
            total += size
        kv_ratio[tokens] = total.coded / total.stored
        snap = data[kv_bytes:].view(np.uint32).copy()
        if snap.size != 18 * (16 * 128 * 128 + 3 * 6144):
            raise SystemExit("refused: the snapshot is %d floats" % snap.size)
        state, said = float_streams(coder, raw, name + "/state", snap)
        print("  " + state.line(name + " recurrent state") + "\n      " + said)

    # 4. The step. Sizes are the model's shapes; K-11 measures what the bus really carries.
    print("\nbytes a decode step reads, by part; saving as a share of all bytes the step reads")
    verdicts = []
    for ctx in (1024, 8192, 32768):
        near = max((t for t in kv_ratio if t <= ctx + PAGE_TOKENS), default=min(kv_ratio))
        step = {k: (p.stored, p.coded) for k, p in parts.items() if not k.startswith("vision")}
        step["K/V pages"] = (ctx * KV_PER_TOKEN, ctx * KV_PER_TOKEN * kv_ratio[near])
        step["recurrent state"] = (state.stored, state.coded)
        total = sum(s for s, _ in step.values())
        print("  context %d: %d bytes read (K/V ratio from the %d-token run)" % (ctx, total, near))
        for k, (s, c) in step.items():
            print("    %-28s %11d (%5.2f%% of step)  coded %11.0f  saves %5.2f%% of itself, %5.2f%% of the step" % (
                k, s, 100 * s / total, c, 100 * (1 - c / s), 100 * (s - c) / total))
            verdicts.append((100 * (s - c) / total, 100 * (1 - c / s), k, ctx))
        saved = sum(s - c for s, c in step.values())
        print("    all parts together               floor %11.0f  saves %5.2f%% of the step" % (total - saved, 100 * saved / total))
    top = max(verdicts)
    print("\nrule (K-10): a coded kernel only for a part that saves at least 15% of the bytes read per step")
    print("largest saving at these contexts: %s at context %d, %.2f%% of the step: %s" % (top[2], top[3], top[0],
          "AT OR ABOVE 15%" if top[0] >= 15 else "below 15%, no part qualifies"))
    # Only the K/V share grows with the context: s * kv = 0.15 * (kv + rest) gives the crossing.
    rest = sum(s for k, (s, _) in step.items() if k != "K/V pages")
    s = 1 - kv_ratio[max(kv_ratio)]
    print("K/V pages reach 15%% of the step from context %s (with the ratio of the %d-token run); weight codes save" % (
        "%d" % -(-0.15 * rest / (s - 0.15) // KV_PER_TOKEN) if s > 0.15 else "never", max(kv_ratio)))
    codes = parts["weight codes"]
    print("at most %.2f%% of a step at any context (their share of a step with no K/V at all)" % (100 * (codes.stored - codes.coded) / rest))
    over = sorted({k for _, own, k, _ in verdicts if own >= 15})
    print("parts that save at least 15%% of their own bytes: %s" % (", ".join(over) or "none"))
    print("bytes per accepted token: the step bytes above for plain decode (one token a step). No acceptance")
    print("rate has been measured on this system, so no figure is given for a drafted step.")


if __name__ == "__main__":
    if len(sys.argv) < 7:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
