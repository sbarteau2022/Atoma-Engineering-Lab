"""K-10: repetition inside a checkpoint's language model. Lossless reading only: nothing is changed or written
back, and no model is run.

Provenance: written for this repository, 2026-12-16, packet K-10 (ONE_MIND.md 8.4.7). Consumer: run.sh beside it.
Usage: python -I -B dup_scan.py <checkpoint dir> <label> <out dir>
Writes <label>-digests.tsv (every tensor), <label>-pairs.tsv.gz (every pair of same-shape matrices) and
<label>-values.tsv (every scales and biases tensor), and prints the summary.

Matrices are compared by the cosine of their dequantized values, code * scale + bias per group in float64 sums
over float32 values. A matrix is any quantized weight or unquantized tensor of two or more dimensions; only equal
shapes are paired, not transposes. Scales and biases are counted by bit pattern.
"""
import collections
import gzip
import hashlib
import itertools
import json
import os
import struct
import sys

import numpy as np

ckpt, label, out = sys.argv[1:4]
path = os.path.join(ckpt, "model.safetensors")
quant = json.load(open(os.path.join(ckpt, "config.json")))["quantization"]
bits, group = quant["bits"], quant["group_size"]
if quant.get("mode", "affine") != "affine" or bits not in (4, 8):
    raise SystemExit("refused: only 4- and 8-bit affine codes are read (quantization=%s)" % quant)
with open(path, "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
header.pop("__metadata__", None)
data = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + size)
names = sorted(k for k in header if k.startswith("language_model."))
DTYPE = {"BF16": "<u2", "F32": "<f4", "U32": "<u4"}


def raw(name):
    a, b = header[name]["data_offsets"]
    return data[a:b]


def floats(name):
    t = header[name]
    v = np.frombuffer(raw(name).tobytes(), dtype=DTYPE[t["dtype"]]).reshape(t["shape"])
    if t["dtype"] == "BF16":
        return (v.astype("<u4") << 16).view("<f4")
    if t["dtype"] == "F32":
        return v
    raise SystemExit("refused: %s holds codes, not floats" % name)


def matrix(base):
    """Dequantized float32 values of a logical tensor."""
    if base + ".scales" not in header:
        return floats(base + ".weight")
    packed = np.frombuffer(raw(base + ".weight").tobytes(), dtype=np.uint8)
    rows = header[base + ".weight"]["shape"][0]
    codes = packed if bits == 8 else np.stack([packed & 15, packed >> 4], axis=1)
    codes = codes.reshape(rows, -1, group).astype(np.float32)
    return (codes * floats(base + ".scales")[:, :, None] + floats(base + ".biases")[:, :, None]).reshape(rows, -1)


say = []
# 1. exact duplicates
digests = collections.defaultdict(list)
with open(os.path.join(out, label + "-digests.tsv"), "w") as f:
    f.write("tensor\tdtype\tshape\tbytes\tsha256\n")
    for n in names:
        b = raw(n)
        h = hashlib.sha256(b).hexdigest()
        digests[h].append(n)
        f.write("%s\t%s\t%s\t%d\t%s\n" % (n, header[n]["dtype"], "x".join(map(str, header[n]["shape"])), b.size, h))
same = [v for v in digests.values() if len(v) > 1]
total = sum(raw(n).size for n in names)
spare = sum(raw(v[0]).size * (len(v) - 1) for v in same)
say.append("%s: %d language model tensors, %d bytes" % (label, len(names), total))
say.append("1. exact duplicates: %d sets, %d bytes that repeat (%.4f%%)" % (len(same), spare, 100.0 * spare / total))
for v in sorted(same):
    say.append("   %d bytes each: %s" % (raw(v[0]).size, ", ".join(v)))

# 2. near duplicates
shapes = collections.defaultdict(list)
for n in names:
    if n.endswith(".weight") and len(header[n]["shape"]) >= 2:
        base = n[: -len(".weight")]
        shape = tuple(header[n]["shape"])
        if base + ".scales" in header:
            shape = (shape[0], header[base + ".scales"]["shape"][1] * group)
        shapes[shape].append(base)
pairs = []
for shape, bases in sorted(shapes.items()):
    if len(bases) < 2:
        say.append("   no partner of its shape: %s %s" % (", ".join(bases), shape))
        continue
    flat = np.stack([matrix(b).reshape(-1) for b in bases])
    gram = np.zeros((len(bases), len(bases)))
    for i in range(0, flat.shape[1], 1 << 16):
        c = flat[:, i : i + (1 << 16)].astype(np.float64)
        gram += c @ c.T
    norm = np.sqrt(np.diag(gram))
    if not (np.isfinite(norm).all() and (norm > 0).all()):
        raise SystemExit("refused: a matrix of shape %s is zero or not finite" % (shape,))
    for i, j in itertools.combinations(range(len(bases)), 2):
        pairs.append((gram[i, j] / (norm[i] * norm[j]), shape, bases[i], bases[j]))
    del flat
pairs.sort(key=lambda p: (-p[0], p[2], p[3]))
with gzip.GzipFile(os.path.join(out, label + "-pairs.tsv.gz"), "wb", mtime=0) as f:
    f.write(b"cosine\tshape\ta\tb\n")
    for c, shape, a, b in pairs:
        f.write(("%.9f\t%s\t%s\t%s\n" % (c, "x".join(map(str, shape)), a, b)).encode())
say.append("2. near duplicates: %d pairs of same-shape matrices; cosine over 0.99: %d; over 0.999: %d; under -0.99: %d"
           % (len(pairs), sum(p[0] > 0.99 for p in pairs), sum(p[0] > 0.999 for p in pairs), sum(p[0] < -0.99 for p in pairs)))
say.append("   top 20:")
say += ["   %.6f  %s  %s" % (c, a, b) for c, _, a, b in pairs[:20]]

# 3. repetition inside scales and biases
say.append("3. distinct bit patterns in the group scales and biases")
with open(os.path.join(out, label + "-values.tsv"), "w") as f:
    f.write("tensor\tvalues\tdistinct\tshare\n")
    for kind in ("scales", "biases"):
        mine = [n for n in names if n.endswith("." + kind)]
        share, everything = [], []
        for n in mine:
            v = np.frombuffer(raw(n).tobytes(), dtype=DTYPE[header[n]["dtype"]])
            d = np.unique(v).size
            share.append(d / v.size)
            everything.append(v)
            f.write("%s\t%d\t%d\t%.6f\n" % (n, v.size, d, d / v.size))
        v = np.concatenate(everything)
        d = np.unique(v).size
        say.append("   %s: %d tensors, %d values, %d distinct over all of them (%.4f%%); distinct share per tensor "
                   "min %.4f median %.4f max %.4f" % (kind, len(mine), v.size, d, 100.0 * d / v.size,
                                                       min(share), float(np.median(share)), max(share)))
print("\n".join(say))
