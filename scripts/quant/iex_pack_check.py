"""Independent check of the PR-IEX-1 packer (ONE_MIND.md section 6).

Provenance: written in this repository (2026-12-16) from the frozen text of PR-IEX-1, not from the packer.
Consumer: the review of the packer, before any arm of PR-IEX-1 is run.

Usage: python -I -B iex_pack_check.py <checkpoint dir> <pack dir> <tensor name> ...

Over the whole pack: pack.txt's digests are those of the files and of every part; every multiplier is in 1..10;
no zero carries a sign. For each named matrix: beta, multipliers and codes are derived again from the bf16 weights
by trying all fifteen signed levels of every weight, and compared byte for byte. For the smallest named matrix, the
multiplier of every block is also found in exact rational arithmetic, which says whether float64 decided any tie.

Exit 0: all equal. 1: a difference, named. 2: a file that cannot be read as stated.
"""
import glob
import hashlib
import json
import struct
import sys
from fractions import Fraction

import numpy as np

LEVELS = [0, 1, 2, 3, 4, 6, 8, 12]
# Smaller |c| first, so the first least error is the one the tie rule wants.
SIGNED = np.array([0] + [s * c for c in LEVELS[1:] for s in (1, -1)], dtype=np.float64)
WIDTH = {"X16": 16, "X8": 8}


def stop(text):
    print("iex_pack_check: " + text)
    raise SystemExit(2)


class Tensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(n))
        head.pop("__metadata__", None)
        self.head = head
        self.base = 8 + n

    def raw(self, name):
        a, b = self.head[name]["data_offsets"]
        with open(self.path, "rb") as f:
            f.seek(self.base + a)
            return f.read(b - a)

    def shape(self, name):
        return tuple(self.head[name]["shape"])


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                return h.hexdigest()
            h.update(b)


def split(raw, shape):
    """Two 4-bit values a byte, the low one first."""
    b = np.frombuffer(raw, np.uint8).reshape(shape)
    out = np.empty((shape[0], shape[1] * 2), np.uint8)
    out[:, 0::2] = b & 15
    out[:, 1::2] = b >> 4
    return out


def in_order(x):
    """Sum over the last axis, left to right."""
    return np.add.accumulate(x, axis=-1)[..., -1]


def derive(w, width):
    """(beta, multipliers, signed levels) of one row."""
    top = np.abs(w).max()
    blocks = len(w) // width
    if top == 0:
        return np.float32(0), np.ones(blocks, int), np.zeros(len(w))
    best = None
    for j in range(8):
        beta = np.float32(top / 120 * 2.0 ** (-j / 8))
        steps = np.float64(beta) * np.arange(1, 11)
        # [m, weight, level]
        gap = np.abs(w[None, :, None] - steps[:, None, None] * SIGNED)
        pick = gap.argmin(axis=2)
        least = np.take_along_axis(gap, pick[:, :, None], 2)[:, :, 0]
        per_block = in_order((least * least).reshape(10, blocks, width))
        m = per_block.argmin(axis=0)
        total = in_order(per_block[m, np.arange(blocks)])
        if best is None or total < best[0]:
            chosen = np.repeat(m, width)
            best = (total, beta, m + 1, SIGNED[pick[chosen, np.arange(len(w))]])
    return best[1:]


def exact_multiplier(w, beta):
    b = Fraction(float(beta))
    least = None
    for m in range(1, 11):
        total = Fraction(0)
        for v in w:
            a = abs(Fraction(float(v)))
            total += min((a - c * m * b) ** 2 for c in LEVELS)
        if least is None or total < least[0]:
            least = (total, m)
    return least[1]


def main():
    if len(sys.argv) < 4:
        stop("usage: iex_pack_check.py <checkpoint dir> <pack dir> <tensor name> ...")
    ckpt, pack, names = sys.argv[1], sys.argv[2], sys.argv[3:]
    sources = [Tensors(p) for p in sorted(glob.glob(ckpt + "/*.safetensors"))]
    lines = open(pack + "/pack.txt", encoding="utf-8").read().splitlines()
    wrong = []
    listed = {}
    for line in lines:
        f = line.split()
        if f[0] in WIDTH:
            listed[(f[0], f[1])] = dict(zip(f[4:10:2], f[5:10:2]))
        if f[0] == "source" and file_sha(ckpt + "/" + f[1]) != f[3]:
            wrong.append("the checkpoint file %s is not the one packed" % f[1])
        if f[0].endswith(".safetensors") and file_sha(pack + "/" + f[0]) != f[2]:
            wrong.append("%s is not the file pack.txt names" % f[0])
    arms = {a: Tensors(pack + "/%s.safetensors" % a) for a in WIDTH}
    for (arm, name), parts in listed.items():
        t = arms[arm]
        for part, want in parts.items():
            if hashlib.sha256(t.raw("%s.%s" % (name, part))).hexdigest() != want:
                wrong.append("%s %s.%s: digest" % (arm, name, part))
        mults = split(t.raw(name + ".mults"), t.shape(name + ".mults"))
        if mults.min() < 1 or mults.max() > 10:
            wrong.append("%s %s: a multiplier outside 1..10" % (arm, name))
        if (split(t.raw(name + ".codes"), t.shape(name + ".codes")) == 8).any():
            wrong.append("%s %s: a zero with a sign" % (arm, name))
    print("whole pack: %d matrices in two formats read" % (len(listed) // 2))

    smallest = None
    for name in names:
        src = next((s for s in sources if name in s.head), None)
        if src is None or src.head[name]["dtype"] != "BF16":
            stop("no bf16 tensor %s" % name)
        rows, cols = src.shape(name)
        w = (np.frombuffer(src.raw(name), "<u2").astype("<u4") << 16).view("<f4").reshape(rows, cols)
        w = w.astype(np.float64)
        for arm, width in WIDTH.items():
            t = arms[arm]
            beta = np.frombuffer(t.raw(name + ".beta"), "<f4")
            mults = split(t.raw(name + ".mults"), t.shape(name + ".mults"))
            codes = split(t.raw(name + ".codes"), t.shape(name + ".codes"))
            level = np.array(LEVELS)[codes & 7] * np.where(codes & 8, -1, 1)
            bad = 0
            for n in range(rows):
                b, m, c = derive(w[n], width)
                diff = [p for p, x, y in (("beta", b, beta[n]), ("mults", m, mults[n]), ("codes", c, level[n]))
                        if not np.array_equal(x, y)]
                if diff:
                    bad += 1
                    if bad == 1:
                        at = np.flatnonzero(m != mults[n])
                        wrong.append("%s %s: row %d differs in %s%s" % (
                            arm, name, n, ", ".join(diff), " (first block %d)" % at[0] if len(at) else ""))
            print("%s %s: %d rows derived again, %d differ" % (arm, name, rows, bad))
            if arm == "X16" and (smallest is None or w.size < smallest[1].size):
                smallest = (name, w, beta, mults)
    name, w, beta, mults = smallest
    off = sum(exact_multiplier(w[n, b * 16:b * 16 + 16], beta[n]) != mults[n, b]
              for n in range(w.shape[0]) for b in range(mults.shape[1]))
    print("X16 %s: %d blocks in exact arithmetic, %d with another multiplier" % (name, mults.size, off))
    if off:
        wrong.append("%s: float64 and exact arithmetic choose other multipliers" % name)
    for x in wrong:
        print("FAIL " + x)
    print("iex_pack_check: " + ("%d difference(s)" % len(wrong) if wrong else "ok"))
    raise SystemExit(1 if wrong else 0)


main()
