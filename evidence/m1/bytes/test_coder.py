"""Planted faults for coder.cpp and the figures read off it (packet K-10). The streams are built here
with an answer known beforehand; no figure of the packet comes from them.
Provenance: written in this repository for packet K-10, 2026-12-15. Consumer: byte_budget.sh, which
runs it before any measurement.
Usage: python -I -B test_coder.py <byte_budget.py> <coder.cpp> <work folder>"""
import importlib.util
import subprocess
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("byte_budget", sys.argv[1])
bb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bb)
source, work = open(sys.argv[2]).read(), sys.argv[3]


def build(name, old=None, new=None):
    text = source
    if old is not None:
        assert source.count(old) == 1, "the planted fault has no single place: " + old
        text = source.replace(old, new)
    open("%s/%s.cpp" % (work, name), "w").write(text)
    subprocess.run(["clang++", "-std=c++20", "-O2", "-shared", "-fPIC", "%s/%s.cpp" % (work, name), "-o",
                    "%s/%s.dylib" % (work, name)], check=True)
    return bb.Coder("%s/%s.dylib" % (work, name))


rng = np.random.default_rng(11)
N, G = 1 << 18, 64
none = np.zeros(N // G, np.uint16)
zero = rng.integers(0, 256, N // G).astype(np.uint8)
noise = rng.integers(0, 256, N).astype(np.uint8)
walk = np.cumsum(rng.integers(0, 4, N)).astype(np.uint8)  # the next code is one of four: 2 bits
near = (np.repeat(zero, G) + rng.integers(0, 8, N)).astype(np.uint8)  # 3 bits given the group


def size(coder, sym, ext, n_ext, z, kind, bits=8):
    counts = coder.new_counts(n_ext, kind, bits)
    coder.count(counts, sym, ext, z, G, kind, bits)
    return bb.closed_form(counts, bits) / len(sym), 8 * coder.round_trip(counts, sym, ext, z, G, kind, bits) / len(sym)


def refused(f, *a):
    try:
        f(*a)
    except SystemExit:
        return True
    return False


good = build("good")
checks = []
for what, got, want in (("noise is 8 bits", size(good, noise, none, 1, zero, 0), 8.0),
                        ("a constant is 0 bits", size(good, np.zeros(N, np.uint8), none, 1, zero, 0), 0.0),
                        ("a walk is 8 bits at order 0", size(good, walk, none, 1, zero, 0), 8.0),
                        # 63 of 64 codes have a neighbour before them, the first costs 8 bits.
                        ("a walk is 2.09 bits given the previous code", size(good, walk, none, 1, zero, 1), (63 * 2 + 8) / 64),
                        ("codes near the group's value are 3 bits given it", size(good, near, zero.astype(np.uint16), 256, zero, 0), 3.0),
                        ("4-bit codes", size(good, noise & 15, none, 1, zero & 15, 3, 4), 4.0)):
    checks.append((what + " (closed %.3f, coded %.3f)" % got, all(abs(g - want) < 0.03 for g in got)))
counts = good.new_counts(1, 1, 8)
good.count(counts, walk, none, zero, G, 1, 8)
other = walk.copy()
other[N // 2] ^= 0x80
checks.append(("one code changed after the count is refused", refused(good.round_trip, counts, other, none, zero, G, 1, 8)))
for name, old, new in (
        ("decoder loses a bit of the state", "(x << 32) | out.back()", "(x << 32) | (out.back() & ~1u)"),
        ("encoder looks ahead for its context", "ctx.push_back(static_cast<uint32_t>(ext[g] * states + r.state(m)));\n            r.take(m, g, sym[i]);",
         "r.take(m, g, sym[i]);\n            ctx.push_back(static_cast<uint32_t>(ext[g] * states + r.state(m)));"),
        ("encoder drops a word", "out.push_back(static_cast<uint32_t>(x)); x >>= 32;", "static int w = 0; if (++w != 100) out.push_back(static_cast<uint32_t>(x)); x >>= 32;")):
    bad = build("bad-" + name.replace(" ", "-"), old, new)  # its own file: dlopen keeps a path it has opened
    hit = refused(size, bad, walk, none, 1, zero, 1)
    checks.append(("planted: " + name + " is caught", hit))
checks.append(("a table is 2 bytes a used cell and a bit a cell", bb.table_bytes(np.array([3, 0, 1, 0] * 4 + [0] * 16), 4) == 2 * 8 + 2))
codes = np.arange(16, dtype=np.uint8)
packed = (codes[0::2] | codes[1::2] << 4).view(np.uint32)
checks.append(("4-bit codes come out low half first", np.array_equal(bb.codes_of(packed, 4), codes)))
for what, ok in checks:
    print(("ok    " if ok else "FAIL  ") + what)
sys.exit(0 if all(ok for _, ok in checks) else 1)
