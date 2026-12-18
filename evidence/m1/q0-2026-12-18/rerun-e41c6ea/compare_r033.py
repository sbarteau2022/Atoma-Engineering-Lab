#!/usr/bin/env python3
"""Compare a replay's raw file with R-033's (evidence/m1/s2/<bits>-raw.txt): every prompt, solo, first, second and
r030 line byte-equal. Timing lines (long, stream-*) are not compared. Written on the M1, 2026-12-18 (Q0 re-run).
Usage: compare_r033.py <repo root> <bits> <raw file>"""
import sys

root, bits, path = sys.argv[1:4]


def rows(p):
    out = {}
    for line in open(p):
        kind, name, *_ = line.split(" ", 2)
        if kind in ("prompt", "solo", "first", "second", "r030"):
            out[kind, name] = line.rstrip("\n")
    return out


ref, got = rows("%s/evidence/m1/s2/%s-raw.txt" % (root, bits)), rows(path)
differ = [k for k in ref if got.get(k) != ref[k]]
extra = [k for k in got if k not in ref]
print("%s: %d lines compared with R-033, %d differ, %d extra%s" % (bits, len(ref), len(differ), len(extra),
      (": " + " ".join("%s/%s" % k for k in differ[:20])) if differ else ""))
sys.exit(1 if differ or extra else 0)
