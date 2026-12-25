#!/usr/bin/env python3
"""Token equality spot check: each 4000-byte request of widths 1, 2, 4, profiled against unprofiled (same text, same usage)."""
import json, sys
D, q = sys.argv[1:3]
def load(p, suffix):
    out = {}
    for l in open(p):
        d = json.loads(l); out[(d["label"].removesuffix(suffix), d["stream"])] = (d["text"], d["usage"], d["status"])
    return out
P, U = load(f"{D}/{q}.jsonl", ""), load(f"{D}/{q}.plain.jsonl", "-plain")
for w in ("1", "2", "4"):
    keys = sorted(k for k in U if k[0] == f"{q}-4000-{w}")
    eq = sum(P.get(k) == U[k] for k in keys)
    print(f"{q} width {w}: {eq} of {len(keys)} requests equal (text and usage) profiled vs unprofiled; statuses {[U[k][2] for k in keys]}")
