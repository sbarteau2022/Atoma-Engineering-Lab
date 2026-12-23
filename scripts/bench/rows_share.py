"""Reads a run of rows_share.sh (probe SHARE, ONE_MIND.md 8.4.28). Provenance: written in this repository, 2026-12-22.

A part's cost is the step with the part computed twice less the step with nothing repeated (part "none"), in ms.
Two checks come first. The replies must be the same for every part of an engine, or the arm did not only repeat work.
The parts' costs must add up to the cost of repeating all of them at once; where they miss it by more than a fifth, the
table says so and its split of the step is not to be used.
Usage: python3 -I rows_share.py <out dir>"""
import json
import os
import statistics
import sys

PARTS = ("matrices", "head", "attention", "recurrence", "rotation", "convolution")
d = sys.argv[1]
ms, texts, bad = {}, {}, 0
for f in sorted(os.listdir(d)):
    if not f.endswith(".jsonl"):
        continue
    width, engine, repeat, part = f[:-len(".jsonl")].split("-")
    cells = {}
    for line in open(os.path.join(d, f)):
        r = json.loads(line)
        if r["status"] != 200 or not r["done"]:
            raise SystemExit(f"refused: {f} holds a request that failed: {r['label']}")
        if r["label"] == "warmup":
            continue
        cells.setdefault(r["label"], []).extend((b - a) / 1e6 for a, b in zip(r["chunk_ns"][32:], r["chunk_ns"][33:]))
        texts.setdefault((width, engine, r["label"], r["stream"]), {}).setdefault(r["text"], []).append(f)
    for streams, gaps in cells.items():
        ms.setdefault((width, engine, streams, part), []).append(statistics.median(gaps))
for key, seen in texts.items():
    if len(seen) != 1:
        bad += 1
        print("DIFFERENT REPLIES", *key, [v for v in seen.values()])
print(f"replies: {len(texts)} requests, {bad} differ between parts")
cost = {}
for width, engine, streams in sorted({k[:3] for k in ms}):
    step = {p: ms[width, engine, streams, p] for p in ("none", "all", *PARTS)}
    none = statistics.mean(step["none"])
    print(f"\n{width} {engine} streams={streams}: step {none:.2f} ms (runs {' '.join(f'{v:.2f}' for v in step['none'])})")
    for p in PARTS:
        cost[width, engine, streams, p] = c = statistics.mean(step[p]) - none
        print(f"  {p:12} {c:7.2f} ms  (runs {' '.join(f'{v - none:.2f}' for v in step[p])})")
    total, whole = sum(cost[width, engine, streams, p] for p in PARTS), statistics.mean(step["all"]) - none
    ok = whole > 0 and abs(total - whole) <= 0.2 * whole
    print(f"  sum {total:.2f} ms, all at once {whole:.2f} ms: {'adds up' if ok else 'DOES NOT ADD UP, do not use this split'}")
    print(f"  rest of the step (norms, gates, copies, idle) {none - total:.2f} ms")
print("\nours less mlx-lm, ms")
for width, streams in sorted({(k[0], k[2]) for k in cost}):
    if all((width, e, streams, PARTS[0]) in cost for e in ("ours", "mlxlm")):
        gap = {p: cost[width, "ours", streams, p] - cost[width, "mlxlm", streams, p] for p in PARTS}
        whole = statistics.mean(ms[width, "ours", streams, "none"]) - statistics.mean(ms[width, "mlxlm", streams, "none"])
        print(f"  {width} streams={streams}: step {whole:+.2f}; " + ", ".join(f"{p} {g:+.2f}" for p, g in gap.items())
              + f", rest {whole - sum(gap.values()):+.2f}")
raise SystemExit(1 if bad else 0)
