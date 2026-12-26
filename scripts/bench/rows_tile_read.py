"""Reads a run of `step_inproc.sh tile` or `out` (PR-TILE-M1, PR-OUT-M1). Provenance: written in this repository, 2026-12-26.
The step of each arm in ms, the median gap between tokens after the 32nd, and each arm over the first one named.
Usage: python3 -I rows_tile_read.py <out dir> [arm ...]"""
import json
import os
import statistics
import sys

step, first, texts = {}, {}, {}
for f in sorted(os.listdir(sys.argv[1])):
    if not f.endswith(".jsonl"):
        continue
    arm = f.rsplit("-r", 1)[0]
    cells = {}
    for line in open(os.path.join(sys.argv[1], f)):
        r = json.loads(line)
        cells.setdefault(int(r["label"]), []).extend(
            (b - a) / 1e6 for a, b in zip(r["chunk_ns"][32:], r["chunk_ns"][33:]))
        texts.setdefault((arm, r["label"], r["stream"]), set()).add(r["text"])
    for n, gaps in cells.items():
        step.setdefault((arm, n), []).append(statistics.median(gaps))
arms = sys.argv[2:] or ["served", "library", "tile", "mlxlm"]
assert all(any(k[0] == a for k in step) for a in arms), "an arm has no run"
for n in sorted({k[1] for k in step}):
    for arm in arms:
        v = step[arm, n]
        m = statistics.median(v)
        print(f"{n} streams {arm:16} step {m:6.2f} ms (runs {' '.join(f'{x:.2f}' for x in v)}), {1000 * n / m:4.0f} tok/s, "
              f"{m / statistics.median(step[arms[0], n]):.3f} of {arms[0]}")
print("requests whose tokens change between runs of one arm:", sum(len(t) > 1 for t in texts.values()))
for arm in arms[1:]:
    same = [texts[arm, *k[1:]] == t for k, t in texts.items() if k[0] == arms[0]]
    print(f"{arm}: {sum(same)} of {len(same)} requests give the tokens of {arms[0]}")
