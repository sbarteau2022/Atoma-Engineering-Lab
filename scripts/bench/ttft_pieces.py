"""Reads a run of `step_inproc.sh ttft`. Provenance: written in this repository, 2026-12-26.
Prints the time to first token of each engine by the length of a prompt's pieces, and whether its tokens stay the same.
The first prompt of a process compiles its kernels and is not read.
Usage: python3 -I ttft_pieces.py <out dir>"""
import json
import os
import statistics
import sys

first, texts = {}, {}
for name in sorted(os.listdir(sys.argv[1])):
    if not name.endswith(".jsonl"):
        continue
    size, engine, piece, _ = name[:-len(".jsonl")].split("-")
    with open(os.path.join(sys.argv[1], name)) as f:
        runs = [json.loads(line) for line in f]
    if len(runs) != 3:
        raise SystemExit(f"refused: {name} holds {len(runs)} runs, not 3")
    key = int(size), engine, int(piece)
    first.setdefault(key, []).extend(r["chunk_ns"][0] / 1e6 for r in runs[1:])
    texts.setdefault(key, set()).update(r["text"] for r in runs)
mid = {k: statistics.median(v) for k, v in first.items()}
for size in sorted({k[0] for k in mid}):
    base = mid[size, "mlxlm", 2048]
    print(f"prompt of {size} bytes")
    for k in sorted(k for k in mid if k[0] == size):
        served = {"ours": 64, "mlxlm": 2048}[k[1]]
        same = "same tokens" if texts[k] == texts[size, k[1], served] else "OTHER TOKENS"
        print(f"  {k[1]:>5} pieces of {k[2]:>4}: {mid[k]:9.1f} ms, {mid[k] / base:.3f} of mlx-lm as served; {same} as its own "
              f"served pieces (all {' '.join(f'{v:.1f}' for v in first[k])})")
