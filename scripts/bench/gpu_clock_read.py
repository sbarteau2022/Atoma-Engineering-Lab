"""Reads a run of gpu_clock.sh (PR-GPU-CLOCK). Provenance: written in this repository, 2026-12-27.
Of the steady steps (tokens 33 to 120 of the first stream), a step: how long it is, how much of it the GPU works (command
buffers' own start and end, overlaps counted once), how many buffers, launches and barriers it holds; and for the arms
with a buffer an operation, the GPU's time by kernel. Usage: python3 -I gpu_clock_read.py <out dir>"""
import json
import os
import re
import statistics
import sys

FROM, TO = 32, 119


def union(spans):
    total, end = 0, 0
    for a, b in sorted(spans):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def short(name):  # MLX puts shapes and types behind a kernel's name
    return re.sub(r"_(float32|float16|bfloat16_t|bfloat16|float|gs_\d+|b_\d+|uint32|int32|complex64)(?=_|$)", "", name)[:70]


cells = {}
for f in sorted(os.listdir(sys.argv[1])):
    if not f.endswith(".gpu"):
        continue
    arm, run = f[:-4].rsplit("-r", 1)
    lines = [json.loads(x) for x in open(os.path.join(sys.argv[1], f))]
    shift, buffers = lines[0]["real"] - lines[0]["uptime"], lines[1:]
    assert buffers, f"{f}: no command buffer seen"
    assert all(0 < b["gpu"][0] <= b["gpu"][1] for b in buffers), f"{f}: a buffer without GPU times"
    for r in map(json.loads, open(os.path.join(sys.argv[1], f"{arm}-r{run}.jsonl"))):
        if r["stream"]:
            continue
        at = [r["start_ns"] - shift + t for t in r["chunk_ns"]]
        a, b, n = at[FROM], at[TO], TO - FROM
        inside = [x for x in buffers if a <= x["gpu"][0] < b]
        kernels, launches = {}, {}
        for x in inside:
            for k, c in x["kernels"].items():
                launches[short(k)] = launches.get(short(k), 0) + c / n
            k = "+".join(sorted({short(k) for k in x["kernels"]})) or "none"
            kernels[k] = kernels.get(k, 0) + (x["gpu"][1] - x["gpu"][0]) / 1e6 / n
        cells.setdefault((int(r["label"]), arm), []).append(dict(
            step=(b - a) / 1e6 / n, busy=union([x["gpu"] for x in inside]) / 1e6 / n, buffers=len(inside) / n,
            launches=sum(launches.values()), barriers=sum(x["barriers"] for x in inside) / n,
            kernels=kernels, by_name=launches))
for (n, arm), runs in sorted(cells.items()):
    med = {k: statistics.median(r[k] for r in runs) for k in ("step", "busy", "buffers", "launches", "barriers")}
    print(f"{n} streams {arm:11} step {med['step']:6.2f} ms, GPU at work {med['busy']:6.2f}, idle {med['step'] - med['busy']:6.2f}; "
          f"{med['buffers']:.1f} buffers, {med['launches']:.0f} launches, {med['barriers']:.0f} barriers "
          f"(busy by run {' '.join(format(r['busy'], '.2f') for r in runs)}; "
          f"step by run {' '.join(format(r['step'], '.2f') for r in runs)})")
for n in sorted({n for n, _ in cells}):  # PR-STEP-DELTA-2: the runs of one round against each other
    for a, b in (("base", "delta"), ("base-off", "delta-off")):
        if (n, a) in cells and (n, b) in cells:
            for k in ("step", "busy"):
                q = [y[k] / x[k] for x, y in zip(cells[n, a], cells[n, b], strict=True)]
                print(f"PAIRED {n} streams {b}/{a} {k}: median {statistics.median(q):.3f}, by round {' '.join(format(v, '.3f') for v in q)}")
for (n, arm), runs in sorted(cells.items()):
    each = arm.endswith("-each")
    table = {}
    for r in runs:
        for k in r["kernels" if each else "by_name"]:
            table.setdefault(k, []).append(r["kernels" if each else "by_name"][k])
    rows = sorted(((sum(v) / len(runs), k) for k, v in table.items()), reverse=True)
    print(f"\n{n} streams {arm}: " + ("GPU ms a step by kernel" if each else "launches a step by kernel"))
    for v, k in rows[:22]:
        count = sum(r["by_name"].get(k, 0) for r in runs) / len(runs)
        print(f"  {v:8.3f}  {k}" + (f"  ({count:.0f} launches)" if each and count else ""))
    print(f"  {sum(v for v, _ in rows[22:]):8.3f}  the other {max(0, len(rows) - 22)}")
