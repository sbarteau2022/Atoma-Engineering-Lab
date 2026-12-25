#!/usr/bin/env python3
"""GPU-BUSY-M1 reader (written on the M1, 2026-12-22, standard library only).
Each `RT_PROFILE exec seqs=N exec_ms gap_ms` line closes a group: the per-pass lines printed since the previous exec line.
A group is a steady decode step of width W when it is exactly one `rows_in_one_pass=W` line (W >= 2), or exactly one
run_seq line with L=1 (W = 1). Every other group (prefill, mixed) is counted but not in the medians. The warm-up cell is
left out. Per width: median gap_ms, exec_ms, and the pass line's build/encode/wait/writeback (and eval for width 1).
GPU utilization (ioreg "Device Utilization %", gpu_util.tsv) is summarised per cell from the marks' wall-clock times.
Usage: gpubusy_read.py DIR Q"""
import re, statistics, sys
D, q = sys.argv[1], sys.argv[2]
def kv(line): return dict(re.findall(r"(\w+)=([-\w.]+)", line))
def med(xs): return statistics.median(xs) if xs else float("nan")
lines = open(f"{D}/{q}.stderr").read().splitlines()
marks = [l.split() for l in open(f"{D}/{q}.marks")]
util = [tuple(map(float, l.split())) for l in open(f"{D}/gpu_util.tsv") if len(l.split()) == 2]
cells = {}
for i in range(0, len(marks), 2):
    size, streams, _, a, ta = marks[i]; _, _, _, b, tb = marks[i + 1]
    cells[(size, streams)] = (int(a), int(b), float(ta), float(tb))
F = ["build_ms", "encode_ms", "wait_ms", "writeback_ms"]
allw = {}
print(f"== {q}")
print("cell | width | steady steps | other groups | gap_ms | exec_ms | " + " | ".join(F) + " | eval_ms(w1) | gpu_util% median (n)")
for (size, streams), (a, b, ta, tb) in cells.items():
    group, steady, other = [], {}, 0
    for l in lines[a:b]:
        if not l.startswith("RT_PROFILE"): continue
        r = kv(l)
        if l.startswith("RT_PROFILE exec"):
            w = None
            if len(group) == 1:
                g = group[0]
                if "rows_in_one_pass" in g: w = g["rows_in_one_pass"]
                elif "seq" in g and g.get("L") == "1" and "program" not in g: w = "1"
            if w is None or float(r["gap_ms"]) < 0: other += 1
            else: steady.setdefault(w, []).append((r, group[0]))
            group = []
        else: group.append(r)
    u = [x for t, x in util if ta <= t <= tb]
    for w, rows in sorted(steady.items()):
        if streams != "warmup": allw.setdefault(w, []).extend(rows)
        ev = f"{med([float(p['eval_ms']) for _, p in rows]):.3f}" if w == "1" else "-"
        print(f"{size} x{streams} | {w} | {len(rows)} | {other} | {med([float(e['gap_ms']) for e, _ in rows]):.3f} | "
              f"{med([float(e['exec_ms']) for e, _ in rows]):.3f} | "
              + " | ".join(f"{med([float(p[f]) for _, p in rows]):.3f}" for f in F) + f" | {ev} | {med(u):.0f} ({len(u)})")
for w, rows in sorted(allw.items()):
    gaps = sorted(float(e["gap_ms"]) for e, _ in rows)
    ex = med([float(e["exec_ms"]) for e, _ in rows]); gp = med(gaps)
    print(f"ALL width {w}: steps {len(rows)}; gap_ms median {gp:.3f} (p10 {gaps[len(gaps)//10]:.3f}, p90 {gaps[9*len(gaps)//10]:.3f}); "
          f"exec_ms {ex:.3f}; gap/(gap+exec) {gp/(gp+ex):.3f}; "
          + "; ".join(f"{f} {med([float(p[f]) for _, p in rows]):.3f}" for f in F))
