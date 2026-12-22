#!/usr/bin/env python3
"""ROWS-PROF-M1 reader (written on the M1, 2026-12-22, standard library only): medians of the RT_PROFILE lines per cell.
Width 1: run_seq lines (seq=...) with L=1 (decode steps; L>1 is prefill), fields build/encode/wait/eval/writeback/graph_nodes.
Widths 2, 4: rows_in_one_pass=W lines, fields build/encode/wait/writeback/host_cpu/graph_nodes. The warm-up cell is left out.
Usage: rowsprof_read.py DIR Q..."""
import re, statistics, sys
D = sys.argv[1]
F1 = ["build_ms", "encode_ms", "wait_ms", "eval_ms", "writeback_ms", "graph_nodes"]
FW = ["build_ms", "encode_ms", "wait_ms", "writeback_ms", "host_cpu_ms", "graph_nodes"]
def kv(line): return dict(re.findall(r"(\w+)=([-\w.]+)", line))
def med(rows, f): return statistics.median(float(r[f]) for r in rows) if rows else float("nan")
for q in sys.argv[2:]:
    lines = open(f"{D}/{q}.stderr").read().splitlines()
    marks = [l.split() for l in open(f"{D}/{q}.marks")]
    cells = {}
    for i in range(0, len(marks), 2):
        size, streams, _, a = marks[i]; _, _, _, b = marks[i + 1]
        cells[(size, streams)] = [kv(l) for l in lines[int(a):int(b)] if l.startswith("RT_PROFILE")]
    print(f"== {q}")
    print("cell | width | lines | prefill L>1 | " + " | ".join(F1) + "   (width 1, run_seq decode)")
    for (size, streams), rows in cells.items():
        if streams == "warmup": continue
        r1 = [r for r in rows if "seq" in r and r.get("L") == "1" and "program" not in r]
        pre = [r for r in rows if "seq" in r and r.get("L") not in (None, "1")]
        print(f"{size} x{streams} | 1 | {len(r1)} | {len(pre)} | " + " | ".join(f"{med(r1, f):.3f}" for f in F1))
        for w in ("2", "3", "4"):
            rw = [r for r in rows if r.get("rows_in_one_pass") == w]
            if rw: print(f"{size} x{streams} | {w} | {len(rw)} | - | " + " | ".join(f"{f}={med(rw, f):.3f}" for f in FW))
    for w in ("1", "2", "4"):
        allr = [r for (s, st), rows in cells.items() if st != "warmup" for r in rows
                if (w == "1" and "seq" in r and r.get("L") == "1" and "program" not in r) or r.get("rows_in_one_pass") == w]
        fs = F1 if w == "1" else FW
        print(f"ALL width {w}: steps {len(allr)}; " + "; ".join(f"{f} {med(allr, f):.3f}" for f in fs))
