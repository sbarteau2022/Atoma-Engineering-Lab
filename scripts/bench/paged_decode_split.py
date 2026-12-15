"""Reads one paged_decode_split sitting (packet J-2). Decides nothing.

Provenance: written in this repository for packet J-2 (ONE_MIND.md 8.4.7), 2026-12-15.
Consumer: scripts/bench/paged_decode_split.sh, whose summary.txt is this output.

Parts of the paged step, medians over rounds, microseconds:
  launch  wall of L_null: a whole step of the shipped call with 16 cached tokens
  kernel  gpu(C_contig) - gpu(L_null): the key loop with flat addresses
  gather  gpu(A_paged) - gpu(C_contig): what the block table and the pages add on the GPU
Three different arms and two clocks go into the sum, so it is a check against wall(A_paged) and
not an identity.

Usage: paged_decode_split.py <raw_samples.csv>
"""
import csv
import statistics
import sys
from collections import defaultdict

ARMS = ["A_paged", "A_ident", "C_contig", "C_tk1", "L_null", "B_mlx"]
COLS = ["wall_us", "build_us", "encode_us", "queue_us", "gpu_us", "tail_us"]

rows = defaultdict(list)
with open(sys.argv[1]) as f:
    for r in csv.DictReader(f):
        rows[int(r["ctx"]), r["arm"]].append({c: float(r[c]) for c in COLS})
for ctx in sorted({c for c, _ in rows}):
    for a in ARMS:
        if len(rows[ctx, a]) != 30:
            raise SystemExit("refused: ctx=%d arm=%s has %d rounds, not 30" % (ctx, a, len(rows[ctx, a])))
    m = {a: {c: statistics.median(x[c] for x in rows[ctx, a]) for c in COLS} for a in ARMS}
    print("ctx=%d  medians of 30, us" % ctx)
    print("  %-9s" % "arm" + "".join("%9s" % c[:-3] for c in COLS))
    for a in ARMS:
        print("  %-9s" % a + "".join("%9.1f" % m[a][c] for c in COLS))
    wall = m["A_paged"]["wall_us"]
    launch = m["L_null"]["wall_us"]
    kernel = m["C_contig"]["gpu_us"] - m["L_null"]["gpu_us"]
    gather = m["A_paged"]["gpu_us"] - m["C_contig"]["gpu_us"]
    total = launch + kernel + gather
    print("  split: launch %.1f (%.1f%%)  kernel %.1f (%.1f%%)  gather %.1f (%.1f%%)" % (
        launch, 100 * launch / wall, kernel, 100 * kernel / wall, gather, 100 * gather / wall))
    off = 100 * (total - wall) / wall
    print("  sum %.1f against step %.1f: %+.1f%% (%s the packet's 5%%)" % (
        total, wall, off, "within" if abs(off) <= 5 else "OUTSIDE"))
    print("  gather, of which page order %.1f, address arithmetic %.1f" % (
        m["A_paged"]["gpu_us"] - m["A_ident"]["gpu_us"], m["A_ident"]["gpu_us"] - m["C_contig"]["gpu_us"]))
    b = m["B_mlx"]
    print("  against MLX: step ratio %.3f, gpu ratio %.3f; gap %.1f = gpu %.1f + host %.1f" % (
        wall / b["wall_us"], m["A_paged"]["gpu_us"] / b["gpu_us"], wall - b["wall_us"],
        m["A_paged"]["gpu_us"] - b["gpu_us"],
        (wall - m["A_paged"]["gpu_us"]) - (b["wall_us"] - b["gpu_us"])))
    print("  flat kernel against MLX's: gpu ratio %.3f with the 4-key loop, %.3f with one key" % (
        m["C_contig"]["gpu_us"] / b["gpu_us"], m["C_tk1"]["gpu_us"] / b["gpu_us"]))
