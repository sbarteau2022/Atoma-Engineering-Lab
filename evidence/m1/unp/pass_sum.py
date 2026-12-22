# Provenance: written in this repository, 2026-12-22 (packet UNP, ONE_MIND.md 8.4.27).
# GPU time of the matrices of one decode pass at 1 to 4 rows, summed from the medians of rows-probe-6cd7de00.log (arm
# "served": the row kernel main serves, each launch timed alone on the M1). These sums do not explain a step: they are
# larger than the whole step at 4 rows (ONE_MIND.md 8.4.27, "What we learned").
# Counts: the 2-D matrices of Qwen3.5-0.8B-4bit's safetensors header. Two shapes were not probed and are scaled from
# q_proj (4096x1024) by their size: in_proj_qkv (6144x1024) and in_proj_z (2048x1024). in_proj_a and _b (16 rows) left out.
# Run: python3 -I evidence/m1/unp/pass_sum.py evidence/m1/unp/rows-probe-6cd7de00.log
import re
import sys

COUNTS = [("gate_up", 48, 1), ("down", 24, 1), ("q_proj", 6, 1), ("kv_proj", 12, 1), ("o_proj", 24, 1),
          ("q_proj", 18, 1.5), ("q_proj", 18, 0.5), ("head", 1, 1)]
HEAD_WEIGHTS = 248320 * 1024
time, cur = {}, None
for line in open(sys.argv[1]):
    m = re.match(r"== arm (\w+)\s+bits (\d)\s+shape (\w+)", line)
    f = line.split()
    if m:
        cur = (m[1], int(m[2]), m[3])
    elif line.startswith("=="):
        cur = None
    elif cur and len(f) >= 9 and f[0].isdigit() and f[-1] == "pass":
        time[cur + (int(f[0]),)] = float(f[5])
for bits in (8, 4):
    t = {n: sum(c * s * time["served", bits, shape, n] for shape, c, s in COUNTS) / 1e3 for n in (1, 2, 3, 4)}
    print(f"{bits} bit, all matrices, ms at 1..4 rows: " + " ".join(f"{v:.1f}" for v in t.values())
          + f"; four rows over one: {t[4] / t[1]:.2f}")
    h = {n: time["served", bits, "head", n] / 1e3 for n in (1, 2, 3, 4)}
    print(f"{bits} bit, head alone, ms at 1..4 rows: " + " ".join(f"{v:.2f}" for v in h.values())
          + f"; row 4 adds {h[4] - h[3]:.2f} ms, {HEAD_WEIGHTS / (h[4] - h[3]) / 1e6:.0f} G weights/s")
