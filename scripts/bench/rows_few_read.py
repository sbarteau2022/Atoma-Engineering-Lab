"""Reads runs of the test `rows_turns` (packet ROWS-FEW, evidence/metal4/rows-few/PREREG.txt).
Provenance: written in this repository, 2026-12-28.
A step is the median gap between tokens after the 16th. Every arm is set over `now` of the same round, and the median over
the counted rounds is read, with the least and the greatest round beside it. `again` is the same kernel as `now`: how far it
strays from 1 is what this machine cannot tell apart. Round 0 warms the kernels and is left out.
Usage: python3 -I rows_few_read.py <said.jsonl>"""
import json
import re
import statistics
import sys

step, prices, other = {}, {}, {}
for line in open(sys.argv[1]):
    if not line.startswith("{"):
        continue
    r = json.loads(line)
    if r["round"] == 0:
        continue
    if "draft" in r:
        for n, cost in re.findall(r"\b(\d+)=(\d+)", r["draft"] + " " + r["source"]):
            prices.setdefault((int(n), r["arm"]), {})[r["round"]] = int(cost)
        continue
    gaps = [(b - a) / 1e6 for a, b in zip(r["at_ns"][16:], r["at_ns"][17:])]
    step.setdefault((r["streams"], r["arm"]), {})[r["round"]] = statistics.median(gaps)
    other[r["arm"]] = other.get(r["arm"], 0) + (not r["same"])


def table(cells, what, unit):
    for n in sorted({k[0] for k in cells}):
        base = cells[n, "now"]
        for arm in dict.fromkeys(k[1] for k in cells if k[0] == n):
            mine = cells[n, arm]
            assert mine.keys() == base.keys(), f"{n} {arm}: rounds {sorted(mine)} against {sorted(base)}"
            over = [mine[r] / base[r] for r in sorted(base)]
            print(f"{what(n)} {arm:12} {statistics.median(mine.values()):8.2f} {unit}  {statistics.median(over):.3f} of now "
                  f"({min(over):.3f} to {max(over):.3f}, {len(over)} rounds)")


table(step, lambda n: f"step, {n} streams", "ms")
table(prices, lambda n: f"check of {n:2} drafts", "hundredths of a step")
print("cohorts whose tokens differ from the first:", {a: n for a, n in other.items() if n} or "none")
