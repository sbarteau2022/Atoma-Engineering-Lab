"""How much of a run on the M1 the record and the journal still are, after packet STATE-ADD.

Reads the `om-report times` tables kept in evidence/metal4/state-add/run and prints, for each run, the share of the
wall clock its `record` and `journal` stages took, and the most throughput could rise if both cost nothing and none
of the time came back as a longer wait. `record` holds page reads and page digests that are not the writer's, so the
writer's own ceiling is lower.
Usage: python3 -IB scripts/bench/writer_ceiling.py evidence/metal4/state-add/run/{4,8}bit.txt
Provenance: written in this repository for issue 348, 2026-12-31.
"""
import re
import statistics
import sys

HEAD = re.compile(r"== (\w+), run (\d+), (\d+) streams")


def tables(text):
    """(arm, run, streams) -> rows of (tokens a step, steps, gap, record, journal), microseconds a step."""
    out, key = {}, None
    for line in text.splitlines():
        m = HEAD.match(line)
        if m:
            key = m[1], int(m[2]), int(m[3])
            out[key] = []
        elif key and re.match(r"\s+\d+\s+\d+\s+\d+\.\d", line):
            f = line.split("|")[0].split()
            out[key].append((int(f[0]), int(f[1]), float(f[2]), float(f[8]), float(f[10])))
    return out


def share(rows):
    wall = sum(n * gap for _, n, gap, _, _ in rows)
    return sum(n * (r + j) for _, n, _, r, j in rows) / wall


def main(paths):
    print("model  arm     streams  whole run: share  most speed-up | full-width steps: share  most speed-up")
    for path in paths:
        cells = {}
        with open(path, encoding="utf-8") as f:
            for (arm, _, streams), rows in tables(f.read()).items():
                full = [r for r in rows if r[0] == streams]
                if not full:
                    raise ValueError(f"no full-width steps in {arm} {streams}")
                cells.setdefault((arm, streams), []).append((share(rows), share(full)))
        for (arm, streams), runs in sorted(cells.items()):
            whole, steps = (statistics.median(x) for x in zip(*runs))
            print(f"{path.rsplit('/', 1)[-1][:4]}   {arm:7} {streams:7}  {whole:16.2%}  {1 / (1 - whole) - 1:13.2%} |"
                  f" {steps:22.2%}  {1 / (1 - steps) - 1:13.2%}   runs {len(runs)}")


if __name__ == "__main__":
    main(sys.argv[1:])
