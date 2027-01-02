"""Provenance: written here for the HyperCore overhead experiment. Run from the repo root."""
from math import comb
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[2] / "evidence/hypercore/runtime"


def blocks(lines, processes):
    """One warmup quartet and eight measured ABBA quartets per process."""
    if len(lines) != processes * 36:
        raise ValueError("missing process or quartet")
    for i in range(0, len(lines), 4):
        group = []
        for j, arm in enumerate(["false", "true", "true", "false"]):
            run, block, enabled, count, elapsed, tail = lines[i+j].split()
            if (int(run), int(block), enabled, int(count)) != (i//36+1, i//4 % 9, arm, 780):
                raise ValueError("wrong process, workload or arm")
            if not 0 < int(tail) <= int(elapsed):
                raise ValueError("invalid clocks")
            group.append((int(elapsed), int(tail)))
        if i % 36:
            yield group


def summarize(label, values):
    n = len(values)
    k = max(i for i in range(n) if sum(comb(n, j) for j in range(i)) * 40 <= 2**n)
    ordered = sorted(values)
    print(label, "median % and sign interval", *(round(x, 3) for x in
          (median(values), ordered[k-1], ordered[-k])), "lower", sum(x < 0 for x in values), "/", n)


def compare(groups):
    for index, name in enumerate(["step time", "p99"]):
        ratios = []
        for group in groups:
            a, b, c, d = (r[index] for r in group)
            ratios.append(100 * ((b+c)/(a+d)-1))
        summarize(name, ratios)


if __name__ == "__main__":
    for name, runs in [("steps", 6), ("fusion", 12)]:
        groups = list(blocks((DATA / f"{name}.txt").read_text().splitlines(), runs))
        if name == "steps":
            print("mirror vs disabled, first build")
            compare(groups)
        else:
            order = "ABBA" + "BAAB" + "ABBA"
            print("mirror vs disabled, fused")
            compare([g for i, g in enumerate(groups) if order[i//8] == "B"])
            print("mirror vs disabled, original")
            compare([g for i, g in enumerate(groups) if order[i//8] == "A"])
            # Compare enabled arms across adjacent processes at equal positions.
            for index, metric in enumerate(["step time", "p99"]):
                ratios = []
                for i in range(0, runs, 2):
                    left, right = (i, i+1) if order[i] == "A" else (i+1, i)
                    for block in range(8):
                        old, new = [sum(r[index] for r in groups[p*8+block][1:3]) for p in (left, right)]
                        ratios.append(100 * (new/old-1))
                summarize("fused vs original " + metric, ratios)
