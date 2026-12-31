"""Read the preregistered warm Metal crossover, one complete run per file.
Provenance: written in this repository for evidence/hypercore/twins/PREREG.txt.
"""
import csv
from statistics import median
import sys


def score(stream):
    reader = csv.reader(stream)
    if next(reader, []) != "bits,rows,cols,out,block,pos,route,calls,ns".split(","):
        raise ValueError("unexpected header")
    records = []
    for bits, widths in [(4, (2, 3, 4, 8)), (8, (8,))]:
        for rows in widths:
            for cols, out in ((1024, 1024), (1536, 4096), (4096, 1536)):
                times = {"generic": [], "few": []}
                ratios = []
                for block in range(12):
                    for pos in range(4):
                        route = "few" if (pos in (1, 2)) != bool(block % 2) else "generic"
                        fields = next(reader, [])
                        expected = [bits, rows, cols, out, block, pos, route, 16]
                        if fields[:-1] != list(map(str, expected)) or int(fields[-1]) <= 0:
                            raise ValueError(f"missing or invalid sample at {expected}")
                        times[route].append(int(fields[-1]))
                    ratios.append(sum(times["generic"][-2:]) / sum(times["few"][-2:]))
                p99 = {k: sorted(v)[22] for k, v in times.items()}
                wins = sum(r < 1 for r in ratios)
                test = median(ratios) <= 0.95 and wins >= 10 and p99["generic"] <= p99["few"]
                records.append([bits, rows, cols, out, round(median(ratios), 5), wins,
                                p99["generic"], p99["few"], "probe" if test else "hold"])
    if next(reader, None) is not None:
        raise ValueError("extra samples")
    return records


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        result = score(f)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("bits rows cols out median_ratio wins generic_p99_ns few_p99_ns verdict".split())
    writer.writerows(result)
