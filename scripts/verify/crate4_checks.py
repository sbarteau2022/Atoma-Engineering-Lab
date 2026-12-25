"""The arithmetic behind evidence/crate-audit/om-intel/RESULTS.txt: A3, A4 and the two calculations of PREREG.txt.

Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).
Run from the repository root: python3 -I scripts/verify/crate4_checks.py
"""
import json
import re
import statistics
from math import comb

HERE = "evidence/crate-audit/om-intel/"
WIDTHS = [1, 2, 3, 4, 6, 8]


def widths():
    text = open(HERE + "a3-a4-widths.txt").read()
    runs = {}
    for number, plan in re.findall(r"^round (\d)\nPLAN (\{.*\})$", text, re.M):
        step = json.loads(plan)
        runs[int(step["load"].split(",")[0]), int(number)] = step["step_ns"]
    assert len(runs) == 18, len(runs)
    rate = {}
    for width in WIDTHS:
        ratios, rates = [], []
        for number in (1, 2, 3):
            steps = runs[width, number]
            assert len(steps) == 49
            late = statistics.median(steps[13:49])
            ratios.append(statistics.median(steps[5:13]) / late)
            rates.append(width * 1e9 / late)
        off = sorted(abs(r - 1) for r in ratios)[1]
        rate[width] = statistics.median(rates)
        print(f"A3 width {width}: early over late {' '.join(f'{r:.3f}' for r in ratios)}, middle one off by {off:.1%}")
    for width in WIDTHS:
        print(f"A4 width {width}: {rate[width]:.3f} tokens/s, {rate[width] / rate[4]:.2f} of width 4")


def split(times, widest=7):
    """Cheapest way to run n rows in pieces of at most `widest`, and the fixed sevens, from measured times."""
    best = [0.0]
    for rows in range(1, 17):
        best.append(min(best[rows - p] + times[p - 1] for p in range(1, min(widest, rows) + 1)))
    sevens = [n // 7 * times[6] + (times[n % 7 - 1] if n % 7 else 0) for n in range(17)]
    return [1 - b / s if s else 0 for b, s in zip(best, sevens)]


def rows():
    # The head is left out: its one-row time (2.607 ms) is contradicted by esy11-sevens-t4.txt (2.79 to 2.82 ms).
    for line in open("evidence/crate-audit/om-engine-sys/s4-wait-t4.txt"):
        found = re.match(r"ROWS (\S+) \(.+?\): ([\d. ]+) \|", line)
        if found:
            saved = split([float(x) for x in found[2].split()])
            print(f"rows {found[1].split('.', 2)[2]}: saves at 8 rows {saved[8]:.0%}, most at 1 to 16 rows {max(saved):.0%}")


def sample():
    for name in ("evidence/kaggle/mlx3-t4-run2/4bit", "evidence/cloud/port1/8bit"):
        text = open(name + "-judgement.txt").read()
        bad, total = map(int, re.search(r"^gate 2 .*, old: FAIL \((\d+) of (\d+) positions fail\)$", text, re.M).groups())
        need = next(m for m in range(1, total + 1) if 1 - comb(total - bad, m) / comb(total, m) >= 0.95)
        print(f"sample {name}: {bad} of {total} positions fail; 95% sure to meet one takes {need}")


widths()
rows()
sample()
