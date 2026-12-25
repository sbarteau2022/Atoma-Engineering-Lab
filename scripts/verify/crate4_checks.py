"""The arithmetic behind evidence/crate-audit/om-intel/RESULTS.txt: A1 to A4 and the calculations of PREREG.txt.

Provenance: written in this repository for the crate audit (ONE_MIND 3.3.2).
Run from the repository root: python3 -I scripts/verify/crate4_checks.py
"""
import json
import re
import statistics
from math import comb

HERE = "evidence/crate-audit/om-intel/"
WIDTHS = [1, 2, 3, 4, 6, 8]


MIB = 1 << 20


def memory():
    text = open(HERE + "a1-a2-memory.txt").read()
    language, whole = 799_885_504, 1_001_071_296  # tensor bytes of the checkpoint: without and with its vision tower
    needs, besides = [], {}
    for line in re.findall(r"^PLAN (\{.*\})$", text, re.M):
        run = json.loads(line)
        opened, end = ({k: int(v) for k, v in re.findall(r"(\w+): (\d+)", run[at])} for at in ("opened", "end"))
        pages, snapshots = run["pages"] * run["page_bytes"], run["snapshots"] * run["snapshot_bytes"]
        weights = opened["active_bytes"] - pages - snapshots
        assert abs(weights - language) < 4096, weights
        need = end["peak_active_bytes"] + end["cache_bytes"] - opened["active_bytes"]
        streams = int(run["load"].split(",")[0])
        beside = need - 3 * streams * run["snapshot_bytes"]  # the plan counts them itself (states_outside_pool)
        besides[run["load"]] = beside
        if run["load"] not in ("4,512,64", "1,8000,64"):
            continue
        needs.append(need)
        held = run["rss_high"] - run["rss_before"]
        today = whole + 2 * pages + snapshots + need  # what is planned today: the vision tower, and K/V as float32
        true = weights + pages + snapshots + need
        print(f"A1 load {run['load']}: need {need} bytes ({need / MIB:.0f} MiB), {beside / MIB:.0f} MiB of it not counted elsewhere")
        print(f"A2 load {run['load']}: held {held}; plan as sized today {today / held - 1:+.1%}, with true sizes {true / held - 1:+.1%}")
    assert len(needs) == 2
    # AIN-8: a line through three loads, asked about two others.
    token = (besides["1,8000,64"] - besides["1,64,8"]) / (8064 - 72)
    each = (besides["4,512,64"] - besides["1,64,8"] - token * (4 * 576 - 72)) / 3
    fixed = besides["1,64,8"] - each - 72 * token
    print(f"AIN-8 line: {fixed / 1e6:.1f} MB + {each / 1e6:.1f} MB a sequence + {token:.0f} bytes a token")
    for load, streams, tokens in (("2,1024,2", 2, 2 * 1026), ("8,512,2", 8, 8 * 514)):
        said = fixed + streams * each + tokens * token
        print(f"AIN-8 load {load}: {besides[load]} bytes, the line says {said:.0f}: off by {besides[load] / said - 1:+.1%}")
    for name, weights, page, reserve in (
        ("today", whole, 2, 1 << 30), ("pages right", whole, 1, 1 << 30), ("and weights right", language, 1, 1 << 30),
        ("and the measured need", language, 1, max(needs))):
        each = 128 * 786_432 * page + 5 * 20_201_472
        print(f"M1 working set, sequences of 8192 tokens, {name}: {(5_726_633_984 - weights - reserve) // each}")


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


memory()
widths()
rows()
sample()
