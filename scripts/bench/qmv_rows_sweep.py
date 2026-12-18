"""Reads the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8), and reads the checkpoint facts it is run with.

Provenance: written in this repository, 2026-12-18, with scripts/bench/qmv_rows_sweep.sh and .mm. The statistic is the
one the card names: per arm and shape, t(M)/t(1) as a ratio of medians of GPU time over 30 rounds, with a paired
bootstrap 95 percent interval over rounds (10,000 resamples, seed 20261218, percentile). Consumers:
scripts/bench/qmv_rows_sweep.sh (summary.txt is this output; the facts mode feeds the harness) and
scripts/bench/tests/test_qmv_rows_sweep.sh.

It judges nothing on time. K-LIN-3's hypothesis, bound and kill line (item 5) are a draft: a card freezes nothing, and
no preregistration in section 6 freezes them for this sweep. The reader prints the statistics and says that a
verdict needs the frozen bound. Correctness is judged, because the card states it as a gate: one row of R or RU that
differs from Q1's is PARITY-FAIL, and then no timing is read. Whether X equals Q1 is printed, never judged.

Usage:
  qmv_rows_sweep.py facts < <`om-server intel --model <dir>` output>
      prints the harness flags the checkpoint states (prefix, hidden, vocab, tied, bits, group), or refuses
  qmv_rows_sweep.py read <out dir>
      reads parity_<bits>bit.csv and raw_samples_<bits>bit.csv for 4 and 8 bits
Exit: 0 read, 1 PARITY-FAIL, 2 refused (input not as the sweep writes it).
"""
import csv
import os
import random
import re
import sys
from collections import defaultdict

ROWS = (1, 2, 4, 8, 16, 32)
ARMS = ("Q1", "R", "RU", "X")
CAPS = {"Q1": 32, "R": 8, "RU": 32, "X": 32}
JUDGED = ("R", "RU")
WIDTHS = (8, 4)
ROUNDS = 30
RESAMPLES = 10000
SEED = 20261218
NO_VERDICT = (
    "VERDICT: none. K-LIN-3 item 5 (H-LIN-3, its bound and kill line) is a draft, and no preregistration in "
    "section 6 freezes a bound, pass or kill line for this sweep. Freeze one, then read this sitting against it."
)


class Refused(Exception):
    pass


def facts(text):
    """The harness flags, from the report of `om-server intel --model <dir>`."""
    def one(pattern, what):
        found = re.findall(pattern, text, re.M)
        if len(found) != 1:
            raise Refused("refused: the facts state %s %d times, not once" % (what, len(found)))
        return found[0]

    hidden, vocab = one(r"^  layers=\d+ hidden_size=(\d+) vocab_size=(\d+) ", "hidden_size and vocab_size")
    tied = one(r"^  tied_embeddings=(\S+)$", "tied_embeddings")
    if tied not in ("true", "false"):
        raise Refused("refused: tied_embeddings=%s is neither true nor false" % tied)
    fmt_bits, fmt_group = one(r"^  weight_format=Affine \{ bits: (\d+), group_size: (\d+), scale: Bf16, bias: Bf16 \}$",
                              "an affine bf16 weight_format")
    prefix, bits, group, rules, shards = one(
        r'^  prefix="([^"]*)" quant_bits=(\d+) quant_group_size=(\d+) quant_rules=(\d+) shards=(\d+)$',
        "the weights descriptor")
    if "\n  the header's rules hold for this model\n" not in text + "\n":
        raise Refused("refused: the facts do not say the header's rules hold for this model")
    if (bits, group) != (fmt_bits, fmt_group):
        raise Refused("refused: weight_format says %s-bit group %s, the descriptor %s-bit group %s" % (
            fmt_bits, fmt_group, bits, group))
    if rules != "0":
        raise Refused("refused: quant_rules=%s; the sweep reads one width a checkpoint" % rules)
    if shards != "1":
        raise Refused("refused: shards=%s; the harness reads one model.safetensors" % shards)
    if not prefix or any(c.isspace() for c in prefix):
        raise Refused("refused: the text prefix %r is empty or holds a space" % prefix)
    return "--prefix %s --hidden %s --vocab %s --tied %s --bits %s --group %s" % (prefix, hidden, vocab, tied, bits, group)


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def resamples():
    rng = random.Random(SEED)
    return [[rng.randrange(ROUNDS) for _ in range(ROUNDS)] for _ in range(RESAMPLES)]


def interval(num, den, draws):
    """Paired over rounds: round k of the numerator goes with round k of the denominator."""
    ratios = sorted(median([num[k] for k in d]) / median([den[k] for k in d]) for d in draws)
    return ratios[int(0.025 * RESAMPLES)], ratios[int(0.975 * RESAMPLES) - 1]


def rows_of(path, header):
    if not os.path.isfile(path):
        raise Refused("refused: no %s" % path)
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != header:
            raise Refused("refused: %s has columns %s, not %s" % (path, r.fieldnames, header))
        return list(r)


def want_cells(arm):
    return [m for m in ROWS if m <= CAPS[arm]]


def read(out):
    shapes = {}  # bits -> {shape: name}
    parity = {}  # (bits, shape, arm, M) -> (rows differing, outputs differing)
    timing = defaultdict(dict)  # (bits, shape, arm, M) -> {round: gpu_us}
    for bits in WIDTHS:
        for r in rows_of(os.path.join(out, "parity_%dbit.csv" % bits),
                         ["bits", "shape", "out", "cols", "name", "arm", "M", "rows_differing", "outputs_differing"]):
            if int(r["bits"]) != bits:
                raise Refused("refused: parity_%dbit.csv holds a %s-bit row" % (bits, r["bits"]))
            key = (bits, r["shape"], r["arm"], int(r["M"]))
            if key in parity:
                raise Refused("refused: parity row %s twice" % (key,))
            parity[key] = (int(r["rows_differing"]), int(r["outputs_differing"]))
            shapes.setdefault(bits, {})[r["shape"]] = r["name"]
    for bits in WIDTHS:
        if bits not in shapes:
            raise Refused("refused: no %d-bit parity rows" % bits)
        for shape in shapes[bits]:
            for arm in ("R", "RU", "X"):
                for m in ROWS:
                    has = (bits, shape, arm, m) in parity
                    if has != (m <= CAPS[arm]):
                        raise Refused("refused: parity of %d-bit %s %s M=%d is %s" % (
                            bits, shape, arm, m, "beyond the arm's cap" if has else "missing"))
    if len(parity) != sum(len(s) for s in shapes.values()) * sum(len(want_cells(a)) for a in ("R", "RU", "X")):
        raise Refused("refused: parity holds an arm other than R, RU and X")

    failed = sorted(k for k, v in parity.items() if k[2] in JUDGED and v[0])
    print("Correctness (before timing): every row of R and RU against Q1's row computed alone, byte for byte")
    for bits in WIDTHS:
        for arm in JUDGED:
            bad = [k for k in failed if k[0] == bits and k[2] == arm]
            cells = len(shapes[bits]) * len(want_cells(arm))
            print("  %d-bit %-2s  %d of %d cells equal" % (bits, arm, cells - len(bad), cells))
    print("X against Q1 (recorded, not judged):")
    for bits in WIDTHS:
        for shape in shapes[bits]:
            marks = []
            for m in ROWS:
                rd, od = parity[bits, shape, "X", m]
                marks.append("M=%d %s" % (m, "equal" if not rd else "%d rows, %d outputs differ" % (rd, od)))
            print("  %d-bit %-12s %s" % (bits, shape, "; ".join(marks)))
    if failed:
        for bits, shape, arm, m in failed:
            rd, od = parity[bits, shape, arm, m]
            print("PARITY-FAIL %d-bit %s %s M=%d: %d rows, %d outputs differ from Q1" % (bits, shape, arm, m, rd, od))
        print("PARITY-FAIL: no timing result")
        return 1

    for bits in WIDTHS:
        for r in rows_of(os.path.join(out, "raw_samples_%dbit.csv" % bits),
                         ["bits", "shape", "out", "cols", "name", "arm", "M", "round", "gpu_us", "wall_us", "buffers"]):
            key = (int(r["bits"]), r["shape"], r["arm"], int(r["M"]))
            if key[0] != bits or key[1] not in shapes[bits] or key[2] not in ARMS or key[3] not in want_cells(key[2]):
                raise Refused("refused: raw_samples_%dbit.csv holds a cell the sweep does not time: %s" % (bits, key))
            k = int(r["round"])
            if k in timing[key]:
                raise Refused("refused: %s round %d twice" % (key, k))
            gpu = float(r["gpu_us"])
            if not gpu > 0 or int(r["buffers"]) < 1:
                raise Refused("refused: %s round %d has no GPU time" % (key, k))
            timing[key][k] = gpu
    for bits in WIDTHS:
        for shape in shapes[bits]:
            for arm in ARMS:
                for m in want_cells(arm):
                    if sorted(timing.get((bits, shape, arm, m), {})) != list(range(ROUNDS)):
                        raise Refused("refused: %d-bit %s %s M=%d does not have rounds 0..%d" % (
                            bits, shape, arm, m, ROUNDS - 1))

    draws = resamples()
    print()
    print("Timing: GPU time a call, median of %d rounds, microseconds; t(M)/t(1) is the ratio of medians of the same "
          "arm and shape," % ROUNDS)
    print("with a paired bootstrap 95%% interval over rounds (%d resamples, seed %d, percentile)." % (RESAMPLES, SEED))
    for bits in WIDTHS:
        for shape, name in shapes[bits].items():
            print()
            print("%d-bit %s (read through %s)" % (bits, shape, name))
            print("  %-3s %10s" % ("arm", "t(1) us") + "".join("%26s" % ("t(%d)/t(1)" % m) for m in ROWS[1:]))
            for arm in ARMS:
                one = timing[bits, shape, arm, 1]
                cells = []
                for m in ROWS[1:]:
                    if m > CAPS[arm]:
                        cells.append("%26s" % "above the cap")
                        continue
                    t = timing[bits, shape, arm, m]
                    lo, hi = interval(t, one, draws)
                    cells.append("%26s" % ("%.3f [%.3f, %.3f]" % (median(t.values()) / median(one.values()), lo, hi)))
                print("  %-3s %10.1f" % (arm, median(one.values())) + "".join(cells))
    print()
    print(NO_VERDICT)
    return 0


def main(argv):
    try:
        if len(argv) == 2 and argv[1] == "facts":
            print(facts(sys.stdin.read()))
            return 0
        if len(argv) == 3 and argv[1] == "read":
            return read(argv[2])
        print("usage: qmv_rows_sweep.py facts < <intel output> | qmv_rows_sweep.py read <out dir>", file=sys.stderr)
        return 2
    except Refused as e:
        print(e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
