"""Reads the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8) against PR-LIN-3, and reads the checkpoint facts it
is run with.

Provenance: written in this repository, 2026-12-18, with scripts/bench/qmv_rows_sweep.sh and .mm; revised the same day
(packet K-E4-FIX) to PR-LIN-3 revision 2 and the first R15 (evidence/review/ke4-rows-sweep-R15.txt). The statistic is
PR-LIN-3's: per arm, shape, width and regime, t(M)/t(1) as a ratio of medians of GPU time over 30 rounds, with a paired
bootstrap 95 percent percentile interval over rounds (10,000 resamples, seed 20261218; the interval's ends are the
251st and the 9,750th of the 10,000 sorted ratios). Consumers: scripts/bench/qmv_rows_sweep.sh (summary.txt is this
output; the facts mode feeds the harness) and scripts/bench/tests/test_qmv_rows_sweep.sh.

Correctness first. The sitting dir holds the logs of PR-LIN-3's three gates (gate_test_qmv_rows.log,
gate_harness_8bit.log, gate_harness_4bit.log). When VOID.txt exists, when a gate log shows a failure, or when a parity
file shows a row of R or RU that differs from Q1's, no timing is read. An RU parity failure is RU-NOT-BITWISE; any
other failure, or an R parity failure beside an RU one, is VOID.

The verdict is mechanical, from PR-LIN-3's Pass, Kill line and Measurement fault: PASS, KILL-K9, KILL-VERIFY-ONLY,
RU-NOT-BITWISE, VOID or INCONCLUSIVE. Whether PR-LIN-3 is frozen is read from preregistrations.freeze at the repo root
alone: with no PR-LIN-3 entry the reader prints the statistics and `VERDICT: none (PR-LIN-3 is not frozen)`, and
applies no threshold. Only the cold pass is judged; the warm pass and the cold-to-warm ratios are reported.

Usage:
  qmv_rows_sweep.py facts < <`om-server intel --model <dir>` output>
      prints the harness flags the checkpoint states (prefix, hidden, vocab, tied, bits, group), or refuses
  qmv_rows_sweep.py read <out dir>
      reads the gate logs, then matrices_, parity_ and raw_samples_<bits>bit.csv for 8 and 4 bits
Exit: 0 timing read; 1 no timing read (VOID, a gate failed, PARITY-FAIL); 2 refused (input not as the sweep writes it).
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
REGIMES = ("cold", "warm")
ROUNDS = 30
RESAMPLES = 10000
SEED = 20261218
PREREG = "PR-LIN-3"
FREEZE_FILE = "preregistrations.freeze"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# PR-LIN-3's lines, cold pass only.
PASS_T8 = 1.5  # RU's upper bound for t(8)/t(1), every layer shape, both widths
PASS_T32 = {4: 4.0, 8: 2.5}  # RU's upper bound for t(32)/t(1), every layer shape
KILL_BITS, KILL_M = 4, 8  # RU's lower bound for t(8)/t(1) at 4-bit, any feed-forward shape
KILL_K9, KILL_VERIFY = 4.0, 6.4
FEED_FORWARD = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
GATE_TEST = "gate_test_qmv_rows.log"
GATE_HARNESS = "gate_harness_%dbit.log"
MATRICES_HEADER = ["bits", "shape", "out", "cols", "name", "read", "head"]
PARITY_HEADER = ["bits", "shape", "out", "cols", "name", "arm", "M", "rows_differing", "outputs_differing"]
RAW_HEADER = ["bits", "regime", "shape", "out", "cols", "name", "arm", "M", "round", "gpu_us", "wall_us", "buffers"]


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


def frozen_entry(root):
    """PR-LIN-3's line of preregistrations.freeze (the format crates/om-freeze writes: id, SHA-256, commit, date, one
    space apart), or None when the file holds no PR-LIN-3 line."""
    path = os.path.join(root, FREEZE_FILE)
    if not os.path.isfile(path):
        raise Refused("refused: no %s at %s" % (FREEZE_FILE, root))
    with open(path, newline="") as f:
        text = f.read()
    found = []
    for n, line in enumerate(text.split("\n")[:-1] if text.endswith("\n") else text.split("\n"), 1):
        parts = line.split(" ")
        if parts[0] != PREREG:
            continue
        ok = (len(parts) == 4 and re.fullmatch(r"[0-9a-f]{64}", parts[1]) is not None
              and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", parts[2]) is not None
              and re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[3]) is not None)
        if not ok:
            raise Refused("refused: %s line %d names %s but is not id, SHA-256, commit and date" % (FREEZE_FILE, n, PREREG))
        found.append(parts)
    if len(found) > 1:
        raise Refused("refused: %s holds %d lines for %s" % (FREEZE_FILE, len(found), PREREG))
    return found[0] if found else None


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def resamples():
    rng = random.Random(SEED)
    return [[rng.randrange(ROUNDS) for _ in range(ROUNDS)] for _ in range(RESAMPLES)]


def boot_medians(values, draws):
    """The median of each resample: draw d takes rounds d[0], ..., d[29] of the series."""
    return [median([values[k] for k in d]) for d in draws]


def interval(num_medians, den_medians):
    """Paired over rounds: resample i of the numerator and of the denominator took the same rounds (draw i)."""
    ratios = sorted(a / b for a, b in zip(num_medians, den_medians))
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


def read_gates(out):
    """The three gate logs. Returns (RU parity failures, R parity failures, other failures); a parity failure is
    (bits, line), another failure a line."""
    ru, r, other = [], [], []
    path = os.path.join(out, GATE_TEST)
    if not os.path.isfile(path):
        other.append("gate 1 (test_qmv_rows): no %s" % GATE_TEST)
    else:
        text = open(path).read()
        for bits in WIDTHS:
            for arm, pattern, into in (("RU", r"^RU %d-bit: (\d+) outputs differ" % bits, ru),
                                       ("R", r"^%d-bit: (\d+) outputs differ" % bits, r)):
                got = re.findall(pattern, text, re.M)
                if len(got) != 1:
                    other.append("gate 1 (test_qmv_rows): its %s %d-bit count is there %d times, not once" % (
                        arm, bits, len(got)))
                elif int(got[0]):
                    into.append((bits, "gate 1 (test_qmv_rows): %s %d-bit: %s outputs differ from one-row calls" % (
                        arm, bits, got[0])))
        for name in re.findall(r"^FAIL (\S+)", text, re.M):
            other.append("gate 1 (test_qmv_rows): FAIL %s" % name)
        if not re.search(r"^=== summary: 1 passed, 0 failed$", text, re.M):
            other.append("gate 1 (test_qmv_rows): run_tests.sh does not report 1 passed, 0 failed")
    for bits in WIDTHS:
        path = os.path.join(out, GATE_HARNESS % bits)
        if not os.path.isfile(path):
            other.append("gates 2 and 3 at %d bit: no %s" % (bits, GATE_HARNESS % bits))
            continue
        text = open(path).read()
        fails = re.findall(r"^PARITY-FAIL bits=%d shape=(\S+) M=(\d+) arm=(R|RU) rows=(\d+) outputs=(\d+)$" % bits,
                           text, re.M)
        for shape, m, arm, rd, od in fails:
            (ru if arm == "RU" else r).append((bits, "gate 2 at %d bit: %s %s M=%s: %s rows, %s outputs differ from Q1" % (
                bits, arm, shape, m, rd, od)))
        if not fails:
            for want in ("FAULTS bits=%d refused=6 of 6" % bits, "GATES-ONLY bits=%d done" % bits):
                if not re.search("^%s$" % re.escape(want), text, re.M):
                    other.append("gates 2 and 3 at %d bit: %s does not say '%s'" % (bits, GATE_HARNESS % bits, want))
    return ru, r, other


def no_timing(entry, ru, r, other, void):
    """Prints why no timing is read and the verdict; returns exit 1."""
    for line in void:
        print(line)
    for line in other:
        print("GATE-FAIL " + line)
    for _, line in r + ru:
        print("PARITY-FAIL " + line)
    print("No timing is read (PR-LIN-3, Correctness first).")
    if entry is None:
        print("VERDICT: none (PR-LIN-3 is not frozen)")
    elif ru and not r:
        print("VERDICT: RU-NOT-BITWISE (RU's rows differ from one-row calls on the M1 at %s: H-LIN-3 fails there)" % (
            " and ".join("%d-bit" % b for b in WIDTHS if any(rb == b for rb, _ in ru))))
    else:
        if ru:
            print("RU's parity failures are not read as RU-NOT-BITWISE: R fails too, so the reference is in question")
        print("VERDICT: VOID")
    return 1


def read(out):
    entry = frozen_entry(ROOT)
    print("%s: %s" % (PREREG, "frozen at %s (%s), block SHA-256 %s" % (entry[2], entry[3], entry[1]) if entry
                      else "not frozen (no line in %s)" % FREEZE_FILE))
    void = []
    if os.path.exists(os.path.join(out, "VOID.txt")):
        void = [l for l in open(os.path.join(out, "VOID.txt")).read().splitlines() if l.strip()] or ["VOID.txt (empty)"]
    ru, r, other = read_gates(out)
    print("Gates (before timing): test_qmv_rows; the harness's parity and planted faults at 8 and 4 bit: %s" % (
        "all passed" if not (ru or r or other) else "%d failures" % (len(ru) + len(r) + len(other))))
    if void or ru or r or other:
        return no_timing(entry, ru, r, other, void)

    shapes = {}  # bits -> {shape: (read name, head)}
    names = defaultdict(set)  # (bits, shape) -> every matrix name
    for bits in WIDTHS:
        for row in rows_of(os.path.join(out, "matrices_%dbit.csv" % bits), MATRICES_HEADER):
            if int(row["bits"]) != bits:
                raise Refused("refused: matrices_%dbit.csv holds a %s-bit row" % (bits, row["bits"]))
            if row["name"] in names[bits, row["shape"]]:
                raise Refused("refused: matrices_%dbit.csv names %s twice" % (bits, row["name"]))
            names[bits, row["shape"]].add(row["name"])
            if row["read"] == "1":
                if row["shape"] in shapes.get(bits, {}):
                    raise Refused("refused: matrices_%dbit.csv reads %s through two matrices" % (bits, row["shape"]))
                shapes.setdefault(bits, {})[row["shape"]] = (row["name"], row["head"] == "1")
        if bits not in shapes or any(s not in shapes[bits] for (b, s) in names if b == bits):
            raise Refused("refused: matrices_%dbit.csv has a shape no matrix is read through" % bits)
        if sum(h for _, h in shapes[bits].values()) != 1:
            raise Refused("refused: matrices_%dbit.csv marks %d head shapes, not one" % (
                bits, sum(h for _, h in shapes[bits].values())))

    parity = {}  # (bits, shape, arm, M) -> (rows differing, outputs differing)
    for bits in WIDTHS:
        for row in rows_of(os.path.join(out, "parity_%dbit.csv" % bits), PARITY_HEADER):
            if int(row["bits"]) != bits:
                raise Refused("refused: parity_%dbit.csv holds a %s-bit row" % (bits, row["bits"]))
            if row["shape"] not in shapes[bits] or row["name"] != shapes[bits][row["shape"]][0]:
                raise Refused("refused: parity_%dbit.csv holds %s %s, not a case of matrices_%dbit.csv" % (
                    bits, row["shape"], row["name"], bits))
            key = (bits, row["shape"], row["arm"], int(row["M"]))
            if key in parity:
                raise Refused("refused: parity row %s twice" % (key,))
            parity[key] = (int(row["rows_differing"]), int(row["outputs_differing"]))
    for bits in WIDTHS:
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
    print("Correctness in the timed runs (the gate repeated): every row of R and RU against Q1's row computed alone")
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
        lines = [(b, a, "parity_%dbit.csv: %s %s M=%d: %d rows, %d outputs differ from Q1" % (
            b, a, s, m, parity[b, s, a, m][0], parity[b, s, a, m][1])) for b, s, a, m in failed]
        return no_timing(entry, [(b, l) for b, a, l in lines if a == "RU"], [(b, l) for b, a, l in lines if a == "R"],
                         [], [])

    timing = defaultdict(dict)  # (bits, regime, shape, arm, M) -> {round: gpu_us}
    for bits in WIDTHS:
        for row in rows_of(os.path.join(out, "raw_samples_%dbit.csv" % bits), RAW_HEADER):
            key = (int(row["bits"]), row["regime"], row["shape"], row["arm"], int(row["M"]))
            if (key[0] != bits or key[1] not in REGIMES or key[2] not in shapes[bits] or key[3] not in ARMS
                    or key[4] not in want_cells(key[3]) or row["name"] != shapes[bits][key[2]][0]):
                raise Refused("refused: raw_samples_%dbit.csv holds a cell the sweep does not time: %s" % (bits, key))
            k = int(row["round"])
            if k in timing[key]:
                raise Refused("refused: %s round %d twice" % (key, k))
            gpu = float(row["gpu_us"])
            if not gpu > 0 or int(row["buffers"]) < 1:
                raise Refused("refused: %s round %d has no GPU time" % (key, k))
            timing[key][k] = gpu
    for bits in WIDTHS:
        for regime in REGIMES:
            for shape in shapes[bits]:
                for arm in ARMS:
                    for m in want_cells(arm):
                        if sorted(timing.get((bits, regime, shape, arm, m), {})) != list(range(ROUNDS)):
                            raise Refused("refused: %d-bit %s %s %s M=%d does not have rounds 0..%d" % (
                                bits, regime, shape, arm, m, ROUNDS - 1))

    def kind(bits, shape):
        if shapes[bits][shape][1]:
            return "head: reported, not judged"
        ff = sorted(f for f in FEED_FORWARD if any(n == f or n.endswith("." + f) for n in names[bits, shape]))
        return "layer shape" + ("; feed-forward (%s)" % ", ".join(ff) if ff else "")

    draws = resamples()
    cells = {}  # (bits, regime, shape, arm, M) -> (point, lo, hi)
    for one in sorted(k for k in timing if k[4] == 1):
        den = boot_medians(timing[one], draws)
        for m in want_cells(one[3])[1:]:
            key = one[:4] + (m,)
            lo, hi = interval(boot_medians(timing[key], draws), den)
            cells[key] = (median(timing[key].values()) / median(timing[one].values()), lo, hi)

    print()
    print("Timing: GPU time a call, median of %d rounds, microseconds; t(M)/t(1) is the ratio of medians of the same "
          "arm and shape," % ROUNDS)
    print("with a paired bootstrap 95%% interval over rounds (%d resamples, seed %d, percentile). Cold: a flush read "
          "before every call (judged). Warm: none (reported only)." % (RESAMPLES, SEED))
    for regime in REGIMES:
        for bits in WIDTHS:
            for shape, (name, _) in shapes[bits].items():
                print()
                print("%s %d-bit %s (read through %s; %s)" % (regime, bits, shape, name, kind(bits, shape)))
                print("  %-3s %10s" % ("arm", "t(1) us") + "".join("%26s" % ("t(%d)/t(1)" % m) for m in ROWS[1:]))
                for arm in ARMS:
                    row = []
                    for m in ROWS[1:]:
                        if m > CAPS[arm]:
                            row.append("%26s" % "above the cap")
                        else:
                            row.append("%26s" % ("%.3f [%.3f, %.3f]" % cells[bits, regime, shape, arm, m]))
                    print("  %-3s %10.1f" % (arm, median(timing[bits, regime, shape, arm, 1].values())) + "".join(row))
    print()
    print("Cold over warm, median GPU time a call (reported, not judged):")
    for bits in WIDTHS:
        for shape in shapes[bits]:
            print("  %d-bit %s" % (bits, shape))
            for arm in ARMS:
                print("    %-3s " % arm + "  ".join("M=%d %.3f" % (m, median(timing[bits, "cold", shape, arm, m].values())
                                                               / median(timing[bits, "warm", shape, arm, m].values()))
                                                 for m in want_cells(arm)))
    print()
    print("Every cell, full precision (bits regime shape arm M point lo hi):")
    for key in sorted(cells):
        print("CELL %d %s %s %s %d %.9f %.9f %.9f" % (key + cells[key]))

    if entry is None:
        print()
        print("VERDICT: none (PR-LIN-3 is not frozen)")
        return 0
    return judge(shapes, names, cells, kind)


def judge(shapes, names, cells, kind):
    """PR-LIN-3's Pass, Kill line and Measurement fault, on the cold pass. The gates have passed to get here."""
    print()
    faults = sorted(k for k, v in cells.items() if v[2] < 1)
    for k in faults:
        print("FAULT %d-bit %s %s %s M=%d: upper bound %.3f is below 1 (Measurement fault)" % (
            k[0], k[1], k[2], k[3], k[4], cells[k][2]))
    layer = {b: [s for s in shapes[b] if not shapes[b][s][1]] for b in WIDTHS}
    ff = [s for s in layer[KILL_BITS] if "feed-forward" in kind(KILL_BITS, s)]
    if not ff:
        raise Refused("refused: no %d-bit shape holds %s, so the Kill line cannot be read" % (
            KILL_BITS, ", ".join(FEED_FORWARD)))

    kill_lo = []
    for s in ff:
        key = (KILL_BITS, "cold", s, "RU", KILL_M)
        lo = cells[key][1]
        if key in faults:
            print("Kill: %d-bit %s RU t(%d)/t(1) is a fault and is not read" % (KILL_BITS, s, KILL_M))
            continue
        print("Kill: %d-bit %s RU t(%d)/t(1) lower bound %.3f" % (KILL_BITS, s, KILL_M, lo))
        kill_lo.append(lo)

    blocked = []
    for b in WIDTHS:
        for s in layer[b]:
            for m, limit in ((8, PASS_T8), (32, PASS_T32[b])):
                key = (b, "cold", s, "RU", m)
                if key in faults:
                    blocked.append("%d-bit %s RU t(%d)/t(1) is a fault: Pass is unavailable at %d bit" % (b, s, m, b))
                elif cells[key][2] > limit:
                    blocked.append("%d-bit %s RU t(%d)/t(1) upper bound %.3f is above %.1f" % (b, s, m, cells[key][2], limit))
    for line in blocked:
        print("Pass: " + line)

    if any(lo > KILL_VERIFY for lo in kill_lo):
        print("VERDICT: KILL-VERIFY-ONLY (RU's lower bound for t(8)/t(1) at 4-bit is above %.1f on a feed-forward "
              "shape: rows stay for exact verify only)" % KILL_VERIFY)
    elif any(lo > KILL_K9 for lo in kill_lo):
        print("VERDICT: KILL-K9 (RU's lower bound for t(8)/t(1) at 4-bit is above %.1f on a feed-forward shape: the "
              "row path moves to K-9's integer form)" % KILL_K9)
    elif not blocked:
        print("VERDICT: PASS (H-LIN-3 holds: every gate passed, and on every layer shape RU's upper bounds are within "
              "t(8)/t(1) <= %.1f and t(32)/t(1) <= %.1f at 4-bit, %.1f at 8-bit)" % (PASS_T8, PASS_T32[4], PASS_T32[8]))
    else:
        print("VERDICT: INCONCLUSIVE (neither Pass nor the Kill line holds)")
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
