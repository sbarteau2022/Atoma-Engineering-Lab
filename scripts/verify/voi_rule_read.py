#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-23, by the author of PR-REG-VOI-1 (ONE_MIND.md section 6,
# packet J-12) before any run of its workload. The session that freezes the block may replace this reading; if
# it does, it says so in the block. Reads the output of scripts/bench/voi_rule.sh and decides the block's lines.
# Usage: python3 -I -B scripts/verify/voi_rule_read.py <runner output file>
# Exit 0 with the verdict lines on stdout; exit 2 and a refusal naming the line on any output it cannot read.
#
# Rules:
#   - the six "workload" lines must carry the digests below (the workload of the block), else refused.
#   - a comparison "X vs Y" prints the relative change of steps per token and its 95 % interval, in percent with
#     two decimals. WIN when the interval's upper end is below 0.00, LOSS when its lower end is above 0.00, else
#     PARITY (an interval that touches zero is parity).
#   - a cell is POOR when every fixed length from 1 up prints above 1.0000 steps per token on TEST, GOOD when
#     some fixed length from 1 up prints below 1.0000, else NEUTRAL.
#   - K6: some cell's replay of W, H0, Wv, V0, V or Hv is false: VOID, no other line is read.
#   - K1: "V vs W" is a LOSS in some POOR cell, or a WIN in fewer than three quarters of the POOR cells
#         (rounded up).
#   - K2: in some GOOD cell "V vs W" is a LOSS and its point change is above +1.00 %.
#   - K3: "V vs Wv" is a WIN in no cell, or in some cell a LOSS with its point change above +1.00 %.
#   - K4: in some cell "V vs C" is a LOSS and its point change is above +1.00 %.
#   - K5: "V vs V0" is a LOSS in more cells than it is a WIN.
#   - PASS: no line fired and at least one POOR and one GOOD cell were scored. INCONCLUSIVE: no line fired and
#     the POOR or the GOOD class is empty. Otherwise FAIL.
#   - A refused cell is published as refused and takes part in no line. A run with no scored cell is refused.
import math
import re
import sys

WORKLOAD = {
    "pin": "c8267477bedd",
    "code_home": "d4dfb878c5973ac59faa51bb4cfe48f97f56bc507c639a938d1eb569269c2544",
    "code_held": "2bf25d2168786970e92ad2d610b848bff48089828ed338c69bc2ff950cf4329d",
    "prose_home": "6a279a1c19db7b0a7ac8ff4bd7f2682959d9ffd9afde8ecd5e2149a30e4dcf38",
    "prose_held": "2ff4c7314fd10233e5ad949345f2b75e8e714b591b467da770e857f894a072bb",
    "jsonl_home": "c3f43c2c35032c91c7561bcfca8a75a5d7fb53fed39815cbe10bd1de5462c372",
    "jsonl_held": "31e122f5497507bae7a6de369845e9fafb6837867c21db23585fb690a8040ac3",
}
PIN = re.compile(r"^workload pin (\S+)$")
LIST = re.compile(r"^workload (\w+) streams (\d+) bytes (\d+) sha256 ([0-9a-f]{64})$")
CELL = re.compile(r"^(\S+) reply=(\d+) fit=(\d+) test=(\d+) test_tokens=(\d+)$")
REFUSED = re.compile(r"^(\S+) reply=(\d+): REFUSED, (\d+) replies cannot be split$")
NEEDED = ("V vs Wv", "V vs W", "V vs H0", "V vs C", "V vs V0", "Wv vs W", "Hv vs V0")
CHANGE = re.compile(
    r"^  J12 (%s)\s+([+-]\d+\.\d\d)%% \[([+-]\d+\.\d\d)%%, ([+-]\d+\.\d\d)%%\]$" % "|".join(NEEDED))
REPLAY = re.compile(
    r"^  J12 replay W (true|false) H0 (true|false) Wv (true|false) V0 (true|false) V (true|false) Hv (true|false)$")
FIXED = re.compile(r"^  fixed lengths \(not arms\): (.*)$")
FIXED_ITEM = re.compile(r"^L=(\d+): (\d+\.\d{4})$")


class Refused(Exception):
    pass


def classify(point, lo, hi):
    if not lo <= point <= hi:
        raise Refused("the point %+.2f lies outside its interval [%+.2f, %+.2f]" % (point, lo, hi))
    if hi < 0.0:
        return "WIN"
    if lo > 0.0:
        return "LOSS"
    return "PARITY"


def lane_class(fixed):
    drafted = [v for length, v in fixed.items() if length >= 1]
    if not drafted or 0 not in fixed:
        raise Refused("the fixed lengths lack no draft or every drafted length")
    best = min(drafted)
    if best > 1.0:
        return "POOR"
    if best < 1.0:
        return "GOOD"
    return "NEUTRAL"


def parse(text):
    seen, cells, refused, cur = {}, [], [], None
    for n, line in enumerate(text.splitlines(), 1):
        m = PIN.match(line)
        if m:
            seen["pin"] = m[1]
            continue
        m = LIST.match(line)
        if m:
            if m[1] in seen:
                raise Refused("line %d: workload %s printed twice" % (n, m[1]))
            seen[m[1]] = m[4]
            continue
        m = CELL.match(line)
        if m:
            cur = {"name": "%s reply=%s" % (m[1], m[2]), "changes": {}, "replay": None, "fixed": None, "line": n}
            cells.append(cur)
            continue
        m = REFUSED.match(line)
        if m:
            refused.append("%s reply=%s" % (m[1], m[2]))
            cur = None
            continue
        m = CHANGE.match(line)
        if m:
            if cur is None:
                raise Refused("line %d: a comparison outside a cell" % n)
            if m[1] in cur["changes"]:
                raise Refused("line %d: %s printed twice in cell %s" % (n, m[1], cur["name"]))
            cur["changes"][m[1]] = (float(m[2]), float(m[3]), float(m[4]))
            continue
        m = REPLAY.match(line)
        if m:
            if cur is None:
                raise Refused("line %d: a replay line outside a cell" % n)
            cur["replay"] = all(v == "true" for v in m.groups())
            continue
        m = FIXED.match(line)
        if m:
            if cur is None:
                raise Refused("line %d: fixed lengths outside a cell" % n)
            fixed = {}
            for item in m[1].split("  "):
                f = FIXED_ITEM.match(item)
                if not f:
                    raise Refused("line %d: cannot read the fixed length %r" % (n, item))
                fixed[int(f[1])] = float(f[2])
            cur["fixed"] = fixed
    if seen != WORKLOAD:
        bad = sorted(k for k in set(seen) | set(WORKLOAD) if seen.get(k) != WORKLOAD.get(k))
        raise Refused("the workload is not the block's (%s)" % ", ".join(bad))
    for c in cells:
        missing = [k for k in NEEDED if k not in c["changes"]]
        if c["replay"] is None:
            missing.append("its replay line")
        if c["fixed"] is None:
            missing.append("its fixed lengths")
        if missing:
            raise Refused("cell %s (line %d) lacks %s" % (c["name"], c["line"], ", ".join(missing)))
    if not cells:
        raise Refused("no scored cell in the output")
    return cells, refused


def read(text):
    cells, refused = parse(text)
    out = ["REFUSED cell %s" % r for r in refused]
    if not all(c["replay"] for c in cells):
        bad = [c["name"] for c in cells if not c["replay"]]
        return out + ["K6 FIRED: a log does not replay (%s)" % ", ".join(bad), "PR-REG-VOI-1 VOID"]
    cls, lane = {}, {}
    for c in cells:
        lane[c["name"]] = lane_class(c["fixed"])
        out.append("cell %s is %s" % (c["name"], lane[c["name"]]))
        for k in NEEDED:
            v = c["changes"][k]
            cls[(c["name"], k)] = classify(*v)
            out.append("cell %s %s %s (%+.2f%% [%+.2f%%, %+.2f%%])" % (c["name"], k, cls[(c["name"], k)], *v))
    names = [c["name"] for c in cells]
    point = {(c["name"], k): c["changes"][k][0] for c in cells for k in NEEDED}
    poor = [n for n in names if lane[n] == "POOR"]
    good = [n for n in names if lane[n] == "GOOD"]

    def over(cell_names, key):
        return [n for n in cell_names if cls[(n, key)] == "LOSS" and point[(n, key)] > 1.0]

    k1_loss = [n for n in poor if cls[(n, "V vs W")] == "LOSS"]
    k1_wins = sum(1 for n in poor if cls[(n, "V vs W")] == "WIN")
    k1_need = math.ceil(3 * len(poor) / 4)
    k1 = bool(poor) and (bool(k1_loss) or k1_wins < k1_need)
    k2 = over(good, "V vs W")
    k3_none = not any(cls[(n, "V vs Wv")] == "WIN" for n in names)
    k3_loss = over(names, "V vs Wv")
    k4 = over(names, "V vs C")
    wins = sum(1 for n in names if cls[(n, "V vs V0")] == "WIN")
    losses = sum(1 for n in names if cls[(n, "V vs V0")] == "LOSS")
    k5 = losses > wins
    out.append("K1 %s (POOR cells %d, wins %d of %d needed, losses %d)" % (
        "FIRED" if k1 else "not fired", len(poor), k1_wins, k1_need, len(k1_loss)))
    out.append("K2 %s" % ("FIRED (%s)" % ", ".join(k2) if k2 else "not fired"))
    out.append("K3 %s" % ("FIRED (no win)" if k3_none else "FIRED (%s)" % ", ".join(k3_loss) if k3_loss else "not fired"))
    out.append("K4 %s" % ("FIRED (%s)" % ", ".join(k4) if k4 else "not fired"))
    out.append("K5 %s (V vs V0: wins %d, losses %d)" % ("FIRED" if k5 else "not fired", wins, losses))
    out.append("K6 not fired")
    if k1 or k2 or k3_none or k3_loss or k4 or k5:
        out.append("PR-REG-VOI-1 FAIL")
    elif not poor or not good:
        out.append("PR-REG-VOI-1 INCONCLUSIVE (POOR cells %d, GOOD cells %d)" % (len(poor), len(good)))
    else:
        out.append("PR-REG-VOI-1 PASS")
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: voi_rule_read.py <runner output file>", file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as f:
            lines = read(f.read())
    except (Refused, OSError, UnicodeDecodeError) as e:
        print("voi_rule_read: refused: %s" % e, file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
