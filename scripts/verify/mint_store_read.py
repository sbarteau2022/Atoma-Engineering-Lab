#!/usr/bin/env python3
# Provenance: written in this repository, 2026-12-24, by the author of PR-REG-MINT-1 (ONE_MIND.md section 6,
# packet J-13) before any run of its workload. The session that freezes the block may replace this reading; if
# it does, it says so in the block. Reads the output of scripts/bench/mint_store.sh and decides the block's lines.
# Usage: python3 -I -B scripts/verify/mint_store_read.py <runner output file>
# Exit 0 with the verdict lines on stdout; exit 2 and a refusal naming the line on any output it cannot read.
#
# Rules:
#   - the six "workload" lines must carry the digests below (the workload of the block), else refused.
#   - a comparison "<part> X vs Y" (part: pass1, late, pass2) prints the relative change of steps per token and
#     its 95 % interval, in percent with two decimals. WIN when the interval's upper end is below 0.00, LOSS when
#     its lower end is above 0.00, else PARITY (an interval that touches zero is parity).
#   - a cell is POOR when every fixed length from 1 up prints above 1.0000 steps per token on TEST, GOOD when
#     some fixed length from 1 up prints below 1.0000, else NEUTRAL.
#   - M5: some cell's replay of W0, V0, WA, VA or VM is false: VOID, no other line is read.
#   - M1 (reuse): in some POOR cell "pass2 VA vs V0" or "pass2 WA vs W0" is not a WIN or its point change is
#         above -20.00 %; or in some other cell one of the two is a LOSS.
#   - M2 (no harm on new text): in some cell "pass1 VA vs V0" is a LOSS and its point change is above +1.00 %.
#   - M3 (accumulation on new text): "late VA vs V0" is a WIN in no cell.
#   - M4 (the same failure again): in some POOR cell where arm VA failed at least 100 times on pass 1, more
#         than a quarter as many of its pass-2 failures are at a position and with a wrong token of an earlier
#         failure (4 * exact > pass1).
#   - PASS: no line fired and at least one POOR cell was scored. INCONCLUSIVE: no line fired and no POOR cell.
#     Otherwise FAIL.
#   - Reported, in no line: "pass2 VM vs VA" (learning from failures only) and arm W0's exact repeats.
#   - A refused cell is published as refused and takes part in no line. A run with no scored cell is refused.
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
NEEDED = ("pass2 VA vs V0", "pass2 WA vs W0", "pass1 VA vs V0", "late VA vs V0", "pass2 VM vs VA")
ARMS = ("W0", "V0", "WA", "VA", "VM")
CHANGE = re.compile(
    r"^  MINT (%s) ([+-]\d+\.\d\d)%% \[([+-]\d+\.\d\d)%%, ([+-]\d+\.\d\d)%%\]$" % "|".join(NEEDED))
FAILS = re.compile(r"^  MINT failures (\w+) pass1 (\d+) pass2 (\d+) exact (\d+)$")
REPLAY = re.compile(r"^  MINT replay ((?:\w+ (?:true|false) ?)+)$")
FIXED = re.compile(r"^  fixed lengths \(not arms\): (.*)$")
FIXED_ITEM = re.compile(r"^L=(\d+): (\d+\.\d{4})$")
M4_FLOOR = 100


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
            cur = {"name": "%s reply=%s" % (m[1], m[2]), "changes": {}, "fails": {}, "replay": None,
                   "fixed": None, "line": n}
            cells.append(cur)
            continue
        m = REFUSED.match(line)
        if m:
            refused.append("%s reply=%s" % (m[1], m[2]))
            cur = None
            continue
        m = CHANGE.match(line) or FAILS.match(line) or REPLAY.match(line) or FIXED.match(line)
        if m and cur is None:
            raise Refused("line %d: a result line outside a cell" % n)
        m = CHANGE.match(line)
        if m:
            if m[1] in cur["changes"]:
                raise Refused("line %d: %s printed twice in cell %s" % (n, m[1], cur["name"]))
            cur["changes"][m[1]] = (float(m[2]), float(m[3]), float(m[4]))
            continue
        m = FAILS.match(line)
        if m:
            if m[1] in cur["fails"]:
                raise Refused("line %d: failures of %s printed twice in cell %s" % (n, m[1], cur["name"]))
            p1, p2, exact = int(m[2]), int(m[3]), int(m[4])
            if exact > p2:
                raise Refused("line %d: more exact repeats than pass-2 failures" % n)
            cur["fails"][m[1]] = (p1, p2, exact)
            continue
        m = REPLAY.match(line)
        if m:
            words = m[1].split()
            got = dict(zip(words[0::2], words[1::2]))
            lacking = [a for a in ARMS if a not in got]
            if lacking:
                raise Refused("line %d: the replay line lacks %s" % (n, ", ".join(lacking)))
            cur["replay"] = all(got[a] == "true" for a in ARMS)
            continue
        m = FIXED.match(line)
        if m:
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
        missing += ["failures of %s" % a for a in ("W0", "VA") if a not in c["fails"]]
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
        return out + ["M5 FIRED: a log does not replay (%s)" % ", ".join(bad), "PR-REG-MINT-1 VOID"]
    cls, lane, point = {}, {}, {}
    for c in cells:
        name = c["name"]
        lane[name] = lane_class(c["fixed"])
        out.append("cell %s is %s" % (name, lane[name]))
        for k in NEEDED:
            v = c["changes"][k]
            cls[(name, k)], point[(name, k)] = classify(*v), v[0]
            out.append("cell %s %s %s (%+.2f%% [%+.2f%%, %+.2f%%])" % (name, k, cls[(name, k)], *v))
        for arm in ("W0", "VA"):
            out.append("cell %s failures %s pass1 %d pass2 %d exact %d" % (name, arm, *c["fails"][arm]))
    names = [c["name"] for c in cells]
    poor = [n for n in names if lane[n] == "POOR"]
    m1 = []
    for n in names:
        for k in ("pass2 VA vs V0", "pass2 WA vs W0"):
            if n in poor:
                if cls[(n, k)] != "WIN" or point[(n, k)] > -20.0:
                    m1.append("%s %s" % (n, k))
            elif cls[(n, k)] == "LOSS":
                m1.append("%s %s" % (n, k))
    m2 = [n for n in names if cls[(n, "pass1 VA vs V0")] == "LOSS" and point[(n, "pass1 VA vs V0")] > 1.0]
    m3 = not any(cls[(n, "late VA vs V0")] == "WIN" for n in names)
    fails = {c["name"]: c["fails"]["VA"] for c in cells}
    m4 = [n for n in poor if fails[n][0] >= M4_FLOOR and 4 * fails[n][2] > fails[n][0]]
    out.append("M1 %s" % ("FIRED (%s)" % "; ".join(m1) if m1 else "not fired"))
    out.append("M2 %s" % ("FIRED (%s)" % ", ".join(m2) if m2 else "not fired"))
    out.append("M3 %s" % ("FIRED (no win on the later half of new text)" if m3 else "not fired"))
    out.append("M4 %s" % ("FIRED (%s)" % ", ".join(m4) if m4 else "not fired"))
    out.append("M5 not fired")
    if m1 or m2 or m3 or m4:
        out.append("PR-REG-MINT-1 FAIL")
    elif not poor:
        out.append("PR-REG-MINT-1 INCONCLUSIVE (no POOR cell)")
    else:
        out.append("PR-REG-MINT-1 PASS")
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: mint_store_read.py <runner output file>", file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as f:
            lines = read(f.read())
    except (Refused, OSError, UnicodeDecodeError) as e:
        print("mint_store_read: refused: %s" % e, file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
