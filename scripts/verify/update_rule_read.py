#!/usr/bin/env python3
# Provenance: written in this repository by the night review of 2026-12-23 (PR 185), which wrote none of
# PR-REG-LEARN-1. Reads the output of scripts/bench/update_rule.sh and decides the block's cells and kill lines
# K1 to K5 (ONE_MIND.md section 6, PR-REG-LEARN-1, "Reading, fixed at the freeze").
# Usage: python3 -I -B scripts/verify/update_rule_read.py <runner output file>
# Exit 0 with the verdict lines on stdout; exit 2 and a refusal naming the line on any output it cannot read.
#
# Rules, as fixed at the freeze:
#   - a comparison "X vs Y" prints its relative change of steps per token and the 95 % interval, in percent with two
#     decimals. It is a WIN when the interval's upper end is below 0.00, a LOSS when its lower end is above 0.00,
#     else PARITY (an interval that touches zero is parity).
#   - K1: in some cell "H vs W" is a LOSS and its point change is above +1.00 %.
#   - K2: "H vs H0" is a WIN in no cell.        K3: "H vs C" is a WIN in no cell.
#   - K4: K2 fired and "H0 vs W" is a WIN in no cell.
#   - K5: some cell's replay of W, H0 or H is false: the run is VOID and no other line is read.
#   - A refused cell is published as refused and takes part in no line. A run with no scored cell is refused.
import re
import sys

CELL = re.compile(r"^(\S+) reply=(\d+) fit=(\d+) test=(\d+) test_tokens=(\d+)$")
REFUSED = re.compile(r"^(\S+) reply=(\d+): REFUSED, (\d+) replies cannot be split$")
CHANGE = re.compile(r"^  (H vs W|H0 vs W|H vs H0|H vs C|H vs B)\s+([+-]\d+\.\d\d)% \[([+-]\d+\.\d\d)%, ([+-]\d+\.\d\d)%\]$")
REPLAY = re.compile(r"^  population after H: .* replay W (true|false) H0 (true|false) H (true|false)$")
NEEDED = ("H vs W", "H0 vs W", "H vs H0", "H vs C", "H vs B")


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


def parse(text):
    cells, refused, cur = [], [], None
    for n, line in enumerate(text.splitlines(), 1):
        m = CELL.match(line)
        if m:
            cur = {"name": "%s reply=%s" % (m[1], m[2]), "changes": {}, "replay": None, "line": n}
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
    for c in cells:
        missing = [k for k in NEEDED if k not in c["changes"]]
        if missing or c["replay"] is None:
            raise Refused("cell %s (line %d) lacks %s" % (c["name"], c["line"], ", ".join(missing) or "its replay line"))
    if not cells:
        raise Refused("no scored cell in the output")
    return cells, refused


def read(text):
    cells, refused = parse(text)
    out = ["REFUSED cell %s" % r for r in refused]
    if not all(c["replay"] for c in cells):
        bad = [c["name"] for c in cells if not c["replay"]]
        return out + ["K5 FIRED: a log does not replay (%s)" % ", ".join(bad), "PR-REG-LEARN-1 VOID"]
    cls = {}
    for c in cells:
        for k, v in c["changes"].items():
            cls[(c["name"], k)] = classify(*v)
            out.append("cell %s %s %s (%+.2f%% [%+.2f%%, %+.2f%%])" % (c["name"], k, cls[(c["name"], k)], *v))
    names = [c["name"] for c in cells]
    k1 = [c["name"] for c in cells if cls[(c["name"], "H vs W")] == "LOSS" and c["changes"]["H vs W"][0] > 1.0]
    k2 = not any(cls[(n, "H vs H0")] == "WIN" for n in names)
    k3 = not any(cls[(n, "H vs C")] == "WIN" for n in names)
    k4 = k2 and not any(cls[(n, "H0 vs W")] == "WIN" for n in names)
    out.append("K1 %s" % ("FIRED (%s)" % ", ".join(k1) if k1 else "not fired"))
    out.append("K2 %s" % ("FIRED" if k2 else "not fired"))
    out.append("K3 %s" % ("FIRED" if k3 else "not fired"))
    out.append("K4 %s" % ("FIRED" if k4 else "not fired"))
    out.append("K5 not fired")
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: update_rule_read.py <runner output file>", file=sys.stderr)
        return 2
    try:
        with open(argv[1], encoding="utf-8") as f:
            lines = read(f.read())
    except (Refused, OSError, UnicodeDecodeError) as e:
        print("update_rule_read: refused: %s" % e, file=sys.stderr)
        return 2
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
