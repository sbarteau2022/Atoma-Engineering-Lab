#!/usr/bin/env bash
# Provenance: certifier, 2026-12-16, review evidence/review/s8-runner-R15.txt. Consumer: that review, before the sitting.
# The order table of scripts/bench/inf1_m1.sh is the Latin square written in the frozen block PR-INF-1-M1b, round by
# round, and the arms' names map one to one (A0 before, A1 after, A2 nooverlap, B mlxlm, C omlx).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
python3 -I - ONE_MIND.md scripts/bench/inf1_m1.sh <<'PY'
import re, sys
doc, runner = (open(p).read() for p in sys.argv[1:])
block = doc[doc.index("<!-- PREREG:PR-INF-1-M1b:BEGIN -->"):doc.index("<!-- PREREG:PR-INF-1-M1b:END -->")]
name = {"A0": "before", "A1": "after", "A2": "nooverlap", "B": "mlxlm", "C": "omlx"}
want = [[name[a] for a in m[2].split()] for m in re.finditer(r"round (\d) ((?:(?:A0|A1|A2|B|C) ?){5})", block)]
assert [int(m[1]) for m in re.finditer(r"round (\d) (?:(?:A0|A1|A2|B|C) ?){5}", block)] == [0, 1, 2, 3, 4], "block rounds"
table = re.search(r"ORDER=\((.*?)\)\n", runner, re.S)[1]
have = [line.split() for line in re.findall(r'"([^"]*)"', table)]
if have != want:
    sys.exit("FAIL the runner's order is not the block's:\n block  %s\n runner %s" % (want, have))
for col in range(5):
    assert len({row[col] for row in have}) == 5, "column %d repeats an arm" % col
print("test_inf1b_order.sh: ok, 5 rounds equal to the frozen block")
PY
