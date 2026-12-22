#!/usr/bin/env bash
# Tests for what PR-INF-1-M1c adds to scripts/bench/inf1_m1.sh and scripts/bench/inf1_read.py. Consumer: the non-author
# review that block asks for before the sitting.
# Provenance: written in this repository, 2026-12-22. The rows are made by rule, so each right answer is known by
# arithmetic; they are not measurements and no figure here is a result.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
# 1. The runner's m1c table is the block's, round by round (N now, B mlxlm, C omlx), and each arm takes each place.
python3 -I - ONE_MIND.md scripts/bench/inf1_m1.sh <<'PY'
import re, sys
doc, runner = (open(p).read() for p in sys.argv[1:])
block = doc[doc.index("<!-- PREREG:PR-INF-1-M1c:BEGIN -->"):doc.index("<!-- PREREG:PR-INF-1-M1c:END -->")]
name = {"N": "now", "B": "mlxlm", "C": "omlx"}
found = list(re.finditer(r"round (\d) ((?:[NBC] ?){3})", block))
assert [int(m[1]) for m in found] == [0, 1, 2, 3, 4], "block rounds"
want = [[name[a] for a in m[2].split()] for m in found]
have = [line.split() for line in re.findall(r'"([^"]*)"', re.search(r"m1c\) ORDER=\((.*?)\)\n", runner, re.S)[1])]
if have != want:
    sys.exit("FAIL the runner's m1c order is not the block's:\n block  %s\n runner %s" % (want, have))
for col in range(3):
    assert len({row[col] for row in have}) == 3, "column %d misses an arm" % col
follows = {}
for row in have:
    for a, b in zip(row, row[1:]):
        follows[a, b] = follows.get((a, b), 0) + 1
assert max(follows.values()) <= 2, follows
print("test_inf1c.sh: order ok, 5 rounds equal to the block")
PY
# 2. The reader under m1c: now's decode is 0.9 times mlxlm's and equal to omlx's; 72 verdicts are counted.
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
mkdir -p "$W/s/servers"
python3 -I - "$W/s" <<'PY'
import json, sys
out = sys.argv[1]
speed = {"now": (200, 20), "mlxlm": (200, 18), "omlx": (200, 20)}
with open(out + "/raw.jsonl", "w") as raw, open(out + "/therm.txt", "w") as therm, open(out + "/apps.txt", "w") as apps:
    for r in range(5):
        for q in ("8bit", "4bit"):
            for arm, (first, step) in speed.items():
                tag = "r%d-%s-%s" % (r, q, arm)
                for size in (4000, 16000):
                    for n in (1, 2, 4):
                        for k in range(n):
                            raw.write(json.dumps({"label": "%s %d %d" % (tag, size, n), "arm": arm, "stream": k,
                                "status": 200, "done": True, "finish": "length", "chunks": 256, "text": "same",
                                "chunk_chars": [4], "sent_ns": 0,
                                "usage": {"prompt_tokens": size // 4 + k, "completion_tokens": 256},
                                "chunk_ns": [(first + step * i) * 10**6 for i in range(256)]}) + "\n")
                therm.write("%s therm 0\n" % tag)
                apps.write("%s /Applications/Claude.app\n" % tag)
PY
python3 -I scripts/bench/inf1_read.py "$W/s" m1c > "$W/out"
grep -q "== verdicts counted: 72 of 72" "$W/out" || { cat "$W/out"; echo "FAIL not 72 verdicts"; exit 1; }
grep -q "8bit 4000 bytes x1 now against mlxlm, decode tok/s: 0.900 \[0.900, 0.900\] LOSS" "$W/out" \
    || { grep "decode" "$W/out" | head -3; echo "FAIL decode against mlxlm"; exit 1; }
grep -q "8bit 4000 bytes x1 now against omlx, decode tok/s: 1.000 \[1.000, 1.000\] PARITY, in the band" "$W/out" \
    || { grep "against omlx, decode" "$W/out" | head -3; echo "FAIL decode against omlx"; exit 1; }
echo "test_inf1c.sh: reader ok, 72 verdicts, the band applied"
# 3. The runner refuses a commit whose engine is not ed03e56's, before it builds anything.
if scripts/bench/inf1_m1.sh "$W/x" 86da9e6 dry m1c 2> "$W/err"; then echo "FAIL accepted 86da9e6"; exit 1; fi
grep -q "refused: the arm is ed03e56" "$W/err" || { cat "$W/err"; echo "FAIL wrong refusal"; exit 1; }
echo "test_inf1c.sh: runner refuses an engine other than ed03e56's"
