#!/usr/bin/env bash
# Tests for what PR-INF-1-M1c and PR-INF-1-M1d add to scripts/bench/inf1_m1.sh and scripts/bench/inf1_read.py. Consumer: the non-author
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
# 4. PR-INF-1-M1d: the runner's m1d table is the block's; no round names omlx; the oMLX lines of env.txt sit behind
# the OMLX guard; arm now is in the client's OURS, in ours() and in start(); both blocks' seeds are the blocks' seed.
python3 -I - ONE_MIND.md scripts/bench/inf1_m1.sh scripts/bench/inf1_client.py scripts/bench/inf1_read.py <<'PY'
import re, sys
doc, runner, client, reader = (open(p).read() for p in sys.argv[1:])
block = doc[doc.index("<!-- PREREG:PR-INF-1-M1d:BEGIN -->"):doc.index("<!-- PREREG:PR-INF-1-M1d:END -->")]
name = {"N": "now", "B": "mlxlm"}
found = list(re.finditer(r"round (\d) ((?:[NB] ?){2})", block))
assert [int(m[1]) for m in found] == [0, 1, 2, 3, 4], "block rounds"
want = [[name[a] for a in m[2].split()] for m in found]
have = [line.split() for line in re.findall(r'"([^"]*)"', re.search(r"m1d\) ORDER=\((.*?)\)\n", runner, re.S)[1])]
assert have == want, "m1d order: block %s runner %s" % (want, have)
assert all("omlx" not in row for row in have), "an m1d round names omlx"
guard = runner.index('[ "$OMLX" = 1 ] || {')
assert guard < runner.index('"$BASE/omlx/bin/omlx" --version') and guard < runner.index("$HOME/.omlx/settings.json"), \
    "an oMLX line of env.txt runs before the guard"
ours_tuple = re.search(r"^OURS = \((.*?)\)", client, re.M)[1]
assert '"now"' in ours_tuple, "the client does not count now as om-server"
assert re.search(r"after \| nooverlap \| now\) OURS=", runner), "ours() does not map now"
assert re.search(r"before \| after \| nooverlap \| now\) ours", runner), "start() does not start now as om-server"
stated = {int(x) for x in re.findall(r"seed (\d{8})", doc[doc.index("<!-- PREREG:PR-INF-1-M1c:BEGIN -->"):
                                                         doc.index("<!-- PREREG:PR-INF-1-M1d:END -->")])}
for b in ("m1c", "m1d"):
    seed = int(re.search(r'"%s": \(.*?, (\d{8}), \(' % b, reader)[1])
    assert stated == {20261222} and seed == 20261222, "%s seed %d, blocks say %s" % (b, seed, stated)
print("test_inf1c.sh: m1d order, oMLX guard, arm now and seeds ok")
PY
# 5. The reader under m1d on rows made by rule: 36 verdicts, now 0.9 times mlxlm on decode; an omlx row is refused.
python3 -I - "$W/s" "$W/d" <<'PY'
import os, sys
src, out = sys.argv[1:]
os.makedirs(out + "/servers")
for name in ("raw.jsonl", "therm.txt", "apps.txt"):
    with open(src + "/" + name) as f, open(out + "/" + name, "w") as g:
        g.writelines(l for l in f if "-omlx" not in l)
PY
python3 -I scripts/bench/inf1_read.py "$W/d" m1d > "$W/outd"
grep -q "== verdicts counted: 36 of 36" "$W/outd" || { cat "$W/outd"; echo "FAIL not 36 verdicts"; exit 1; }
grep -q "8bit 4000 bytes x1 now against mlxlm, decode tok/s: 0.900 \[0.900, 0.900\] LOSS" "$W/outd" \
    || { echo "FAIL m1d decode against mlxlm"; exit 1; }
if python3 -I scripts/bench/inf1_read.py "$W/s" m1d > /dev/null 2>&1; then echo "FAIL m1d read an omlx row"; exit 1; fi
echo "test_inf1c.sh: m1d reader ok, 36 verdicts, an omlx row refused"
if scripts/bench/inf1_m1.sh "$W/y" 86da9e6 dry m1d 2> "$W/err"; then echo "FAIL m1d accepted 86da9e6"; exit 1; fi
grep -q "refused: the arm is ed03e56" "$W/err" || { cat "$W/err"; echo "FAIL m1d wrong refusal"; exit 1; }
echo "test_inf1c.sh: m1d runner refuses an engine other than ed03e56's"
# 6. (Night review 2026-12-22.) The runner's own lines, run as written: what each block and mode resolves to, and the
# freeze check of the sitting. Lines 'ORDER=(' to the OMLX line and the sitting's 'if' are cut from inf1_m1.sh and run
# in a subshell with the arguments set, so a block that checks another block's status, a dry-ours that runs another
# block's arms, or oMLX touched by a run without an omlx arm, fails here before any server is built.
R=scripts/bench/inf1_m1.sh
CONF=$(sed -n '/^ORDER=("before after nooverlap mlxlm omlx"$/,/^case " \${ORDER\[\*\]} " in/p' "$R")
CHECK=$(sed -n '/^if \[ "\$MODE" = sitting \]; then$/,/^fi$/p' "$R" | head -5)
[ -n "$CONF" ] && [ -n "$CHECK" ] || { echo "FAIL the runner's config or freeze lines were not found"; exit 1; }
resolve() { # block mode -> "PREREG|ORDER rows joined by ;|OMLX"
    (BLOCK=$1 MODE=$2; eval "$CONF"; IFS=';'; echo "$PREREG|${ORDER[*]}|$OMLX")
}
for want in "m1b sitting|PR-INF-1-M1b|5|1" "m1c sitting|PR-INF-1-M1c|5|1" "m1d sitting|PR-INF-1-M1d|5|0" \
    "m1c dry|PR-INF-1-M1c|1|1" "m1d dry|PR-INF-1-M1d|1|0"; do
    args=${want%%|*}; rest=${want#*|}; got=$(resolve $args)
    rows=$(echo "${got#*|}" | cut -d'|' -f1 | tr ';' '\n' | grep -c .)
    [ "${got%%|*}|$rows|${got##*|}" = "$rest" ] || { echo "FAIL $args resolves to $got, want $rest"; exit 1; }
done
for b in m1c m1d; do
    [ "$(resolve $b dry-ours | cut -d'|' -f2)" = now ] || { echo "FAIL $b dry-ours runs $(resolve $b dry-ours)"; exit 1; }
    [ "$(resolve $b dry-ours | cut -d'|' -f3)" = 0 ] || { echo "FAIL $b dry-ours touches oMLX"; exit 1; }
done
mkdir -p "$W/freeze"
for b in m1c m1d; do
    P=$(resolve $b sitting | cut -d'|' -f1)
    for status in FROZEN DRAFT; do
        # Every block of the copy is frozen except the one under test, which takes $status.
        python3 -I - ONE_MIND.md "$W/freeze/ONE_MIND.md" "${b#m1}" "$status" <<'PY'
import re, sys
src, dst, letter, status = sys.argv[1:]
doc = open(src).read()
name = "PR-INF-1-M1" + letter
a, z = doc.index("<!-- PREREG:%s:BEGIN -->" % name), doc.index("<!-- PREREG:%s:END -->" % name)
block = re.sub(r"(?m)^Status: .*$", "Status: **%s 2026-12-22**" % status, doc[a:z], count=1)
open(dst, "w").write(doc[:a] + block + doc[z:])
PY
        if (cd "$W/freeze" && PREREG=$P MODE=sitting; eval "$CHECK") 2> "$W/ferr"; then got=pass; else got=refused; fi
        want=pass; [ $status = FROZEN ] || want=refused
        [ $got = $want ] || { cat "$W/ferr"; echo "FAIL $b sitting with its block $status: $got"; exit 1; }
    done
done
echo "test_inf1c.sh: each block resolves to its own prereg, arms and oMLX use; the sitting refuses a DRAFT block"
