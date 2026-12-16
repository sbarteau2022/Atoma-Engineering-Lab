#!/usr/bin/env bash
# Tests for what PR-INF-1-M1b adds to scripts/bench/inf1_read.py (packet S-8); test_inf1_read.sh holds the rest.
# Consumer: the review that block asks for before the sitting.
# Provenance: written in this repository, 2026-12-16. The rows are made by rule, so each right answer is known by
# arithmetic; they are not measurements and no figure here is a result.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
make() { # dir edit: every arm sends its first token at `first` ms and one each `step` ms after; `edit` changes a row
    rm -rf "${W:?}/$1"; mkdir -p "$W/$1/servers"
    python3 -I - "$W/$1" "$2" <<'PY'
import json, sys
out, edit = sys.argv[1:]
speed = {"before": (400, 40), "after": (200, 20), "nooverlap": (200, 25), "mlxlm": (100, 10), "omlx": (200, 20)}
with open(out + "/raw.jsonl", "w") as raw, open(out + "/therm.txt", "w") as therm, \
        open(out + "/apps.txt", "w") as apps:
    for r in range(5):
        for q in ("8bit", "4bit"):
            for arm, (first, step) in speed.items():
                tag = "r%d-%s-%s" % (r, q, arm)
                log = "om-server: run: steps=9 steps_failed=0 tokens_out=9 submitted=9 refused=0 ended=9\n"
                if arm in ("after", "nooverlap"):
                    on = arm == "after"
                    log += "om-server: steps enqueued ahead: overlap=%s enqueued=%d used=%d dropped=%d\n" % (
                        "on" if on else "off", 7 * on, 6 * on, 1 * on)
                    log += "om-server: several sequences in one pass: passes=3 rows=8\n"
                for size in (4000, 16000):
                    for n in (1, 2, 4):
                        for k in range(n):
                            d = {"label": "%s %d %d" % (tag, size, n), "arm": arm, "stream": k, "status": 200,
                                 "done": True, "finish": "length", "chunks": 256, "text": "same", "chunk_chars": [4],
                                 "sent_ns": 0, "usage": {"prompt_tokens": size // 4 + k, "completion_tokens": 256},
                                 "chunk_ns": [(first + step * i) * 10**6 for i in range(256)]}
                            here = r == 2 and q == "4bit" and size == 4000 and n == 2 and k == 1
                            exec(edit)
                            raw.write(json.dumps(d) + "\n")
                if arm in ("before", "after", "nooverlap"):
                    with open("%s/servers/%s.log" % (out, tag), "w") as f:
                        f.write(log)
                apps.write("%s /Applications/Claude.app\n" % tag)
                therm.write("%s therm 0\n" % tag)
PY
}
BAD=0
want() { # name dir text...
    local name=$1 dir=$2; shift 2
    python3 -I scripts/bench/inf1_read.py "$W/$dir" m1b > "$W/got" 2>&1 || true
    for t in "$@"; do
        if grep -qF -- "$t" "$W/got"; then echo "ok   $name: $t"; else echo "FAIL $name: no '$t'"; BAD=1; fi
    done
}
count() { # name pattern wanted
    local n; n=$(grep -cE -- "$2" "$W/got" || true)
    if [ "$n" -eq "$3" ]; then echo "ok   $1: $n"; else echo "FAIL $1: $n, wanted $3"; BAD=1; fi
}
make base 'pass'
want "known figures" base "300 of 300 cell-rounds stand" \
    "8bit 4000 bytes x1 after against before, ttft ms: 2.000 [2.000, 2.000] WIN; by round 2.000 2.000 2.000 2.000 2.000" \
    "8bit 4000 bytes x1 after against before, decode tok/s: 2.000 [2.000, 2.000] WIN" \
    "8bit 4000 bytes x1 after against nooverlap, decode tok/s: 1.250 [1.250, 1.250] WIN" \
    "8bit 4000 bytes x1 nooverlap against before, decode tok/s: 1.600 [1.600, 1.600] WIN" \
    "8bit 4000 bytes x1 after against mlxlm, decode tok/s: 0.500 [0.500, 0.500] LOSS" \
    "8bit 4000 bytes x1 after against omlx, decode tok/s: 1.000 [1.000, 1.000] PARITY" \
    "after against before: 140 of 140 replies equal" "nooverlap against before: 140 of 140 replies equal" \
    "r0 8bit after: overlap on, early steps 7 enqueued, 6 used, 1 dropped; 3 shared passes, 8 rows" \
    "r4 4bit nooverlap: overlap off, early steps 0 enqueued"
count "verdicts published" ' (WIN|LOSS|PARITY)(, in the band)?; by round ' 180
want "the count" base "verdicts counted: 180 of 180" "after against nooverlap: 24 WIN" "after against omlx: 36 PARITY in the band"
for e in '0.966 [0.966, 0.966] LOSS, in the band|0.966' '0.964 [0.964, 0.964] LOSS; by round|0.964' \
    '1.034 [1.034, 1.034] WIN, in the band|1.034' '1.036 [1.036, 1.036] WIN; by round|1.036'; do
    make band "if arm == 'omlx': d['chunk_ns'] = [round(t * ${e#*|}) for t in d['chunk_ns']]"
    want "the band" band "8bit 4000 bytes x1 after against omlx, decode tok/s: ${e%|*}"
done
make text 'if here and arm == "after": d["text"] = "sane"'
want "a reply that differs is a defect and voids nothing" text "300 of 300 cell-rounds stand" \
    "DEFECT 4bit 4000 bytes x2 round 2 stream 1: after and before part after 2 characters" \
    "after against before: 139 of 140 replies equal" "nooverlap against before: 140 of 140 replies equal"
make void 'if here and arm == "before": d["finish"] = "stop"'
want "a void arm spoils only its own pair" void "299 of 300" \
    "4bit 4000 bytes x2 after against before: INCOMPLETE, 4 of 5 rounds, not judged" \
    "4bit 4000 bytes x2 after against nooverlap, decode tok/s: 1.250"
make swap 'log = log.replace("overlap=on", "overlap=off")'
want "an arm served with the wrong setting stops the reader" swap "r0 4bit after: the server's overlap is not its arm's"
make old 'if arm == "before" and "ahead" not in log: log += "om-server: steps enqueued ahead: overlap=on enqueued=1 used=1 dropped=0\n"'
want "the new build in the old arm stops the reader" old "a server of the old commit printed counts it does not have"
make dead 'if arm == "after" and r == 1: log = ""'
want "a server that died is said" dead "r1 8bit after: no counts, the server did not stop in order"
[ "$BAD" -eq 0 ] && echo "test_inf1b_read.sh: ok"
