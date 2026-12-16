#!/usr/bin/env bash
# Tests for scripts/bench/inf1_read.py (packet S-6). Consumer: the review PR-INF-1-M1 asks for before the sitting.
# Provenance: written in this repository, 2026-12-16. The rows are made by rule, so each right answer is known by
# arithmetic; they are not measurements and no figure here is a result.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
make() { # dir edit: every arm sends a token each `step` ms after a first one at `first` ms; `edit` changes rows
    mkdir -p "$W/$1"
    python3 -I - "$W/$1" "$2" <<'PY'
import json, sys
out, edit = sys.argv[1:]
speed = {"ours": (100, 20), "mlxlm": (200, 10), "omlx": (100, 20)}
with open(out + "/raw.jsonl", "w") as raw, open(out + "/therm.txt", "w") as therm, \
        open(out + "/apps.txt", "w") as apps:
    for r in range(5):
        for q in ("8bit", "4bit"):
            for arm, (first, step) in speed.items():
                tag = "r%d-%s-%s" % (r, q, arm)
                code, opened = 0, "/Applications/Claude.app"
                for size in (4000, 16000):
                    for n in (1, 2, 4):
                        for k in range(n):
                            d = {"label": "%s %d %d" % (tag, size, n), "arm": arm, "stream": k, "status": 200,
                                 "done": True, "finish": "length", "chunks": 256, "text": "same", "chunk_chars": [4], "sent_ns": 0,
                                 "usage": {"prompt_tokens": size // 4 + k, "completion_tokens": 256},
                                 "chunk_ns": [(first + step * i) * 10**6 for i in range(256)]}
                            here = arm == "ours" and r == 2 and q == "4bit" and size == 4000 and n == 2 and k == 1
                            exec(edit)
                            if d is not None:
                                raw.write(json.dumps(d) + "\n")
                apps.write("%s %s\n" % (tag, opened))
                therm.write("%s therm %d\n" % (tag, code))
PY
}
BAD=0
want() { # name dir text...
    local name=$1 dir=$2; shift 2
    python3 -I scripts/bench/inf1_read.py "$W/$dir" > "$W/got" 2>&1 || true
    for t in "$@"; do
        if grep -qF -- "$t" "$W/got"; then echo "ok   $name: $t"; else echo "FAIL $name: no '$t'"; BAD=1; fi
    done
}
make base 'pass'
want "known figures" base "180 of 180 cell-rounds stand" "apps open: the same for every arm" \
    "8bit 4000 bytes x1 ours against mlxlm, ttft ms: 2.000 [2.000, 2.000] WIN" \
    "8bit 4000 bytes x1 ours against mlxlm, decode tok/s: 0.500 [0.500, 0.500] LOSS" \
    "8bit 4000 bytes x1 ours against omlx, aggregate tok/s: 1.000 [1.000, 1.000] PARITY" \
    "4bit 16000 bytes x4 ours, 5 rounds: ttft ms 100.00 (100.00 to 100.00); decode tok/s 50.00 (50.00 to 50.00); aggregate tok/s 196.92"
for e in 'd["usage"]["completion_tokens"] = 255 if here else 256|255 new tokens' \
    'if here: d["finish"] = "stop"|finish stop' \
    'if here: d["usage"]["prompt_tokens_details"] = {"cached_tokens": 9}|9 prompt tokens reused' \
    'if here: d["error"] = "out of memory"|request failed: out of memory' \
    'if here: del d["done"]|no complete reply' \
    'if here: d["usage"]["prompt_tokens"] += 1|prompt token counts differ between arms'; do
    make edit "${e%|*}"
    want "condition" edit "VOID 4bit 4000 bytes x2 round 2 ours: " "${e#*|}" \
        "4bit 4000 bytes x2 ours against mlxlm: INCOMPLETE, 4 of 5 rounds, not judged"
done
make hot 'code = 1 if arm == "ours" and r == 2 and q == "4bit" else 0'
want "a speed limit voids the arm's round" hot "VOID 8bit 4000 bytes x1 round 2 ours: a speed limit" "168 of 180"
make apps 'opened = "/Applications/Other.app" if arm == "omlx" else opened'
want "another app open is said" apps "apps open: NOT THE SAME"
make lost 'd = None if here else d'
want "a missing stream stops the reader" lost "wanted each of 2 once"
make swing 'if arm == "ours" and r < 2: d["chunk_ns"] = [t // 4 for t in d["chunk_ns"]]'
want "rounds that disagree are parity" swing "8bit 4000 bytes x1 ours against mlxlm, decode tok/s: 0.500 [0.500, 2.000] PARITY"
make pieces 'if arm == "omlx": d["chunks"], d["chunk_chars"], d["text"] = 34, [30], " same"'
want "bundled tokens and a leading space are said" pieces "omlx: 34 to 34 pieces; first piece up to 30 characters" \
    "8bit 4000 bytes x1 omlx: 4/4"
# Added by the certifier: streams that differ, so a median and a mean give different answers.
make skew 'd["chunk_ns"] = [(500 + 40 * i) * 10**6 for i in range(256)] if (arm, q, size, n, k) == ("ours", "4bit", 16000, 4, 3) else d["chunk_ns"]'
want "the round's TTFT is the median and its decode rate the mean over streams" skew \
    "4bit 16000 bytes x4 ours, 5 rounds: ttft ms 100.00 (100.00 to 100.00); decode tok/s 43.75 (43.75 to 43.75)" \
    "slowest stream 25.00 tok/s"
make piece 'if here: d["chunks"], d["chunk_ns"], d["chunk_chars"] = 1, d["chunk_ns"][:1], [1000]'
want "a reply in one piece has no decode rate and voids its cell" piece "VOID 4bit 4000 bytes x2 round 2 ours: " \
    "1 chunks carried text"
make dry 'del d["chunk_ns"], d["sent_ns"]'
want "a dry run makes no figure" dry "no figure and no verdict"
if grep -q 'tok/s' "$W/got"; then echo "FAIL a dry run printed a rate"; BAD=1; fi
[ "$BAD" -eq 0 ] && echo "test_inf1_read.sh: ok"
