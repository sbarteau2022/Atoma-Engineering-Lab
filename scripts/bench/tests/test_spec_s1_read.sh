#!/usr/bin/env bash
# Provenance: written in this repository for packet SPEC-S1 (PR-SPEC-S1), 2026-12-19, with spec_s1_read.py.
# Tests of scripts/bench/spec_s1_read.py. The records are made here, in a temporary directory, with times
# from a formula: they are reader test input and measure nothing. Each planted fault must be refused by name.
#   scripts/bench/tests/test_spec_s1_read.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
READ=(python3 -I scripts/bench/spec_s1_read.py)
BAD=0
make() { # file, label, rounds (0 = dry), pass time in single steps per row (percent)
    python3 -I - "$@" <<'PY'
import sys
path, label, rounds, per_row = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
dry = rounds == 0
t = (lambda ns: "-") if dry else str
out = [f"PR-SPEC-S1 {'dry' if dry else 'run'}", f"checkpoint_label {label}", "weights_digest " + "ab" * 32,
       "commit " + "cd" * 20, "ids_sha256 " + "ef" * 32, "vocab 248320", "arch test", "attn_read paged-decode",
       "overlap on", "ignored_prefixes vision_tower.", "page_tokens 64", f"rounds {rounds}", "kernel_answer verify 11"]
solo = lambda e: [f"solo {e} {p} {r} {i} {t(30_000_000 + p * 1000 + r * 7 + i)}"
                  for r in range(rounds + 1) for p in (128, 512, 1024) for i in range(16)]
out += solo("verify")
n = 0
for r in range(rounds + 1):
    for p in (128, 512, 1024):
        for m in (2, 4, 8, 16):
            mid = (m - 1) // 2
            for a in ["full", "0"] + ([str(mid)] if mid else []):
                step = 30_000_000 + p * 1000
                out.append(f"pass {p} {r} {m} {a} {t(step * m * per_row // 100 + r * 11)} next {t(step + r * 5)}")
                n += 1
out += ["kernel_answer off 11"] + solo("off") + [f"end {n}"]
open(path, "w").write("\n".join(out) + "\n")
PY
}
want() { # name, exit status, text the output must hold, command...
    local name=$1 status=$2 text=$3 out rc=0; shift 3
    out=$("$@" 2>&1) || rc=$?
    if [ "$rc" -ne "$status" ] || ! grep -qF -- "$text" <<<"$out"; then
        echo "FAIL $name: exit $rc (want $status), want text: $text"; echo "$out" | tail -3; BAD=1
    else echo "ok   $name"; fi
}
make "$W/8.txt" 8bit 20 60; make "$W/4.txt" 4bit 20 60
want "a whole sitting is read" 0 "H1 HOLDS (12 of 12 cells)" "${READ[@]}" "$W/8.txt" "$W/4.txt"
want "no kill when rows share" 0 "K1 no kill (0 of 24 cells)" "${READ[@]}" "$W/8.txt" "$W/4.txt"
make "$W/slow.txt" 8bit 20 101
want "a pass that costs M steps is the kill" 0 "K1 KILL (12 of 12 cells)" "${READ[@]}" "$W/slow.txt"
want "and misses H1" 0 "H1 MISSED (0 of 6 cells)" "${READ[@]}" "$W/slow.txt"
make "$W/dry.txt" 8bit 0 60
want "a dry record gives no table" 0 "DRY 8bit: 33 passes" "${READ[@]}" "$W/dry.txt"
want "dry and timed do not mix" 1 "dry and timed records together" "${READ[@]}" "$W/dry.txt" "$W/4.txt"
want "one checkpoint twice" 1 "two records of one checkpoint" "${READ[@]}" "$W/8.txt" "$W/8.txt"
grep -v '^pass 512 7 8 full ' "$W/8.txt" > "$W/f.txt"
want "a missing cell" 1 "the end line counts" "${READ[@]}" "$W/f.txt"
sed 's/^end .*/end 692/' "$W/f.txt" > "$W/g.txt"
want "a missing cell with the count mended" 1 "pass cells: 1 missing" "${READ[@]}" "$W/g.txt"
{ grep -v '^end ' "$W/8.txt"; grep '^pass 512 7 8 full ' "$W/8.txt"; grep '^end ' "$W/8.txt"; } > "$W/f.txt"
want "a repeated cell" 1 "repeated pass line" "${READ[@]}" "$W/f.txt"
grep -v '^solo off 128 3 5 ' "$W/8.txt" > "$W/f.txt"
want "a missing solo step" 1 "solo cells: 1 missing" "${READ[@]}" "$W/f.txt"
sed 's/^kernel_answer off 11$/kernel_answer off 12/' "$W/8.txt" > "$W/f.txt"
want "two kernel answers" 1 "different kernels" "${READ[@]}" "$W/f.txt"
sed 's/^\(pass 128 0 2 full\) - /\1 5 /' "$W/dry.txt" > "$W/f.txt"
want "a time in a dry record" 1 "a dry record holds a time" "${READ[@]}" "$W/f.txt"
sed '$d' "$W/8.txt" > "$W/f.txt"
want "no end line" 1 "the end line counts None" "${READ[@]}" "$W/f.txt"
# One cell made noisy: its last five rounds take twice as long.
awk '$1 == "pass" && $2 == 1024 && $4 == 16 && $5 == "full" && $3 >= 16 { $6 = $6 * 2 } { print }' "$W/8.txt" > "$W/f.txt"
want "a noisy cell is void" 0 "VOID" "${READ[@]}" "$W/f.txt"
want "and its lines are not judged" 0 "H1 NOT JUDGED" "${READ[@]}" "$W/f.txt"
[ "$BAD" -eq 0 ] && echo "all reader tests passed" || { echo "reader tests FAILED"; exit 1; }
