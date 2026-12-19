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
# ---- Decision lines, at and either side of each threshold (review B-132-1, 2026-12-19). ----
# These records hold the same time in every round, so each median is the number written here and a
# verdict can sit exactly on its limit. key=value arguments, all in nanoseconds unless said:
#   T single step under the test arm     OFF single step without it        NEXT the step after a pass
#   FULL a full pass, in thousandths of M single steps     FULL_ADD added to every full pass
#   ZERO_PER what each rejected draft token adds to a pass (arm 0 against arm full)
#   ONE_ADD added to the full pass of one cell only (P=128 M=8)
#   NOISY one timing doubled in its last 8 rounds: solo_verify, solo_off (P=512), pass2 (P=128 M=2 full),
#         pass16 (P=1024 M=16 full), next (P=1024 M=16 arm 0)
#   SPREAD_ADD if given, P=1024 M=16 full takes 1.25 times as long (plus this) in rounds 11 to 20,
#         so its p75 / p25 is 1.25 (plus this over the p25)
exact() { # file, key=value ...
    python3 -I - "$@" <<'PY'
import sys
path = sys.argv[1]
a = dict(T="1000000", OFF="1000000", FULL="600", FULL_ADD="0", ZERO_PER="0", NOISY="none")
a.update(kv.split("=", 1) for kv in sys.argv[2:])
T, OFF, FULL, FULL_ADD, ZERO_PER = (int(a[k]) for k in ("T", "OFF", "FULL", "FULL_ADD", "ZERO_PER"))
NEXT, NOISY, R = int(a.get("NEXT", T)), a["NOISY"], 20
late = lambda r: 2 if r > R - 8 else 1
out = ["PR-SPEC-S1 run", "checkpoint_label 8bit", "weights_digest " + "ab" * 32, "commit " + "cd" * 20,
       "ids_sha256 " + "ef" * 32, "vocab 248320", "arch test", "attn_read paged-decode", "overlap on",
       "ignored_prefixes vision_tower.", "page_tokens 64", f"rounds {R}", "kernel_answer verify 11"]
def solo(e, ns):
    return [f"solo {e} {p} {r} {i} {ns * (late(r) if NOISY == 'solo_' + e and p == 512 else 1)}"
            for r in range(R + 1) for p in (128, 512, 1024) for i in range(16)]
out += solo("verify", T)
n = 0
for r in range(R + 1):
    for p in (128, 512, 1024):
        for m in (2, 4, 8, 16):
            mid = (m - 1) // 2
            for arm in ["full", "0"] + ([str(mid)] if mid else []):
                ns = m * T * FULL // 1000 + FULL_ADD + ((m - 1) * ZERO_PER if arm == "0" else 0)
                nx = NEXT
                if (p, m, arm) == (128, 8, "full"): ns += int(a.get("ONE_ADD", 0))
                if (p, m, arm) == (128, 2, "full") and NOISY == "pass2": ns *= late(r)
                if (p, m, arm) == (1024, 16, "full") and NOISY == "pass16": ns *= late(r)
                if (p, m, arm) == (1024, 16, "0") and NOISY == "next": nx *= late(r)
                if (p, m, arm) == (1024, 16, "full") and "SPREAD_ADD" in a and r > 10:
                    ns = ns * 5 // 4 + int(a["SPREAD_ADD"])
                out.append(f"pass {p} {r} {m} {arm} {ns} next {nx}")
                n += 1
out += ["kernel_answer off 11"] + solo("off", OFF) + [f"end {n}"]
open(path, "w").write("\n".join(out) + "\n")
PY
}
line() { # name, text the output must hold, key=value ...   (one 8-bit record: K1 12, H1 6, H2 6, H3 33, H4 3 cells)
    local name=$1 text=$2; shift 2
    exact "$W/x.txt" "$@"
    want "$name" 0 "$text" "${READ[@]}" "$W/x.txt"
}
lacks() { # name, text the output must not hold, key=value ...
    local name=$1 text=$2 out; shift 2
    exact "$W/x.txt" "$@"
    if ! out=$("${READ[@]}" "$W/x.txt" 2>&1) || grep -qF -- "$text" <<<"$out"; then
        echo "FAIL $name: the output holds: $text"; BAD=1
    else echo "ok   $name"; fi
}
# K1: a full pass of M rows costs M single steps or more.
line "K1 at exactly M steps is the kill"        "K1 KILL (12 of 12 cells)"     FULL=1000
line "K1 one nanosecond under M is no kill"     "K1 no kill (0 of 12 cells)"   FULL=1000 FULL_ADD=-1
line "K1 above M is the kill"                   "K1 KILL (12 of 12 cells)"     FULL=1000 FULL_ADD=1
line "K1 needs every cell: one cell under M is no kill" "K1 no kill (11 of 12 cells)" FULL=1000 ONE_ADD=-1
# H1: a full pass of 8 or 16 rows costs at most 0.75 M single steps.
line "H1 at exactly 0.75 M holds"               "H1 HOLDS (6 of 6 cells)"      FULL=750
line "H1 one nanosecond over 0.75 M misses"     "H1 MISSED (0 of 6 cells)"     FULL=750 FULL_ADD=1
line "H1 one nanosecond under 0.75 M holds"     "H1 HOLDS (6 of 6 cells)"      FULL=750 FULL_ADD=-1
line "H1 at 0.78 M misses"                      "H1 MISSED (0 of 6 cells)"     FULL=780
line "H1 needs every cell: one cell over misses"  "H1 MISSED (5 of 6 cells)"     FULL=750 ONE_ADD=1
# H2: a rejected draft token adds at most 5 percent of a single step.
line "H2 at exactly 5 percent holds"            "H2 HOLDS (6 of 6 cells)"      ZERO_PER=50000
line "H2 one nanosecond a token over misses"    "H2 MISSED (0 of 6 cells)"     ZERO_PER=50001
line "H2 one nanosecond a token under holds"    "H2 HOLDS (6 of 6 cells)"      ZERO_PER=49999
# H3: the step after a pass is within 5 percent of a single step.
line "H3 at exactly 0.95 holds"                 "H3 HOLDS (33 of 33 cells)"    NEXT=950000
line "H3 under 0.95 misses"                     "H3 MISSED (0 of 33 cells)"    NEXT=949999
line "H3 at exactly 1.05 holds"                 "H3 HOLDS (33 of 33 cells)"    NEXT=1050000
line "H3 over 1.05 misses"                      "H3 MISSED (0 of 33 cells)"    NEXT=1050001
# H4: single steps under the test arm are within 3 percent of single steps without it.
line "H4 at exactly 0.97 holds"                 "H4 HOLDS (3 of 3 cells)"      T=970000
line "H4 under 0.97 misses"                     "H4 MISSED (0 of 3 cells)"     T=969999
line "H4 at exactly 1.03 holds"                 "H4 HOLDS (3 of 3 cells)"      T=1030000
line "H4 over 1.03 misses"                      "H4 MISSED (0 of 3 cells)"     T=1030001
# A VOID input: each line is withheld when a timing it reads is VOID, and only then.
for l in K1 H1 H2 H3 H4; do
    line "noisy single steps under the arm: $l is not judged" "$l NOT JUDGED" NOISY=solo_verify
done
line "noisy single steps without the arm: H4 is not judged" "H4 NOT JUDGED"            NOISY=solo_off
line "  and H1 still is"                                     "H1 HOLDS (6 of 6 cells)"  NOISY=solo_off
line "  and H3 still is"                                     "H3 HOLDS (33 of 33 cells)" NOISY=solo_off
line "  and K1 still is"                                     "K1 no kill (0 of 12 cells)" NOISY=solo_off
for l in K1 H1 H2 H3; do
    line "a noisy 16-row pass: $l is not judged" "$l NOT JUDGED" NOISY=pass16
done
line "  and H4 still is"                                     "H4 HOLDS (3 of 3 cells)"  NOISY=pass16
line "a noisy 2-row pass: K1 is not judged"                  "K1 NOT JUDGED"            NOISY=pass2
line "  and H3 is not"                                       "H3 NOT JUDGED"            NOISY=pass2
line "  and H1, which reads 8 and 16 rows only, still is"    "H1 HOLDS (6 of 6 cells)"  NOISY=pass2
line "  and H2 still is"                                     "H2 HOLDS (6 of 6 cells)"  NOISY=pass2
for l in K1 H1 H2 H3; do
    line "a noisy step after a pass: $l is not judged" "$l NOT JUDGED" NOISY=next
done
# The VOID rule itself: p75 / p25 above 1.25.
lacks "a spread of exactly 1.25 is not void"     "VOID"                         SPREAD_ADD=0
line  "a spread over 1.25 is void"               "H1 NOT JUDGED"                SPREAD_ADD=1
# The preregistered text and the reader state the same limits (review N-132-1): each limit the reader's constants
# and summary lines carry must be worded in the PR-SPEC-S1 block of ONE_MIND.md.
BLOCK=$(awk '/PREREG:PR-SPEC-S1:BEGIN/,/PREREG:PR-SPEC-S1:END/' ONE_MIND.md)
both() { # name, text the block must hold, text the reader must hold
    if grep -qF -- "$2" <<<"$BLOCK" && grep -qF -- "$3" scripts/bench/spec_s1_read.py; then echo "ok   $1"
    else echo "FAIL $1: block wants '$2', reader wants '$3'"; BAD=1; fi
}
both "H1's limit is in the block and the reader"   "at most 0.75 M single steps"        "r_full <= 0.75 * m"
both "K1's limit is in the block and the reader"   "costs M single steps or more"       "r_full >= m"
both "H2's limit is in the block and the reader"   "≤ 0.05 \`t\` at M = 8 and 16"         "back <= 0.05"
both "H3's limit is in the block and the reader"   "is within 5 percent of \`t\`"         "0.95 <= nmed / t <= 1.05"
both "H4's limit is in the block and the reader"   "are within 3 percent of single steps" "0.97 <= ratio <= 1.03"
both "the VOID spread is in the block and the reader" "upper quartile is more than 1.25 times its lower quartile is VOID" "VOID_SPREAD = 1.25"
[ "$BAD" -eq 0 ] && echo "all reader tests passed" || { echo "reader tests FAILED"; exit 1; }
