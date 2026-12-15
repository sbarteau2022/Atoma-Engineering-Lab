#!/usr/bin/env bash
# The thermal rule of PR-PAGED-1 (ONE_MIND.md section 6), as one filter.
# Reads the output of `pmset -g therm` on standard input.
# The frozen text: "if `pmset -g therm` after the sitting reports a CPU or GPU
# speed limit below 100, the sitting is void." Only a reported limit voids.
# Exit 0: no CPU or GPU speed limit below 100 is reported. That includes
#         output that names no speed limit at all, in whatever words the
#         machine prints it ("No CPU power status has been recorded", the
#         thermal and performance notes alone, a scheduler limit alone). A
#         limit the Mac never reported does not void a sitting; the output is
#         recorded as printed in env.txt for a reader to see.
# Exit 1: a CPU_Speed_Limit or GPU_Speed_Limit below 100 is reported.
# Exit 2: a speed-limit line is present but its value is not a number, or the
#         input is empty. A limit was reported and cannot be read, or nothing
#         was printed at all; neither is "no limit reported". Whether `pmset`
#         itself ran is the caller's check (its exit status), not this filter's.
# Consumer: scripts/bench/paged_sdpa_m1.sh. Test: scripts/bench/test_therm_gate.sh.
# Provenance: written in this repository, 2026-12-14; 2026-12-15 exit 2 narrowed
# on the owner's instruction, after a sitting was stopped for a limit the Mac
# had not reported.
set -euo pipefail
awk -F= '
/[^[:space:]]/ { any = 1 }
/CPU_Speed_Limit|GPU_Speed_Limit/ {
    v = $2
    gsub(/[[:space:]]/, "", v)
    if (v !~ /^[0-9]+$/) { bad = 1; next }
    if (v + 0 < 100) limited = 1
}
END {
    if (bad || !any) exit 2
    if (limited) exit 1
    exit 0
}'
