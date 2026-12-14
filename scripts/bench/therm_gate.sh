#!/usr/bin/env bash
# The thermal rule of PR-PAGED-1 (ONE_MIND.md section 6), as one filter.
# Reads the output of `pmset -g therm` on standard input.
# Exit 0: no CPU or GPU speed limit below 100 is reported. Output that names
#         no speed limit at all ("No CPU power status has been recorded")
#         is this case: the block records it and it does not void a sitting.
# Exit 1: a CPU_Speed_Limit or GPU_Speed_Limit below 100 is reported.
# Exit 2: a speed-limit line whose value is not a number, or output that holds
#         neither a speed-limit line nor the "No CPU power status" note (empty
#         output, an error text). Such output was not a reading of the thermal
#         state, and a check that was not evaluated is not a check that passed.
# Consumer: scripts/bench/paged_sdpa_m1.sh. Test: scripts/bench/test_therm_gate.sh.
# Provenance: written in this repository, 2026-12-14, replacing a grep under
# pipefail that failed on output with no speed-limit line.
set -euo pipefail
awk -F= '
/No CPU power status has been recorded/ { seen = 1 }
/CPU_Speed_Limit|GPU_Speed_Limit/ {
    seen = 1
    v = $2
    gsub(/[[:space:]]/, "", v)
    if (v !~ /^[0-9]+$/) { bad = 1; next }
    if (v + 0 < 100) limited = 1
}
END {
    if (bad || !seen) exit 2
    if (limited) exit 1
    exit 0
}'
