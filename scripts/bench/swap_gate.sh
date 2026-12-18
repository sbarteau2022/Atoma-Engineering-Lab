#!/usr/bin/env bash
# PR-PAGED-5's swap rule (ONE_MIND.md section 6, frozen 2026-12-17), as one filter: "the sitting does not
# start above 1 GB of swap unless the owner says otherwise". Reads the output of `sysctl vm.swapusage`
# on standard input and prints `used_mib=<value as printed>`.
# 1 GB is 1024 MiB: macOS prints swap in MiB with the suffix M (`used = 1159.44M`); a G suffix is
# read as 1024 MiB a unit.
# Exit 0: used is at most 1024 MiB. Exit 1: used is above 1024 MiB. Exit 2: the input names no single
#         readable `used = <number>M|G` (empty, absent, not a number, or more than one), so the rule
#         cannot be applied; that is never read as "under the limit".
# Consumer: scripts/bench/paged5_w.sh. Test: scripts/bench/tests/test_paged5_w.sh.
# Provenance: written in this repository, 2026-12-18, for PR-PAGED-5, on the pattern of
# scripts/bench/therm_gate.sh (a recorded command's text in, an exit code out).
set -euo pipefail
awk '
{
    line = $0
    while (match(line, /used[[:space:]]*=[[:space:]]*[^[:space:]]+/)) {
        field = substr(line, RSTART, RLENGTH)
        line = substr(line, RSTART + RLENGTH)
        sub(/^used[[:space:]]*=[[:space:]]*/, "", field)
        n++
        value = field
    }
}
END {
    if (n != 1) exit 2
    unit = substr(value, length(value), 1)
    num = substr(value, 1, length(value) - 1)
    if (num !~ /^[0-9]+(\.[0-9]+)?$/ || (unit != "M" && unit != "G")) exit 2
    mib = (unit == "G") ? num * 1024 : num + 0
    printf "used_mib=%.2f\n", mib
    if (mib > 1024) exit 1
    exit 0
}'
