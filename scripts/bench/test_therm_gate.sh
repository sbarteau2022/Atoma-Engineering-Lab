#!/usr/bin/env bash
# Provenance: written in this repository with scripts/bench/therm_gate.sh (PR-PAGED-1,
# ONE_MIND.md section 6); first commit ceb5bd5. No source repository.
# Tests of scripts/bench/therm_gate.sh on the forms `pmset -g therm` prints.
# The first case is the output recorded in evidence/m1/paged-sdpa/env.txt on
# 2026-12-14, on which the runner's earlier line printed VOID.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
fail=0
check() {
    local name="$1" want="$2" text="$3" got
    printf '%s\n' "$text" | ./therm_gate.sh
    got=$?
    if [ "$got" -eq "$want" ]; then
        echo "ok   $name (exit $got)"
    else
        echo "FAIL $name: exit $got, want $want"
        fail=1
    fi
}
NONE='Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded'
check "no speed-limit line, as recorded on the M1" 0 "$NONE"
check "limits at 100" 0 'CPU_Scheduler_Limit 	= 100
CPU_Available_CPUs 	= 8
CPU_Speed_Limit 	= 100
GPU_Speed_Limit 	= 100'
check "CPU limited" 1 'CPU_Speed_Limit 	= 80'
check "GPU limited" 1 'CPU_Speed_Limit 	= 100
GPU_Speed_Limit 	= 99'
check "scheduler limit with the speed limits at 100 does not void" 0 'CPU_Scheduler_Limit 	= 50
CPU_Speed_Limit 	= 100
GPU_Speed_Limit 	= 100'
check "scheduler limit alone reports no speed limit" 0 'CPU_Scheduler_Limit 	= 50'
check "unreadable value" 2 'CPU_Speed_Limit 	= hot'
check "empty output is not a reading" 2 ''
check "text with no speed-limit line reports no limit (the runner checks that pmset ran)" 0 'some other note'
check "two notes without the CPU power note report no limit" 0 'Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded'

check "a limit below 100 beside the notes still voids" 1 'Note: No thermal warning level has been recorded
CPU_Speed_Limit 	= 60'
check "whitespace only is empty" 2 '   '

# The line this replaces, kept to show the defect: it reads the recorded
# output as a failure.
old() {
    ( set -o pipefail
      echo "$1" | grep -E "CPU_Speed_Limit|GPU_Speed_Limit" | awk -F= '{if ($2+0 < 100) exit 1}' )
}
if old "$NONE"; then
    echo "FAIL the old line no longer shows the defect"
    fail=1
else
    echo "ok   the old line fails on the recorded output (the defect)"
fi
exit $fail
