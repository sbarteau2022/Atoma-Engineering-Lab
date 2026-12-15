#!/usr/bin/env bash
# Provenance: written in this repository for batch V3, 2026-12-15; the limits are those of the
# PR-PAGED-1 runner (scripts/bench/paged_sdpa_m1.sh). Consumers: paged_decode_split.sh, bus_share.sh.
# The gate before a timed sitting on the M1: AC power, 1-minute load under 3.0, GPU under 10
# percent, and scripts/bench/therm_gate.sh. A refusal is written to the log and the gate is asked
# again every 30 seconds, for at most the minutes given. Exit 0 passed, 1 never passed.
# Usage: m1_gate.sh <log file> <minutes>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
LOG="$1"
END=$(( $(date +%s) + $2 * 60 ))
while :; do
    WHY=""
    pmset -g batt | grep "AC Power" > /dev/null || WHY="not on AC power; "
    LOAD=$(sysctl -n vm.loadavg | awk '{print $2}')
    awk -v l="$LOAD" 'BEGIN { exit !(l < 3.0) }' || WHY="${WHY}load $LOAD is not under 3.0; "
    GPU=$(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"[[:space:]]*=[[:space:]]*[0-9]*' | head -n1 | awk -F= '{print $2+0}')
    if [ -z "$GPU" ]; then WHY="${WHY}GPU utilization is unreadable; "
    elif [ "$GPU" -ge 10 ]; then WHY="${WHY}GPU at ${GPU} percent; "; fi
    RC=0
    pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
    [ "$RC" -eq 0 ] || WHY="${WHY}therm_gate exit $RC; "
    if [ -z "$WHY" ]; then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) PASSED load=$LOAD gpu=$GPU" >> "$LOG"
        exit 0
    fi
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) REFUSED $WHY" >> "$LOG"
    [ "$(date +%s)" -lt "$END" ] || exit 1
    sleep 30
done
