#!/bin/bash
# usage: step.sh LOGFILE cmd...   records swap/therm before/after, tees output, records exit code
log="$1"; shift
{ echo "== $(date -u +%FT%TZ) BEFORE"; sysctl vm.swapusage; pmset -g therm; echo "== cwd $(pwd) head $(git rev-parse HEAD 2>/dev/null)"; echo "== cmd: $*"; } >> "$log"
"$@" >> "$log" 2>&1; rc=$?
{ echo "== exit $rc"; echo "== $(date -u +%FT%TZ) AFTER"; sysctl vm.swapusage; pmset -g therm; } >> "$log"
exit $rc
