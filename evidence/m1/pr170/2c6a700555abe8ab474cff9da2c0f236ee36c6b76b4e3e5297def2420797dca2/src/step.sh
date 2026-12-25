#!/bin/bash
# step.sh LOG cmd...  — runs cmd in the cwd, logs conditions before and after.
L="$1"; shift
mkdir -p "$(dirname "$L")"
cond() { echo "== $(date -u +%FT%TZ) $1"; sysctl vm.swapusage; pmset -g therm 2>/dev/null; }
{ cond BEFORE; echo "== cwd $PWD head $(git rev-parse HEAD 2>/dev/null)"; echo "== cmd: $*"; } > "$L"
"$@" >> "$L" 2>&1; rc=$?
{ echo "== exit $rc"; cond AFTER; } >> "$L"
exit $rc
