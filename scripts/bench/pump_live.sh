#!/usr/bin/env bash
# Packet PUMP-1, ledger R-041: live requests against the reference backend,
# one process per arm. Prints one PUMP_LIVE_RESULT line per arm and repeat.
# Usage: scripts/bench/pump_live.sh <repeats> <live count>...
# Provenance: written in this repository (2026-12-18, packet PUMP-1). No
# source file is carried.
# Linux only (reads /proc/self/status). Run from the repository root.
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "usage: $0 <repeats> <live count>..." >&2
  exit 2
fi
repeats="$1"
shift
cargo test -q --release -p om-server --test reference --no-run
for n in "$@"; do
  for r in $(seq 1 "$repeats"); do
    PUMP_LIVE="$n" cargo test -q --release -p om-server --test reference \
      pump_live_load_measure -- --ignored --nocapture --test-threads=1 2>&1 \
      | grep '^PUMP_LIVE_RESULT' | sed "s/^/repeat=$r /"
  done
done
