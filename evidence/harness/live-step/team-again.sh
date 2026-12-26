#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-25, for run 4 of LIVE-STEP (PREREG.txt beside it).
#
# Starts the team of an earlier run.sh again from a turn of one agent. Like run.sh it builds nothing and
# holds no key.
#
# Usage: evidence/harness/live-step/team-again.sh PREV-OUTDIR AGENT TURN OUTDIR   (a new directory)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
bin="$(git -C "$here" rev-parse --show-toplevel)/target/release"
prev="$(cd "$1" && pwd)"
mkdir "$4"; out="$(cd "$4" && pwd)"
model="${LIVE_STEP_MODEL:-qwen/qwen4-35b-a3b}"
export LIVE_STEP_PLACEHOLDER='nvapi-placeholder-not-a-key'

"$bin/om-server" relay --listen 127.0.0.1:18080 --edge-threads 4 \
  --upstream-url https://integrate.api.nvidia.com/v1 --upstream-model "$model" \
  --context-window 131072 --run-dir "$out/relay" --api-key-env LIVE_STEP_PLACEHOLDER \
  --unauthenticated-listen --timeout-seconds 330 2> "$out/relay.err" &
relay=$!
trap 'kill -TERM $relay 2>/dev/null || true' EXIT
for _ in $(seq 100); do grep -q 'listening on ' "$out/relay.err" && break; sleep 0.1; done
grep -q 'listening on ' "$out/relay.err" || { cat "$out/relay.err" >&2; exit 1; }

say() { printf '%s\n' "$*" | tee -a "$out/RESULT.txt"; }
say "model $model start $(date -u +%FT%TZ)"
rc=0; "$bin/om-loop" dispatch --from "$prev/T" --from-agent "$2" --from-turn "$3" \
  --workspace "$here/start" --out "$out/T" --parallel 2 > "$out/T.out" 2>&1 || rc=$?
say "exit $rc"; cat "$out/T/from.txt" | tee -a "$out/RESULT.txt"
grep '^slice\|^merge' "$out/T/dispatch.txt" | cut -c1-160 | tee -a "$out/RESULT.txt"
[ -d "$out/T/merged" ] && say "tests: $(cd "$out/T/merged" && python3 -B -m unittest discover -s tests 2>&1 | tail -1)"
"$bin/om-loop" dispatch verify "$out/T" > "$out/T-verify.txt" && say "the record verifies"
for i in 1 2; do "$bin/om-report" compile "$out/T" --out "$out/report-$i" > /dev/null; done
diff -r "$out/report-1" "$out/report-2" > /dev/null && say "report the same twice"

kill -TERM $relay; wait $relay || true; trap - EXIT
"$bin/om-server" relay-verify "$out/relay" > "$out/relay-verify.txt" && say "relay: the record verifies"
say "end $(date -u +%FT%TZ)"
