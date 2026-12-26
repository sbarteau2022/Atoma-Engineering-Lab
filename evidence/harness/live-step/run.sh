#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-25, for LIVE-STEP (PREREG.txt beside it).
#
# Builds nothing: it uses target/release's om-server (feature upstream-tls), om-loop and om-report.
# The machine's proxy puts the provider's key into the Authorization header; the relay is given a
# placeholder and no key is in a variable, file or record here. The model's commands run in the jail
# with no network, so they do not reach the relay.
#
# Usage: evidence/harness/live-step/run.sh OUTDIR [team]   (a new directory; `team` runs only T)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(git -C "$here" rev-parse --show-toplevel)"
bin="$root/target/release"
mkdir "$1"; out="$(cd "$1" && pwd)"
model="${LIVE_STEP_MODEL:-qwen/qwen4-35b-a3b}"
port=18080
export LIVE_STEP_PLACEHOLDER='nvapi-placeholder-not-a-key'

"$bin/om-server" relay --listen 127.0.0.1:$port --edge-threads 4 \
  --upstream-url https://integrate.api.nvidia.com/v1 --upstream-model "$model" \
  --context-window 131072 --run-dir "$out/relay" --api-key-env LIVE_STEP_PLACEHOLDER \
  --unauthenticated-listen --timeout-seconds 330 2> "$out/relay.err" &
relay=$!
trap 'kill -TERM $relay 2>/dev/null || true' EXIT
for _ in $(seq 100); do grep -q 'listening on ' "$out/relay.err" && break; sleep 0.1; done
grep -q 'listening on ' "$out/relay.err" || { cat "$out/relay.err" >&2; exit 1; }

commit=0000000000000000000000000000000000000001
common=(--endpoint "http://127.0.0.1:$port" --model "$model" --context-window 131072
  --token-ceiling 400000 --max-turns 40 --max-output-tokens 4096 --temperature-milli 0 --offline-shell
  --tap --whole-replies --keep-steps)
rules='Make the module do what its documentation text says, and only that. Run `python3 -B -m unittest discover -s tests` to see the tests. Do not change the tests. Call finish when the work is done.'

say() { printf '%s\n' "$*" | tee -a "$out/RESULT.txt"; }
tests() { (cd "$1" && python3 -B -m unittest discover -s tests 2>&1 | tail -1); }
twice() { # RUN NAME: the report, compiled twice
  "$bin/om-report" compile "$1" --out "$out/$2-report" > /dev/null
  "$bin/om-report" compile "$1" --out "$out/$2-report-2" > /dev/null
  diff -r "$out/$2-report" "$out/$2-report-2" > /dev/null && say "$2: report the same twice"
}
turns() { # RUN NAME: every turn opened with its files
  "$bin/om-loop" step "$1" > "$out/$2-turns.txt"
  n=$(wc -l < "$out/$2-turns.txt")
  for i in $(seq "$n"); do
    "$bin/om-loop" step "$1" "$i" --out "$out/$2-at/$i" > "$out/$2-at-$i.txt"
    grep -q 'request 1: sha256=' "$out/$2-at-$i.txt" || say "$2: turn $i shows no request"
  done
  say "$2: $n turns, each opened"
}

say "commit $(git -C "$root" rev-parse --short=12 HEAD) model $model start $(date -u +%FT%TZ)"
if [ "${2:-all}" = all ]; then
mkdir "$out/S" "$out/S/run" && chmod 700 "$out/S/run"
cp -r "$here/start" "$out/S/run/work"
printf 'textkit/wrap.py and textkit/table.py are wrong. %s\n' "$rules" > "$out/task.txt"
rc=0; (cd "$out/S" && "$bin/om-loop" "${common[@]}" --wall-seconds 600 --out run "$out/task.txt") \
  > "$out/S.out" 2>&1 || rc=$?
say "S: exit $rc, $(grep '^outcome:' "$out/S/run/run.txt"), tests: $(tests "$out/S/run/work")"
twice "$out/S/run" S
turns "$out/S/run" S

mid=$(( ($(wc -l < "$out/S-turns.txt") + 1) / 2 )); [ "$mid" -ge 2 ] || mid=2
rc=0; mkdir "$out/F"; (cd "$out/F" && "$bin/om-loop" "${common[@]}" --wall-seconds 600 --out run \
  --from "$out/S/run" --from-turn "$mid" "$out/task.txt") > "$out/F.out" 2>&1 || rc=$?
say "F: from turn $mid, exit $rc, $(grep '^outcome:' "$out/F/run/run.txt"), tests: $(tests "$out/F/run/work")"
say "F: $(grep '^from:' "$out/F/run/run.txt")"
twice "$out/F/run" F
turns "$out/F/run" F
fi

"$bin/om-loop" manifest --workspace "$here/start" --workspace-commit $commit "$out/base.manifest" > "$out/manifest.out"
base=$(sha256sum "$out/base.manifest" | cut -d' ' -f1)
printf 'om-decomposition v1\nbase %s\nslice table\ninterior textkit/table.py\nslice wrap\ninterior textkit/wrap.py\n' "$base" > "$out/plan.decomp"
{
  printf 'om-loop dispatch template v2\nwall-seconds 600\n'
  for a in "${common[@]}" --wall-seconds 540; do printf 'arg %s\n' "$a"; done
  for m in table wrap; do
    t="textkit/$m.py is wrong. $rules Change no other file; tests/test_$m.py has its tests."
    printf 'task %s %s\n%s\n' "$m" "${#t}" "$t"
  done
} > "$out/template.txt"
printf '%s\n' 'om-loop dispatch coord v1' 'repeat-window 8' 'repeat-count 3' 'failing-streak 4' \
  'grace-turns 3' 'envelope none' 'answerer rule' 'redesign-bound 4' 'wait-ms 30000' \
  'on-silence own' 'max-redesigns 2' 'same-approach 2' 'nudges on' > "$out/coord.txt"
rc=0; "$bin/om-loop" dispatch --workspace "$here/start" --workspace-commit $commit \
  --decomposition "$out/plan.decomp" --template "$out/template.txt" --out "$out/T" --parallel 2 \
  --coord "$out/coord.txt" > "$out/T.out" 2>&1 || rc=$?
say "T: exit $rc, tests: $([ -d "$out/T/merged" ] && tests "$out/T/merged" || echo 'no merge')"
"$bin/om-loop" dispatch verify "$out/T" > "$out/T-verify.txt" && say "T: the record verifies"
twice "$out/T" T
for m in table wrap; do turns "$out/T/slices/$m/run" "T-$m"; done

kill -TERM $relay; wait $relay || true; trap - EXIT
"$bin/om-server" relay-verify "$out/relay" > "$out/relay-verify.txt" && say "relay: the record verifies"
say "end $(date -u +%FT%TZ)"
