#!/usr/bin/env bash
# Provenance: written in this repository for the first live pass of the labelled track
# PR-HAR-1-API (evidence/harness/har1-api/PREREG.txt), 2026-12-21. One model, arm OM-A,
# PILOT bucket 0 of set M: scripts/har1/adapter.py run per entry, through `om-server relay`.
#
# Chain: om-loop -> the adapter's counting relay (scripts/har1/proxy.py, loopback)
#        -> om-server relay (loopback :18080, one record per entry) -> the hosted API.
# Runs as root in a cloud container whose environment proxy injects the provider key
# into the Authorization header. No key is in any variable, file or record here: om-loop
# gets no key, and om-server relay gets a placeholder through --api-key-env.
# om-loop offers an unconfined shell, so the adapter (and every child: proxy.py,
# om-loop, the tool server) runs as `rlrun` with PATH only. That user's traffic is
# REJECTED except loopback, and loopback to the environment proxy's port is REJECTED
# too (the proxy listens on loopback). Only om-server relay, as root, reaches the host.
#
# Usage: scripts/bench/har1_api_pass.sh LABEL UPSTREAM_URL MODEL_ID CONTEXT_WINDOW OUTROOT [ENTRY...]
#   With no ENTRY, every set-M bucket-0 entry the manifest keeps, in manifest order.
# Needs: HAR1_SUITE (unpacked wheel), HAR1_SUITE_PYTHON (set-M venv made with --copies),
#        HAR1_OM_LOOP, HAR1_OM_SERVER (built with feature upstream-tls, from 2026-12-24 or later:
#        an earlier one refuses --unauthenticated-listen), all readable by rlrun.
# HAR1_RUN_ARGS (optional, word-split) is appended to `adapter.py run`, e.g.
#   "--context-window 1048576 --max-output-tokens 4096" (pass 2).
set -euo pipefail
label="$1"; url="$2"; model="$3"; window="$4"; outroot="$5"; shift 5
root="$(git rev-parse --show-toplevel)"
manifest="$root/evidence/harness/har1-api/MANIFEST"
port=18080
uid="$(id -u rlrun)"; gid="$(id -g rlrun)"

# The confinement this pass depends on; refuse to run without it.
proxy_port="${HTTPS_PROXY##*:}"; proxy_port="${proxy_port%%/*}"
iptables -S OUTPUT | grep -q -- "-o lo -p tcp -m owner --uid-owner $uid -m tcp --dport $proxy_port -j REJECT" \
  || { echo "rlrun may reach the environment proxy on port $proxy_port" >&2; exit 2; }
iptables -S OUTPUT | grep -q -- "--uid-owner $uid -j REJECT" || { echo "rlrun's traffic is not dropped" >&2; exit 2; }

if [ "$#" -eq 0 ]; then
  mapfile -t entries < <(python3 -I -B - "$manifest" <<'PY'
import sys
for line in open(sys.argv[1], encoding="utf-8"):
    f = line.split()
    # task <id> set <set> bucket <n> pool <pool>
    if len(f) >= 8 and f[0] == "task" and f[3] == "M" and f[5] == "0":
        print(f[1])
PY
)
else
  entries=("$@")
fi
echo "entries: ${#entries[@]}"

case "$url" in
  *nvidia*) export RL_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key';;
  *) export RL_KEY_PLACEHOLDER='placeholder-not-a-key';;
esac
results="$outroot/$label/results"; records="$outroot/$label/relay"
install -d -o rlrun "$outroot/$label" "$results"
mkdir -p "$records"
for eid in "${entries[@]}"; do
  rec="$records/$eid"
  [ -e "$rec" ] && { echo "$eid: $rec exists, skipped"; continue; }
  mkdir -p "$rec"
  # --unauthenticated-listen: from 2026-12-24 a relay given a key asks for a token, or says by name
  # that it does not. As before, any program here that reaches the port is served: the rules above
  # hold the run's own user to the loopback, and root and that user are to be the only ones here.
  "$HAR1_OM_SERVER" relay --listen "127.0.0.1:$port" --edge-threads 2 --upstream-url "$url" \
    --upstream-model "$model" --context-window "$window" --run-dir "$rec/record" \
    --api-key-env RL_KEY_PLACEHOLDER --unauthenticated-listen --timeout-seconds "${RELAY_TIMEOUT:-1800}" 2> "$rec/relay.err" &
  relay_pid=$!
  trap 'kill -TERM $relay_pid 2>/dev/null || true' EXIT
  for _ in $(seq 1 100); do grep -q 'listening on ' "$rec/relay.err" && break; sleep 0.1; done
  grep -q 'listening on ' "$rec/relay.err" || {
    # Out of the way, or the next pass would skip the entry as recorded.
    cat "$rec/relay.err" >&2; mv "$rec" "$rec.not-started-$(date -u +%Y%m%dT%H%M%SZ)"; exit 1; }
  start=$(date -u +%FT%TZ)
  set +e
  ( cd "$outroot/$label" && env -i PATH=/usr/local/bin:/usr/bin:/bin \
      setpriv --reuid="$uid" --regid="$gid" --clear-groups \
      python3 -I -B "$root/scripts/har1/adapter.py" run \
        --suite "$HAR1_SUITE" --suite-python "$HAR1_SUITE_PYTHON" --manifest "$manifest" \
        --entry "$eid" --arm OM-A --om-loop "$HAR1_OM_LOOP" --endpoint "http://127.0.0.1:$port" \
        --model "$model" --results "$results" --track PR-HAR-1-API ${HAR1_RUN_ARGS:-} ) > "$rec/adapter.out" 2>&1
  rc=$?
  set -e
  end=$(date -u +%FT%TZ)
  kill -TERM $relay_pid; wait $relay_pid || true
  trap - EXIT
  echo "$eid start $start end $end adapter exit $rc" | tee "$rec/RUN.txt"
done
