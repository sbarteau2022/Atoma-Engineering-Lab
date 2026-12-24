#!/usr/bin/env bash
# Provenance: written in this repository for RELAY-LIVE (evidence/review/relay-r22.txt
# part 4.6), 2026-12-19. One live run: om-loop -> om-server relay -> a hosted API.
#
# Runs as root in a cloud container whose environment proxy injects the provider key
# into the Authorization header (no key is in any variable, file or record here; the
# relay is given a placeholder through --api-key-env). om-loop's shell tool is
# unconfined, so om-loop runs as the unprivileged user `rlrun` with PATH only, in an
# empty scratch folder; that user's traffic is dropped except TCP to 127.0.0.1:18080,
# the relay (card 4.6 f). The relay runs as root.
#
# RELAY_TIMEOUT=S sets the relay's --timeout-seconds (default 300).
# Usage: scripts/bench/relay_live.sh LABEL T1|T2 UPSTREAM_URL MODEL_ID CONTEXT_WINDOW OUTROOT
set -euo pipefail
label="$1"; task="$2"; url="$3"; model="$4"; window="$5"; outroot="$6"
root="$(git rev-parse --show-toplevel)"
server="$root/target/release/om-server"; loop="$root/target/release/om-loop"
port=18080
dir="$outroot/$label-$task"
mkdir -p "$dir"
rec="$dir/record"; run="$dir/run"; scratch="$dir/scratch"
rm -rf "$rec" "$run" "$scratch"
install -d -o rlrun "$scratch" "$dir/loop"
case "$task" in
  T1) echo 'Create two small files, read them back, and report what they hold.' > "$dir/loop/task.txt"; extra=();;
  T2) echo 'Run the shell command `sleep 15` four times, each in its own call, then call finish and say how many ran.' > "$dir/loop/task.txt"; extra=(--wall-seconds 60);;
  *) echo "task must be T1 or T2" >&2; exit 2;;
esac

# The confinement this run depends on (card 4.6 f); refuse to run without it.
uid="$(id -u rlrun)"
iptables -S OUTPUT | grep -q -- "--uid-owner $uid -j REJECT" || { echo "rlrun's traffic is not dropped" >&2; exit 2; }

# Placeholder in the key's format; the proxy replaces the header.
case "$url" in
  *nvidia*) export RL_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key';;
  *) export RL_KEY_PLACEHOLDER='placeholder-not-a-key';;
esac
# --unauthenticated-listen: from 2026-12-24 a relay given a key asks for a token, or says by name
# that it does not. As before, any program here that reaches the port is served: the rules above
# hold the run's own user to the loopback, and root and that user are to be the only ones here.
"$server" relay --listen "127.0.0.1:$port" --edge-threads 2 --upstream-url "$url" \
  --upstream-model "$model" --context-window "$window" --run-dir "$rec" \
  --api-key-env RL_KEY_PLACEHOLDER --unauthenticated-listen --timeout-seconds "${RELAY_TIMEOUT:-300}" 2> "$dir/relay.err" &
relay_pid=$!
trap 'kill -TERM $relay_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 100); do grep -q 'listening on ' "$dir/relay.err" && break; sleep 0.1; done
grep -q 'listening on ' "$dir/relay.err" || { cat "$dir/relay.err" >&2; exit 1; }

start=$(date -u +%FT%TZ)
set +e
( cd "$scratch" && env -i PATH=/usr/local/bin:/usr/bin:/bin \
    setpriv --reuid="$uid" --regid="$(id -g rlrun)" --clear-groups \
    "$loop" --endpoint "http://127.0.0.1:$port" --model "$model" --out "$dir/loop/out" \
    --token-ceiling 200000 "${extra[@]}" "$dir/loop/task.txt" ) > "$dir/loop.out" 2>&1
rc=$?
set -e
end=$(date -u +%FT%TZ)
kill -TERM $relay_pid; wait $relay_pid || true
trap - EXIT
mv "$dir/loop/out" "$run"
{
  echo "run $label $task model=$model window=$window"
  echo "commit $(git -C "$root" rev-parse --short HEAD)"
  echo "start $start end $end om-loop exit $rc"
} > "$dir/RUN.txt"
cat "$dir/RUN.txt"
