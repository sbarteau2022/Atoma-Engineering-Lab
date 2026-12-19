#!/usr/bin/env bash
# Provenance: written in this repository for RELAY-LIVE (evidence/review/relay-r22.txt
# part 4.6 g, H-RL10), 2026-12-19. Re-drives om-loop against `om-server relay --replay`
# of a kept live record (no host is called) and compares the requests byte for byte.
# Confinement as scripts/bench/relay_live.sh: om-loop runs as `rlrun`, PATH only, in an
# empty scratch folder, and the recorded scripts the model wrote are executed again there.
#
# Usage: scripts/bench/relay_live_replay.sh RUNDIR   (a folder relay_live.sh wrote)
set -euo pipefail
dir="$1"
root="$(git rev-parse --show-toplevel)"
server="$root/target/release/om-server"; loop="$root/target/release/om-loop"
port=18080
read -r _ _ _ modelkv windowkv < <(head -1 "$dir/RUN.txt")
model="${modelkv#model=}"; window="${windowkv#window=}"
task="$(sed -n '1s/^run [^ ]* \(T[12]\).*/\1/p' "$dir/RUN.txt")"
extra=(); [ "$task" = T2 ] && extra=(--wall-seconds 60)
rec2="$dir/replay-record"; run2="$dir/replay-run"; scratch="$dir/replay-scratch"
rm -rf "$rec2" "$run2" "$scratch" "$dir/rloop"
install -d -o rlrun "$scratch" "$dir/rloop"
uid="$(id -u rlrun)"
iptables -S OUTPUT | grep -q -- "--uid-owner $uid -j REJECT" || { echo "rlrun's traffic is not dropped" >&2; exit 2; }
"$server" relay --listen "127.0.0.1:$port" --edge-threads 2 --replay "$dir/record" \
  --upstream-model "$model" --context-window "$window" --run-dir "$rec2" 2> "$dir/replay-relay.err" &
relay_pid=$!
trap 'kill -TERM $relay_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 100); do grep -q 'listening on ' "$dir/replay-relay.err" && break; sleep 0.1; done
set +e
( cd "$scratch" && env -i PATH=/usr/local/bin:/usr/bin:/bin \
    setpriv --reuid="$uid" --regid="$(id -g rlrun)" --clear-groups \
    "$loop" --endpoint "http://127.0.0.1:$port" --model "$model" --out "$dir/rloop/out" \
    --token-ceiling 200000 "${extra[@]}" "$dir/loop/task.txt" ) > "$dir/replay-loop.out" 2>&1
set -e
kill -TERM $relay_pid; wait $relay_pid || true
trap - EXIT
mv "$dir/rloop/out" "$run2"
same=0; total=0
for f in "$dir"/run/transcript/*-request.json; do
  total=$((total + 1))
  if cmp -s "$f" "$run2/transcript/$(basename "$f")"; then same=$((same + 1)); fi
done
echo "replay $(basename "$dir"): requests byte-identical to the live run's: $same of $total (replay sent $(ls "$run2"/transcript/*-request.json 2>/dev/null | wc -l))"
for key in 'outcome: ' 'turns: ' 'tool_calls: ' 'http_exchanges: '; do
  echo "  live   $(grep "^$key" "$dir/run/run.txt")"
  echo "  replay $(grep "^$key" "$run2/run.txt")"
done
