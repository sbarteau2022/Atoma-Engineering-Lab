#!/usr/bin/env bash
# Provenance: written in this repository for the PR-MEM-1/PR-MEM-2 session corpus
# (ONE_MIND.md §8.4.13, DAG-3/DAG-4), 2026-12-21, after scripts/bench/relay_live.sh.
# Records ONE agent session: om-loop -> om-server relay -> a hosted API, over a read-only
# workspace (the lab repository exported at a pinned commit), with the code tools and the
# session's user turns. The prompts this records are the workload: they are later rendered
# with the served model's own chat template (om-bench mem corpus), so who wrote the replies
# does not enter the K/V question, only what the harness sent.
#
# Confinement as relay_live.sh: om-loop's shell is unconfined, so om-loop runs as `rlrun`
# with PATH only; that user's traffic is rejected except TCP to 127.0.0.1:18080-18099.
#
# Usage: scripts/bench/mem_corpus_record.sh SESSION_DIR PORT UPSTREAM_URL MODEL_ID WORKSPACE COMMIT
#   SESSION_DIR holds task.txt and turns.txt (om-loop turns v1); results go beside them.
set -euo pipefail
dir="$1"; port="$2"; url="$3"; model="$4"; ws="$5"; commit="$6"
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
server="$root/target/release/om-server"; loop="$root/target/release/om-loop"
window="${MEM_WINDOW:-32768}"
rec="$dir/record"; run="$dir/run"; scratch="$dir/scratch"
[ -f "$dir/task.txt" ] && [ -f "$dir/turns.txt" ] || { echo "missing task.txt or turns.txt in $dir" >&2; exit 2; }
rm -rf "$rec" "$run" "$scratch" "$dir/out"
install -d -o rlrun "$scratch" "$dir/out"
uid="$(id -u rlrun)"
iptables -S OUTPUT | grep -q -- "--uid-owner $uid -j REJECT" || { echo "rlrun's traffic is not dropped" >&2; exit 2; }
case "$url" in
  *nvidia*) export RL_KEY_PLACEHOLDER='nvapi-placeholder-not-a-key';;
  *) export RL_KEY_PLACEHOLDER='placeholder-not-a-key';;
esac
# --unauthenticated-listen: from 2026-12-24 a relay given a key asks for a token, or says by name
# that it does not. As before, any program here that reaches the port is served: the rules above
# hold the run's own user to the loopback, and root and that user are to be the only ones here.
"$server" relay --listen "127.0.0.1:$port" --edge-threads 2 --upstream-url "$url" \
  --upstream-model "$model" --context-window "$window" --run-dir "$rec" \
  --api-key-env RL_KEY_PLACEHOLDER --unauthenticated-listen --timeout-seconds 400 2> "$dir/relay.err" &
relay_pid=$!
trap 'kill -TERM $relay_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 100); do grep -q 'listening on ' "$dir/relay.err" && break; sleep 0.1; done
grep -q 'listening on ' "$dir/relay.err" || { cat "$dir/relay.err" >&2; exit 1; }
start=$(date -u +%FT%TZ)
set +e
( cd "$scratch" && env -i PATH=/usr/local/bin:/usr/bin:/bin \
    setpriv --reuid="$uid" --regid="$(id -g rlrun)" --clear-groups \
    "$loop" --endpoint "http://127.0.0.1:$port" --model "$model" --out "$dir/out/run" \
    --token-ceiling 400000 --max-turns 60 --max-tool-calls 80 --wall-seconds 900 \
    --model-call-seconds 300 --hooks --no-executor \
    --workspace "$ws" --workspace-commit "$commit" --code \
    --turns "$dir/turns.txt" "$dir/task.txt" ) > "$dir/loop.out" 2>&1
rc=$?
set -e
end=$(date -u +%FT%TZ)
kill -TERM $relay_pid; wait $relay_pid || true
trap - EXIT
mv "$dir/out/run" "$run"; rmdir "$dir/out" 2>/dev/null || true
{
  echo "session $(basename "$dir") model=$model window=$window workspace_commit=$commit"
  echo "commit $(git -C "$root" rev-parse --short HEAD)"
  echo "start $start end $end om-loop exit $rc"
} > "$dir/RUN.txt"
cat "$dir/RUN.txt"
