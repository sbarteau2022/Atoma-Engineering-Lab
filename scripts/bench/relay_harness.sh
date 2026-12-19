#!/usr/bin/env bash
# Provenance: written in this repository for RELAY-1 (evidence/review/relay-r22.txt), 2026-12-19.
# Reruns part 6 of the card: one om-loop run of six turns through `om-server relay`
# to the harness crate's protocol peer, then the same run from a replay of the
# record, then relay-report with the real Qwen3.5-0.8B tokenizer and chat template
# (branch fixtures/qwen35-tokenizer).
#
# The peer is a conformance fixture, NOT a model: its replies are fixed. What this
# measures is the REQUEST side only (the harness's real requests, real tool output
# in turns 2 to 6) read through this server's own text edge. Nothing about a
# model's replies is measured here.
#
# Usage: scripts/bench/relay_harness.sh [out file]
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
work="$(mktemp -d)"
pids=()
cleanup() {
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
  rm -rf "$work"
}
trap cleanup EXIT

git fetch -q origin fixtures/qwen35-tokenizer
tok="$work/qwen3.5-0.8b"
mkdir -p "$tok"
for f in tokenizer.json tokenizer_config.json chat_template.jinja; do
  git show "FETCH_HEAD:tokenizer/qwen3.5-0.8b/$f" > "$tok/$f"
done

# Build the three programs and take their paths from cargo itself.
built="$work/built.json"
cargo build --release --quiet --message-format=json \
  -p om-server -p om-harness-model --bin om-server --bin om-loop --example om-protocol-peer > "$built"
exe() {
  python3 - "$built" "$1" <<'PY'
import json, sys
found = None
for line in open(sys.argv[1]):
    try:
        v = json.loads(line)
    except ValueError:
        continue
    if v.get("reason") == "compiler-artifact" and v["target"]["name"] == sys.argv[2] and v.get("executable"):
        found = v["executable"]
if not found:
    sys.exit(f"cargo reported no executable for {sys.argv[2]}")
print(found)
PY
}
server="$(exe om-server)"; loop="$(exe om-loop)"; peer="$(exe om-protocol-peer)"

# Five shell calls whose output is real, then finish. Fields are tab-separated.
printf '%s\t%s\t%s\t%s\n' \
  call c1 shell '{"script":"echo alpha > a.txt; ls"}' \
  call c2 shell '{"script":"cat a.txt; wc -c a.txt"}' \
  call c3 shell '{"script":"printf \\"one\\\\ntwo\\\\nthree\\\\n\\" > b.txt; ls -1"}' \
  call c4 shell '{"script":"sort -r b.txt"}' \
  call c5 shell '{"script":"grep -c t b.txt; echo checked"}' > "$work/script.txt"
echo 'finish-call' >> "$work/script.txt"
echo 'Create two small files, read them back, and report what they hold.' > "$work/task.txt"

wait_line() { # file, needle
  for _ in $(seq 1 300); do
    if grep -q "$2" "$1" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  echo "no line with '$2' in $1:" >&2; cat "$1" >&2; return 1
}

"$peer" --script "$work/script.txt" > "$work/peer.out" &
pids+=($!); peer_pid=$!
wait_line "$work/peer.out" '^listening '
peer_addr="$(sed -n 's/^listening //p' "$work/peer.out" | head -1)"

start_relay() { # log file, then relay arguments
  local log="$1"; shift
  "$server" relay --listen 127.0.0.1:0 --edge-threads 2 --upstream-model peer-model \
    --context-window 8192 "$@" 2> "$log" &
  relay_pid=$!; pids+=($relay_pid)
  wait_line "$log" 'listening on '
  relay_addr="$(sed -n 's/.*listening on \([0-9.:]*\) .*/\1/p' "$log" | head -1)"
}
stop_relay() { kill -TERM "$relay_pid"; wait "$relay_pid" || true; }

start_relay "$work/relay.err" --upstream-url "http://$peer_addr/v1" --run-dir "$work/record"
"$loop" --endpoint "http://$relay_addr" --model peer-model --out "$work/run" \
  --token-ceiling 200000 "$work/task.txt" > "$work/loop.out" 2>&1 || { cat "$work/loop.out" >&2; exit 1; }
stop_relay
kill "$peer_pid" 2>/dev/null || true

# The same run against a replay of the record; the peer is gone.
start_relay "$work/replay.err" --replay "$work/record" --run-dir "$work/record-2"
"$loop" --endpoint "http://$relay_addr" --model peer-model --out "$work/run-2" \
  --token-ceiling 200000 "$work/task.txt" > "$work/loop-2.out" 2>&1 || { cat "$work/loop-2.out" >&2; exit 1; }
stop_relay

{
  echo "relay_harness: om-loop -> om-server relay -> protocol peer (a fixture, not a model)"
  echo "commit: $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates scripts || echo ' (tree differs)')"
  echo "tokenizer: fixtures/qwen35-tokenizer tokenizer/qwen3.5-0.8b ($(sha256sum "$tok/tokenizer.json" | cut -c1-16) tokenizer.json, $(sha256sum "$tok/chat_template.jinja" | cut -c1-16) chat_template.jinja)"
  echo
  echo "== relay-verify (live record)"
  "$server" relay-verify "$work/record" | sed -e "s#$work#WORK#g" -e 's#upstream=http://127.0.0.1:[0-9]*#upstream=http://127.0.0.1:PORT#'
  echo
  echo "== relay-report (live record, real tokenizer, harness run joined)"
  "$server" relay-report "$work/record" --tokenizer-dir "$tok" --harness-run "$work/run" \
    | sed -e "s#$work#WORK#g" -e 's#upstream=http://127.0.0.1:[0-9]*#upstream=http://127.0.0.1:PORT#' \
    | grep -v -e 'upstream_ms' -e '^    log_head: ' -e '^    plan_digest: '
  echo
  echo "== replay (the same om-loop run against --replay of the record; no peer)"
  "$server" relay-verify "$work/record-2" | sed -e "s#$work#WORK#g" | grep -e '^exchanges' -e '^PASS' -e 'mode='
  same=0
  for f in "$work"/run/transcript/*-request.json; do
    if cmp -s "$f" "$work/run-2/transcript/$(basename "$f")"; then same=$((same + 1)); fi
  done
  echo "requests byte-identical to the live run's: $same of $(ls "$work"/run/transcript/*-request.json | wc -l)"
  for key in 'outcome: ' 'turns: ' 'tool_calls: ' 'http_exchanges: '; do
    echo "live   $(grep "^$key" "$work/run/run.txt")"
    echo "replay $(grep "^$key" "$work/run-2/run.txt")"
  done
} > "$work/report.txt"
cat "$work/report.txt"
if [ -n "${1:-}" ]; then cp "$work/report.txt" "$1"; fi
