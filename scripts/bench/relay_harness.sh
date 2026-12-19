#!/usr/bin/env bash
# Provenance: written in this repository for RELAY-1 (evidence/review/relay-r22.txt), 2026-12-19.
# Reruns part 6 of the card: om-loop runs of six turns through `om-server relay`
# to the harness crate's protocol peer, then relay-report with the real
# Qwen3.5-0.8B tokenizer and chat template (branch fixtures/qwen35-tokenizer).
# Arm A: five well-formed shell calls, then finish; then the same run from a
# replay of the record with the peer gone. Arm B: as A, but the third call's
# arguments are cut short (not valid JSON), which the harness refuses and keeps
# in its history. (Result 1 of the card met arm B's case by accident: a quoting
# slip in this script at commit a691f8b.)
#
# The peer is a conformance fixture, NOT a model: its replies are fixed. What this
# measures is the REQUEST side only (the harness's real requests, real tool output
# in turns 2 to 6) read through this server's own text edge. Nothing about a
# model's replies is measured here.
#
# Usage: [KEEP=1] scripts/bench/relay_harness.sh [out file]
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
work="$(mktemp -d)"
pids=()
cleanup() {
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
  # KEEP=1 leaves the records and run folders in place and says where.
  if [ "${KEEP:-}" = 1 ]; then echo "kept: $work" >&2; else rm -rf "$work"; fi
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

# Shell calls whose output is real, then finish. Fields are tab-separated;
# printf's %s leaves each JSON text exactly as written here.
calls() { # the third call's arguments
  printf 'call\t%s\tshell\t%s\n' \
    c1 '{"script":"echo alpha > a.txt; ls"}' \
    c2 '{"script":"cat a.txt; wc -c a.txt"}' \
    c3 "$1" \
    c4 '{"script":"sort -r b.txt 2>&1; ls -1"}' \
    c5 '{"script":"grep -c a a.txt; echo checked"}'
  echo 'finish-call'
}
calls '{"script":"printf \"one\\ntwo\\nthree\\n\" > b.txt; ls -1"}' > "$work/script-a.txt"
calls '{"script":"printf \"one\\ntwo\\nthree\\n\" > b.txt; ls -1"' > "$work/script-b.txt"
echo 'Create two small files, read them back, and report what they hold.' > "$work/task.txt"

wait_line() { # file, needle
  for _ in $(seq 1 300); do
    if grep -q "$2" "$1" 2>/dev/null; then return 0; fi
    sleep 0.1
  done
  echo "no line with '$2' in $1:" >&2; cat "$1" >&2; return 1
}

start_relay() { # log file, then relay arguments
  local log="$1"; shift
  "$server" relay --listen 127.0.0.1:0 --edge-threads 2 --upstream-model peer-model \
    --context-window 8192 "$@" 2> "$log" &
  relay_pid=$!; pids+=($relay_pid)
  wait_line "$log" 'listening on '
  relay_addr="$(sed -n 's/.*listening on \([0-9.:]*\) .*/\1/p' "$log" | head -1)"
}
stop_relay() { kill -TERM "$relay_pid"; wait "$relay_pid" || true; }
run_loop() { # out folder
  "$loop" --endpoint "http://$relay_addr" --model peer-model --out "$1" \
    --token-ceiling 200000 "$work/task.txt" > "$1.out" 2>&1 || { cat "$1.out" >&2; exit 1; }
}
scrub() {
  sed -e "s#$work#WORK#g" -e 's#upstream=http://127.0.0.1:[0-9]*#upstream=http://127.0.0.1:PORT#'
}

live() { # arm letter
  "$peer" --script "$work/script-$1.txt" > "$work/peer-$1.out" &
  local peer_pid=$!; pids+=($peer_pid)
  wait_line "$work/peer-$1.out" '^listening '
  local peer_addr; peer_addr="$(sed -n 's/^listening //p' "$work/peer-$1.out" | head -1)"
  start_relay "$work/relay-$1.err" --upstream-url "http://$peer_addr/v1" --run-dir "$work/record-$1"
  run_loop "$work/run-$1"
  stop_relay
  kill "$peer_pid" 2>/dev/null || true
}
report() { # arm letter
  "$server" relay-verify "$work/record-$1" | scrub | grep -e '^exchanges' -e '^head' -e '^PASS'
  "$server" relay-report "$work/record-$1" --tokenizer-dir "$tok" --harness-run "$work/run-$1" \
    | scrub | grep -v -e 'upstream_ms' -e '^    log_head: ' -e '^    plan_digest: '
}

live a
live b
# Arm A again, against a replay of its record; the peer is gone.
start_relay "$work/replay.err" --replay "$work/record-a" --run-dir "$work/record-a2"
run_loop "$work/run-a2"
stop_relay

{
  echo "relay_harness: om-loop -> om-server relay -> protocol peer (a fixture, not a model)"
  echo "commit: $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates scripts || echo ' (tree differs)')"
  echo "tokenizer: fixtures/qwen35-tokenizer tokenizer/qwen3.5-0.8b ($(sha256sum "$tok/tokenizer.json" | cut -c1-16) tokenizer.json, $(sha256sum "$tok/chat_template.jinja" | cut -c1-16) chat_template.jinja)"
  echo
  echo "== ARM A: five well-formed calls, then finish"
  report a
  echo
  echo "== ARM A from a replay of its record (no peer)"
  "$server" relay-verify "$work/record-a2" | scrub | grep -e '^exchanges' -e '^PASS' -e 'mode='
  same=0
  for f in "$work"/run-a/transcript/*-request.json; do
    if cmp -s "$f" "$work/run-a2/transcript/$(basename "$f")"; then same=$((same + 1)); fi
  done
  echo "requests byte-identical to the live run's: $same of $(ls "$work"/run-a/transcript/*-request.json | wc -l)"
  for key in 'outcome: ' 'turns: ' 'tool_calls: ' 'http_exchanges: '; do
    echo "live   $(grep "^$key" "$work/run-a/run.txt")"
    echo "replay $(grep "^$key" "$work/run-a2/run.txt")"
  done
  echo
  echo "== ARM B: the third call's arguments are not valid JSON"
  report b
} > "$work/report.txt"
cat "$work/report.txt"
if [ -n "${1:-}" ]; then cp "$work/report.txt" "$1"; fi
