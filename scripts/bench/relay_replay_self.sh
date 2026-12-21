#!/usr/bin/env bash
# Provenance: written in this repository for the relay card
# (evidence/review/relay-r22.txt part 4.7, hypothesis H-RF1), 2026-12-19.
# A record replays to itself: each record given is served by `om-server relay
# --replay`, its recorded request bytes are sent again in recorded order with
# no harness, and every answer is compared with what the record holds: for an
# answer the status and the body bytes, for a fault the status and error code
# the live edge gives that fault. A recorded client_gone is the one outcome
# with no answer (the live client left with nothing; card 4.9 b): the replay
# holds it, so this script waits 2 s for an answer, counts the exchange as
# recorded when none came, and leaves, which the replay records as client_gone.
# The replay's own record must then carry the same outcome column. Nothing is
# called: a replay links no upstream.
#
# The status of each fault word is restated here on purpose, so this check
# does not read it from the code it checks.
#
# Usage: scripts/bench/relay_replay_self.sh RECORD_DIR...   (folders holding relay.log)
# Exit 0 when every exchange of every record is as recorded, else 1.
set -euo pipefail
[ "$#" -ge 1 ] || { echo "usage: $0 RECORD_DIR..." >&2; exit 2; }
root="$(git rev-parse --show-toplevel)"
work="$(mktemp -d)"
relay_pid=""
cleanup() {
  [ -n "$relay_pid" ] && kill "$relay_pid" 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT

built="$work/built.json"
(cd "$root" && cargo build --release --quiet --message-format=json -p om-server --bin om-server > "$built")
server="$(python3 - "$built" <<'PY'
import json, sys
found = None
for line in open(sys.argv[1]):
    try:
        v = json.loads(line)
    except ValueError:
        continue
    if v.get("reason") == "compiler-artifact" and v["target"]["name"] == "om-server" and v.get("executable"):
        found = v["executable"]
if not found:
    sys.exit("cargo reported no executable for om-server")
print(found)
PY
)"

fault_status() {
  case "$1" in
    timeout) echo 504 ;;
    shutdown) echo 503 ;;
    replay_miss) echo 404 ;;
    *) echo 502 ;;
  esac
}
header_field() { # record dir, key
  head -1 "$1/relay.log" | tr '\t' '\n' | sed -n "s/^$2=//p"
}
outcome_column() { # record dir
  tail -n +2 "$1/relay.log" | tr '\t' '\n' | grep '^outcome='
}

all=0; all_same=0; failed=0; n=0
for rec in "$@"; do
  n=$((n + 1))
  "$server" relay-verify "$rec" > /dev/null
  model="$(header_field "$rec" model)"
  window="$(header_field "$rec" context_window)"
  out="$work/replay-$n"; log="$work/relay-$n.err"
  "$server" relay --listen 127.0.0.1:0 --edge-threads 2 --replay "$rec" \
    --upstream-model "$model" --context-window "$window" --run-dir "$out" 2> "$log" &
  relay_pid=$!
  for _ in $(seq 1 300); do grep -q 'listening on ' "$log" && break; sleep 0.1; done
  addr="$(sed -n 's/.*listening on \([0-9.:]*\) .*/\1/p' "$log" | head -1)"
  [ -n "$addr" ] || { echo "$rec: the replay did not start:" >&2; cat "$log" >&2; exit 1; }

  total=0; same=0
  while IFS= read -r outcome; do
    total=$((total + 1))
    seq6="$(printf '%06d' "$total")"
    if [ "$outcome" = outcome=fault:client_gone ]; then
      # No answer is the recorded outcome: curl's exit 28 is its own limit.
      rc=0
      curl -s -o "$work/body" --max-time 2 -X POST \
        -H 'content-type: application/json' \
        --data-binary "@$rec/exchanges/$seq6.request.json" "http://$addr/v1/chat/completions" || rc=$?
      if [ "$rc" = 28 ]; then
        same=$((same + 1))
        # The replay writes the exchange when it sees this client gone.
        for _ in $(seq 1 50); do
          [ "$(grep -c 'outcome=' "$out/relay.log" || true)" -ge "$total" ] && break; sleep 0.1
        done
      else
        echo "  $rec exchange $total: recorded fault client_gone (no answer), replay answered (curl exit $rc)"
      fi
      continue
    fi
    code="$(curl -s -o "$work/body" -w '%{http_code}' -X POST \
      -H 'content-type: application/json' \
      --data-binary "@$rec/exchanges/$seq6.request.json" "http://$addr/v1/chat/completions")"
    case "$outcome" in
      outcome=status:*)
        if [ "$code" = "${outcome#outcome=status:}" ] && cmp -s "$work/body" "$rec/exchanges/$seq6.response.body"; then
          same=$((same + 1))
        else
          echo "  $rec exchange $total: recorded ${outcome#outcome=}, replay answered $code or another body"
        fi ;;
      outcome=fault:*)
        word="${outcome#outcome=fault:}"
        got="$(jq -r '.error.code // empty' "$work/body" 2>/dev/null || true)"
        if [ "$code" = "$(fault_status "$word")" ] && [ "$got" = "upstream_$word" ]; then
          same=$((same + 1))
        else
          echo "  $rec exchange $total: recorded fault $word, replay answered $code ${got:-no code}"
        fi ;;
      *) echo "  $rec exchange $total: outcome not read: $outcome" ;;
    esac
  done < <(outcome_column "$rec")

  kill -TERM "$relay_pid"; wait "$relay_pid" || true; relay_pid=""
  "$server" relay-verify "$out" > /dev/null
  if [ "$(outcome_column "$rec")" = "$(outcome_column "$out")" ]; then column=equal; else column=DIFFERENT; failed=1; fi
  [ "$same" = "$total" ] || failed=1
  echo "$(basename "$(dirname "$rec")")/$(basename "$rec"): $same of $total as recorded ($(outcome_column "$rec" | sed 's/^outcome=//' | sort | uniq -c | awk '{printf "%s%s %s", sep, $2, $1; sep=", "}')); the replay's outcome column: $column"
  all=$((all + total)); all_same=$((all_same + same))
done
echo "relay_replay_self: $all_same of $all exchanges as recorded, $# records"
exit "$failed"
