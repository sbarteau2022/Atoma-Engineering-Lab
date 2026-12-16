#!/usr/bin/env bash
# Provenance: written in this repository for packet S-6 (PR-INF-1-M1), 2026-12-16. Consumer: scripts/bench/inf1_read.py.
# One sitting of PR-INF-1-M1: om-server on MLX, mlx_lm.server and oMLX on the same requests, one server at a time.
#   scripts/bench/inf1_m1.sh <out dir>        the sitting: 5 rounds, 12 cells an arm. Refused while the block is a DRAFT.
#   scripts/bench/inf1_m1.sh <out dir> dry    one round that keeps no time: counts, refusals and texts only
#   A dry run writes no clock time, and of a server's log only our arm's manifest digest: the servers log their speeds.
# Order: the arms rotate by one each round and the checkpoint that goes first alternates. For each checkpoint each arm
# in turn passes the gate, starts its server, answers one discarded warm-up, runs its 6 cells and is stopped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT="${1:?usage: inf1_m1.sh <out dir> [dry]}"; MODE="${2:-sitting}"
case $MODE in sitting) ROUNDS=5 DRY=() ;; dry) ROUNDS=1 DRY=(dry) ;; *) echo "refused: mode $MODE" >&2; exit 2 ;; esac
[ ! -e "$OUT" ] || { echo "refused: $OUT exists" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "refused: the tree has changes, so no commit names this run" >&2; exit 2; }
if [ "$MODE" = sitting ]; then
    awk '/PREREG:PR-INF-1-M1:BEGIN/{on=1} /PREREG:PR-INF-1-M1:END/{on=0} on && /^Status:/' ONE_MIND.md | grep -q 'FROZEN' \
        || { echo "refused: PR-INF-1-M1 is not frozen, and no timed number is read before it is" >&2; exit 2; }
fi
BASE="$HOME/baselines"; MODELS="$HOME/models"; PORT=4811
export OM_MLX_ROOT="${OM_MLX_ROOT:-$BASE/mlx-lm/lib/python3.12/site-packages/mlx}" HF_HUB_OFFLINE=1
export INF1_OMLX_KEY_FILE="$BASE/omlx_api_key"
cargo build --release --offline -p om-server --features mlx
OURS="${CARGO_TARGET_DIR:-target}/release/om-server"
mkdir -p "$OUT/servers" "$OUT/runs"; OUT=$(cd "$OUT" && pwd)
W=$(mktemp -d); PID=
trap '[ -z "$PID" ] || kill "$PID" 2> /dev/null || true; rm -rf "$W"' EXIT
git show 651cb11:ONE_MIND.md > "$W/prompts"

state() {
    echo "=== $1 ==="; [ "$MODE" = dry ] || date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.loadavg vm.swapusage; pmset -g batt; pmset -g therm
    echo "busiest:"; ps -Aro pcpu=,rss=,comm= | awk 'NR <= 5' | sed "s|$HOME|~|g"
}
apps() { ps -Axo comm= | grep -o '^/Applications/[^/]*\.app' | sort -u | tr '\n' ' '; }
{
    echo "mode=$MODE commit=$(git rev-parse HEAD)"; sw_vers; uname -srm; sysctl hw.model hw.memsize
    shasum -a 256 "$OURS" "$W/prompts" "$MODELS"/Qwen3.5-0.8B-{8,4}bit/model.safetensors
    "$BASE/mlx-lm/bin/python" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'
    echo "omlx $("$BASE/omlx/bin/omlx" --version)"
    echo "oMLX settings file, the parts that govern a request (no key, no account):"
    python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1]))
for k in ("version", "server", "model", "memory", "scheduler", "cache", "sampling"): print(k, json.dumps(d.get(k), sort_keys=True))' \
        "$HOME/.omlx/settings.json" | sed "s|$HOME|~|g"
    echo "mlx_lm.server options and defaults:"; "$BASE/mlx-lm/bin/mlx_lm.server" --help
} | sed "s|$HOME|~|g" > "$OUT/env.txt"

start() { # arm width round -> PID, MODEL
    local m="$MODELS/Qwen3.5-0.8B-${2}bit" tag="r$3-${2}bit-$1" cmd
    MODEL="Qwen3.5-0.8B-${2}bit"
    case $1 in
        ours) cmd=("$OURS" --listen "127.0.0.1:$PORT" --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$RUNS/$tag") ;;
        mlxlm) cmd=("$BASE/mlx-lm/bin/mlx_lm.server" --model "$m" --host 127.0.0.1 --port $PORT --prompt-cache-size 0)
            MODEL=default_model ;;
        omlx) cmd=("$BASE/omlx/bin/omlx" serve --model-dir "$MODELS" --host 127.0.0.1 --port $PORT --memory-guard aggressive) ;;
    esac
    echo "$tag: ${cmd[*]}" | sed "s|$HOME|~|g" >> "$OUT/commands.txt"
    # By environment, so that the key is in no process list. R-010 and R-011 gave the same key as --api-key.
    if [ "$1" = omlx ]; then export OMLX_API_KEY; OMLX_API_KEY=$(cat "$INF1_OMLX_KEY_FILE"); fi
    ! nc -z 127.0.0.1 $PORT 2> /dev/null || { echo "refused: port $PORT is in use" >&2; exit 1; }
    "${cmd[@]}" > "$W/server.log" 2>&1 &
    PID=$!; unset OMLX_API_KEY
    for _ in $(seq 600); do
        nc -z 127.0.0.1 $PORT 2> /dev/null && return 0
        kill -0 "$PID" 2> /dev/null || break
        sleep 0.5
    done
    # A server that does not start is the result of its cells: the client writes the refused connections down.
    echo "$tag did not open its port" | tee -a "$OUT/commands.txt" >&2; tail -5 "$W/server.log" >&2
}
stop() { # tag
    footprint "$PID" 2> /dev/null | grep 'phys_footprint' | sed "s/^/$1 /" >> "$OUT/footprint.txt" \
        || echo "$1 no footprint: the server had ended" >> "$OUT/footprint.txt"
    kill "$PID" 2> /dev/null || true
    for _ in $(seq 240); do kill -0 "$PID" 2> /dev/null || break; sleep 0.5; done
    ! kill -0 "$PID" 2> /dev/null || { echo "refused: $1 did not stop in 120 s" >&2; exit 1; }
    wait "$PID" || echo "$1 exit $?" >> "$OUT/commands.txt"
    PID=
    # Whatever a server wrote, the key must not reach a file that is committed.
    KEY=$(cat "$INF1_OMLX_KEY_FILE") python3 -I -c 'import os, sys
t = sys.stdin.read().replace(os.environ["KEY"], "<key>").replace(os.environ["HOME"], "~"); print(t[-20000:], end="")' \
        < "$W/server.log" > "$W/clean.log"
    if [ "$MODE" = dry ]; then grep '^om-server: manifest digest' "$W/clean.log" > "$OUT/servers/$1.log" || true
    else cp "$W/clean.log" "$OUT/servers/$1.log"; fi
}

RUNS="$OUT/runs"; ARMS=(ours mlxlm omlx)
for r in $(seq 0 $((ROUNDS - 1))); do
    if [ $((r % 2)) -eq 0 ]; then WIDTHS=(8 4); else WIDTHS=(4 8); fi
    for q in "${WIDTHS[@]}"; do
        for i in 0 1 2; do
            a=${ARMS[$(((i + r) % 3))]}; tag="r$r-${q}bit-$a"
            if [ "$MODE" = sitting ]; then
                scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed before $tag" >&2; exit 1; }
            fi
            state "before $tag" >> "$OUT/states.txt"; echo "$tag $(apps)" >> "$OUT/apps.txt"
            start "$a" "$q" "$r"
            ask() { python3 -I scripts/bench/inf1_client.py "$a" $PORT "$MODEL" "$W/prompts" "$1" "$2" "$tag $1 $2" ${DRY[@]+"${DRY[@]}"}; }
            ask 4000 warmup >> "$OUT/warmups.jsonl"
            for size in 4000 16000; do for n in 1 2 4; do ask $size $n >> "$OUT/raw.jsonl"; done; done
            state "after $tag" >> "$OUT/states.txt"
            RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
            echo "$tag therm $RC" >> "$OUT/therm.txt"
            stop "$tag"
            echo "$tag done"
        done
    done
done
# Our arm's run records, replayed after the last timed request. The records stay in $OUT/runs and are not committed.
BAD=0
for log in "$OUT"/servers/*-ours.log; do
    tag=$(basename "$log" .log); q=${tag#*-}; q=${q%%-*}
    digest=$(sed -n 's/^om-server: manifest digest //p' "$log")
    if "$OURS" verify-run --engine mlx --model "$MODELS/Qwen3.5-0.8B-$q" --run-dir "$RUNS/$tag" \
        --manifest-digest "${digest:-none}" > "$W/verify" 2>&1; then R=verified; else R=FAILED; BAD=1; fi
    echo "$tag $R $(tail -1 "$W/verify")" | sed "s|$HOME|~|g" >> "$OUT/verify-run.txt"
done
# A reply's error text comes from the server and goes to raw.jsonl unscrubbed, so look for the key in every file.
# Read with -f so the key is in no process list. (Added by the certifier.)
! grep -rqF -f "$INF1_OMLX_KEY_FILE" "$OUT" || { echo "refused: the oMLX key is in a file of $OUT; nothing is committed" >&2; exit 1; }
python3 -I scripts/bench/inf1_read.py "$OUT" | tee "$OUT/summary.txt"
[ "$BAD" -eq 0 ] || { echo "a run record of ours did not verify, see $OUT/verify-run.txt" >&2; exit 1; }
