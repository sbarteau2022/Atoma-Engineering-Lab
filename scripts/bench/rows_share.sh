#!/usr/bin/env bash
# Probe SHARE (ONE_MIND.md 8.4.28): what each part of a decode step costs inside a running step, for om-server and for
# mlx_lm.server on the same requests. Provenance: written in this repository, 2026-12-22. Reader: rows_share.py.
# One server start per arm and part. A part is computed twice and its second result thrown away, so replies keep their
# text and the step gets longer by what the part costs. om-server is built from this commit with rows_share.patch
# applied in a tree of its own; the patch is never on main.
# Usage: OM_MLX_ROOT=<mlx> scripts/bench/rows_share.sh <out dir>   (the M1; untimed look, not a certified run)
#   STREAMS  the widths of the runs, 1 4 by default; the largest is also --max-running
#   BASE   holds mlx-lm/bin/python (default ~/baselines)     MODELS  holds Qwen3.5-0.8B-{8,4}bit (default ~/models)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] && [ -n "${OM_MLX_ROOT:-}" ] || { echo "usage: OM_MLX_ROOT=<mlx> $0 <out dir>" >&2; exit 2; }
BASE=${BASE:-$HOME/baselines} MODELS=${MODELS:-$HOME/models} PORT=${PORT:-4881}
WIDTHS=${WIDTHS:-"8bit 4bit"} ENGINES=${ENGINES:-"ours mlxlm"} STREAMS=${STREAMS:-"1 4"} NEW_PY="$BASE/mlx-lm/bin/python"
FORWARD=(none matrices head attention recurrence rotation convolution all)
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=$(mktemp -d); PID=
cleanup() {
    [ -z "$PID" ] || kill "$PID" 2> /dev/null || true
    [ ! -e "$W/tree" ] || git worktree remove --force "$W/tree"
    rm -rf "$W"
}
trap cleanup EXIT
git worktree add -q --detach "$W/tree" HEAD
git -C "$W/tree" apply "$PWD/scripts/bench/rows_share.patch"
(cd "$W/tree" && CARGO_TARGET_DIR="${SHARE_TARGET:-$W/target}" cargo build --release --offline -p om-server --features mlx)
BIN="${SHARE_TARGET:-$W/target}/release/om-server"
git show 651cb11:ONE_MIND.md > "$W/prompts"
{
    echo "commit=$(git rev-parse HEAD) patch=$(git hash-object scripts/bench/rows_share.patch)"; uname -srm
    "$NEW_PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'
    sysctl hw.model vm.swapusage 2> /dev/null || true
} > "$OUT/env.txt"

run() { # engine width repeat part
    local m="$MODELS/Qwen3.5-0.8B-$2" tag="$2-$1-r$3-$4" arm name
    ! nc -z 127.0.0.1 "$PORT" 2> /dev/null || { echo "refused: port $PORT is in use" >&2; exit 1; }
    if [ "$1" = ours ]; then
        arm=now name="Qwen3.5-0.8B-$2"
        RT_SHARE=$4 "$BIN" --listen "127.0.0.1:$PORT" --engine mlx --model "$m" --tokenizer-dir "$m" \
            --run-dir "$W/run-$tag" --overlap on --state-residency on --max-running "${STREAMS##* }" 2> "$OUT/$tag.stderr" &
    else
        arm=mlxlm name=default_model
        RT_SHARE=$4 "$NEW_PY" scripts/bench/rows_share_mlxlm.py --model "$m" --host 127.0.0.1 --port "$PORT" \
            --prompt-cache-size 0 2> "$OUT/$tag.stderr" > /dev/null &
    fi
    PID=$!
    for _ in $(seq 1200); do
        nc -z 127.0.0.1 "$PORT" 2> /dev/null && break
        kill -0 "$PID" 2> /dev/null || { echo "$tag did not start" >&2; tail -5 "$OUT/$tag.stderr" >&2; exit 1; }
        sleep 0.1
    done
    : > "$OUT/$tag.jsonl"
    for streams in warmup $STREAMS; do
        python3 -I scripts/bench/inf1_client.py "$arm" "$PORT" "$name" "$W/prompts" 4000 "$streams" "$streams" >> "$OUT/$tag.jsonl"
    done
    kill -TERM "$PID"; wait "$PID" || true; PID=; rm -rf "$W/run-$tag"
    grep -q "RT_SHARE part=$4 " "$OUT/$tag.stderr" || { echo "$tag: the server did not say which part it repeated" >&2; exit 1; }
    echo "$(date -u +%H:%M:%SZ) $tag done, $(sysctl -n vm.swapusage 2> /dev/null || true)" | tee -a "$OUT/progress.txt"
}
for w in $WIDTHS; do
    for e in $ENGINES; do for p in "${FORWARD[@]}"; do run "$e" "$w" 1 "$p"; done; done
    for e in $ENGINES; do for ((i = ${#FORWARD[@]} - 1; i >= 0; i--)); do run "$e" "$w" 2 "${FORWARD[i]}"; done; done
done
python3 -I scripts/bench/rows_share.py "$OUT" | tee "$OUT/summary.txt"
