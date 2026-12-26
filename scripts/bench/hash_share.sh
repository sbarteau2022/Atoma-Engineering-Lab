#!/usr/bin/env bash
# PR-HASH-SHARE (evidence/metal4/hash-share/PREREG.txt), a probe branch only. After scripts/bench/step_inproc.sh.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<.../Qwen3.5-0.8B-8bit> scripts/bench/hash_share.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
git show 651cb11:ONE_MIND.md > "$W/text"
RT_SHARE=none "$PY" scripts/bench/rows_share_inproc.py --prompts "$MODEL" "$W/text" 4000 8 > "$W/ids"
{ echo "commit=$(git rev-parse HEAD)"; "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'; } > "$OUT/env.txt"
run() { # arm run
    local out=served hash=on piece=64
    local cmd=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency step_stream -- --ignored --nocapture --test-threads=1)
    case "$1" in
        on | off | one) hash=$1 ;;
        bare-*) out=bare hash=${1#bare-} ;;
        mlxlm) piece=2048 cmd=("$PY" scripts/bench/step_out_mlxlm.py "$MODEL" "$W/ids") ;;
    esac
    echo "$(date -u +%H:%M:%SZ) $1-r$2"
    RT_SHARE=none OM_OUT=$out OM_HASH=$hash OM_STEP_STREAMS="1 4 8" OM_STEP_PIECE=$piece OM_STEP_PAGE=64 OM_STEP_NEW=128 \
        OM_STEP_PROMPTS=$W/ids OM_STEP_MODEL=$MODEL "${cmd[@]}" 2> "$OUT/$1-r$2.stderr" > "$W/said" \
        || { tail -20 "$OUT/$1-r$2.stderr" "$W/said" >&2; exit 1; }
    grep chunk_ns "$W/said" > "$OUT/$1-r$2.jsonl"
    grep -q "OM_OUT arm=$out\$" "$OUT/$1-r$2.stderr"
    [ "$1" = mlxlm ] || grep -q "OM_HASH arm=$hash\$" "$OUT/$1-r$2.stderr"
}
ARMS=(on off mlxlm one bare-on bare-off)
for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
    [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
done; done
python3 -I scripts/bench/rows_tile_read.py "$OUT" "${ARMS[@]}" | tee "$OUT/summary.txt"
