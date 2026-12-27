#!/usr/bin/env bash
# PR-QMV-TILE stage 2 (evidence/metal4/qmv-tile/PREREG.txt), a probe branch only. After scripts/bench/gdn_token.sh.
# Arms: before; tile, the products alone; both, with the one-token recurrence; mlxlm. -each: a buffer an operation.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<.../Qwen3.5-0.8B-8bit> scripts/bench/qmv_tile_step.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -dynamiclib scripts/bench/gpu_clock.mm -framework Metal -framework Foundation -o "$W/clock.dylib"
git show 651cb11:ONE_MIND.md > "$W/text"
RT_SHARE=none "$PY" scripts/bench/rows_share_inproc.py --prompts "$MODEL" "$W/text" 4000 8 > "$W/ids"
{ echo "commit=$(git rev-parse HEAD)"; "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'; } > "$OUT/env.txt"
run() { # arm run
    local piece=64 more=(RT_SHARE=none) with="DYLD_INSERT_LIBRARIES=$W/clock.dylib OM_GPU_CLOCK=$OUT/$1-r$2.gpu"
    local cmd=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency step_stream -- --ignored --nocapture --test-threads=1)
    case "$1" in *-off) more+=(OM_HASH=off) ;; esac  # PR-HASH-SHARE: 4,096 bytes of each state digested
    case "$1" in *-each) more+=(MLX_MAX_OPS_PER_BUFFER=0) ;; esac
    case "$1" in before*) more+=(RT_GDN_TOKEN=off RT_QMV=off) ;; tile*) more+=(RT_GDN_TOKEN=off) ;; esac
    case "$1" in
        mlxlm*) piece=2048 more+=($with) cmd=("$PY" scripts/bench/rows_share_inproc.py "$MODEL" "$W/ids") ;;
        *) more+=(CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER="env $with") ;;
    esac
    echo "$(date -u +%H:%M:%SZ) $1-r$2"
    env OM_STEP_STREAMS="1 8" OM_STEP_PIECE=$piece OM_STEP_PAGE=64 OM_STEP_NEW=128 \
        OM_STEP_PROMPTS="$W/ids" OM_STEP_MODEL="$MODEL" "${more[@]}" "${cmd[@]}" 2> "$OUT/$1-r$2.stderr" > "$W/said" \
        || { tail -20 "$OUT/$1-r$2.stderr" "$W/said" >&2; exit 1; }
    grep chunk_ns "$W/said" > "$OUT/$1-r$2.jsonl"
    grep -q 'gpu_clock: on' "$OUT/$1-r$2.stderr"
    # The arm ran the kernel it is named for.
    case "$1" in
        before*) grep -q rt_qmv_rows "$OUT/$1-r$2.gpu"; if grep -qE 'rt_gdn_token|rt_qmv_(tile|lone)' "$OUT/$1-r$2.gpu"; then exit 1; fi ;;
        tile*) grep -q rt_qmv_tile "$OUT/$1-r$2.gpu"; grep -q rt_qmv_lone "$OUT/$1-r$2.gpu"
            if grep -qE 'rt_gdn_token|rt_qmv_rows' "$OUT/$1-r$2.gpu"; then exit 1; fi ;;
        both*) grep -q rt_qmv_tile "$OUT/$1-r$2.gpu"; grep -q rt_qmv_lone "$OUT/$1-r$2.gpu"; grep -q rt_gdn_token "$OUT/$1-r$2.gpu"
            if grep -q rt_qmv_rows "$OUT/$1-r$2.gpu"; then exit 1; fi ;;
    esac
}
read -ra ARMS <<< "${ARMS:-before tile both mlxlm before-each both-each}"
for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
    if [ $((r % 2)) = 1 ]; then run "${ARMS[i]}" $r; else run "${ARMS[${#ARMS[@]} - 1 - i]}" $r; fi
done; done
python3 -I scripts/bench/rows_tile_read.py "$OUT" "${ARMS[@]}" | tee "$OUT/summary.txt"
python3 -I scripts/bench/gpu_clock_read.py "$OUT" | tee -a "$OUT/summary.txt"
grep -q "GPU at work" "$OUT/summary.txt"
