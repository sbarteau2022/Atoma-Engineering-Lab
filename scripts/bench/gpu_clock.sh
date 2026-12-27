#!/usr/bin/env bash
# PR-GPU-CLOCK (evidence/metal4/gpu-clock/PREREG.txt), a probe branch only. After scripts/bench/step_inproc.sh.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<.../Qwen3.5-0.8B-8bit> scripts/bench/gpu_clock.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -dynamiclib scripts/bench/gpu_clock.mm -framework Metal -framework Foundation -o "$W/clock.dylib"
# The clock is tried on a small product first, so that a machine it does not work on says so in seconds.
env DYLD_INSERT_LIBRARIES="$W/clock.dylib" OM_GPU_CLOCK="$W/try" "$PY" -I -c 'import mlx.core as mx
for _ in range(5): mx.eval(mx.random.normal((512, 512)) @ mx.random.normal((512, 512)))'
head -4 "$W/try"
grep -q '"kernels": {"' "$W/try" || { echo "the clock saw no launch" >&2; exit 1; }
git show 651cb11:ONE_MIND.md > "$W/text"
RT_SHARE=none "$PY" scripts/bench/rows_share_inproc.py --prompts "$MODEL" "$W/text" 4000 8 > "$W/ids"
{ echo "commit=$(git rev-parse HEAD)"; "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'; } > "$OUT/env.txt"
run() { # arm run
    local piece=64 more=(RT_SHARE=none) with=OM_CLOCK=off  # never empty: macOS's bash 3.2 calls an empty list unbound
    local cmd=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency step_stream -- --ignored --nocapture --test-threads=1)
    case "$1" in *-plain) ;; *) with="DYLD_INSERT_LIBRARIES=$W/clock.dylib OM_GPU_CLOCK=$OUT/$1-r$2.gpu" ;; esac
    # MLX's own setting: a command buffer is handed over once it holds more operations than this.
    case "$1" in *-each) more+=(MLX_MAX_OPS_PER_BUFFER=0) ;; esac
    case "$1" in
        ours*) more+=(CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER="env $with") ;;
        mlxlm*) piece=2048 more+=($with) cmd=("$PY" scripts/bench/rows_share_inproc.py "$MODEL" "$W/ids") ;;
    esac
    echo "$(date -u +%H:%M:%SZ) $1-r$2"
    env OM_STEP_STREAMS="1 8" OM_STEP_PIECE=$piece OM_STEP_PAGE=64 OM_STEP_NEW=128 \
        OM_STEP_PROMPTS="$W/ids" OM_STEP_MODEL="$MODEL" "${more[@]}" "${cmd[@]}" 2> "$OUT/$1-r$2.stderr" > "$W/said" \
        || { tail -20 "$OUT/$1-r$2.stderr" "$W/said" >&2; exit 1; }
    grep chunk_ns "$W/said" > "$OUT/$1-r$2.jsonl"
    case "$1" in *-plain) ;; *) grep -q 'gpu_clock: on' "$OUT/$1-r$2.stderr" ;; esac
}
ARMS=(ours mlxlm ours-each mlxlm-each ours-plain mlxlm-plain)
for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
    if [ $((r % 2)) = 1 ]; then run "${ARMS[i]}" $r; else run "${ARMS[${#ARMS[@]} - 1 - i]}" $r; fi
done; done
python3 -I scripts/bench/rows_tile_read.py "$OUT" ours ours-plain ours-each mlxlm mlxlm-plain mlxlm-each | tee "$OUT/summary.txt"
python3 -I scripts/bench/gpu_clock_read.py "$OUT" | tee -a "$OUT/summary.txt"
grep -q "GPU at work" "$OUT/summary.txt"
