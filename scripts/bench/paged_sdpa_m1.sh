#!/usr/bin/env bash
# Provenance: written in this repository for PR-PAGED-1 (ONE_MIND.md section 6); first
# commit 90e3451. No source repository.
# PR-PAGED-1 runner for Apple Silicon (ONE_MIND.md section 6).
# Usage:
#   scripts/bench/paged_sdpa_m1.sh --build-only
#   scripts/bench/paged_sdpa_m1.sh [--out-dir evidence/m1/paged-sdpa] [--ids <path>] [--rounds 30]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

BUILD_ONLY=0
OUT_DIR="evidence/m1/paged-sdpa"
IDS_PATH="evidence/m1/paged-sdpa/token_ids_32784.u32"
ROUNDS=30
WARMUP=5
MODEL="${MODEL:-/Users/alexbutkovich/models/Qwen3.5-0.8B-8bit/model.safetensors}"
MLX_ROOT="${OM_MLX_ROOT:-/Users/alexbutkovich/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
MLX_PY="${MLX_PY:-/Users/alexbutkovich/baselines/mlx-lm/bin/python}"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --build-only) BUILD_ONLY=1; shift ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --ids) IDS_PATH="$2"; shift 2 ;;
        --rounds) ROUNDS="$2"; shift 2 ;;
        --warmup) WARMUP="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ ! -f "$MLX_ROOT/include/mlx/mlx.h" ] || [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "FAIL: MLX headers/lib not found under $MLX_ROOT" >&2
    exit 1
fi

BIN_DIR="${TMPDIR:-/tmp}/rt-tests"
mkdir -p "$BIN_DIR"
BIN="$BIN_DIR/bench_paged_sdpa"

CXX="${CXX:-clang++}"
"$CXX" -std=c++20 -O2 -Wall -Wextra -Werror \
    -Inative/rt -isystem "$MLX_ROOT/include" \
    native/rt/tests/bench_paged_sdpa.cpp native/rt/rt_paged_sdpa.cpp \
    -L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$MLX_ROOT/lib" -lobjc \
    -o "$BIN"

if [ "$BUILD_ONLY" -eq 1 ]; then
    echo "BUILD-OK: $BIN (no timed sitting executed)"
    exit 0
fi

if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL" >&2
    exit 1
fi
if [ ! -f "$IDS_PATH" ]; then
    echo "FAIL: token ids file not found: $IDS_PATH" >&2
    exit 1
fi
if [ -n "$(git status --porcelain)" ]; then
    echo "FAIL: git working tree must be clean before a PR-PAGED-1 sitting" >&2
    exit 1
fi

# Pre-run gate: AC power, 1-min load < 3.0, GPU utilization < 10%.
if ! pmset -g batt | grep -q "AC Power"; then
    echo "FAIL pre-run gate: not on AC Power" >&2
    exit 1
fi
LOAD1=$(sysctl -n vm.loadavg | awk '{print $2}')
if awk -v l="$LOAD1" 'BEGIN { exit !(l >= 3.0) }'; then
    echo "FAIL pre-run gate: 1-min loadavg=$LOAD1 >= 3.0" >&2
    exit 1
fi
GPU_UTIL=$(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"[[:space:]]*=[[:space:]]*[0-9]*' | head -n1 | awk -F= '{print $2+0}')
if [ "${GPU_UTIL:-0}" -ge 10 ]; then
    echo "FAIL pre-run gate: GPU utilization=${GPU_UTIL}% >= 10%" >&2
    exit 1
fi

mkdir -p "$OUT_DIR"
record_env() {
    local phase="$1"
    echo "=== $phase ==="
    echo "utc_timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    sw_vers
    uname -a
    echo "cpu=$(sysctl -n machdep.cpu.brand_string)"
    echo "compiler=$("$CXX" --version | head -n 1)"
    echo "flags=-std=c++20 -O2 -Wall -Wextra -Werror"
    echo "mlx_version=$("$MLX_PY" -c 'import mlx.core as mx; print(mx.__version__)')"
    echo "git_commit=$(git rev-parse HEAD)"
    echo "git_branch=$(git rev-parse --abbrev-ref HEAD)"
    echo "loadavg=$(sysctl -n vm.loadavg)"
    echo "swapusage=$(sysctl -n vm.swapusage)"
    echo "gpu_util_pct=$(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"[[:space:]]*=[[:space:]]*[0-9]*' | head -n1 | awk -F= '{print $2+0}')"
    pmset -g batt
    pmset -g therm
}

record_env "BEFORE" > "$OUT_DIR/env.txt"
"$BIN" --model "$MODEL" --ids "$IDS_PATH" --csv "$OUT_DIR/raw_samples.csv" --warmup "$WARMUP" --rounds "$ROUNDS" | tee "$OUT_DIR/harness.log"
record_env "AFTER" >> "$OUT_DIR/env.txt"

# Post-sitting thermal gate: any CPU or GPU speed limit < 100 voids the sitting.
# The rule is scripts/bench/therm_gate.sh. Output with no speed-limit line is
# recorded and does not void (the block says so), in whatever words the Mac
# prints it; a speed-limit line that cannot be read, or no output, stops here.
if ! THERM_AFTER=$(pmset -g therm); then
    echo "REFUSED: pmset -g therm did not run; the sitting is neither valid nor void until the thermal state is read" | tee "$OUT_DIR/REFUSED.txt" >&2
    exit 2
fi
THERM_RC=0
printf '%s\n' "$THERM_AFTER" | scripts/bench/therm_gate.sh || THERM_RC=$?
if [ "$THERM_RC" -eq 1 ]; then
    echo "VOID SITTING: thermal throttling detected after sitting (speed limit < 100)" | tee "$OUT_DIR/VOID.txt" >&2
    exit 1
elif [ "$THERM_RC" -ne 0 ]; then
    echo "REFUSED: the thermal output could not be read (therm_gate exit $THERM_RC); the sitting is neither valid nor void until it is" | tee "$OUT_DIR/REFUSED.txt" >&2
    exit 2
fi

python3 scripts/bench/paged_sdpa_summary.py "$OUT_DIR/raw_samples.csv" > "$OUT_DIR/summary.txt"
echo "SUMMARY WRITTEN: $OUT_DIR/summary.txt"
