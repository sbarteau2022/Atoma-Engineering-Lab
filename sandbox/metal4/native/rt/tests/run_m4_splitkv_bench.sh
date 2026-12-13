#!/usr/bin/env bash
# Builds and runs native/rt/tests/bench_m4_splitkv_vs_sdpa.cpp.
# Method and gates: docs/RT_METAL4_SPLITKV_THROUGHPUT_PREREGISTRATION.md (frozen 2026-11-29).
#
# Usage: native/rt/tests/run_m4_splitkv_bench.sh [--smoke]
#   --smoke  correctness/wiring only; no timings printed; environment gate is reported, not enforced.
# Env:   CXX (default clang++), MLX_ROOT (default vendor/mlx)
# Full runs write a receipt to evidence/rt-m4-splitkv-throughput/<UTC timestamp>.jsonl.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CXX=${CXX:-clang++}
MLX_ROOT=${MLX_ROOT:-vendor/mlx}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}
mkdir -p "$OUT_DIR"
MODE=${1:-}

if [ ! -f "$MLX_ROOT/include/mlx/mlx.h" ] || [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "MLX SDK not found under $MLX_ROOT" >&2
    exit 1
fi

COMMON=(-std=c++20 -O2 -Wall -Wextra -Inative/rt -isystem "$MLX_ROOT/include")
"$CXX" "${COMMON[@]}" -fobjc-arc -c native/rt/rt_metal4_tensorops.mm -o "$OUT_DIR/rt_metal4_tensorops.o"
"$CXX" "${COMMON[@]}" -c native/rt/tests/bench_m4_splitkv_vs_sdpa.cpp -o "$OUT_DIR/bench_m4_splitkv_vs_sdpa.o"
"$CXX" "$OUT_DIR/rt_metal4_tensorops.o" "$OUT_DIR/bench_m4_splitkv_vs_sdpa.o" -o "$OUT_DIR/bench_m4_splitkv_vs_sdpa" \
    -L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$MLX_ROOT/lib" && pwd)" -framework Metal -framework Foundation

env_json() {
    local ac load top
    if pmset -g batt | awk 'NR==1' | grep -q "AC Power"; then ac=true; else ac=false; fi
    load=$(sysctl -n vm.loadavg | awk '{print $2}')
    top=$(ps -Ao pcpu=,comm= -r | awk 'NR==1{print $1}')
    printf '{"env":{"phase":"%s","ac_power":%s,"loadavg1":%s,"top_process_cpu":%s,"utc":"%s"}}\n' \
        "$1" "$ac" "$load" "$top" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
env_ok() {
    pmset -g batt | awk 'NR==1' | grep -q "AC Power" || return 1
    awk -v l="$(sysctl -n vm.loadavg | awk '{print $2}')" 'BEGIN{exit !(l < 3.0)}' || return 1
    awk -v c="$(ps -Ao pcpu=,comm= -r | awk 'NR==1{print $1}')" 'BEGIN{exit !(c < 50.0)}' || return 1
}

if [ "$MODE" = "--smoke" ]; then
    env_json start
    "$OUT_DIR/bench_m4_splitkv_vs_sdpa" --smoke
    exit 0
fi

RECEIPT_DIR=evidence/rt-m4-splitkv-throughput
mkdir -p "$RECEIPT_DIR"
RECEIPT="$RECEIPT_DIR/$(date -u +%Y%m%dT%H%M%SZ).jsonl"
{
    printf '{"prereg":"docs/RT_METAL4_SPLITKV_THROUGHPUT_PREREGISTRATION.md","prereg_sha256":"%s","kernel_sha256":"%s","bench_sha256":"%s","os":"%s","hw":"%s","mlx":"%s"}\n' \
        "$(shasum -a 256 docs/RT_METAL4_SPLITKV_THROUGHPUT_PREREGISTRATION.md | cut -d' ' -f1)" \
        "$(shasum -a 256 native/rt/rt_metal4_tensorops.mm | cut -d' ' -f1)" \
        "$(shasum -a 256 native/rt/tests/bench_m4_splitkv_vs_sdpa.cpp | cut -d' ' -f1)" \
        "$(sw_vers -productVersion)" "$(sysctl -n machdep.cpu.brand_string) $(($(sysctl -n hw.memsize) / 1073741824))GB" \
        "$(grep -E 'define MLX_VERSION_(MAJOR|MINOR|PATCH)' "$MLX_ROOT/include/mlx/version.h" | awk '{printf "%s.", $3}' | sed 's/\.$//')"
    env_json start
} > "$RECEIPT"
OVERRIDE=0
if ! env_ok; then
    if [ "${RT_BENCH_OWNER_OVERRIDE:-}" = "battery" ]; then
        OVERRIDE=1  # prereg amendment A1: owner-directed run, exploratory only
        echo '{"override":"owner-directed (prereg A1): environment gate failed; results exploratory, not admitted"}' >> "$RECEIPT"
    else
        echo '{"verdict":"ENV-INVALID","reason":"environment gate failed at start; no timing taken"}' >> "$RECEIPT"
        cat "$RECEIPT"
        exit 10
    fi
fi
set +e
"$OUT_DIR/bench_m4_splitkv_vs_sdpa" >> "$RECEIPT"
rc=$?
set -e
env_json end >> "$RECEIPT"
if [ $rc -ne 0 ]; then
    echo "{\"verdict\":\"INVALID\",\"bench_exit\":$rc}" >> "$RECEIPT"
elif [ $OVERRIDE -eq 1 ]; then
    echo '{"verdict":"OWNER-OVERRIDE-EXPLORATORY","reason":"prereg A1; does not decide H1"}' >> "$RECEIPT"
elif ! env_ok; then
    echo '{"verdict":"ENV-INVALID","reason":"environment gate failed at end"}' >> "$RECEIPT"
else
    echo '{"verdict":"ADMITTED"}' >> "$RECEIPT"
fi
cat "$RECEIPT"
echo "receipt: $RECEIPT"
