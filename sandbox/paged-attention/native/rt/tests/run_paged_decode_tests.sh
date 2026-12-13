#!/usr/bin/env bash
# Builds and runs native/rt/tests/test_paged_decode.cpp (gate U-BIT,
# docs/RT_S1_PAGED_DECODE_PREREGISTRATION.md).
#
# Usage: native/rt/tests/run_paged_decode_tests.sh [--quick]
# Env:   CXX (default clang++), MLX_ROOT (default vendor/mlx)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CXX=${CXX:-clang++}
MLX_ROOT=${MLX_ROOT:-vendor/mlx}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}
mkdir -p "$OUT_DIR"

if [ ! -f "$MLX_ROOT/include/mlx/mlx.h" ] || [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "MLX SDK not found under $MLX_ROOT" >&2
    exit 1
fi

FLAGS=(-std=c++20 -O2 -g -Wall -Wextra -Werror -Inative/rt -isystem "$MLX_ROOT/include")
"$CXX" "${FLAGS[@]}" native/rt/tests/test_paged_decode.cpp native/rt/rt_paged_sdpa.cpp \
    -o "$OUT_DIR/test_paged_decode" \
    -L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$MLX_ROOT/lib" && pwd)"
"$OUT_DIR/test_paged_decode" "$@"
