#!/usr/bin/env bash
# Builds and runs native/rt/tests/test_mlx_executor.cpp under ASan + UBSan.
# PROPOSED. Separate from run_tests.sh because this test needs the MLX
# include path and -lmlx, which run_tests.sh's sources_for()/FLAGS don't carry.
#
# Usage: native/rt/tests/run_mlx_tests.sh
# Env:   CXX (default c++), MLX_ROOT (default vendor/mlx)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CXX=${CXX:-c++}
MLX_ROOT=${MLX_ROOT:-vendor/mlx}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}
mkdir -p "$OUT_DIR"

if [ ! -f "$MLX_ROOT/include/mlx/mlx.h" ] || [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "MLX SDK not found under $MLX_ROOT (set MLX_ROOT=...); skipping test_mlx_executor" >&2
    exit 1
fi

FLAGS=(-std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -g -pthread \
       -DRT_TESTING -DRT_HAVE_MLX_EXECUTOR -Inative/rt -isystem "$MLX_ROOT/include")
LINK_FLAGS=(-L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$MLX_ROOT/lib" && pwd)")

SRCS=(
    native/rt/tests/test_mlx_executor.cpp
    native/rt/rt_mlx_executor.cpp
    native/rt/rt_reference_executor.cpp
    native/rt/rt_position.cpp
    native/rt/rt_attention_reference.cpp
    native/rt/rt_page_pool.cpp
    native/rt/rt_snapshot_store.cpp
    native/rt/rt_embed_pool.cpp
    native/rt/rt_plan_validator.cpp
)

for f in "${SRCS[@]}"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 1; }
done

echo "=== test_mlx_executor"
if ! "$CXX" "${FLAGS[@]}" "${SRCS[@]}" "${LINK_FLAGS[@]}" -o "$OUT_DIR/test_mlx_executor"; then
    echo "  FAIL test_mlx_executor (build)"
    exit 1
fi
if "$OUT_DIR/test_mlx_executor"; then
    echo "  PASS test_mlx_executor"
else
    echo "  FAIL test_mlx_executor (run)"
    exit 1
fi
