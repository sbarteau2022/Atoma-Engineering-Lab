#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-28, for PR-POOL-ELASTIC (evidence/mem/pool-elastic/PREREG.txt).
# Builds probe_pool_elastic against the MLX under OM_MLX_ROOT (Metal on macOS, the CPU library elsewhere) and runs it
# three times at the server's shape: a ceiling of 512 pages (384 MiB), 64 written, 32 given back.
# Usage: OM_MLX_ROOT=<mlx> native/rt/tests/run_pool_elastic.sh [ceiling written given_back]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
[ -f "${OM_MLX_ROOT:-}/include/mlx/mlx.h" ] || { grep -m1 '^# Usage' "$0" >&2; exit 2; }
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}; mkdir -p "$OUT_DIR"
LINK=(-L"$OM_MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$OM_MLX_ROOT/lib" && pwd)")
if [ "$(uname -s)" = Darwin ]; then LINK+=(-lobjc -framework Accelerate); fi
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -isystem "$OM_MLX_ROOT/include" \
    native/rt/tests/probe_pool_elastic.cpp "${LINK[@]}" -o "$OUT_DIR/probe_pool_elastic"
for round in 1 2 3; do
    echo "round=$round"
    "$OUT_DIR/probe_pool_elastic" "${1:-512}" "${2:-64}" "${3:-32}"
done
