#!/usr/bin/env bash
# Provenance: written in this repository for PR-PAGED-1 (ONE_MIND.md section 6) and
# intake IR-A-PAGED-01; first commit 90e3451. No sandbox/*/MANIFEST.sha256 lists this file.
# Builds and runs native/rt/tests/test_paged_sdpa.cpp on Apple Silicon against
# local MLX 0.32.5 and real Qwen3.5-0.8B-8bit weights (no env vars inside kernel).
#
# Usage: native/rt/tests/run_paged_sdpa_tests.sh [MLX_ROOT] [MODEL_SAFETENSORS]
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

# Gate: zero std::getenv or MLX_SDPA_BLOCKS/RT_ROWS_* reads in rt_paged_sdpa.{h,cpp}. The branch compiled only for the
# Metal text capture (`#elif defined(RT_METAL_TEXT)`, a build that launches nothing) is left out: it reads one.
served_text() { awk '/^#elif defined\(RT_METAL_TEXT\)/ { skip = 1 } skip && /^#(else|endif)/ { skip = 0 } !skip { print FILENAME ":" FNR ":" $0 }' "$@"; }
if served_text native/rt/rt_paged_sdpa.h native/rt/rt_paged_sdpa.cpp | grep -E "getenv|MLX_SDPA_BLOCKS|RT_ROWS_R|RT_ROWS_TK|RT_ROWS_ABL"; then
    echo "FAIL: forbidden environment read found in native/rt/rt_paged_sdpa.{h,cpp}" >&2
    exit 1
fi

MLX_ROOT="${1:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
MODEL_FILE="${2:-$HOME/models/Qwen3.5-0.8B-8bit/model.safetensors}"
OUT_DIR="${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}"
mkdir -p "$OUT_DIR"

if [ ! -f "$MLX_ROOT/include/mlx/mlx.h" ] || [ ! -f "$MLX_ROOT/lib/libmlx.dylib" ]; then
    echo "FAIL: MLX headers/lib not found under $MLX_ROOT" >&2
    exit 1
fi
if [ ! -f "$MODEL_FILE" ]; then
    echo "FAIL: real safetensors checkpoint not found at $MODEL_FILE" >&2
    exit 1
fi

clang++ -std=c++20 -O2 -Wall -Wextra -Werror \
    -DRT_HAVE_MLX_EXECUTOR -Inative/rt -isystem "$MLX_ROOT/include" \
    native/rt/tests/test_paged_sdpa.cpp \
    native/rt/rt_paged_sdpa.cpp \
    native/rt/rt_attention_reference.cpp \
    native/rt/rt_page_pool.cpp \
    native/rt/rt_content_tag.cpp \
    native/rt/rt_sha256.cpp \
    native/rt/rt_plan_validator.cpp \
    native/rt/rt_reference_executor.cpp \
    native/rt/rt_position.cpp \
    native/rt/rt_snapshot_store.cpp \
    -L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$MLX_ROOT/lib" -lobjc -framework Accelerate \
    -o "$OUT_DIR/test_paged_sdpa"

"$OUT_DIR/test_paged_sdpa" "$MODEL_FILE"
