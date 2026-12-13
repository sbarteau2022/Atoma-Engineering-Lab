#!/usr/bin/env bash
# Builds and runs every native/rt test under ASan + UBSan. PROPOSED.
# Usage: native/rt/tests/run_tests.sh [test_name ...]   (CXX overrides the compiler)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CXX=${CXX:-c++}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}
mkdir -p "$OUT_DIR"
FLAGS=(-std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -g -pthread -DRT_TESTING -Inative/rt -Inative/rt/tests)

ALL_TESTS=(test_plan_validator test_pools test_sha256 test_attention test_position test_reference_executor test_engine test_rope_tppe_ab test_diag test_completion test_fault test_substrate)

sources_for() {
    case "$1" in
        test_plan_validator) echo "rt_plan_validator.cpp" ;;
        test_pools) echo "rt_page_pool.cpp rt_snapshot_store.cpp" ;;
        test_sha256) echo "rt_sha256.cpp" ;;
        test_attention) echo "rt_attention_reference.cpp rt_page_pool.cpp rt_plan_validator.cpp" ;;
        test_reference_executor)
            echo "rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp" ;;
        test_engine)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_position) echo "rt_position.cpp" ;;
        test_diag | test_completion | test_fault)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_substrate) echo "rt_substrate.cpp" ;;
        test_rope_tppe_ab)
            echo "rt_position.cpp rt_reference_executor.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp" ;;
        *) return 1 ;;
    esac
}

if [ "$#" -gt 0 ]; then TESTS=("$@"); else TESTS=("${ALL_TESTS[@]}"); fi

passed=()
failed=()
for t in "${TESTS[@]}"; do
    echo "=== $t"
    if ! srcs=$(sources_for "$t"); then
        echo "unknown test: $t"
        failed+=("$t (unknown)")
        continue
    fi
    files=("native/rt/tests/$t.cpp")
    missing=()
    extra=()
    for s in $srcs; do files+=("native/rt/$s"); done
    # On macOS the accelerator half of the hardware record is Objective-C++ over Metal.
    if [ "$t" = test_substrate ] && [ "$(uname -s)" = Darwin ]; then
        files+=("native/rt/rt_accel_metal.mm")
        extra=(-fobjc-arc -framework Metal -framework Foundation)
    fi
    for f in "${files[@]}"; do [ -f "$f" ] || missing+=("$f"); done
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "missing: ${missing[*]}"
        failed+=("$t (missing files)")
        continue
    fi
    if ! "$CXX" "${FLAGS[@]}" "${files[@]}" "${extra[@]+"${extra[@]}"}" -o "$OUT_DIR/$t"; then
        failed+=("$t (build)")
        continue
    fi
    if "$OUT_DIR/$t"; then
        passed+=("$t")
    else
        failed+=("$t (run)")
    fi
done

echo
echo "=== summary: ${#passed[@]} passed, ${#failed[@]} failed"
for t in "${passed[@]+"${passed[@]}"}"; do echo "  PASS $t"; done
for t in "${failed[@]+"${failed[@]}"}"; do echo "  FAIL $t"; done
[ "${#failed[@]}" -eq 0 ]
