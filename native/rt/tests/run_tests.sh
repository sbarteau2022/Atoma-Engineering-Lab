#!/usr/bin/env bash
# Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/run_tests.sh.
# Intake IR-A-ENG-01 (ONE_MIND.md 4.6); changed in this repository (diff against
# sandbox/engine-core, which holds the unchanged source).
# Builds and runs every native/rt test under ASan + UBSan. PROPOSED.
# Usage: native/rt/tests/run_tests.sh [test_name ...]   (CXX overrides the compiler)
#
# The MLX suites (test_paged_decode, test_qmv_rows, test_mlx_model_executor) need MLX's C++ library. They run
# when OM_MLX_ROOT names a directory holding include/mlx/mlx.h and lib/libmlx.dylib. With OM_MLX_ROOT unset they
# are reported as not run and the portable suites decide the result; with OM_MLX_ROOT set to a directory that
# does not hold the library the script fails before building anything.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

CXX=${CXX:-c++}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-tests}
mkdir -p "$OUT_DIR"
FLAGS=(-std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -g -pthread -DRT_TESTING -Inative/rt -Inative/rt/tests)

ALL_TESTS=(test_plan_validator test_pools test_sha256 test_content_tag test_attention test_position test_reference_executor test_engine test_rope_tppe_ab test_diag test_completion test_fault test_substrate test_qmv_rows_check test_sampling test_pmath test_exact_qmv test_fx test_fx_qmv test_fx_kernels test_fx_ops test_fx_attn test_fx_gdn test_qmv_rows_emulated)

MLX_TESTS=(test_paged_decode test_qmv_rows test_mlx_model_executor test_mlx_step_program test_mlx_pmath test_mlx_exact_qmv test_mlx_fx_qmv test_mlx_fx_ops test_mlx_fx_attn test_mlx_fx_gdn test_mlx_fx_step)
MLX_NOTE=""
if [ -n "${OM_MLX_ROOT:-}" ]; then
    # macOS: MLX with Metal (libmlx.dylib), every MLX suite. Linux: MLX's CPU library (libmlx.so, the mlx-cpu wheel
    # of the pinned version), which has no Metal kernels: only the executor suite runs there, on the CPU, and the
    # two kernel suites are named as not run (packet T-S1a, ONE_MIND.md 3.4.5.2).
    if [ "$(uname -s)" = Darwin ]; then MLX_LIB=lib/libmlx.dylib; else MLX_LIB=lib/libmlx.so; fi
    for part in include/mlx/mlx.h "$MLX_LIB"; do
        if [ ! -f "$OM_MLX_ROOT/$part" ]; then
            echo "OM_MLX_ROOT does not hold MLX's C++ library (missing=$OM_MLX_ROOT/$part)" >&2
            exit 1
        fi
    done
    MLX_FLAGS=(-DRT_HAVE_MLX_EXECUTOR -isystem "$OM_MLX_ROOT/include")
    # Off macOS the build names its MLX device (rt_mlx_device.h, packet PORT-0): MLX's CPU library here.
    # OM_MLX_DEVICE=cuda (packet PORT-2): MLX's CUDA library, where the math kernel suites run their kernels on the GPU
    # through rt_mlx_kernel.h and compare them with the C++ twin.
    if [ "$(uname -s)" != Darwin ]; then
        if [ "${OM_MLX_DEVICE:-cpu}" = cuda ]; then MLX_FLAGS+=(-DRT_MLX_DEVICE_CUDA); else MLX_FLAGS+=(-DRT_MLX_DEVICE_CPU); fi
    fi
    if [ "$(uname -s)" = Darwin ]; then
        ALL_TESTS+=("${MLX_TESTS[@]}")
        MLX_LINK=(-L"$OM_MLX_ROOT/lib" -lmlx -lobjc -Wl,-rpath,"$(cd "$OM_MLX_ROOT/lib" && pwd)" -framework Accelerate)
    else
        ALL_TESTS+=(test_mlx_model_executor test_mlx_step_program test_mlx_pmath test_mlx_exact_qmv test_mlx_fx_qmv test_mlx_fx_ops test_mlx_fx_attn test_mlx_fx_gdn test_mlx_fx_step)
        MLX_LINK=(-L"$OM_MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$OM_MLX_ROOT/lib" && pwd)")
        MLX_NOTE="MLX kernel suites not run (no Metal on this machine): test_paged_decode test_qmv_rows"
    fi
else
    MLX_NOTE="MLX suites not run (OM_MLX_ROOT unset): ${MLX_TESTS[*]}"
fi

is_mlx_test() {
    case "$1" in test_paged_decode | test_qmv_rows | test_mlx_model_executor | test_mlx_step_program | test_mlx_pmath | test_mlx_exact_qmv | test_mlx_fx_qmv | test_mlx_fx_ops | test_mlx_fx_attn | test_mlx_fx_gdn | test_mlx_fx_step) return 0 ;; *) return 1 ;; esac
}

sources_for() {
    case "$1" in
        test_paged_decode) echo "rt_paged_sdpa.cpp" ;;
        test_qmv_rows | test_qmv_rows_check | test_qmv_rows_emulated | test_sampling | test_pmath | test_exact_qmv | test_fx | test_fx_qmv | test_fx_kernels | test_fx_ops | test_fx_attn | test_fx_gdn | test_mlx_pmath | test_mlx_exact_qmv | test_mlx_fx_qmv | test_mlx_fx_ops | test_mlx_fx_attn | test_mlx_fx_gdn) echo "" ;;
        test_mlx_model_executor)
            echo "rt_mlx_model_executor.cpp rt_paged_sdpa.cpp rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_mlx_step_program | test_mlx_fx_step)
            echo "rt_engine.cpp rt_mlx_model_executor.cpp rt_paged_sdpa.cpp rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_plan_validator) echo "rt_plan_validator.cpp" ;;
        test_pools) echo "rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_sha256.cpp" ;;
        test_sha256) echo "rt_sha256.cpp" ;;
        test_content_tag) echo "rt_content_tag.cpp" ;;
        test_attention) echo "rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_reference_executor)
            echo "rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_engine)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_position) echo "rt_position.cpp" ;;
        test_diag | test_completion | test_fault)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_substrate) echo "rt_substrate.cpp" ;;
        test_rope_tppe_ab)
            echo "rt_position.cpp rt_reference_executor.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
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
    args=()
    flags=("${FLAGS[@]}")
    # test_fx_gdn's H-FX-3 run steps a 2-head, 128 x 128 state 4,096 times beside a long double recurrence: built
    # optimized (sanitizers kept), it takes about a minute and a half; at -O0 under ASan it would take several.
    # test_fx_kernels' FX-4 simulations step 128 x 128 heads and a 96-token prefill with 256 host threads a
    # threadgroup: optimized (sanitizers kept) for the same reason.
    if [ "$t" = test_fx_gdn ] || [ "$t" = test_fx_kernels ]; then flags+=(-O2); fi
    # The emulated row kernel compiles the Metal body of rt_qmv_rows.h as C++: take the raw string out of the header.
    if [ "$t" = test_qmv_rows_emulated ]; then
        gen="$OUT_DIR/gen"
        mkdir -p "$gen"
        awk '/^    return R"METAL\($/ { on = 1; n++; next } /^\)METAL";$/ { on = 0 } on { print } END { if (n != 1) exit 1 }' \
            native/rt/rt_qmv_rows.h >"$gen/rt_qmv_rows_body.inc" || {
            echo "rt_qmv_rows.h does not hold exactly one METAL raw string (file=native/rt/rt_qmv_rows.h)"
            failed+=("$t (body)")
            continue
        }
        if [ ! -s "$gen/rt_qmv_rows_body.inc" ]; then
            echo "the METAL raw string of rt_qmv_rows.h is empty (file=native/rt/rt_qmv_rows.h)"
            failed+=("$t (body)")
            continue
        fi
        flags+=(-I"$gen")
    fi
    if is_mlx_test "$t"; then
        if [ -z "${OM_MLX_ROOT:-}" ]; then
            echo "needs OM_MLX_ROOT (unset)"
            failed+=("$t (OM_MLX_ROOT unset)")
            continue
        fi
        extra=("${MLX_LINK[@]}")
        flags+=("${MLX_FLAGS[@]}")
        # MLX's CUDA backend allocates with cudaMallocManaged, which fails under AddressSanitizer's shadow mapping
        # (KAGGLE0_MODE=math run 1: "cudaMallocManaged ... out of memory" on the first array). Those builds keep
        # UndefinedBehaviorSanitizer and drop ASan.
        if [ "$(uname -s)" != Darwin ] && [ "${OM_MLX_DEVICE:-cpu}" = cuda ]; then
            flags=("${flags[@]/-fsanitize=address,undefined/-fsanitize=undefined}")
        fi
        # The paged-decode comparison is the source's own build: optimized, no sanitizers, its quick shape set.
        if [ "$t" = test_paged_decode ]; then
            flags=(-std=c++20 -O2 -g -Wall -Wextra -Werror -Inative/rt -isystem "$OM_MLX_ROOT/include")
            args=(--quick)
        fi
    fi
    for f in "${files[@]}"; do [ -f "$f" ] || missing+=("$f"); done
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "missing: ${missing[*]}"
        failed+=("$t (missing files)")
        continue
    fi
    if ! "$CXX" "${flags[@]}" "${files[@]}" "${extra[@]+"${extra[@]}"}" -o "$OUT_DIR/$t"; then
        failed+=("$t (build)")
        continue
    fi
    if "$OUT_DIR/$t" "${args[@]+"${args[@]}"}"; then
        passed+=("$t")
    else
        failed+=("$t (run)")
    fi
done

echo
echo "=== summary: ${#passed[@]} passed, ${#failed[@]} failed"
for t in "${passed[@]+"${passed[@]}"}"; do echo "  PASS $t"; done
for t in "${failed[@]+"${failed[@]}"}"; do echo "  FAIL $t"; done
[ -z "$MLX_NOTE" ] || echo "  $MLX_NOTE"
[ "${#failed[@]}" -eq 0 ]
