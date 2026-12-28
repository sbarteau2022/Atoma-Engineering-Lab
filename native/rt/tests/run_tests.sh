#!/usr/bin/env bash
# Provenance: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245b, native/rt/tests/run_tests.sh.
# Intake IR-A-ENG-01 (ONE_MIND.md 4.6); changed in this repository (diff against
# sandbox/engine-core, which holds the unchanged source).
# Builds and runs every native/rt test under ASan + UBSan. PROPOSED.
# Usage: native/rt/tests/run_tests.sh [test_name ...]   (CXX overrides the compiler, JOBS the compilers at a time,
#        UNOPTIMIZED=1 builds the suites that compute without -O2, as the nightly run does)
#
# The suites are built side by side, each source file once for all the suites that take it with the same flags, and
# then run one after another: a suite has the machine to itself, as before (ONE_MIND.md 3.3.1, Result 16).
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
# What this run builds is its own until it ends: another run in the same OUT_DIR (another checkout), or a compiler that
# a killed run left working, must not put its objects or programs in place of these.
WORK=$(mktemp -d "$OUT_DIR/run.XXXXXX")
FLAGS=(-std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -g -pthread -DRT_TESTING -Inative/rt -Inative/rt/tests)

ALL_TESTS=(test_plan_validator test_pools test_sha256 test_content_tag test_attention test_position test_reference_executor test_engine test_rope_tppe_ab test_diag test_completion test_fault test_substrate test_qmv_rows_check test_sampling test_pmath test_exact_qmv test_fx test_fx_qmv test_fx_kernels test_fx_ops test_fx_attn test_fx_gdn test_qmv_rows_emulated test_cuda_rows_emulated)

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
        if [ "${OM_MLX_DEVICE:-cpu}" = cuda ]; then ALL_TESTS+=(test_mlx_cuda_rows); else MLX_NOTE="$MLX_NOTE; (no CUDA): test_mlx_cuda_rows"; fi
    fi
else
    MLX_NOTE="MLX suites not run (OM_MLX_ROOT unset): ${MLX_TESTS[*]}"
fi

is_mlx_test() {
    case "$1" in test_paged_decode | test_qmv_rows | test_mlx_model_executor | test_mlx_step_program | test_mlx_pmath | test_mlx_exact_qmv | test_mlx_fx_qmv | test_mlx_fx_ops | test_mlx_fx_attn | test_mlx_fx_gdn | test_mlx_fx_step | test_mlx_cuda_rows) return 0 ;; *) return 1 ;; esac
}

sources_for() {
    case "$1" in
        test_paged_decode) echo "rt_paged_sdpa.cpp" ;;
        test_qmv_rows | test_qmv_rows_check | test_qmv_rows_emulated | test_cuda_rows_emulated | test_sampling | test_pmath | test_exact_qmv | test_fx | test_fx_qmv | test_fx_kernels | test_fx_ops | test_fx_attn | test_fx_gdn | test_mlx_pmath | test_mlx_exact_qmv | test_mlx_fx_qmv | test_mlx_fx_ops | test_mlx_fx_attn | test_mlx_fx_gdn | test_mlx_cuda_rows) echo "" ;;
        test_mlx_model_executor)
            echo "rt_mlx_model_executor.cpp rt_paged_sdpa.cpp rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_mlx_step_program | test_mlx_fx_step)
            echo "rt_engine.cpp rt_mlx_model_executor.cpp rt_paged_sdpa.cpp rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_plan_validator) echo "rt_plan_validator.cpp" ;;
        test_pools) echo "rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_sha256.cpp" ;;
        test_sha256) echo "rt_sha256.cpp" ;;
        test_content_tag) echo "rt_content_tag.cpp" ;;
        test_attention) echo "rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_reference_executor)
            echo "rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_engine)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_position) echo "rt_position.cpp" ;;
        test_diag | test_completion | test_fault)
            echo "rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp" ;;
        test_substrate) echo "rt_substrate.cpp" ;;
        test_rope_tppe_ab)
            echo "rt_position.cpp rt_reference_executor.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        *) return 1 ;;
    esac
}

# How suite $1 is built: its files, the flags of one compiler call, the name of those flags (kind), what it is linked
# with (extra) and run with (args). Returns 1, with the reason in why and its short form in short, when it cannot be.
plan() {
    local t="$1" srcs s f gen
    why=""
    short=""
    if ! srcs=$(sources_for "$t"); then
        why="unknown test: $t"
        short=unknown
        return 1
    fi
    files=("native/rt/tests/$t.cpp")
    extra=()
    for s in $srcs; do files+=("native/rt/$s"); done
    # On macOS the accelerator half of the hardware record is Objective-C++ over Metal.
    if [ "$t" = test_substrate ] && [ "$(uname -s)" = Darwin ]; then
        files+=("native/rt/rt_accel_metal.mm")
        extra=(-framework Metal -framework Foundation)
    fi
    args=()
    flags=("${FLAGS[@]}")
    kind=plain
    # The suites that compute: optimized, sanitizers kept, they run 2 to 10 times shorter than at -O0. The others are
    # mostly compiler time, which the optimizer would double. libstdc++ checks its containers' bounds by itself only
    # at -O0 (GCC 15), so the checks are asked for by name, libstdc++'s and libc++'s, as om-engine-sys's build does.
    # What the optimizer costs: it takes out a read past the end, or a signed overflow, whose value nothing uses on
    # the path taken, before the sanitizer can see it. UNOPTIMIZED=1 leaves -O2 out (not of the last two, which had it
    # from the start): the nightly run does, and a suite that is red only there goes back (Result 16).
    case "$t" in
        test_pmath | test_fx | test_fx_ops | test_fx_attn | test_mlx_exact_qmv | test_mlx_fx_qmv | test_mlx_fx_ops | test_mlx_fx_attn | test_mlx_fx_gdn)
            [ "${UNOPTIMIZED:-}" = 1 ] || kind=optimized
            ;;
        test_fx_gdn | test_fx_kernels) kind=optimized ;;
    esac
    if [ "$kind" = optimized ]; then
        flags+=(-O2 -D_GLIBCXX_ASSERTIONS -D_LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
    fi
    # The emulated row kernel compiles the Metal body of rt_qmv_rows.h as C++: take the raw string out of the header.
    if [ "$t" = test_qmv_rows_emulated ]; then
        gen="$WORK/gen"
        mkdir -p "$gen"
        awk '/^    return R"METAL\($/ { on = 1; n++; next } /^\)METAL";$/ { on = 0 } on { print } END { if (n != 1) exit 1 }' \
            native/rt/rt_qmv_rows.h >"$gen/rt_qmv_rows_body.inc" ||
            why="rt_qmv_rows.h does not hold exactly one METAL raw string (file=native/rt/rt_qmv_rows.h)"
        if [ -z "$why" ] && [ ! -s "$gen/rt_qmv_rows_body.inc" ]; then
            why="the METAL raw string of rt_qmv_rows.h is empty (file=native/rt/rt_qmv_rows.h)"
        fi
        if [ -n "$why" ]; then
            short=body
            return 1
        fi
        flags+=(-I"$gen")
        kind=emulated
    fi
    # The NVIDIA texts of rt_cuda_rows.h, each a raw string of the function that names it.
    if [ "$t" = test_cuda_rows_emulated ]; then
        gen="$WORK/gen-cuda"
        mkdir -p "$gen"
        awk -v dir="$gen" '/^inline const char\* cuda_[a-z_]*\(\) \{$/ { name = $4; sub(/\(\)/, "", name) }
            /^    return R"CUDA\($/ { on = 1; n++; next } /^\)CUDA";$/ { on = 0 } on { print >(dir "/" name ".inc") }
            END { if (n != 4) exit 1 }' native/rt/rt_cuda_rows.h ||
            why="rt_cuda_rows.h does not hold its four CUDA raw strings (file=native/rt/rt_cuda_rows.h)"
        if [ -n "$why" ]; then
            short=body
            return 1
        fi
        flags+=(-I"$gen" -Wno-unknown-pragmas)  # NVIDIA's unroll means nothing to this compiler
        kind=emulated-cuda
    fi
    if is_mlx_test "$t"; then
        if [ -z "${OM_MLX_ROOT:-}" ]; then
            why="needs OM_MLX_ROOT (unset)"
            short="OM_MLX_ROOT unset"
            return 1
        fi
        extra=("${MLX_LINK[@]}")
        flags+=("${MLX_FLAGS[@]}")
        kind="mlx-$kind"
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
            kind=paged
        fi
    fi
    for f in "${files[@]}"; do [ -f "$f" ] || why="$why $f"; done
    if [ -n "$why" ]; then
        why="missing:$why"
        short="missing files"
        return 1
    fi
}

# Sets o to the object of source file $1 under the flags named $2.
object() {
    local name="${1##*/}"
    o="$WORK/$2/${name%.*}.o"
}

# Counts the compilers at work in at_work. Not with $(...), nor object above: an interrupt that comes while bash 5.2 is in
# a $(...) can be lost, and the run then goes on to its end and answers 0. Both run once per file while compilers work.
working() {
    local line
    at_work=0
    jobs -rp >"$WORK/jobs"
    while read -r line; do at_work=$((at_work + 1)); done <"$WORK/jobs"
}

# Starts the compiler for the object $1 with the arguments after it, beside the others, at most JOBS at a time. What it
# says goes to $1.log. The object is there only when this compiler succeeded. Each has a process group of its own
# (set -m), so that the end of the script, Ctrl-C included, ends the compiler too and not only the shell that waits.
compile() {
    local made="$1"
    shift
    while working; [ "$at_work" -ge "$JOBS" ]; do sleep 0.05; done
    set -m
    { "$CXX" "$@" -o "$made.part" && mv "$made.part" "$made"; } </dev/null >"$made.log" 2>&1 &
    set +m
}
ended() {
    local group
    for group in $(jobs -rp); do kill -- "-$group" 2>/dev/null || true; done
    wait 2>/dev/null || true
    rm -rf "$WORK"
}
trap ended EXIT
# Without this, bash forgets an interrupt that comes while a short program of its own runs in front (the `sleep`
# above) and that program ends well: the run then went on to its end and could answer 0.
trap 'exit 130' INT

if [ "$#" -gt 0 ]; then TESTS=("$@"); else TESTS=("${ALL_TESTS[@]}"); fi

JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN)}
if ! [ "$JOBS" -ge 1 ]; then
    echo "JOBS is not a positive number (JOBS=$JOBS)" >&2
    exit 1
fi
case "${UNOPTIMIZED:-}" in "" | 1) ;; *) echo "UNOPTIMIZED is neither empty nor 1 (UNOPTIMIZED=$UNOPTIMIZED)" >&2; exit 1 ;; esac
echo "=== building ${#TESTS[@]} suites, $JOBS compilers at a time${UNOPTIMIZED:+ (UNOPTIMIZED=1)}"
begun=" "
for t in "${TESTS[@]}"; do
    plan "$t" || continue
    mkdir -p "$WORK/$kind"
    for f in "${files[@]}"; do
        object "$f" "$kind"
        case "$begun" in *" $o "*) continue ;; esac
        begun="$begun$o "
        own=()
        case "$f" in *.mm) own=(-fobjc-arc) ;; esac
        compile "$o" "${flags[@]}" "${own[@]+"${own[@]}"}" -c "$f"
    done
done
wait

passed=()
failed=()
for t in "${TESTS[@]}"; do
    echo "=== $t"
    if ! plan "$t"; then
        echo "$why"
        failed+=("$t ($short)")
        continue
    fi
    objects=()
    built=1
    for f in "${files[@]}"; do
        object "$f" "$kind"
        objects+=("$o")
        cat "$o.log" || true  # none for a file that was missing above and is there now
        [ -f "$o" ] || built=0
    done
    if [ "$built" = 0 ] || ! "$CXX" "${flags[@]}" "${objects[@]}" "${extra[@]+"${extra[@]}"}" -o "$WORK/$t"; then
        failed+=("$t (build)")
        continue
    fi
    if "$WORK/$t" "${args[@]+"${args[@]}"}"; then
        passed+=("$t")
    else
        failed+=("$t (run)")
    fi
    mv -f "$WORK/$t" "$OUT_DIR/$t"  # for whoever wants to run it by hand
done

echo
echo "=== summary: ${#passed[@]} passed, ${#failed[@]} failed"
for t in "${passed[@]+"${passed[@]}"}"; do echo "  PASS $t"; done
for t in "${failed[@]+"${failed[@]}"}"; do echo "  FAIL $t"; done
[ -z "$MLX_NOTE" ] || echo "  $MLX_NOTE"
[ "${#failed[@]}" -eq 0 ]
