#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-24, for fix ESY-2 of the om-engine-sys crate audit.
# Runs the engine, completion and pool suites and a short run of the shadow checker (shadow.cpp) under
# ThreadSanitizer, and fails on any report. Linux with gcc: setarch -R turns address randomization off, because
# ThreadSanitizer refuses the address layout some kernels give it.
# Usage: native/rt/tests/run_tsan.sh [calls of the shadow checker]     (CXX overrides g++)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."

calls="${1:-20000}"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
flags=(-std=c++20 -O1 -g -fsanitize=thread -pthread -DRT_TESTING -Inative/rt -Inative/rt/tests)
engine=(rt_engine rt_sha256 rt_plan_validator rt_page_pool rt_content_tag rt_snapshot_store rt_embed_pool
        rt_attention_reference rt_reference_executor rt_position)
mains=(test_pools test_engine test_completion shadow)
mkdir "$out/tests"
printf '%s\n' "${engine[@]}" "${mains[@]/#/tests/}" |
    xargs -P "$(nproc)" -I{} "${CXX:-g++}" "${flags[@]}" -c "native/rt/{}.cpp" -o "$out/{}.o"
objs=("${engine[@]/#/$out/}")
objs=("${objs[@]/%/.o}")
for m in "${mains[@]}"; do
    "${CXX:-g++}" -fsanitize=thread -pthread "$out/tests/$m.o" "${objs[@]}" -o "$out/$m"
done

failed=0
run() {
    echo "=== $*"
    if ! setarch -R "$out/$1" "${@:2}" >"$out/log" 2>&1; then
        failed=$((failed + 1))
        sed -n '1,200p' "$out/log"
    fi
}
run test_pools
run test_engine
for _ in 1 2 3; do run test_completion; done
run shadow --calls "$calls" --stop-at 1
echo "=== $failed of 6 runs failed under ThreadSanitizer"
[ "$failed" -eq 0 ]
