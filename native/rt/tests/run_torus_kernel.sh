#!/bin/bash
# Provenance: packet T-K1, ONE_MIND.md §8.4.12.
# Compiles the toroidal-kernel test and runs it against the T-B vector file.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
out=$(mktemp "${TMPDIR:-/tmp}/test_torus_kernel.XXXXXX")
trap 'rm -f "$out"' EXIT
clang++ -std=c++20 -fobjc-arc -Wall -Wextra -Werror \
    -framework Metal -framework Foundation \
    -I native/rt \
    -o "$out" \
    native/rt/tests/test_torus_kernel.mm \
    native/rt/rt_torus_kernel.mm
"$out" native/rt/rt_torus_kernel.metal scripts/verify/torus_kernel_vectors.txt
