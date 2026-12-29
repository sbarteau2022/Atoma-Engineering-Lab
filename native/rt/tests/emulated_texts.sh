#!/usr/bin/env bash
# Take the GPU kernel texts that the *_emulated suites compile as C++ out of their headers, one <name>.inc each.
# Usage: native/rt/tests/emulated_texts.sh DIR   (from the repository root; run_tests.sh and the clang step of
# .github/workflows/gate.yml call it, so both compile the same texts)
# Provenance: written in this repository (2026-12-28, packet ROWS-CUDA); the Metal line was run_tests.sh's.
set -euo pipefail
dir="$1"
mkdir -p "$dir"
# texts HEADER TAG FUNCTION COUNT: the raw strings R"TAG( .. )TAG" of the functions `inline const char* FUNCTION()`.
texts() {
    awk -v dir="$dir" -v open="    return R\"$2(" -v shut=")$2\";" -v fn="^inline const char[*] $3[(][)] [{]\$" -v want="$4" '
        $0 ~ fn { name = $4; sub(/[(][)]/, "", name) }
        $0 == open { on = 1; n++; next }
        $0 == shut { on = 0 }
        on { print > (dir "/" name ".inc"); if (!(name in seen)) { seen[name] = 1; got++ } }
        END { if (n != want || got != want) exit 1 }' "$1" || {
        echo "$1 does not hold exactly $4 non-empty $2 raw strings (file=$1)" >&2
        exit 1
    }
}
texts native/rt/rt_qmv_rows.h METAL 'rt_qmv_rows_body' 1
texts native/rt/rt_qmv_rows_few.h METAL 'rt_qmv_rows_few_body' 1
texts native/rt/rt_cuda_rows.h CUDA 'cuda_[a-z_]*' 4
