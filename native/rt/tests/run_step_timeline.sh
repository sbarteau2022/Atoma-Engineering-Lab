#!/usr/bin/env bash
# Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
#
# Builds probe_step_timeline optimized (no sanitizers) and runs it over a
# range of context sizes. Output goes to
# evidence/intake/engine-core/timeline/<host tag>.txt with the machine record.
# This measures the engine shell and the probe's own turnaround on the CPU
# oracle. It is NOT a model throughput number (see probe_step_timeline.cpp).
# Usage: native/rt/tests/run_step_timeline.sh [tag]     (CXX overrides the compiler)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
CXX=${CXX:-c++}
TAG=${1:-$(uname -s | tr 'A-Z' 'a-z')-$(uname -m)}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-timeline}
EVID="$ROOT/evidence/intake/engine-core/timeline"
mkdir -p "$OUT_DIR" "$EVID"
CORE=(rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp)
files=(native/rt/tests/probe_step_timeline.cpp)
for s in "${CORE[@]}"; do files+=("native/rt/$s"); done
"$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Inative/rt -Inative/rt/tests "${files[@]}" -o "$OUT_DIR/probe_step_timeline"
# The machine lines come from the substrate test. On macOS its accelerator half is Objective-C++ over Metal.
sub=(native/rt/tests/test_substrate.cpp native/rt/rt_substrate.cpp)
if [ "$(uname -s)" = Darwin ]; then sub+=(native/rt/rt_accel_metal.mm -fobjc-arc -framework Metal -framework Foundation); fi
"$CXX" -std=c++20 -O2 -Wall -Wextra -Werror -DRT_TESTING -Inative/rt -Inative/rt/tests "${sub[@]}" -o "$OUT_DIR/test_substrate"
{
    echo "probe: engine shell cost per decode step, CPU oracle executor (not model throughput)"
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "repo_commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "compiler: $("$CXX" --version | head -1)  flags: -O2"
    "$OUT_DIR/test_substrate" | grep -E '^  (substrate|accel) '
    for round in 1 2 3; do
        for mode in inline detached; do
            for ctx in 0 1024 8192 32768; do
                printf 'round=%s ' "$round"
                "$OUT_DIR/probe_step_timeline" "$ctx" 16 200 "$mode"
            done
        done
    done
} | tee "$EVID/$TAG.txt"
