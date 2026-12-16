#!/usr/bin/env bash
# Provenance: written in Atoma-Engineering-Lab for intake IR-A-ENG-01 (ONE_MIND.md 4.6).
#
# Intake stage I8: parity of the refactored engine core against its source.
# The criterion was fixed before the first run (ONE_MIND.md 4.6, IR-A-ENG-01):
#
#   P1  The sandbox copy matches its manifest (the source at the pinned commit).
#   P2  The source's own eight test suites, byte-identical to the sandbox copy,
#       pass against the REFACTORED sources under ASan + UBSan.
#   P3  tests/parity_trace.cpp prints byte-identical output when built against
#       the SOURCE and against the REFACTORED engine: tokens, receipts, logits
#       bits, page and snapshot bytes, and every refusal's status code.
#
# Usage: native/rt/tests/run_parity.sh [tag]      (CXX overrides the compiler)
# Writes its receipt to evidence/intake/engine-core/parity/<tag>/ (default tag: os-arch),
# so a run on one machine never overwrites the evidence from another.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
CXX=${CXX:-c++}
# Portable SHA-256: macOS has no GNU `sha256sum -c --quiet`; `shasum -a 256` exists on both.
if command -v shasum >/dev/null 2>&1; then SHA=(shasum -a 256); else SHA=(sha256sum); fi
lines() { wc -l < "$1" | tr -d ' '; }
WORK=${WORK:-$(mktemp -d "${TMPDIR:-/tmp}/rt-parity.XXXXXX")}
TAG=${1:-$(uname -s | tr 'A-Z' 'a-z')-$(uname -m)}
EVID="$ROOT/evidence/intake/engine-core/parity/$TAG"
SANDBOX="$ROOT/sandbox/engine-core"
mkdir -p "$EVID" "$WORK/src/native/rt/tests" "$WORK/new/native/rt/tests" "$WORK/bin"
FLAGS=(-std=c++20 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -g -pthread -DRT_TESTING)
SUITES=(test_plan_validator test_pools test_sha256 test_attention test_position test_reference_executor test_engine test_rope_tppe_ab)
CORE=(rt_engine.cpp rt_sha256.cpp rt_plan_validator.cpp rt_page_pool.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_attention_reference.cpp rt_reference_executor.cpp rt_position.cpp)
# Files the refactored engine has and the source copy does not (packet SV-7b).
NEW_ONLY=(rt_content_tag.cpp)

echo "== P1 sandbox manifest"
if ! out=$(cd "$SANDBOX" && grep -v '^#' MANIFEST.sha256 | "${SHA[@]}" -c 2>&1); then echo "$out" | grep -v ': OK$'; echo "P1 FAIL: sandbox differs from its manifest"; exit 1; fi
echo "P1 PASS: $(grep -vc '^#' "$SANDBOX/MANIFEST.sha256" | tr -d ' ') files match the manifest"

# Two staged trees. `src` is the sandbox, untouched. `new` is the refactored
# engine with the SANDBOX's test files laid over it, so the tests that run are
# the source's tests byte for byte and the code under test is ours.
cp "$SANDBOX"/native/rt/*.h "$SANDBOX"/native/rt/*.cpp "$WORK/src/native/rt/"
cp "$SANDBOX"/native/rt/tests/* "$WORK/src/native/rt/tests/"
cp "$ROOT"/native/rt/*.h "$ROOT"/native/rt/*.cpp "$WORK/new/native/rt/"
cp "$SANDBOX"/native/rt/tests/*.cpp "$SANDBOX"/native/rt/tests/rt_test.h "$WORK/new/native/rt/tests/"
for t in "${SUITES[@]}"; do
    cmp -s "$SANDBOX/native/rt/tests/$t.cpp" "$WORK/new/native/rt/tests/$t.cpp" || { echo "staged $t.cpp differs from the sandbox"; exit 1; }
done
cp "$ROOT/native/rt/tests/parity_trace.cpp" "$ROOT/native/rt/tests/rt_step_driver.h" "$WORK/src/native/rt/tests/"
cp "$ROOT/native/rt/tests/parity_trace.cpp" "$ROOT/native/rt/tests/rt_step_driver.h" "$WORK/new/native/rt/tests/"

sources_for() {
    case "$1" in
        test_plan_validator) echo "rt_plan_validator.cpp" ;;
        test_pools) echo "rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_sha256.cpp" ;;
        test_sha256) echo "rt_sha256.cpp" ;;
        test_attention) echo "rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_position) echo "rt_position.cpp" ;;
        test_reference_executor | test_rope_tppe_ab)
            echo "rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp" ;;
        test_engine) echo "${CORE[*]} ${NEW_ONLY[*]}" ;;
    esac
}

echo "== P2 source suites against refactored sources"
: > "$EVID/suites.txt"
fail=0
for t in "${SUITES[@]}"; do
    files=("$WORK/new/native/rt/tests/$t.cpp")
    for s in $(sources_for "$t"); do files+=("$WORK/new/native/rt/$s"); done
    if (cd "$WORK/new" && "$CXX" "${FLAGS[@]}" -Inative/rt "${files[@]}" -o "$WORK/bin/$t") &&
        (cd "$WORK/new" && "$WORK/bin/$t" > "$WORK/bin/$t.log" 2>&1); then
        echo "PASS $t" | tee -a "$EVID/suites.txt"
    else
        echo "FAIL $t" | tee -a "$EVID/suites.txt"
        tail -20 "$WORK/bin/$t.log" 2>/dev/null || true
        fail=1
    fi
done
[ "$fail" -eq 0 ] || { echo "P2 FAIL"; exit 1; }
echo "P2 PASS: ${#SUITES[@]} of ${#SUITES[@]} source suites"

echo "== P3 parity trace, source against refactored"
for side in src new; do
    files=("$WORK/$side/native/rt/tests/parity_trace.cpp")
    for s in "${CORE[@]}"; do files+=("$WORK/$side/native/rt/$s"); done
    if [ "$side" = new ]; then for s in "${NEW_ONLY[@]}"; do files+=("$WORK/new/native/rt/$s"); done; fi
    (cd "$WORK/$side" && "$CXX" "${FLAGS[@]}" -Inative/rt -Inative/rt/tests "${files[@]}" -o "$WORK/bin/parity_trace_$side")
    "$WORK/bin/parity_trace_$side" > "$WORK/bin/trace_$side.txt"
done
cp "$WORK/bin/trace_src.txt" "$EVID/trace_source.txt"
cp "$WORK/bin/trace_new.txt" "$EVID/trace_refactored.txt"
if cmp -s "$WORK/bin/trace_src.txt" "$WORK/bin/trace_new.txt"; then
    echo "P3 PASS: $(lines "$WORK/bin/trace_new.txt") trace lines identical, sha256 $("${SHA[@]}" < "$WORK/bin/trace_new.txt" | cut -c1-64)"
else
    echo "P3 FAIL: traces differ"
    diff "$WORK/bin/trace_src.txt" "$WORK/bin/trace_new.txt" | head -20
    exit 1
fi

{
    echo "intake: IR-A-ENG-01  stage: I8 parity"
    echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "repo_commit: $(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown) (tree may hold uncommitted changes; see refactored_tree_sha256)"
    echo "source: sbarteau2022/Rust-TS-Tokio-Inference-Engine @ e2ef7dc5245bcd00abdec78bacff4f7a006b8f55"
    echo "manifest_sha256: $("${SHA[@]}" < "$SANDBOX/MANIFEST.sha256" | cut -c1-64)"
    echo "refactored_tree_sha256: $(cd "$ROOT/native/rt" && find . -maxdepth 1 -type f \( -name '*.h' -o -name '*.cpp' \) | sort | xargs "${SHA[@]}" | "${SHA[@]}" | cut -c1-64)"
    echo "compiler: $("$CXX" --version | head -1)"
    echo "host: $(uname -srm)"
    echo "flags: ${FLAGS[*]}"
    echo "P1: PASS"
    echo "P2: PASS ${#SUITES[@]}/${#SUITES[@]}"
    echo "P3: PASS trace_lines=$(lines "$WORK/bin/trace_new.txt") trace_sha256=$("${SHA[@]}" < "$WORK/bin/trace_new.txt" | cut -c1-64)"
} > "$EVID/RECEIPT.txt"
cat "$EVID/RECEIPT.txt"
