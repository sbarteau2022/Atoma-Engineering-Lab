#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18, for the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8),
# on the pattern of scripts/bench/paged_r2.sh. Builds scripts/bench/qmv_rows_sweep.mm against the MLX of
# baselines/mlx-lm, reads each checkpoint's facts with `om-server intel`, waits for the M1 gate, takes one sitting of
# both checkpoints, checks the thermal state after, and reads it with scripts/bench/qmv_rows_sweep.py.
# Revised 2026-12-18 (packet K-E4-FIX) to PR-LIN-3 revision 2 and the first R15 (evidence/review/ke4-rows-sweep-R15.txt),
# and again to revision 3 and the second R15 (evidence/review/ke4-rows-sweep-2-R15.txt on submit/ke4-rows-sweep-2-review):
# test_qmv_rows.cpp, gate 1, is hashed with the other frozen files (N2); a harness that stops on a parity failure in a
# timed run says so in VOID.txt, and the reader reads that failure as PR-LIN-3's parity (N5).
# Usage:
#   scripts/bench/qmv_rows_sweep.sh --dry-run <out dir>   every refusal the sitting makes before it builds; builds
#                                                         and runs nothing (portable)
#   scripts/bench/qmv_rows_sweep.sh --gates-only          PR-LIN-3's three correctness gates, no timing: test_qmv_rows
#                                                         (native/rt/tests/run_tests.sh with OM_MLX_ROOT), then the
#                                                         harness's parity and planted faults at 8 then 4 bit. Every
#                                                         gate runs (gate 1 and each width's harness run, whatever the
#                                                         one before gave; within one harness run a parity failure
#                                                         stops it before its planted faults, N10); their logs are
#                                                         printed; exit 1 if any failed
#   scripts/bench/qmv_rows_sweep.sh <out dir>             the sitting, in this order: swap rule and env.txt; the three
#                                                         gates, each logged in the out dir (gate_test_qmv_rows.log,
#                                                         gate_harness_8bit.log, gate_harness_4bit.log), every one run
#                                                         even after a failure (as --gates-only), and any failure makes
#                                                         the sitting VOID
#                                                         (VOID.txt, no timed call); m1_gate.sh (gate.txt); the timed
#                                                         runs at 8 then 4 bit, each a cold pass (a 256 MiB flush read
#                                                         before every call) then a warm pass, stdout and stderr in
#                                                         harness.log, and a harness that stops makes the sitting VOID
#                                                         with no further run (VOID.txt says when it stopped on a parity
#                                                         failure, which the reader reads from harness.log as PR-LIN-3's
#                                                         parity); therm_gate.sh (a limit is VOID); then
#                                                         the reader writes summary.txt in every case, VOID included
# Exit: 0 the sitting was read; 1 VOID or a gate failed (summary.txt says which); 2 refused before anything ran.
# Checkpoint directories: MODEL8 and MODEL4, by default $HOME/models/Qwen3.5-0.8B-8bit and -4bit (R-008). Swap rule of
# PR-PAGED-5: the swap in use is recorded before and after, and the sitting does not start above 1 GB of it unless
# OM_SWAP_OVERRIDE holds the owner's words, which env.txt records. The harness's header (flush bytes, regimes) is
# recorded in env.txt after the timed runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: qmv_rows_sweep.sh --dry-run <out dir> | --gates-only | <out dir>"
refuse() { echo "refused: $*" >&2; exit 2; }
MODE=sitting OUT=""
case "${1:-}" in
    --dry-run) [ $# -eq 2 ] && [ -n "$2" ] || { echo "$USAGE" >&2; exit 2; }; MODE=dry OUT=$2 ;;
    --gates-only) [ $# -eq 1 ] || { echo "$USAGE" >&2; exit 2; }; MODE=gates ;;
    "" | -*) echo "$USAGE" >&2; exit 2 ;;
    *) [ $# -eq 1 ] || { echo "$USAGE" >&2; exit 2; }; OUT=$1 ;;
esac
MODEL8="${MODEL8:-$HOME/models/Qwen3.5-0.8B-8bit}"
MODEL4="${MODEL4:-$HOME/models/Qwen3.5-0.8B-4bit}"
MLX="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
BIN="${TMPDIR:-/tmp}/qmv_rows_sweep"
READER=scripts/bench/qmv_rows_sweep.py
# PR-LIN-3's frozen files, hashed into env.txt BEFORE and AFTER; the reader's FROZEN_FILES lists the same seven and
# checks them against the freeze commit (N2). test_qmv_rows.cpp is gate 1.
SOURCES=(scripts/bench/qmv_rows_sweep.sh scripts/bench/qmv_rows_sweep.mm "$READER" native/rt/rt_qmv_rows.h
         native/rt/rt_qmv_rows_ru.h native/rt/rt_qmv_rows_check.h native/rt/tests/test_qmv_rows.cpp)

for d in "$MODEL8" "$MODEL4"; do [ -f "$d/model.safetensors" ] || refuse "no checkpoint at $d/model.safetensors"; done
[ -f "$IDS" ] || refuse "no ids at $IDS"
for part in include/mlx/mlx.h lib/libmlx.dylib; do [ -f "$MLX/$part" ] || refuse "no MLX at $MLX ($part missing)"; done
# A sitting is taken once (PR-LIN-3): a dir holding any of its records is refused. Gate logs and env.txt alone are
# what a run refused by m1_gate.sh leaves, with nothing timed; they are written again.
if [ -n "$OUT" ] && [ -n "$(ls "$OUT"/raw_samples_*.csv "$OUT"/parity_*.csv "$OUT"/matrices_*.csv "$OUT"/VOID.txt \
                              "$OUT"/summary.txt 2>/dev/null)" ]; then
    refuse "$OUT already holds a sitting"
fi

# The swap in use in MB, from `sysctl -n vm.swapusage` ("total = 3072.00M  used = 1093.25M  free = ...").
swap_used_mb() {
    local line
    line=$(sysctl -n vm.swapusage 2>/dev/null) || return 1
    printf '%s\n' "$line" | awk '{
        for (i = 1; i + 2 <= NF; i++) if ($i == "used" && $(i + 1) == "=") {
            v = $(i + 2); u = substr(v, length(v)); n = substr(v, 1, length(v) - 1)
            if (n !~ /^[0-9]+(\.[0-9]+)?$/) exit 1
            if (u == "M") { print n + 0; exit 0 }
            if (u == "G") { print n * 1024; exit 0 }
            if (u == "K") { print n / 1024; exit 0 }
            exit 1
        }
        exit 1 }'
}
# Prints the line env.txt records; refuses above 1 GB without the owner's override.
swap_rule() {
    local mb
    mb=$(swap_used_mb) || refuse "the swap in use is unreadable (sysctl -n vm.swapusage)"
    if awk -v m="$mb" 'BEGIN { exit !(m > 1024) }'; then
        [ -n "${OM_SWAP_OVERRIDE:-}" ] || refuse "swap in use is $mb MB, above 1 GB (PR-PAGED-5's rule); the owner's override goes in OM_SWAP_OVERRIDE"
        echo "swap_used_mb=$mb, above 1 GB; started on the owner's override: $OM_SWAP_OVERRIDE"
    else
        echo "swap_used_mb=$mb, at most 1 GB"
    fi
}

if [ "$MODE" = dry ]; then
    swap_rule
    echo "plan: checkpoints $MODEL8 and $MODEL4, facts from om-server intel, built against $MLX"
    echo "plan: arms Q1 R RU X; M in 1 2 4 8 16 32 (R at most 8); every matrix shape and the head, 8 then 4 bit"
    echo "plan: gates first, all of them at both widths: test_qmv_rows, then parity and planted faults; any failure is VOID"
    echo "plan: then m1_gate.sh; a cold pass (256 MiB flush read before every call), then a warm pass; 5 unmeasured calls an item and 30 rounds rotated, GPU time"
    echo "plan: writes $OUT/{env.txt,facts_8bit.txt,facts_4bit.txt,gate_test_qmv_rows.log,gate_harness_8bit.log,gate_harness_4bit.log,gate.txt,matrices_*bit.csv,parity_*bit.csv,raw_samples_*bit.csv,harness.log,summary.txt} and VOID.txt if void"
    echo "dry run: nothing built, nothing run"
    exit 0
fi

clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc -Inative/rt -isystem "$MLX/include" \
    -isystem "$MLX/include/metal_cpp" scripts/bench/qmv_rows_sweep.mm -L"$MLX/lib" -lmlx \
    -Wl,-rpath,"$MLX/lib" -framework Metal -framework Foundation -o "$BIN"

# <bits> <facts file>: the checkpoint's report kept in the file; prints the harness flags it states.
flags() {
    local dir=MODEL$1 f
    cargo run -q --offline -p om-server -- intel --model "${!dir}" > "$2" || refuse "om-server intel failed on ${!dir}"
    f=$(python3 -I -B "$READER" facts < "$2") || refuse "the facts of ${!dir} (kept in $2) are not what the sweep reads"
    case " $f " in *" --bits $1 "*) ;; *) refuse "$dir (${!dir}) is not a $1-bit checkpoint: $f" ;; esac
    echo "$f"
}

# <log dir>: PR-LIN-3's three gates, each to its own log, every one run whatever the one before gave, so a failure at
# one width leaves the other width's parity read. Within one width's harness run gates 2 and 3 are one process, and a
# parity failure stops it before the planted faults (N10): that log then shows no gate 3, and the sitting is VOID either
# way. Uses F8 and F4. Prints one line a failure, nothing when all pass.
run_gates() {
    local d=$1 b dir F rc=0
    OM_MLX_ROOT="$MLX" native/rt/tests/run_tests.sh test_qmv_rows > "$d/gate_test_qmv_rows.log" 2>&1 || rc=$?
    [ "$rc" -eq 0 ] || echo "gate 1, test_qmv_rows, failed (exit $rc): see gate_test_qmv_rows.log"
    for b in 8 4; do
        dir=MODEL$b F=F$b rc=0
        # shellcheck disable=SC2086
        "$BIN" --model "${!dir}/model.safetensors" --ids "$IDS" ${!F} --gates-only > "$d/gate_harness_${b}bit.log" 2>&1 \
            || rc=$?
        [ "$rc" -eq 0 ] || echo "gates 2 and 3, the harness's parity and planted faults at $b bit, failed (exit $rc): see gate_harness_${b}bit.log"
    done
}

if [ "$MODE" = gates ]; then
    W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SOURCES[@]}"
    # shellcheck disable=SC2034  # read by name in run_gates
    F8=$(flags 8 "$W/facts_8bit.txt")
    F4=$(flags 4 "$W/facts_4bit.txt")
    FAILED=$(run_gates "$W")
    for g in gate_test_qmv_rows gate_harness_8bit gate_harness_4bit; do echo "=== $g.log"; cat "$W/$g.log"; done
    [ -z "$FAILED" ] || { printf '%s\n' "$FAILED" >&2; exit 1; }
    echo "gates: test_qmv_rows, and parity and planted faults at 8 and 4 bit, all passed"
    exit 0
fi

mkdir -p "$OUT"
# shellcheck disable=SC2034  # F8 and F4 are read by name (${!F}) in run_gates and the timed runs
F8=$(flags 8 "$OUT/facts_8bit.txt")
# shellcheck disable=SC2034
F4=$(flags 4 "$OUT/facts_4bit.txt")
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sw_vers; uname -a
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SOURCES[@]}"
    (cd "$MLX/lib" && shasum -a 256 libmlx.dylib)
    clang++ --version | head -1; sysctl vm.loadavg vm.swapusage hw.memsize; pmset -g batt; pmset -g therm
}
# A cause of VOID, appended to VOID.txt.
void() { echo "VOID: $*" | tee -a "$OUT/VOID.txt" >&2; }
# The end of every sitting that started: the state after, then the reader, whose summary.txt says what was read.
finish() {
    local rc=0
    state AFTER >> "$OUT/env.txt"
    python3 -I -B "$READER" read "$OUT" > "$OUT/summary.txt" 2>&1 || rc=$?
    cat "$OUT/summary.txt"
    [ ! -e "$OUT/VOID.txt" ] || exit 1
    exit "$rc"
}
SWAP=$(swap_rule)
{ state BEFORE; echo "$SWAP"; } > "$OUT/env.txt"
FAILED=$(run_gates "$OUT")
if [ -n "$FAILED" ]; then
    while IFS= read -r line; do void "$line"; done <<< "$FAILED"
    echo "no timed call: a gate failed (PR-LIN-3, Correctness first)" >&2
    finish
fi
scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt; nothing was timed" >&2; exit 1; }
for b in 8 4; do
    dir=MODEL$b F=F$b RC=0
    # shellcheck disable=SC2086
    "$BIN" --model "${!dir}/model.safetensors" --ids "$IDS" ${!F} --csv "$OUT/raw_samples_${b}bit.csv" \
        --parity "$OUT/parity_${b}bit.csv" --matrices "$OUT/matrices_${b}bit.csv" 2>&1 | tee -a "$OUT/harness.log" || RC=$?
    if [ "$RC" -ne 0 ]; then
        # N5: the harness repeats the parity check before timing and stops on a failure; the reader reads those
        # PARITY-FAIL lines from harness.log, so the verdict is PR-LIN-3's parity rule, not VOID alone.
        WHY=""
        if grep -q "^PARITY-FAIL bits=$b " "$OUT/harness.log"; then
            WHY=" on a parity failure in the timed run (PARITY-FAIL in harness.log)"
        fi
        void "the harness stopped (exit $RC) at $b bit$WHY; no later run was started; see harness.log"
        finish
    fi
done
HEADERS=$(grep '^arch=' "$OUT/harness.log") || { void "harness.log holds no harness header (flush bytes)"; finish; }
printf '%s\n' "$HEADERS" | sed 's/^/harness: /' >> "$OUT/env.txt"
RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
[ "$RC" -eq 0 ] || void "therm_gate exit $RC after the sitting"
finish
