#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18, for the K-E4 rows sweep (ONE_MIND.md 3.4.5.1, K-LIN-3 item 8),
# on the pattern of scripts/bench/paged_r2.sh. Builds scripts/bench/qmv_rows_sweep.mm against the MLX of
# baselines/mlx-lm, reads each checkpoint's facts with `om-server intel`, waits for the M1 gate, takes one sitting of
# both checkpoints, checks the thermal state after, and reads it with scripts/bench/qmv_rows_sweep.py.
# Usage:
#   scripts/bench/qmv_rows_sweep.sh --dry-run <out dir>   every refusal the sitting makes before it builds; builds
#                                                         and runs nothing (portable)
#   scripts/bench/qmv_rows_sweep.sh --gates-only          correctness and planted faults on both checkpoints, no timing
#   scripts/bench/qmv_rows_sweep.sh <out dir>             the sitting
# Checkpoint directories: MODEL8 and MODEL4, by default $HOME/models/Qwen3.5-0.8B-8bit and -4bit (R-008). Swap rule of
# PR-PAGED-5: the swap in use is recorded before and after, and the sitting does not start above 1 GB of it unless
# OM_SWAP_OVERRIDE holds the owner's words, which env.txt records.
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
SOURCES=(scripts/bench/qmv_rows_sweep.sh scripts/bench/qmv_rows_sweep.mm "$READER" native/rt/rt_qmv_rows.h
         native/rt/rt_qmv_rows_ru.h native/rt/rt_qmv_rows_check.h)

for d in "$MODEL8" "$MODEL4"; do [ -f "$d/model.safetensors" ] || refuse "no checkpoint at $d/model.safetensors"; done
[ -f "$IDS" ] || refuse "no ids at $IDS"
for part in include/mlx/mlx.h lib/libmlx.dylib; do [ -f "$MLX/$part" ] || refuse "no MLX at $MLX ($part missing)"; done
if [ -n "$OUT" ] && [ -n "$(ls "$OUT"/raw_samples_*.csv "$OUT"/parity_*.csv 2>/dev/null)" ]; then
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
    echo "plan: parity and planted faults first, then 5 unmeasured calls an item and 30 rounds rotated, GPU time"
    echo "plan: writes $OUT/{gate.txt,env.txt,facts_8bit.txt,facts_4bit.txt,parity_*bit.csv,raw_samples_*bit.csv,harness.log,summary.txt}"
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

if [ "$MODE" = gates ]; then
    W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SOURCES[@]}"
    for b in 8 4; do
        F=$(flags "$b" "$W/facts_${b}bit.txt"); dir=MODEL$b
        # shellcheck disable=SC2086
        "$BIN" --model "${!dir}/model.safetensors" --ids "$IDS" $F --gates-only
    done
    exit 0
fi

mkdir -p "$OUT"
F8=$(flags 8 "$OUT/facts_8bit.txt")
F4=$(flags 4 "$OUT/facts_4bit.txt")
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sw_vers; uname -a
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SOURCES[@]}"
    (cd "$MLX/lib" && shasum -a 256 libmlx.dylib)
    clang++ --version | head -1; sysctl vm.loadavg vm.swapusage hw.memsize; pmset -g batt; pmset -g therm
}
scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt" >&2; exit 1; }
SWAP=$(swap_rule)
{ state BEFORE; echo "$SWAP"; } > "$OUT/env.txt"
RC=0
for b in 8 4; do
    dir=MODEL$b F=F$b
    # shellcheck disable=SC2086
    "$BIN" --model "${!dir}/model.safetensors" --ids "$IDS" ${!F} --csv "$OUT/raw_samples_${b}bit.csv" \
        --parity "$OUT/parity_${b}bit.csv" | tee -a "$OUT/harness.log" || RC=$?
    [ "$RC" -eq 0 ] || break
done
state AFTER >> "$OUT/env.txt"
[ "$RC" -eq 0 ] || { echo "the harness stopped (exit $RC) before the sitting ended: see $OUT/harness.log" >&2; exit 1; }
RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
[ "$RC" -eq 0 ] || { echo "VOID: therm_gate exit $RC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
RC=0; python3 -I -B "$READER" read "$OUT" > "$OUT/summary.txt" || RC=$?
cat "$OUT/summary.txt"
exit "$RC"
