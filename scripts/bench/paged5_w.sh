#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18, for PR-PAGED-5 (ONE_MIND.md section 6, frozen
# 2026-12-17), from scripts/bench/paged_page_sweep.sh (same build, M1 gate, environment record and
# reader hand-off), with the block's swap rule added (scripts/bench/swap_gate.sh).
# Builds scripts/bench/paged5_w.mm and either runs its gates only (no timing) or takes the one sitting.
#
# Usage: scripts/bench/paged5_w.sh [--owner-allows-swap] (--gates-only | <out dir>)
#   --gates-only          build, then at every context: the planted faults, parity with B, the pool check
#                         and the repeat check. No gate wait, no timing, nothing written but standard output.
#                         The dry run: it also says whether a sitting would start at the swap now in use.
#   <out dir>             the sitting: swap check, M1 gate (up to 60 minutes), swap check again, the
#                         harness, the thermal check, the reader. Refused if <out dir> holds a sitting.
#   --owner-allows-swap   the owner's word to start above 1 GB of swap in use (the block: "unless the
#                         owner says otherwise"). Recorded in swap.txt. It does not excuse an unreadable swap.
# Mac only: clang++, Metal, MLX's C++ library, the model. Exit 0 done; 1 refused, void or failed; 2 usage.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: scripts/bench/paged5_w.sh [--owner-allows-swap] (--gates-only | <out dir>)"
refuse() { echo "refused: $1" >&2; exit "${2:-1}"; }
MODE="" OUT="" ALLOW_SWAP=0
for a in "$@"; do
    case "$a" in
        --owner-allows-swap) ALLOW_SWAP=1 ;;
        --gates-only) [ -z "$MODE" ] || refuse "one mode only; $USAGE" 2; MODE=gates ;;
        -*) refuse "unknown option $a; $USAGE" 2 ;;
        *) [ -z "$MODE" ] || refuse "one mode only; $USAGE" 2; MODE=sitting; OUT="$a" ;;
    esac
done
[ -n "$MODE" ] || refuse "$USAGE" 2
if [ "$MODE" = sitting ]; then
    # One sitting, not repeated: a directory where the harness has run is never reused.
    for f in raw_samples.csv harness.log summary.txt; do
        [ ! -e "$OUT/$f" ] || refuse "$OUT already holds a sitting ($f)" 2
    done
fi

# swap_reading <label>: sets SWAP_LINE to "<label> used_mib=<n> <verdict> (<sysctl text>)" and SWAP_RC
# (0 at most 1 GB, 1 above). An unreadable swap is refused in every mode, the owner's flag or not.
swap_reading() {
    local text rc=0 used
    text=$(sysctl vm.swapusage 2>&1) || refuse "sysctl vm.swapusage failed, so swap cannot be recorded: $text"
    used=$(printf '%s\n' "$text" | scripts/bench/swap_gate.sh) || rc=$?
    [ "$rc" -ne 2 ] || refuse "swap in use is unreadable: $text"
    SWAP_RC=$rc
    if [ "$rc" -eq 0 ]; then SWAP_LINE="$1 $used at most 1 GB ($text)"; else SWAP_LINE="$1 $used ABOVE 1 GB ($text)"; fi
}

MODEL="${MODEL:-$HOME/models/Qwen3.5-0.8B-8bit/model.safetensors}"
MLX="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
BIN="${TMPDIR:-/tmp}/paged5_w"
SRCS=(scripts/bench/paged5_w.mm native/rt/rt_paged_sdpa.cpp native/rt/rt_paged_write_first.h
      native/rt/tests/bench_paged_sdpa.cpp scripts/bench/paged5_w.py scripts/bench/swap_gate.sh)

if [ "$MODE" = sitting ]; then
    # Refuse at once rather than after the gate's wait; the reading that counts is taken after the gate.
    swap_reading "swap early"
    if [ "$SWAP_RC" -ne 0 ] && [ "$ALLOW_SWAP" -ne 1 ]; then
        echo "$SWAP_LINE" >&2
        refuse "more than 1 GB of swap is in use; the block does not start a sitting there unless the owner says otherwise (--owner-allows-swap)"
    fi
fi
for f in "$MODEL" "$IDS" "$MLX/include/mlx/mlx.h" "$MLX/lib/libmlx.dylib"; do
    [ -f "$f" ] || refuse "missing $f (MODEL and OM_MLX_ROOT name the model and MLX)"
done
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc -Inative/rt -isystem "$MLX/include" \
    -isystem "$MLX/include/metal_cpp" scripts/bench/paged5_w.mm -L"$MLX/lib" -lmlx \
    -Wl,-rpath,"$MLX/lib" -framework Metal -framework Foundation -o "$BIN"

if [ "$MODE" = gates ]; then
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SRCS[@]}"
    swap_reading "swap now"
    echo "$SWAP_LINE"
    if [ "$SWAP_RC" -ne 0 ] && [ "$ALLOW_SWAP" -ne 1 ]; then
        echo "a sitting started now would be refused (more than 1 GB of swap; --owner-allows-swap is the owner's override)"
    fi
    exec "$BIN" --model "$MODEL" --ids "$IDS" --gates-only
fi

mkdir -p "$OUT"
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sw_vers; uname -a
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 "${SRCS[@]}"
    clang++ --version | head -1; sysctl vm.loadavg vm.swapusage; pmset -g batt; pmset -g therm; pmset -g | grep -i display || true
}
scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || refuse "the gate never passed, see $OUT/gate.txt"
swap_reading "swap before"
echo "$SWAP_LINE" > "$OUT/swap.txt"
if [ "$SWAP_RC" -ne 0 ]; then
    if [ "$ALLOW_SWAP" -ne 1 ]; then
        echo "REFUSED: more than 1 GB of swap in use at the start" | tee -a "$OUT/swap.txt" "$OUT/REFUSED.txt" >&2
        exit 1
    fi
    echo "started above 1 GB of swap on the owner's word (--owner-allows-swap)" >> "$OUT/swap.txt"
fi
state BEFORE > "$OUT/env.txt"
HRC=0
"$BIN" --model "$MODEL" --ids "$IDS" --csv "$OUT/raw_samples.csv" 2>&1 | tee "$OUT/harness.log" || HRC=$?
state AFTER >> "$OUT/env.txt"
# The reading after is recorded whatever it is; an unreadable one is written down, not a reason to skip the reader.
( swap_reading "swap after"; echo "$SWAP_LINE" ) >> "$OUT/swap.txt" 2>&1 || echo "swap after: no reading" >> "$OUT/swap.txt"
if [ "$HRC" -eq 0 ]; then
    TRC=0; pmset -g therm | scripts/bench/therm_gate.sh || TRC=$?
    if [ "$TRC" -ne 0 ]; then echo "VOID: therm_gate exit $TRC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; fi
fi
# The reader decides what the files hold, a stopped harness included (PARITY-FAIL is a reading of the
# sitting: it has no timing result).
RRC=0
python3 -I -B scripts/bench/paged5_w.py "$OUT" > "$OUT/summary.txt" || RRC=$?
cat "$OUT/summary.txt"
[ "$HRC" -eq 0 ] && [ "$RRC" -eq 0 ]
