#!/usr/bin/env bash
# Provenance: written in this repository for PR-PAGED-5 arm W (write-first), 2026-12-17.
# Builds scripts/bench/paged_w.mm, waits for the M1 gate, takes one sitting, reads it.
# Usage: scripts/bench/paged_w.sh --gates-only | <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
MODEL="${MODEL:-$HOME/models/Qwen3.5-0.8B-8bit/model.safetensors}"
MLX="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
BIN="${TMPDIR:-/tmp}/paged_w"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc -Inative/rt -isystem "$MLX/include" \
    -isystem "$MLX/include/metal_cpp" scripts/bench/paged_w.mm -L"$MLX/lib" -lmlx \
    -Wl,-rpath,"$MLX/lib" -framework Metal -framework Foundation -o "$BIN"
if [ "${1:?usage: paged_w.sh --gates-only | <out dir>}" = --gates-only ]; then
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 scripts/bench/paged_w.mm native/rt/rt_paged_sdpa.cpp
    exec "$BIN" --model "$MODEL" --ids "$IDS" --gates-only
fi
OUT="$1"
[ ! -e "$OUT/raw_samples.csv" ] || { echo "refused: $OUT already holds a sitting" >&2; exit 2; }
# PR-PAGED-5: the sitting does not start above 1 GB of swap in use unless the owner says otherwise
# (SWAP_OWNER_OVERRIDE=1, set only on the owner's word).
SWAP_MB=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
echo "swap in use before: ${SWAP_MB} MB"
if [ "${SWAP_OWNER_OVERRIDE:-0}" != 1 ] && awk -v s="$SWAP_MB" 'BEGIN { exit !(s > 1024) }'; then
    echo "refused: ${SWAP_MB} MB of swap in use is above 1 GB (PR-PAGED-5); no sitting started" >&2; exit 3
fi
mkdir -p "$OUT"
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sw_vers; uname -a
    echo "commit=$(git rev-parse HEAD)"; shasum -a 256 scripts/bench/paged_w.mm native/rt/rt_paged_sdpa.cpp
    clang++ --version | head -1; sysctl vm.loadavg vm.swapusage; pmset -g batt; pmset -g therm
}
scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt" >&2; exit 1; }
state BEFORE > "$OUT/env.txt"
"$BIN" --model "$MODEL" --ids "$IDS" --csv "$OUT/raw_samples.csv" | tee "$OUT/harness.log"
state AFTER >> "$OUT/env.txt"
RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
[ "$RC" -eq 0 ] || { echo "VOID: therm_gate exit $RC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
python3 scripts/bench/paged_w.py "$OUT/raw_samples.csv" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
