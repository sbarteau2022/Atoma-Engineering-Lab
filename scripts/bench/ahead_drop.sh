#!/usr/bin/env bash
# PR-AHEAD-DROP (evidence/metal4/ahead-drop/PREREG.txt): the work run ahead that is thrown away when streams do not
# start and end together, counted by the engine, and the time of each workload with the step ahead on and off.
# Provenance: written in this repository, 2026-12-28.
# Usage: OM_MLX_ROOT=<mlx> MODEL=<checkpoint dir> scripts/bench/ahead_drop.sh <out dir>   (ROUNDS=3)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -d "${MODEL:-}" ] || { grep -m1 '^# Usage' "$0" >&2; exit 2; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd)
{ echo "commit=$(git rev-parse HEAD)"; uname -srm; } > "$OUT/env.txt"
run() { # name gap new cancel overlap
    OM_STEP_MODEL=$MODEL OM_STAGGER_STREAMS=8 OM_STAGGER_GAP=$2 OM_STEP_NEW=$3 OM_STAGGER_CANCEL=$4 OM_STEP_OVERLAP=$5 \
        cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency \
        step_stagger -- --ignored --nocapture --test-threads=1 2> "$OUT/last.stderr" | grep '^STAGGER' | sed "s/^STAGGER/STAGGER name=$1/" \
        || { tail -20 "$OUT/last.stderr" >&2; exit 1; }
}
for round in $(seq "${ROUNDS:-3}"); do
    for overlap in 1 0; do
        run W1 0 64 0 $overlap; run W2 8 64 0 $overlap; run W3 4 16 0 $overlap; run W4 8 64 20 $overlap
    done
done | tee "$OUT/stagger.txt"
rm -f "$OUT/last.stderr"
python3 -I scripts/bench/ahead_drop_read.py "$OUT/stagger.txt" | tee "$OUT/summary.txt"
