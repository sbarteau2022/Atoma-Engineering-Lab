#!/usr/bin/env bash
# PR-AHEAD-HOLD (evidence/metal4/ahead-drop/PREREG-HOLD.txt): the four workloads of ahead_drop.sh, the commit before
# the change and this tree by turns, the step ahead on in both.
# Provenance: written in this repository, 2026-12-28.
# Usage: OM_MLX_ROOT=<mlx> MODEL=<checkpoint dir> BASE=<commit> scripts/bench/ahead_hold.sh <out dir>   (ROUNDS=17, the first not read)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -d "${MODEL:-}" ] && [ -n "${BASE:-}" ] || { grep -m1 '^# Usage' "$0" >&2; exit 2; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd); HERE=$PWD; WORK=$(mktemp -d)
trap 'git worktree remove --force "$WORK/base" 2> /dev/null; rm -rf "$WORK"' EXIT
git worktree add --quiet --detach "$WORK/base" "$BASE"
{ echo "base=$(git -C "$WORK/base" rev-parse HEAD)"; echo "hold=$(git rev-parse HEAD)"; uname -srm; } > "$OUT/env.txt"
run() { # arm tree name gap new cancel
    (cd "$2" && CARGO_TARGET_DIR="$WORK/target-$1" OM_STEP_MODEL=$MODEL OM_STAGGER_STREAMS=8 OM_STAGGER_GAP=$4 OM_STEP_NEW=$5 \
        OM_STAGGER_CANCEL=$6 OM_STEP_OVERLAP=1 cargo test --release --offline --quiet -p om-drive --features om-drive/mlx \
        --test mlx_residency step_stagger -- --ignored --nocapture --test-threads=1) 2> "$OUT/last.stderr" \
        | grep '^STAGGER' | sed "s/^STAGGER/STAGGER arm=$1 name=$3/" || { tail -20 "$OUT/last.stderr" >&2; exit 1; }
}
workloads() { run "$1" "$2" W1 0 64 0; run "$1" "$2" W2 8 64 0; run "$1" "$2" W3 4 16 0; run "$1" "$2" W4 8 64 20; }
for round in $(seq "${ROUNDS:-17}"); do
    if [ $((round % 2)) = 1 ]; then workloads base "$WORK/base"; workloads hold "$HERE"
    else workloads hold "$HERE"; workloads base "$WORK/base"; fi
done | tee "$OUT/hold.txt"
rm -f "$OUT/last.stderr"
python3 -I scripts/bench/ahead_hold_read.py "$OUT/hold.txt" | tee "$OUT/hold-summary.txt"
