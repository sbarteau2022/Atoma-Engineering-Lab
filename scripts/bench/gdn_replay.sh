#!/usr/bin/env bash
# Provenance: written in this repository for packet GDN-REPLAY (PR-GDN-REPLAY-1), 2026-12-21, on the pattern of scripts/bench/spec_s1.sh,
# scripts/bench/verify_m_sitting.sh and scripts/bench/paged_w.sh.
# Consumer: scripts/bench/gdn_replay_read.py.
# PR-GDN-REPLAY-1 (ONE_MIND.md §6, §3.4.5.6): every PR-SPEC-S1 cell with the gated-delta state kept and replayed.
#   scripts/bench/gdn_replay.sh --dry-run <out dir>
#       builds the runner and runs every cell once at 8 then 4 bit, checking every id, accepted length and both modes' commits. NO
#       time is recorded or printed, so it may run before the block is frozen, on any tree, with no gate.
#   scripts/bench/gdn_replay.sh <out dir>
#       the sitting, once: refused while the block is not frozen, on a tree with changes, when <out dir> holds
#       a record, and above 1 GB of swap in use (SWAP_OWNER_OVERRIDE=1 only on the owner's word; env.txt
#       records it). Then m1_gate.sh, 8 bit, 4 bit, therm_gate.sh, the reader. A thermal limit after the
#       sitting makes it VOID.
# Exit: 0 read; 1 VOID or the reader refused; 2 refused before anything ran.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: gdn_replay.sh --dry-run <out dir> | <out dir>"
ROUNDS=20   # PR-GDN-REPLAY-1 "Procedure"
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
P=sandbox/mlx-executor/parity
DRY=0
if [ "${1:?$USAGE}" = --dry-run ]; then DRY=1; shift; fi
OUT="${1:?$USAGE}"
[ $# -eq 1 ] || { echo "$USAGE" >&2; exit 2; }
# The binary is run from $P/target; a target directory set by the caller would leave an older binary there.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR CARGO_BUILD_TARGET
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
digest() { case $1 in
    8bit) echo 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
    4bit) echo b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
esac; }
[ -z "$(find "$OUT" -maxdepth 1 -name '*bit.txt' 2>/dev/null)" ] || { echo "refused: $OUT holds a record; it is taken once" >&2; exit 2; }
[ -f "$IDS" ] || { echo "refused: no ids file $IDS" >&2; exit 2; }
if [ "$DRY" -eq 0 ]; then
    awk '/PREREG:PR-GDN-REPLAY-1:BEGIN/{on=1} /PREREG:PR-GDN-REPLAY-1:END/{on=0} on && /^Status:/' ONE_MIND.md \
        | grep -q 'FROZEN' || { echo "refused: PR-GDN-REPLAY-1 is not frozen" >&2; exit 2; }
    cargo run -q --release -p om-freeze -- verify > /dev/null || { echo "refused: om-freeze verify fails" >&2; exit 2; }
    grep -q '^PR-GDN-REPLAY-1 ' preregistrations.freeze || { echo "refused: PR-GDN-REPLAY-1 has no freeze entry" >&2; exit 2; }
    [ -z "$(git status --porcelain)" ] || { echo "refused: the tree has changes, so no commit names this sitting" >&2; exit 2; }
    SWAP_MB=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    echo "swap in use before: ${SWAP_MB} MB"
    if [ "${SWAP_OWNER_OVERRIDE:-0}" != 1 ] && awk -v s="$SWAP_MB" 'BEGIN { exit !(s > 1024) }'; then
        echo "refused: ${SWAP_MB} MB of swap in use is above 1 GB (PR-GDN-REPLAY-1); no sitting started" >&2; exit 2
    fi
fi
mkdir -p "$OUT"
(cd "$P" && cargo build --release --offline)
BIN=$P/target/release/sandbox-mlx-executor-parity
COMMIT=$(git rev-parse HEAD)
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ
    echo "commit $COMMIT$([ -z "$(git status --porcelain -- crates native "$P" scripts/bench)" ] || echo ' and changes')"
    shasum -a 256 "$BIN" "$IDS"
    (cd "$OM_MLX_ROOT/lib" && shasum -a 256 libmlx.dylib mlx.metallib)
    sw_vers; sysctl -n machdep.cpu.brand_string hw.model hw.memsize; sysctl vm.loadavg vm.swapusage
    pmset -g batt; pmset -g therm
    echo "SWAP_OWNER_OVERRIDE=${SWAP_OWNER_OVERRIDE:-0}"
}
if [ "$DRY" -eq 0 ]; then
    scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt" >&2; exit 2; }
    state BEFORE > "$OUT/env.txt"; MODE="$ROUNDS"
else
    state "DRY RUN" > "$OUT/env.txt"; MODE=dry
fi
for q in 8bit 4bit; do
    "$BIN" verify-time "$HOME/models/Qwen3.5-0.8B-$q" "$(digest "$q")" "$IDS" "$OUT/$q.txt" "$q" "$COMMIT" "$MODE" vision_tower. --gdn-verify both
done
if [ "$DRY" -eq 0 ]; then
    state AFTER >> "$OUT/env.txt"
    RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
    [ "$RC" -eq 0 ] || { echo "VOID: therm_gate exit $RC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
fi
rc=0
python3 -I scripts/bench/gdn_replay_read.py "$OUT/8bit.txt" "$OUT/4bit.txt" > "$OUT/summary.txt" || rc=$?
cat "$OUT/summary.txt"; echo "reader exit $rc"
[ "$rc" -eq 0 ] || exit 1
