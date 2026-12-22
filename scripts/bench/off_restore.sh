#!/usr/bin/env bash
# Provenance: written in this repository for stage OFF (PR-OFF-1, ONE_MIND.md §6 and §3.4.5.6), 2026-12-22, engine
# thread, on the pattern of scripts/bench/gdn_replay.sh. Runner: scripts/bench/off_restore_run.py; reader:
# scripts/bench/off_restore_read.py (self-test scripts/bench/tests/test_off_restore_read.sh).
# PR-OFF-1: restore an evicted recurrent checkpoint from the SSD against recomputing its prefix, on om-server.
# Revision 3 (2026-12-22): the sitting is gated on PR-OFF-1b, which replaces PR-OFF-1 unread (page runs spill too; the
# 6cd7de00 dry run of PR-OFF-1 voided every round). Record headers keep the "PR-OFF-1" format name.
#   scripts/bench/off_restore.sh --dry-run <out dir>
#       builds om-server with MLX and runs round 0 of every cell once at 8 then 4 bit, with the no-reuse run, and reads
#       it: evictions, spills, restores, verify-run and tokens. NO time is recorded, so it may run before the block is
#       frozen, on any tree, with no gate.
#   scripts/bench/off_restore.sh <out dir>
#       the sitting, once: refused while the block is not frozen, on a tree with changes, when <out dir> holds a
#       record, and above 1 GB of swap in use (SWAP_OWNER_OVERRIDE=1 only on the owner's word; env.txt records it).
#       Then m1_gate.sh, 8 bit, 4 bit, therm_gate.sh, the reader. A thermal limit after the sitting makes it VOID.
#   Off macOS (cloud MLX CPU after PORT-1, or Kaggle) only --dry-run runs: H-OFF-0 on real weights, untimed; build with
#   OM_MLX_DEVICE=cpu and OM_MLX_ROOT naming the MLX wheel's package directory (cloud-testing-howto.md section 3).
# Env: OM_MLX_ROOT (default ~/baselines/mlx-lm/.../mlx), MODELS (default ~/models).
# Exit: 0 read; 1 VOID or the reader refused; 2 refused before anything ran.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: off_restore.sh --dry-run <out dir> | <out dir>"
BLOCK=PR-OFF-1b   # the block this sitting answers (ONE_MIND.md §6)
ROUNDS=20   # PR-OFF-1 "Procedure", unchanged in PR-OFF-1b
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
MODELS=${MODELS:-$HOME/models}
DRY=0
if [ "${1:?$USAGE}" = --dry-run ]; then DRY=1; shift; fi
OUT="${1:?$USAGE}"
[ $# -eq 1 ] || { echo "$USAGE" >&2; exit 2; }
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR CARGO_BUILD_TARGET
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
digest() { case $1 in
    8bit) echo 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
    4bit) echo b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
esac; }
[ -z "$(find "$OUT" -maxdepth 1 -name '*bit.txt' 2>/dev/null)" ] || { echo "refused: $OUT holds a record; it is taken once" >&2; exit 2; }
[ -f "$IDS" ] || { echo "refused: no ids file $IDS" >&2; exit 2; }
if [ "$DRY" -eq 0 ] && [ "$(uname)" != Darwin ]; then
    echo "refused: the timed sitting is M1 only (PR-OFF-1b); off macOS run --dry-run" >&2; exit 2
fi
if [ "$DRY" -eq 0 ]; then
    awk -v b="$BLOCK" '$0 ~ "PREREG:" b ":BEGIN"{on=1} $0 ~ "PREREG:" b ":END"{on=0} on && /^Status:/' ONE_MIND.md \
        | grep -q 'FROZEN' || { echo "refused: $BLOCK is not frozen" >&2; exit 2; }
    cargo run -q --release -p om-freeze -- verify > /dev/null || { echo "refused: om-freeze verify fails" >&2; exit 2; }
    grep -q "^$BLOCK " preregistrations.freeze || { echo "refused: $BLOCK has no freeze entry" >&2; exit 2; }
    [ -z "$(git status --porcelain)" ] || { echo "refused: the tree has changes, so no commit names this sitting" >&2; exit 2; }
    SWAP_MB=$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')
    echo "swap in use before: ${SWAP_MB} MB"
    if [ "${SWAP_OWNER_OVERRIDE:-0}" != 1 ] && awk -v s="$SWAP_MB" 'BEGIN { exit !(s > 1024) }'; then
        echo "refused: ${SWAP_MB} MB of swap in use is above 1 GB (PR-OFF-1); no sitting started" >&2; exit 2
    fi
fi
mkdir -p "$OUT"
cargo build -q --release -p om-server --features mlx
BIN=target/release/om-server
COMMIT=$(git rev-parse HEAD)
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ
    echo "commit $COMMIT$([ -z "$(git status --porcelain -- crates native scripts/bench)" ] || echo ' and changes')"
    if [ "$(uname)" = Darwin ]; then
        shasum -a 256 "$BIN" "$IDS"
        (cd "$OM_MLX_ROOT/lib" && shasum -a 256 libmlx.dylib mlx.metallib)
        sw_vers; sysctl -n machdep.cpu.brand_string hw.model hw.memsize; sysctl vm.loadavg vm.swapusage
        pmset -g batt; pmset -g therm
    else
        # Cloud MLX CPU (PORT-1) or Kaggle: dry run only, untimed (PR-OFF-1b "Where each line is settled").
        sha256sum "$BIN" "$IDS" "$OM_MLX_ROOT"/lib/libmlx.so
        echo "OM_MLX_DEVICE=${OM_MLX_DEVICE:-unset}"; uname -srm
        grep -m1 'model name' /proc/cpuinfo; nproc; grep -E 'MemTotal|SwapTotal|SwapFree' /proc/meminfo; cat /proc/loadavg
    fi
    df -h "$TMPDIR" 2>/dev/null || df -h /tmp
    echo "SWAP_OWNER_OVERRIDE=${SWAP_OWNER_OVERRIDE:-0}"
}
if [ "$DRY" -eq 0 ]; then
    scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt" >&2; exit 2; }
    state BEFORE > "$OUT/env.txt"; MODE=(--rounds "$ROUNDS")
else
    state "DRY RUN" > "$OUT/env.txt"; MODE=(--dry)
fi
for q in 8bit 4bit; do
    python3 -I scripts/bench/off_restore_run.py --server "$BIN" --model "$MODELS/Qwen3.5-0.8B-$q" --label "$q" \
        --digest "$(digest "$q")" --ids "$IDS" --commit "$COMMIT" --out "$OUT/$q.txt" "${MODE[@]}"
done
state AFTER >> "$OUT/env.txt"
if [ "$DRY" -eq 0 ]; then
    RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
    [ "$RC" -eq 0 ] || { echo "VOID: therm_gate exit $RC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
fi
rc=0
python3 -I scripts/bench/off_restore_read.py "$OUT/8bit.txt" "$OUT/4bit.txt" > "$OUT/summary.txt" || rc=$?
cat "$OUT/summary.txt"; echo "reader exit $rc"
[ "$rc" -eq 0 ] || exit 1
