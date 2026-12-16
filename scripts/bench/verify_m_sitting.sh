#!/usr/bin/env bash
# Provenance: written in this repository for packet U-1 (PR-VERIFY-M-1), 2026-12-16. Consumer: scripts/bench/verify_m_read.py.
# PR-VERIFY-M-1 (ONE_MIND.md §6), or the same procedure on development texts. Nothing here is timed.
#   scripts/bench/verify_m_sitting.sh gate <logits dir> <R-034 logits dir>
#       the gate, once: 2 checkpoints x runs A and B, a process each. Refused while the block is not frozen, on a
#       tree with changes, and when evidence/m1/verify-m/ holds a record.
#   scripts/bench/verify_m_sitting.sh dev <logits dir> <development file> <records dir> [<label>-<run> ...]
#       the same on texts that are none of the cases; any tree. The runs named, or all four.
# The logits, about 12 GB for the gate, stay in <logits dir>; records and environment go to evidence/m1/verify-m/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: verify_m_sitting.sh gate <logits dir> <R-034 dir> | dev <logits dir> <development file> <records dir> [run ...]"
MODE="${1:?$USAGE}"; LOGITS="${2:?$USAGE}"; THIRD="${3:?$USAGE}"
CASES=evidence/m1/mlx3/cases-mlx3.txt
P=sandbox/mlx-executor/parity
# The binary is run from $P/target. A target directory set by the caller would build elsewhere and leave an older
# binary there to be run under this commit's name.
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR CARGO_BUILD_TARGET
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
digest() { case $1 in
    8bit) echo 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
    4bit) echo b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
    *) echo "refused: no checkpoint $1" >&2; exit 2 ;;
esac; }
RUNS=(8bit-A 8bit-B 4bit-A 4bit-B) DEV=()
case $MODE in
    gate)
        [ $# -eq 3 ] || { echo "$USAGE" >&2; exit 2; }
        OUT=evidence/m1/verify-m NEED=14000000
        awk '/PREREG:PR-VERIFY-M-1:BEGIN/{on=1} /PREREG:PR-VERIFY-M-1:END/{on=0} on && /^Status:/' ONE_MIND.md \
            | grep -q 'FROZEN' || { echo "refused: PR-VERIFY-M-1 is not frozen" >&2; exit 2; }
        [ -z "$(git status --porcelain)" ] || { echo "refused: the tree has changes, so no commit names this run" >&2; exit 2; }
        [ -d "$THIRD/paged-decode-served" ] || { echo "refused: no R-034 logits in $THIRD" >&2; exit 2; } ;;
    dev)
        OUT="${4:?$USAGE}" NEED=8000000 DEV=(--dev "$THIRD")
        [ $# -le 4 ] || RUNS=("${@:5}") ;;
    *) echo "$USAGE" >&2; exit 2 ;;
esac
mkdir -p "$OUT"
[ -z "$(find "$OUT" -maxdepth 1 -name '*bit-?.txt')" ] || { echo "refused: $OUT holds a run; it is taken once" >&2; exit 2; }
[ ! -e "$LOGITS" ] || { echo "refused: $LOGITS exists" >&2; exit 2; }
mkdir -p "$LOGITS"
[ "$(df -k "$LOGITS" | awk 'NR == 2 { print $4 }')" -gt "$NEED" ] || { echo "refused: less than $NEED KB free" >&2; exit 2; }
(cd "$P" && cargo build --release --offline)
BIN=$P/target/release/sandbox-mlx-executor-parity
COMMIT=$(git rev-parse HEAD)
{
    echo "commit $COMMIT$([ -z "$(git status --porcelain -- crates native "$P")" ] || echo ' and changes')"
    shasum -a 256 "$BIN"
    (cd "$OM_MLX_ROOT/lib" && shasum -a 256 libmlx.dylib mlx.metallib)
    sw_vers; sysctl -n machdep.cpu.brand_string hw.model hw.memsize
} > "$OUT/env.txt"
for r in "${RUNS[@]}"; do
    q=${r%-*} ab=${r#*-} d="$LOGITS/${r%-*}/${r#*-}"
    mkdir -p "$d"
    "$BIN" verify-m "$HOME/models/Qwen3.5-0.8B-$q" "$(digest "$q")" "$CASES" "$d" "$q" "$ab" "$COMMIT" \
        ${DEV[@]+"${DEV[@]}"} vision_tower.
    cp "$d/$r.txt" "$OUT/$r.txt"
done
rc=0
if [ "$MODE" = gate ]; then
    python3 -I scripts/bench/verify_m_read.py gate "$OUT" "$LOGITS" "$CASES" "$THIRD" evidence/m1/s2b/SHA256SUMS > "$OUT/verdict.txt" || rc=$?
else
    python3 -I scripts/bench/verify_m_read.py dev "$OUT" "$LOGITS" "$THIRD" > "$OUT/verdict.txt" || rc=$?
fi
cat "$OUT/verdict.txt"; echo "reader exit $rc"
exit "$rc"
