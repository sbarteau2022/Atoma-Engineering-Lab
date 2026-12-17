#!/usr/bin/env bash
# Provenance: written in this repository for packet U-1 (PR-VERIFY-M-1), 2026-12-16. Consumer: the review that block asks
# for before its first run; output in evidence/m1/verify-m/dev/engine-faults.txt.
# Faults planted in the engine, on development texts: each patch of evidence/m1/verify-m/dev/faults/ goes onto HEAD in a
# checkout of its own, the runner is built there and run on both checkpoints, and scripts/bench/verify_m_read.py must
# fail every width the patch touches. Then the fault owed from review s7b-R15 F1, which crates/om-server/tests/overlap.rs
# must fail on. Last, the checkout without a patch must pass both.
#   scripts/bench/tests/verify_m_engine_faults.sh        (M1; the working tree is not touched)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
[ -z "$(git status --porcelain -- crates native sandbox scripts evidence/m1/verify-m/dev)" ] || { echo "refused: commit first; the faults go onto HEAD" >&2; exit 2; }
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}"
export OM_MLX_MODEL_8BIT="$HOME/models/Qwen3.5-0.8B-8bit" OM_MLX_MODEL_4BIT="$HOME/models/Qwen3.5-0.8B-4bit"
unset CARGO_TARGET_DIR CARGO_BUILD_TARGET_DIR CARGO_BUILD_TARGET  # each checkout builds in itself
W=$(mktemp -d); T="$W/tree"; BAD=0
trap 'git worktree remove --force "$T" 2> /dev/null || true; rm -rf "$W"' EXIT
git worktree add -q --detach "$T" HEAD
D=evidence/m1/verify-m/dev
echo "commit $(git rev-parse HEAD)"
gate() { # name: the procedure on the small development file, run A of both checkpoints; leaves the reader's exit in RC
    RC=0
    (cd "$T" && scripts/bench/verify_m_sitting.sh dev "$W/logits" $D/cases-small.txt "$W/rec" 8bit-A 4bit-A) > "$W/out" 2>&1 || RC=$?
    [ "$RC" -lt 2 ] && grep -q '^reader exit' "$W/out" || { tail -20 "$W/out"; echo "refused: $1 did not run to a verdict" >&2; exit 2; }
    sed -n '/^development text/,$p' "$W/out"
    rm -rf "$W/logits" "$W/rec"
}
overlap() { # leaves the test's exit in RC
    RC=0
    (cd "$T" && cargo test --release --offline -p om-server --features mlx --test overlap -- --test-threads=1) > "$W/out" 2>&1 || RC=$?
    grep -q '^test result' "$W/out" || { tail -20 "$W/out"; echo "refused: overlap.rs did not run" >&2; exit 2; }
    grep -E '^test |panicked|^test result|not run' "$W/out"
}
said() { if [ "$1" = "$2" ]; then echo "ok: $3"; else echo "NOT as expected: $3"; BAD=1; fi; }
for p in one-row-too-many state-of-the-full-pass mlx-rows-product one-kv-row-too-many; do
    echo; echo "== $p"
    git -C "$T" apply "$PWD/$D/faults/$p.patch"
    gate "$p"
    git -C "$T" checkout -q -- native
    if [ "$p" = one-kv-row-too-many ]; then
        # The extra row lies past the live positions and the next step overwrites it: live state is right, so no
        # property of the block can fail. The runner's `tail` column sees it.
        said "$RC $(grep -c '; 0 left a byte changed' "$W/out" || true)" "0 0" "$p passes the properties and is seen in the tail"
    elif [ "$p" = mlx-rows-product ]; then
        # MLX sends one or two rows to its one-row kernel (evidence/intake/qmv-rows/AUDIT.txt), so at M = 2 this patch
        # changes no bit (mlx_rows_bits.py beside this script; output in the dev folder) and there is no fault to see.
        # The first run, at 16b3db2, expected four failing widths; its output is kept as engine-faults-first.txt.
        said "$RC $(grep '^M=' "$W/out" | sed 's/  .*//' | tr '\n' ',')" "0 M=2 pass,M=4 FAIL,M=8 FAIL,M=16 FAIL," \
            "$p is caught at 4, 8 and 16 rows; at 2 it is the same product"
    else
        said "$RC $(grep -c '^M=.* FAIL' "$W/out" || true)" "1 4" "$p is caught at every width"
    fi
done
echo; echo "== end_sequence is not called when a request ends (s7b-R15 F1)"
git -C "$T" apply "$PWD/$D/faults/no-end-sequence.patch"
overlap; if [ "$RC" -ne 0 ]; then echo "ok: caught by overlap.rs"; else echo "NOT caught by overlap.rs"; BAD=1; fi
git -C "$T" checkout -q -- crates
echo; echo "== no fault"
gate clean; said "$RC $(grep -c '^M=.* pass' "$W/out" || true)" "0 4" "every width passes"
overlap; said "$RC" 0 "overlap.rs passes"
exit "$BAD"
