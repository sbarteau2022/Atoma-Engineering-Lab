#!/usr/bin/env bash
# Builds the two arms of issue 348 and runs the paired benchmark of one precision. The base arm is this tree; the
# candidate is this tree with evidence/hypercore/writer/CANDIDATE.patch, which is not on main.
# Provenance: written in this repository, 2026-12-31.
# Usage: OM_MLX_ROOT=<mlx> scripts/bench/writer_m1.sh 4|8 <checkpoint dir> <out dir>   (PAIRS, WIDTHS, NEW, COMPLETIONS)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 3 ] && [ -n "${OM_MLX_ROOT:-}" ] || { grep -m1 '^# Usage' "$0" >&2; exit 2; }
# What the arms are built from and run by. The rest is not looked at: on a disk that folds case, evidence files whose names
# differ in case alone read as changed in a clean checkout.
git diff --stat --exit-code HEAD -- crates native scripts evidence/hypercore Cargo.toml Cargo.lock >&2 ||
    { echo "the tree has changes: commit them, so that the arms have names" >&2; exit 1; }
mkdir -p "$3"; OUT=$(cd "$3" && pwd); MODEL=$(cd "$2" && pwd); W=$(mktemp -d); TREE=$PWD
trap '[ ! -e "$W/tree" ] || git worktree remove --force "$W/tree"; rm -rf "$W"' EXIT
T=${CARGO_TARGET_DIR:-$W/target}
build() { # arm; each tree builds in a folder of its own, or cargo takes one's library for the other's
    local bin
    bin=$(CARGO_TARGET_DIR=$T/$1 cargo test --release --locked -p om-drive --features mlx --test writer_stream --no-run 2>&1 |
        tee "$OUT/build-$1.txt" | sed -n 's/.*Executable.*(\(.*\))/\1/p')
    [ -n "$bin" ] || { tail -20 "$OUT/build-$1.txt" >&2; exit 1; }
    cp "$bin" "$W/$1"
}
build base
git worktree add -q --detach "$W/tree" HEAD
cd "$W/tree"; git apply "$TREE/evidence/hypercore/writer/CANDIDATE.patch"; build candidate; cd "$TREE"
{
    echo "commit=$(git rev-parse HEAD) candidate_patch=$(git hash-object evidence/hypercore/writer/CANDIDATE.patch) bits=$1"
    shasum -a 256 "$W/base" "$W/candidate" "$MODEL/model.safetensors" | sed "s|$W/||"
    uname -srm; rustc --version
    ! command -v sw_vers >/dev/null || { sw_vers; sysctl -n machdep.cpu.brand_string hw.model hw.memsize hw.ncpu; sysctl vm.swapusage; }
} > "$OUT/env-$1.txt"
python3 -IB scripts/bench/writer_pairs.py run --bits "$1" --model "$MODEL" --base "$W/base" --candidate "$W/candidate" --out "$OUT" \
    --pairs "${PAIRS:-12}" --widths "${WIDTHS:-4,8}" --new "${NEW:-64}" --completions "${COMPLETIONS:-128}"
! command -v sysctl >/dev/null || sysctl vm.swapusage >> "$OUT/env-$1.txt" 2>/dev/null || true
