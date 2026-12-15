#!/usr/bin/env bash
# Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-15.
# Captures K/V pages from runs of this repository's MLX executor, then prints the byte budget of
# both checkpoints. Run from anywhere; writes <q>bit-budget.txt and <q>bit-raw-counts.tsv.gz here.
# The page files (model activations, up to 420 MB each) stay in a work folder; their hashes are kept.
# Usage: evidence/m1/bytes/byte_budget.sh <empty work folder>
set -euo pipefail
WORK="$(cd "${1:?usage: byte_budget.sh <empty work folder>}" && pwd)"
[ -z "$(ls -A "$WORK")" ] || { echo "refused: $WORK is not empty" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
HERE=evidence/m1/bytes
PY="$HOME/baselines/mlx-lm/bin/python"
P=sandbox/mlx-executor/parity
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}" HF_HUB_OFFLINE=1
(cd $P && cargo build --offline --release)
clang++ -std=c++20 -O3 -Wall -Wextra -Werror -shared -fPIC $HERE/coder.cpp -o "$WORK/coder.dylib"
mkdir "$WORK/test"
"$PY" -I -B $HERE/test_coder.py $HERE/byte_budget.py $HERE/coder.cpp "$WORK/test" > $HERE/test_coder.txt
# The ids of PR-MLX-2's case p1-1024, and PR-PAGED-1's ids file for the longer run.
"$PY" -I -c 'import struct, sys
lines = open(sys.argv[1]).read().splitlines()
ids = [int(x) for x in lines[lines.index("case p1-1024") + 1].split()[2:]]
assert len(ids) == 1024
open(sys.argv[2], "wb").write(struct.pack("<1024I", *ids))' $P/cases-mlx2.txt "$WORK/p1-1024.u32"
: > $HERE/captures.txt
for q in 8 4; do
    case $q in
        8) D=7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
        4) D=b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
    esac
    M="$HOME/models/Qwen3.5-0.8B-${q}bit"
    for run in "p1-1024 $WORK/p1-1024.u32 1024 64" "text-8192 evidence/m1/paged-sdpa/token_ids_32784.u32 8128 64" \
            "text-32768 evidence/m1/paged-sdpa/token_ids_32784.u32 32704 64"; do
        read -r name ids prompt new <<< "$run"
        F="$WORK/${q}bit-$name.pages"
        echo "${q}bit $name prompt=$prompt new=$new $($P/target/release/sandbox-mlx-executor-parity decode "$M" $D "$ids" \
            "$prompt" "$new" paged-decode "$F" vision_tower. | grep '^pages')" >> $HERE/captures.txt
        shasum -a 256 "$F" | sed "s#$WORK/##" >> $HERE/captures.txt
    done
    "$PY" -I -B $HERE/byte_budget.py "$M" $q $P/weights_digest.py "$WORK/coder.dylib" "$WORK/${q}bit-raw-counts.tsv" \
        "p1-1024=$WORK/${q}bit-p1-1024.pages:1088" "text-8192=$WORK/${q}bit-text-8192.pages:8192" \
        "text-32768=$WORK/${q}bit-text-32768.pages:32768" > $HERE/${q}bit-budget.txt
    gzip -9 -n -c "$WORK/${q}bit-raw-counts.tsv" > $HERE/${q}bit-raw-counts.tsv.gz
done
