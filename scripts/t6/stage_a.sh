#!/usr/bin/env bash
# The run of PR-DECOUPLE-1 stage (a) (ONE_MIND.md section 6, packet T-6): four captures side by side, the score, then
# part 0 again.
#
# Provenance: written in this repository (2026-12-29, packet T-6); no source counterpart.
#
# Usage: stage_a.sh OUT M8 M4      OUT is a new folder; M8 and M4 are the two checkpoints. PYTHON (default python3)
#                                  needs pyarrow; the build needs what `--features mlx` needs (OM_MLX_ROOT).
#        stage_a.sh --again OUT M8 M4   the same OUT after a fault of the machine: a part or score that has its
#                                  receipt is kept, an unfinished one is set aside and run again, and run.txt says so.
# It refuses unless the block is frozen and the code it runs is the freeze commit's, with nothing changed beside it.
set -euo pipefail
again=0
if [ "${1:-}" = --again ]; then again=1; shift; fi
[ $# -eq 3 ] || { echo "stage_a: usage: stage_a.sh [--again] OUT M8 M4" >&2; exit 2; }
out=$1 m8=$2 m4=$3
cd "$(git rev-parse --show-toplevel)"
frozen=$(awk '$1 == "PR-DECOUPLE-1" { print $3 }' preregistrations.freeze)
[ -n "$frozen" ] || { echo "stage_a: PR-DECOUPLE-1 is not frozen (preregistrations.freeze has no line for it)" >&2; exit 1; }
cargo run --quiet --package om-freeze -- verify > /dev/null
code=(crates native third_party Cargo.toml Cargo.lock scripts/t6)
git diff --quiet "$frozen" -- "${code[@]}" || { echo "stage_a: the code is not the freeze commit's ($frozen)" >&2; exit 1; }
[ -z "$(git ls-files --others --exclude-standard -- "${code[@]}")" ] || { echo "stage_a: files git does not know beside the code" >&2; exit 1; }
if [ $again = 0 ]; then mkdir "$out"; fi
cargo build --quiet --release --package om-ffread --features mlx
bin=target/release/om-ffread
export LD_LIBRARY_PATH="$OM_MLX_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
{
    echo "start $(date -u +%FT%TZ) again $again"
    echo "frozen $frozen head $(git rev-parse HEAD)"
    echo "binary $(sha256sum < $bin | cut -d' ' -f1)"
    echo "cpu $(uname -m) $(nproc) threads, $(sed -n 's/^model name[^:]*: //p' /proc/cpuinfo | head -1)"
} >> "$out/run.txt"
"${PYTHON:-python3}" scripts/t6/source.py "$out/source.txt"

capture() { # FIRST FOLDER
    if [ -f "$2/receipt.txt" ]; then return 0; fi
    if [ -e "$2" ]; then mv "$2" "$2.stopped.$(date +%s)"; echo "$(basename "$2") had stopped; run again" >> "$out/run.txt"; fi
    "$bin" capture --model "$m8" --source "$out/source.txt" --out "$2" --windows 256 --first "$1" --count 64 \
        --prompt-tokens 64 --steps 48 --positions 2500 --seed 20261229 > "$2.log" 2>&1
}
running=()
for f in 0 64 128 192; do capture $f "$out/part-$f" & running+=($!); done
for p in "${running[@]}"; do wait "$p" || { echo "stage_a: a capture failed; its log is in $out" >&2; exit 1; }; done
echo "captured $(date -u +%FT%TZ)" >> "$out/run.txt"
if [ ! -f "$out/score/score.txt" ]; then
    if [ -e "$out/score" ]; then mv "$out/score" "$out/score.stopped.$(date +%s)"; echo "score had stopped; run again" >> "$out/run.txt"; fi
    "$bin" score --model "$m8" --fewer-bits "$m4" --sets "$out/part-0,$out/part-64,$out/part-128,$out/part-192" \
        --out "$out/score" --positions 10000 --seed 20261229 --threads 4 > "$out/score.log" 2>&1
fi
echo "scored $(date -u +%FT%TZ)" >> "$out/run.txt"
capture 0 "$out/part-0-repeat"
if cmp -s "$out/part-0/receipt.txt" "$out/part-0-repeat/receipt.txt"; then r=identical; else r=different; fi
echo "part 0 repeated: $r $(date -u +%FT%TZ)" >> "$out/run.txt"
