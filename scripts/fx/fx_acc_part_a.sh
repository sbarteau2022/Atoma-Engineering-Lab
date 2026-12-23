#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-23, PR-FX-ACC-1, ONE_MIND.md 3.4.5.5). No source counterpart.
# PR-FX-ACC-1 part A (ONE_MIND.md section 6): every gated-delta layer of one checkpoint's capture
# (scripts/fx/capture_gdn_inputs.py) through fx_gdn_real, JOBS at a time, then the reader.
# Usage: scripts/fx/fx_acc_part_a.sh <capture dir> <label> <out dir> [JOBS]
set -euo pipefail
cap=$1 label=$2 out=$3 jobs=${4:-4}
cd "$(dirname "$0")/../.."
mkdir -p "$out"
bin="$out/fx_gdn_real"
g++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative/rt native/rt/tests/fx_gdn_real.cpp -o "$bin"
read -r Hk Hv Dk Dv K < <(awk '$1=="Hk"{print $2, $4, $6, $8, $10}' "$cap/meta.txt")
tokens=$(awk '$1=="tokens"{print $2}' "$cap/meta.txt")
rms=$(awk '$1=="rms_eps"{print $2}' "$cap/meta.txt")
l2=$(awk '$1=="l2_eps"{print $2}' "$cap/meta.txt")
for w in "$cap"/layer-*.w; do
    n=$(basename "$w" .w)
    echo "$w ${w%.w}.f32 $Hk $Hv $Dk $Dv $K $tokens $rms $l2 $label-$n $out/$label-$n"
done | xargs -P "$jobs" -L 1 "$bin"
python3 -I -B scripts/fx/fx_acc_read.py "$label" "$out"/"$label"-layer-*.txt | tee "$out/$label-part-a.txt"
