#!/bin/bash
# One part of PR-MISS-CAUSE (evidence/metal4/miss-cause/PREREG.txt). Usage: miss_cause.sh <first rank> <count> <dir>
# Needs PY, MODEL, WIDTH, DIGEST, DATA and the parity runner built. No server is started.
set -euo pipefail
first=$1 count=$2 d=$3 chunk=25
runner=sandbox/mlx-executor/parity/target/release/sandbox-mlx-executor-parity
cause="$PY -I -B scripts/bench/miss_cause.py"
mkdir -p "$d"; : > "$d/part.tsv"
for ((at = first; at < first + count; at += chunk)); do
  n=$((first + count - at < chunk ? first + count - at : chunk)); c="$d/$at"; mkdir -p "$c/main"
  $cause prompts "$MODEL" "$DATA" "$c/cases.txt" "$at" "$n"
  $cause feed "$MODEL" "$c/cases.txt" "$c"
  "$runner" fed "$MODEL" "$DIGEST" evidence/m1/mlx3/cases-mlx3.txt "$c/cases.txt" "$c/fed.txt" \
    "$c/main" ours "$(git rev-parse HEAD)" vision_tower. 2> "$c/main.err" || { cat "$c/main.err"; exit 1; }
  $cause part "$MODEL" "$c/cases.txt" "$c" "$WIDTH" "$d/part.tsv" "$c/main"
  rm -rf "$c"; date -u +%T
done
$cause machinery "$d/part.tsv"
