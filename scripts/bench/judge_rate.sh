#!/bin/bash
# One part of PR-JUDGE-RATE (evidence/metal4/judge-rate/PREREG.txt). Usage: judge_rate.sh <first rank> <count> <dir>
# Needs PY, MODEL, WIDTH, DIGEST, DATA and the parity runner built. No server is started.
set -euo pipefail
first=$1 count=$2 d=$3 chunk=25
runner=sandbox/mlx-executor/parity/target/release/sandbox-mlx-executor-parity
rate="$PY -I -B scripts/bench/judge_rate.py"
mkdir -p "$d"; : > "$d/part.tsv"
for ((at = first; at < first + count; at += chunk)); do
  n=$((first + count - at < chunk ? first + count - at : chunk)); c="$d/$at"; mkdir -p "$c"/{ours,main}
  $rate prompts "$MODEL" "$DATA" "$c/cases.txt" "$at" "$n"
  $rate feed "$MODEL" "$c/cases.txt" "$c"
  for arm in ours main; do
    s=on; [ "$arm" = main ] && s=off
    RT_QMV=$s RT_GDN_TOKEN=$s "$runner" fed "$MODEL" "$DIGEST" evidence/m1/mlx3/cases-mlx3.txt "$c/cases.txt" "$c/fed.txt" \
      "$c/$arm" ours "$(git rev-parse HEAD)" vision_tower. 2> "$c/$arm.err" || { cat "$c/$arm.err"; exit 1; }
    echo "$arm $(grep '^kernel_answer' "$c/$arm/ours-fed.txt") $(grep '^rows_sha256' "$c/$arm/ours-fed.txt" | shasum -a 256 | cut -c1-16)"
  done
  $rate part "$MODEL" "$c/cases.txt" "$c" "$WIDTH" "$d/part.tsv" "ours=$c/ours" "main=$c/main"
  rm -rf "$c"; date -u +%T
done
