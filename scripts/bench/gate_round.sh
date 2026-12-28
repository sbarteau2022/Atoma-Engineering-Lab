#!/bin/bash
# One part of PR-GATE-ROUND (evidence/metal4/gate-round/PREREG.txt). Usage: gate_round.sh <first rank> <count> <dir>
# Needs PY, MODEL, WIDTH, DIGEST, DATA, MAIN_RUNNER, FIX_RUNNER and MAIN. No server is started.
set -euo pipefail
first=$1 count=$2 d=$3 chunk=25
cause="$PY -I -B scripts/bench/miss_cause.py" round="$PY -I -B scripts/bench/gate_round.py"
mkdir -p "$d"; : > "$d/part.tsv"
for ((at = first; at < first + count; at += chunk)); do
  n=$((first + count - at < chunk ? first + count - at : chunk)); c="$d/$at"; mkdir -p "$c/main" "$c/fix"
  $cause prompts "$MODEL" "$DATA" "$c/cases.txt" "$at" "$n"
  $cause feed "$MODEL" "$c/cases.txt" "$c"
  for arm in main fix; do
    if [ $arm = main ]; then r=$MAIN_RUNNER at_commit=$MAIN; else r=$FIX_RUNNER at_commit=$(git rev-parse HEAD); fi
    "$r" fed "$MODEL" "$DIGEST" evidence/m1/mlx3/cases-mlx3.txt "$c/cases.txt" "$c/fed.txt" \
      "$c/$arm" ours "$at_commit" vision_tower. 2> "$c/$arm.err" || { cat "$c/$arm.err"; exit 1; }
  done
  $round part "$MODEL" "$c/cases.txt" "$c" "$WIDTH" "$d/part.tsv" "$c/main" "$c/fix"
  rm -rf "$c"; date -u +%T
done
$round machinery "$d/part.tsv"
