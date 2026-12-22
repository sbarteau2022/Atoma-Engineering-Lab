#!/bin/bash
source $HOME/dev/inf1-evidence/bin/env6cd.sh; mkdir -p $E/b; RU=$CARGO_TARGET_DIR/runs
for bits in 8bit 4bit; do
  $S/serve6.sh $E/b X $bits $RU "--step-program compiled --math exact" -- --overlap off --step-program compiled --math exact
  $S/serve6.sh $E/b P $bits $RU "--step-program compiled --math pinned" -- --overlap off --step-program compiled --math pinned
  echo "b $bits exact vs pinned: $(python3 -I $S/diverge.py $E/b/P-$bits-raw.txt $E/b/X-$bits-raw.txt 2>&1 | head -3 | tr '\n' ' ')"
done
echo "b done"
