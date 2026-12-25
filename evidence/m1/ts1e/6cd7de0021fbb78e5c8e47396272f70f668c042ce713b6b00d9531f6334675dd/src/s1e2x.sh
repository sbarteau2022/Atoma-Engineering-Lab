#!/bin/bash
# Exact arms again, replies only (the runs were verified in s1e2.sh), with the client's wait raised from 300 s to 1800 s.
source $HOME/dev/inf1-evidence/bin/env6cd.sh; mkdir -p $E/b2; RU=$CARGO_TARGET_DIR/runs2
for bits in 8bit 4bit; do
  $S/serve6t.sh $E/b2 X $bits $RU -- --overlap off --step-program compiled --math exact
  echo "b2 $bits exact vs pinned: $(python3 -I $S/diverge.py $E/b/P-$bits-raw.txt $E/b2/X-$bits-raw.txt 2>&1 | head -3 | tr '\n' ' ')"
done
echo "b2 done"
