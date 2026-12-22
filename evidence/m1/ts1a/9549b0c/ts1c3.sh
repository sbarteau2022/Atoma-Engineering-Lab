#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; A=$HOME/wdo-mtest/ts1a-9549b0c; mkdir -p $A; cd "$R" || exit 1
[ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
{ echo "commit $H"; echo "server: git archive of that commit, optional TLS dependencies and crates om-server does not use removed (source.diff)"; date -u; sw_vers; rustc --version; sysctl vm.swapusage; } > $A/env.txt
for f in crates/om-server/Cargo.toml Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $A/source.diff
cd $W; $S/step.sh $A/build.log cargo build --release --offline --locked -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || { grep -A6 "^error" $A/build.log | head -20; exit 1; }
cp $CARGO_TARGET_DIR/release/om-server $B; shasum -a 256 $B | tee -a $A/env.txt
$S/serve1.sh $A C 8bit $CARGO_TARGET_DIR/runs "--step-program compiled" -- --overlap off --step-program compiled
echo "retrace lines: $(grep -c 'RT_STEP_PROGRAM retrace' $A/C-8bit-server.log)"; grep "RT_STEP_PROGRAM\|step program" $A/C-8bit-server.log
