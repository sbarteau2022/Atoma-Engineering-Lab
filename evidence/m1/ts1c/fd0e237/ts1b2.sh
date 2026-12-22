#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; E=$HOME/wdo-mtest/ts1c-fd0e237; A=$HOME/wdo-mtest/ts1a-fd0e237; RUNS=$HOME/dev/targets/ts1b/runs; mkdir -p $E/step2 $A; cd "$R" || exit 1
[ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
{ echo "commit $H"; echo "server: git archive of that commit, optional TLS dependencies and crates om-server does not use removed (source.diff)"; date -u; sw_vers; rustc --version; sysctl vm.swapusage; } > $E/env.txt
for f in crates/om-server/Cargo.toml Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $E/source.diff
$S/step.sh $E/step1-native.log native/rt/tests/run_tests.sh test_pmath test_mlx_pmath test_mlx_step_program; s1=$?; echo "S1b step 1 rc=$s1"; grep "=== summary\|  FAIL\|^FAIL\|the file's\|exact graph\|differ" $E/step1-native.log | cut -c1-220
cd $W; $S/step.sh $E/build.log cargo build --release --offline --locked -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || { grep -A6 "^error" $E/build.log | head -20; exit 1; }
cp $CARGO_TARGET_DIR/release/om-server $B; shasum -a 256 $B | tee -a $E/env.txt; cp $E/env.txt $E/source.diff $E/build.log $A/
$S/serve1.sh $A C 8bit $RUNS "--step-program compiled" -- --overlap off --step-program compiled
grep -h "RT_STEP_PROGRAM\|step program" $A/C-8bit-server.log
[ $s1 = 0 ] || { echo "S1b stopped at step 1"; exit 1; }
for q in 8bit 4bit; do $S/serve1.sh $E/step2 P $q $RUNS "--step-program compiled --math pinned" -- --overlap off --step-program compiled --math pinned; done
du -sh $RUNS/P-*; find $RUNS/P-8bit -type f | head; sysctl vm.swapusage
