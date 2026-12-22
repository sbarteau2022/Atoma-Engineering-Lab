#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; E=$HOME/wdo-mtest/ts1a; mkdir -p $E; cd "$R" || exit 1
[ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
{ echo "commit $H"; echo "server: git archive of that commit, optional TLS dependencies and crates om-server does not use removed (source.diff)"; date -u; sw_vers; rustc --version; sysctl vm.swapusage; } > $E/env.txt
for f in crates/om-server/Cargo.toml Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $E/source.diff
$S/step.sh $E/step1-native.log native/rt/tests/run_tests.sh test_mlx_step_program test_mlx_model_executor test_paged_decode test_qmv_rows; echo "step 1 native rc=$?"; grep "=== summary\|  FAIL" $E/step1-native.log
P=$HOME/dev/ts1-paged; rm -rf $P; mkdir -p $P; git archive $H native | tar xm -C $P; sed -i '' 's/st.attn_read = RT_MLX_ATTN_GATHER_SDPA;/st.attn_read = RT_MLX_ATTN_PAGED_DECODE;/' $P/native/rt/tests/test_mlx_step_program.cpp
git show $H:native/rt/tests/test_mlx_step_program.cpp | diff -u - $P/native/rt/tests/test_mlx_step_program.cpp > $E/step1-paged.diff
(cd $P && OUT_DIR=$OUT_DIR-paged $S/step.sh $E/step1-paged.log native/rt/tests/run_tests.sh test_mlx_step_program); echo "step 1 paged rc=$?"; grep "=== summary\|  FAIL\|traces\|differ" $E/step1-paged.log | head
cd $W; $S/step.sh $E/build.log cargo build --release --offline --locked -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || { grep -A6 "^error" $E/build.log | head -20; exit 1; }
cp $CARGO_TARGET_DIR/release/om-server $B; shasum -a 256 $B | tee -a $E/env.txt; RUNS=$HOME/dev/targets/ts1/runs; mkdir -p $E/step2
for q in 8bit 4bit; do
 $S/serve1.sh $E/step2 B $q $RUNS "--step-program off" -- --overlap off --step-program off
 $S/serve1.sh $E/step2 C $q $RUNS "--step-program compiled" "--step-program off" -- --overlap off --step-program compiled
 $S/serve1.sh $E/step2 D $q $RUNS "--step-program fused" "--step-program off" -- --overlap off --step-program fused
 for a in C D; do cmp $E/step2/B-$q-raw.txt $E/step2/$a-$q-raw.txt && echo "$q $a replies = B byte equal"; done
done; sysctl vm.swapusage
