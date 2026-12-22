#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; E=$HOME/wdo-mtest/ts1c; mkdir -p $E/step2; cd "$R" || exit 1
[ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
{ echo "commit $H"; shasum -a 256 $B; date -u; sysctl vm.swapusage; } > $E/env.txt
$S/step.sh $E/step1-native.log native/rt/tests/run_tests.sh test_pmath test_mlx_pmath test_mlx_step_program; r=$?; echo "step 1 rc=$r"; grep "=== summary\|  FAIL\|^FAIL\|the file's\|digest\|floats differ" $E/step1-native.log | cut -c1-220
[ $r = 0 ] || { echo "stopped at step 1"; tail -30 $E/step1-native.log | cut -c1-300; exit 1; }
for q in 8bit 4bit; do $S/serve1.sh $E/step2 P $q $HOME/dev/targets/ts1/runs "--step-program fused --math pinned" -- --overlap off --step-program fused --math pinned; done
du -sh $HOME/dev/targets/ts1/runs/P-*; sysctl vm.swapusage
