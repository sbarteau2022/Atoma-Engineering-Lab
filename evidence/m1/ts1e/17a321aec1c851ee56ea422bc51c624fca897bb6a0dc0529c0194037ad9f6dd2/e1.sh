#!/bin/bash
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1eenv.sh; S=/private/tmp/claude-501/s/979507835553/scratchpad; mkdir -p $E/s1
cd "$R"; [ "$(git rev-parse HEAD)" = $H ] && [ -z "$(git status --porcelain)" ] || { echo "tree wrong"; exit 1; }
{ echo "commit $H"; date -u; sw_vers; rustc --version; c++ --version | head -1; sysctl vm.swapusage; } > $E/env.txt
$S/step.sh $E/s1/native.log native/rt/tests/run_tests.sh test_qmv_rows test_mlx_model_executor; echo "s1 native rc=$?"
cd $W; $S/step.sh $E/s1/rows.log cargo test --release --offline --locked -p om-server --features mlx --test rows -- --nocapture --test-threads 1; echo "s1 rows rc=$?"
