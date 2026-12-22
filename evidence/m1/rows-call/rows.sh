#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; H=34f717274c223b3073e3779206339626b2d5f73eef158b2d71287f7cd0567135; W=/Users/alexbutkovich/dev/rows-notls; C=/Users/alexbutkovich/dev/rows-stats; E=$HOME/wdo-mtest/rows-call; mkdir -p $E
cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1; [ -z "$(git status --porcelain)" ] || { echo "tree not clean"; exit 1; }; git checkout -q --detach $H || exit 1
{ echo "commit $H"; echo "rows.rs: git archive of that commit, optional TLS dependencies removed (notls.diff)"; date -u; sw_vers; } > $E/env.txt
for f in crates/om-server/Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $E/notls.diff
$S/step.sh $E/step1-run_tests.log native/rt/tests/run_tests.sh; a=$?; echo "step 1 suites rc=$a"; grep "=== summary\|  FAIL" $E/step1-run_tests.log; [ $a = 0 ] || exit 1
cd $W; $S/step.sh $E/step1-rows.log cargo test --release --offline --locked -p om-server --features mlx --test rows -- --nocapture --test-threads=1; a=$?; echo "step 1 rows.rs rc=$a"; grep "^test \|^test result\|panicked\|^error" $E/step1-rows.log | head -20; [ $a = 0 ] || exit 1
clang++ -std=c++20 -O2 -fobjc-arc -I$W/native/rt -isystem $OM_MLX_ROOT/include $C/rows_stats.mm -o $C/rows_stats -L$OM_MLX_ROOT/lib -lmlx -Wl,-rpath,$OM_MLX_ROOT/lib -framework Metal -framework Foundation > $E/step2-build.log 2>&1; echo "step 2 build rc=$?"; grep error $E/step2-build.log | head
for bits in 8 4; do for rows in 4 8; do f=$E/step2-b$bits-r$rows; $C/rows_stats --source $rows $bits 1024 > $f.source.txt 2>&1; sed -n '/Generated source/,$p' $f.source.txt | sed '1d;/^```/d' > $f.metal; $C/rows_stats $f.metal > $f.stats.txt 2>&1; echo "bits=$bits rows=$rows rc=$?"; head -40 $f.stats.txt; done; done
sysctl -n vm.swapusage | tee $E/step3-swap.txt
