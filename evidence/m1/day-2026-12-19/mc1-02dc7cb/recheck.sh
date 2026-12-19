#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; E=/Users/alexbutkovich/wdo-mtest/mc1-02dc7cb; cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1
{ echo "commit $(git rev-parse HEAD)"; git status --porcelain | wc -l; date -u; sw_vers; rustc --version; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib; } > $E/env.txt 2>&1; cat $E/env.txt | head -2
$S/step.sh $E/run_tests.log native/rt/tests/run_tests.sh; echo "step 1 run_tests rc=$?"; grep "=== summary\|  FAIL" $E/run_tests.log
(cd /Users/alexbutkovich/dev/mc1-recheck && RUSTFLAGS="-Clink-arg=-Wl,-rpath,$OM_MLX_ROOT/lib" CARGO_TARGET_DIR=$CARGO_TARGET_DIR/mc1 cargo build --release --offline) > $E/build-chk.log 2>&1; echo "chk build rc=$?"; grep -A8 "^error" $E/build-chk.log | head -20
for b in 8BIT 4BIT; do v=OM_MLX_MODEL_$b; for p in "" plant-gated; do $S/step.sh $E/step3-$b-${p:-clean}.log $CARGO_TARGET_DIR/mc1/release/mc1-chk ${!v} $p; echo "$b ${p:-clean}: $(grep 'engine \|panicked' $E/step3-$b-${p:-clean}.log)"; done; done
$S/step.sh $E/om-core-mlx_real_model.log cargo test --release --offline -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1; echo "om-core mlx_real_model rc=$?"; grep "planted\|^test result" $E/om-core-mlx_real_model.log
for r in 1 2; do OM_S2_REPORT=$E/replay$r $S/step.sh $E/mlx_server-replay$r.log cargo test --release --offline -p om-server --features mlx --test mlx_server -- --nocapture --test-threads=1; echo "replay$r rc=$?"; for q in 8bit 4bit; do python3 -I $HOME/wdo-mtest/compare_r033.py . $q $E/replay$r/$q-raw.txt | tail -1; done; done | tee $E/compare-r033.txt
git status --porcelain | wc -l; sysctl vm.swapusage
