#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; H=cb3cd431e024a972b9b9d67ec16f33f478949a4d45fb65ade96812761bda3dce; W=/Users/alexbutkovich/dev/pr117-notls; C=/Users/alexbutkovich/dev/pr117-chk; E=$HOME/wdo-mtest/pr117-cb3cd43; mkdir -p $E/replay1 $E/replay2
while kill -0 38203 2>/dev/null; do sleep 10; done
cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1; [ -z "$(git status --porcelain)" ] || { echo "tree not clean"; exit 1; }; git checkout -q --detach $H || exit 1
{ echo "commit $H"; echo "steps 3 and replays: git archive of that commit, optional TLS dependencies removed (notls.diff)"; date -u; sw_vers; rustc --version; } > $E/env.txt
for f in crates/om-server/Cargo.toml Cargo.lock; do git show $H:$f | diff -u - $W/$f; done > $E/notls.diff
$S/step.sh $E/run_tests.log native/rt/tests/run_tests.sh; echo "step 1 rc=$?"; grep "=== summary\|  FAIL" $E/run_tests.log
cd $W; $S/step.sh $E/om-core-mlx_real_model.log cargo test --release --offline --locked -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1; echo "om-core rc=$?"; grep "planted\|^test result\|^error" $E/om-core-mlx_real_model.log
(cd $C && RUSTFLAGS="-Clink-arg=-Wl,-rpath,$OM_MLX_ROOT/lib" CARGO_TARGET_DIR=$CARGO_TARGET_DIR/mc1 cargo build --release --offline) > $E/build-chk.log 2>&1; echo "chk build rc=$?"; grep -A8 "^error" $E/build-chk.log | head
for b in 8BIT 4BIT; do v=OM_MLX_MODEL_$b; for p in clean plant-gated; do a=$p; [ $p = clean ] && a=""; $S/step.sh $E/step3-$b-$p.log $CARGO_TARGET_DIR/mc1/release/mc1-chk ${!v} $a; echo "$b $p: $(grep 'engine \|panicked' $E/step3-$b-$p.log)"; done; done
for r in 1 2; do OM_S2_REPORT=$E/replay$r $S/step.sh $E/mlx_server-replay$r.log cargo test --release --offline --locked -p om-server --features mlx --test mlx_server -- --nocapture --test-threads=1; echo "replay$r rc=$?"; for q in 8bit 4bit; do python3 -I $HOME/wdo-mtest/compare_r033.py . $q $E/replay$r/$q-raw.txt | tail -1; done; done | tee $E/compare-r033.txt
sysctl vm.swapusage
