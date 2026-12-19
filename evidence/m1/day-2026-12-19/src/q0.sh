#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh
E=$HOME/wdo-mtest/day-659464b; mkdir -p $E/replay1 $E/replay2
cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1
{ echo "commit $(git rev-parse HEAD)"; git status --porcelain | wc -l; date -u; sw_vers; rustc --version; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib; pmset -g batt | head -1; } > $E/env.txt 2>&1
$S/step.sh $E/run_tests.log native/rt/tests/run_tests.sh; echo "run_tests rc=$?"
$S/step.sh $E/aud1-m5-torus.log cargo test --release --offline -p om-engine-sys --features torus-kernel --no-fail-fast -- --test-threads=1; echo "AUD1-M5 torus rc=$?"
$S/step.sh $E/cargo-om-engine-sys.log cargo test --release --offline -p om-engine-sys --features mlx --no-fail-fast -- --test-threads=1; echo "engine-sys rc=$?"
cargo build --release --offline -p om-server --features mlx > $E/build.log 2>&1; echo "build rc=$?"
B=$CARGO_TARGET_DIR/release/om-server
$S/step.sh $E/intel-8bit.log $B intel --model $OM_MLX_MODEL_8BIT; echo "intel8 rc=$?"
$S/step.sh $E/intel-4bit.log $B intel --model $OM_MLX_MODEL_4BIT; echo "intel4 rc=$?"
grep -h "^machine" $E/intel-*.log
OM_S2_REPORT=$E/replay1 $S/step.sh $E/cargo-om-server.log cargo test --release --offline -p om-server --features mlx --no-fail-fast -- --nocapture --test-threads=1; echo "om-server rc=$?"
$S/step.sh $E/cargo-om-drive.log cargo test --release --offline -p om-drive --features mlx --no-fail-fast -- --nocapture --test-threads=1; echo "om-drive rc=$?"
OM_S2_REPORT=$E/replay2 $S/step.sh $E/mlx_server-replay2.log cargo test --release --offline -p om-server --features mlx --test mlx_server -- --nocapture --test-threads=1; echo "replay2 rc=$?"
