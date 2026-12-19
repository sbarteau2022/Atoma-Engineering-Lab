#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh; W=$HOME/dev/mc1-checks; E=$HOME/wdo-mtest/mc1-d10255b/norm-h2; mkdir -p $E; export CARGO_TARGET_DIR=$HOME/dev/targets/mtest/mc1
export RUSTFLAGS="-Clink-arg=-Wl,-rpath,$OM_MLX_ROOT/lib"
for t in old pr; do f=""; [ $t = pr ] && f="--features pr"; [ $t = old ] && f="--features lh"
 (cd $W/chk-$t && cargo build --release --offline $f) > $E/build-$t.log 2>&1; r=$?; echo "build $t rc=$r"; [ $r = 0 ] || { grep -A6 "^error" $E/build-$t.log | head -20; continue; }; cp $CARGO_TARGET_DIR/release/mc1-chk $W/mc1-chk-$t; done
for b in 8BIT 4BIT; do v=OM_MLX_MODEL_$b; M=${!v}
 for t in old pr; do MC1_DUMP=$W/$b-$t.bin $S/step.sh $E/$b-$t.log $W/mc1-chk-$t $M; grep "MC1_DUMP\|engine \|discovered" $E/$b-$t.log; done
 cmp $W/$b-old.bin $W/$b-pr.bin && echo "$b: resident norm, conv1d, A_log, dt_bias byte equal"; ls -l $W/$b-*.bin; shasum -a 256 $W/$b-*.bin >> $E/dumps.sha256
 MC1_DUMP=$W/$b-plant.bin $S/step.sh $E/$b-plant.log $W/mc1-chk-pr $M plant-gated; grep "planted\|engine " $E/$b-plant.log; cmp $W/$b-pr.bin $W/$b-plant.bin; done
for t in pr old; do n=6e5a49b524507de1281812e622143a1f13ecc9a3e1d50d1d1722a8719f2a2f1a; [ $t = pr ] && n=d10255b3dc7d795ef7753297d26e100de5dc931343a46a7965cc0bfff06ba49a; git -C "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" show $n:native/rt/rt_mlx_model_executor.cpp | diff -u - $W/$t/native/rt/rt_mlx_model_executor.cpp > $E/dump-$t.diff; done
mkdir -p $E/src; cp $W/chk-pr/src/main.rs $E/src/mc1-chk.rs; sysctl vm.swapusage
