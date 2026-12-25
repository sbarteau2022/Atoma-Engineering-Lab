#!/bin/bash
# ATT-M1 part A at b514522c. Stops at the first failure.
E=$HOME/dev/att-evidence/b514522c; source $E/env.sh; cd $HOME/dev/atoma-res || exit 1
run(){ n=$1; shift; echo "$n: $*" >> $E/logs/commands.txt; "$@" > $E/logs/$n.log 2>&1; r=$?; echo "$n rc=$r $(date -u +%H:%M:%SZ)" | tee -a $E/logs/progress.txt; [ $r = 0 ] || exit $r; }
run A1 env OUT_DIR=$CARGO_TARGET_DIR/rt-tests-att native/rt/tests/run_paged_sdpa_tests.sh $OM_MLX_ROOT $OM_MLX_MODEL_8BIT/model.safetensors
run A2 cargo test --release -p om-core --features mlx --test mlx_real_model residency -- --nocapture --test-threads=1
run A3 cargo test --release -p om-drive --features mlx --test mlx_residency -- --nocapture --test-threads=1
run A4 cargo test --release -p om-server --features mlx --test overlap --test rows -- --nocapture --test-threads=1
echo "parta done $(sysctl -n vm.swapusage)" >> $E/logs/progress.txt
