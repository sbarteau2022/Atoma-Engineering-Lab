#!/bin/bash
# GDB-M1b part A at b4e9ae9e. Stops at the first failure.
E=$HOME/dev/gdb-evidence/b4e9ae9e; source $E/env.sh; cd $HOME/dev/atoma-res || exit 1
run(){ n=$1; shift; echo "$n: $*" >> $E/logs/commands.txt; "$@" > $E/logs/$n.log 2>&1; r=$?; echo "$n rc=$r $(date -u +%H:%M:%SZ)" | tee -a $E/logs/progress.txt; [ $r = 0 ] || exit $r; }
run A1 cargo test --release -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1
run A2 cargo test --release -p om-drive --features mlx --test mlx_residency -- --nocapture --test-threads=1
run A3 cargo test --release -p om-server --features mlx --test overlap --test rows -- --nocapture --test-threads=1
run A5 env OUT_DIR=$CARGO_TARGET_DIR/rt-tests native/rt/tests/run_tests.sh
echo "parta done $(sysctl -n vm.swapusage)" >> $E/logs/progress.txt
