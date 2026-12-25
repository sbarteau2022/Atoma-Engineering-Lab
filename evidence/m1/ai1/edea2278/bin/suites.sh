#!/bin/bash
# AI1-M1 item 1 at edea2278. Stops at the first failure.
E=$HOME/dev/ai1-evidence/edea2278; source $E/env.sh; cd $HOME/dev/atoma-ai1 || exit 1
run(){ n=$1; shift; echo "$n: $*" >> $E/logs/commands.txt; "$@" > $E/logs/$n.log 2>&1; r=$?; echo "$n rc=$r $(date -u +%H:%M:%SZ)" | tee -a $E/logs/progress.txt; [ $r = 0 ] || exit $r; }
run S1 env OUT_DIR=$CARGO_TARGET_DIR/rt-tests native/rt/tests/run_tests.sh
run S2 cargo test --release -p om-server --features mlx --test rows --test overlap -- --nocapture --test-threads=1
echo "suites done $(sysctl -n vm.swapusage)" >> $E/logs/progress.txt
