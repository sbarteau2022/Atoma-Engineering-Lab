#!/bin/bash
# UNP-M1 part A on NEW 64125702. Stops at the first failure.
E=$HOME/dev/unp-evidence/64125702; source $E/env.sh; cd $HOME/dev/atoma-res || exit 1
run(){ n=$1; shift; echo "$n: $*" >> $E/logs/commands.txt; "$@" > $E/logs/$n.log 2>&1; r=$?; echo "$n rc=$r $(date -u +%H:%M:%SZ)" | tee -a $E/logs/progress.txt; [ $r = 0 ] || exit $r; }
run A1 native/rt/tests/run_tests.sh test_qmv_rows test_qmv_rows_emulated test_mlx_model_executor
run A2 cargo test --release -p om-server --features mlx --test rows --test overlap -- --nocapture --test-threads=1
run A3 cargo test --release -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1
echo "parta done" | tee -a $E/logs/progress.txt
