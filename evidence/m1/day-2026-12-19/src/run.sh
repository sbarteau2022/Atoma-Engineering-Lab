#!/bin/bash
# AUD1-M1 (thread sanitizer), M2, M3 at the tree in wt-mfix. One build or model at a time.
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh
R="/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix"; D=$HOME/dev/aud1-checks; E=$HOME/wdo-mtest/day-659464b; O=$HOME/dev/targets/mtest/aud1; mkdir -p $O
cd "$R" || exit 1
MF=(-std=c++20 -Wall -Wextra -Werror -g -pthread -DRT_HAVE_MLX_EXECUTOR -Inative/rt -Inative/rt/tests -isystem $OM_MLX_ROOT/include)
ML=(-L$OM_MLX_ROOT/lib -lmlx -lobjc -Wl,-rpath,$OM_MLX_ROOT/lib -framework Accelerate)
SRC=$(sed -n '/^        test_mlx_model_executor)/,/;;/p' native/rt/tests/run_tests.sh | grep -o 'rt_[a-z0-9_]*\.cpp' | sed 's#^#native/rt/#')
echo "== M1b test_mlx_model_executor under tsan"
c++ "${MF[@]}" -DRT_TESTING -fsanitize=thread native/rt/tests/test_mlx_model_executor.cpp $SRC "${ML[@]}" -o $O/tsan_exec > $E/aud1-m1-tsan-exec.log 2>&1; echo "build rc=$?"
$S/step.sh $E/aud1-m1-tsan-exec.log $O/tsan_exec; echo "run rc=$?"; grep -c "WARNING: ThreadSanitizer" $E/aud1-m1-tsan-exec.log
echo "== M2"
c++ "${MF[@]}" -Wno-unused -O1 $D/m2/aud1_m2.cpp native/rt/rt_paged_sdpa.cpp "${ML[@]}" -o $O/m2 > $E/aud1-m2.log 2>&1; echo "build rc=$?"
ok=0; for i in $(seq 30); do out=$($O/m2 2>>$E/aud1-m2.log); rc=$?; echo "run $i rc=$rc stdout=$out" >> $E/aud1-m2.log; [ $rc = 0 ] && [ "$out" = COUT-ALIVE ] && ok=$((ok+1)); done; echo "M2 $ok of 30" | tee -a $E/aud1-m2.log
echo "== M3"
export RUSTFLAGS="-Clink-arg=-Wl,-rpath,$OM_MLX_ROOT/lib"
for q in 8BIT 4BIT; do m=OM_MLX_MODEL_$q; $S/step.sh $E/aud1-m3-$q.log cargo run --release --offline --manifest-path $D/m3/Cargo.toml -- "${!m}"; echo "M3 $q rc=$?"; grep "^AUD1\|^FAIL\|error\|panicked" $E/aud1-m3-$q.log | head -8; done
echo "== M1c the same program with the C++ under tsan (real forward and K/V write)"
export RUSTFLAGS="$RUSTFLAGS -Clink-arg=-fsanitize=thread" CXXFLAGS="-fsanitize=thread -g"
$S/step.sh $E/aud1-m1-tsan-forward.log cargo run --release --offline --target aarch64-apple-darwin --manifest-path $D/m3/Cargo.toml -- "$OM_MLX_MODEL_4BIT"; echo "tsan forward rc=$?"
grep -c "WARNING: ThreadSanitizer" $E/aud1-m1-tsan-forward.log; grep "SUMMARY: ThreadSan" $E/aud1-m1-tsan-forward.log | sort | uniq -c | head; grep "^AUD1\|^error" $E/aud1-m1-tsan-forward.log
