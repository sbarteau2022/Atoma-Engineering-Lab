#!/bin/bash
# (c) OFF-SMOKE, both checkpoints: arm R with --restore-points, arm C without; then verify-run R's record.
source $HOME/dev/inf1-evidence/bin/env6cd.sh
C=$E/c; RU=$CARGO_TARGET_DIR/offruns; mkdir -p $C $RU
for bits in 8bit 4bit; do
  M=$HOME/models/Qwen3.5-0.8B-$bits
  for arm in R C; do
    t=$arm-$bits; RD=$RU/$t; RP=$RU/$t.restore; rm -rf $RD $RP; mkdir -p $RD
    X=(); [ $arm = R ] && X=(--restore-points $RP)
    L=$C/$t-server.log; sysctl -n vm.swapusage > $C/$t-client.log
    $B --engine mlx --model $M --tokenizer-dir $M --run-dir $RD --listen 127.0.0.1:4878 --context 2048 --max-running 2 --prefix dag --checkpoint-stride 1 "${X[@]}" > $L 2>&1 & PID=$!
    for i in $(seq 120); do grep -q "listening on" $L && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
    grep -q "listening on" $L || { echo "$t: FAIL server did not start: $(tail -2 $L)"; kill $PID 2>/dev/null; continue; }
    python3 -I $HOME/wdo-mtest/offsmoke.py 127.0.0.1:4878 $C/$t-replies.json 3 4 >> $C/$t-client.log 2>&1; crc=$?
    kill -TERM $PID; wait $PID; src=$?; D=$(grep -o "manifest digest [0-9a-f]*" $L | awk '{print $3}'); echo "$D" > $RD.manifest-digest
    echo "$t: client=$crc server=$src $(tail -1 $C/$t-client.log)"
    if [ $arm = R ]; then
      du -sk $RP | tee $C/$t-restore-size.txt; ls $RP | wc -l >> $C/$t-restore-size.txt
      sqlite3 -readonly $RP/index.sqlite "select count(*), sum(bytes), sum(restores), sum(restores>0) from restore_points;" | tee $C/$t-index.txt
      $S/step.sh $C/$t-verify.log $B verify-run --engine mlx --run-dir $RD --manifest-digest $D --model $M; echo "$t verify-run rc=$? $(grep '^om-server' $C/$t-verify.log | tail -1 | cut -c1-260)"
    fi
  done
  cmp -s $C/R-$bits-replies.json $C/C-$bits-replies.json && echo "$bits: replies equal with and without --restore-points" || echo "$bits: REPLIES DIFFER"
done
echo "c done"
