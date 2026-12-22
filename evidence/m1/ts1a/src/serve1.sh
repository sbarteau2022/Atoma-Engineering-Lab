#!/bin/bash
# one served replay of R-033's cases. usage: serve1.sh EVIDENCE_DIR NAME BITS RUNS_DIR verify-args -- server-args
source /private/tmp/claude-501/s/979507835553/scratchpad/ts1env.sh; cd "$R" || exit 1
E=$1; t=$2-$3; bits=$3; RD=$4/$t; shift 4; V=(); while [ "$1" != -- ]; do V+=("$1"); shift; done; shift
M=$HOME/models/Qwen3.5-0.8B-$bits; L=$E/$t-server.log; rm -rf $RD; mkdir -p $RD
sysctl -n vm.swapusage > $E/$t-client.log
$B --engine mlx --model $M --tokenizer-dir $M --run-dir $RD --listen 127.0.0.1:4878 --context 2048 --max-running 4 "$@" > $L 2>&1 & PID=$!
for i in $(seq 120); do grep -q "listening on" $L && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
grep -q "listening on" $L || { echo "$t: FAIL server did not start"; tail -3 $L; kill $PID 2>/dev/null; exit 1; }
curl -s http://127.0.0.1:4878/v1/engine > $E/$t-engine.json
python3 -I $HOME/wdo-mtest/async_replay.py . $bits 127.0.0.1:4878 $E/$t-raw.txt >> $E/$t-client.log 2>&1; crc=$?
kill -TERM $PID; wait $PID; src=$?; D=$(grep -o "manifest digest [0-9a-f]*" $L | awk '{print $3}'); echo "$D" > $RD.manifest-digest
echo "$t: client=$crc server=$src; $(grep differing $E/$t-client.log || tail -1 $E/$t-client.log); $(grep 'step program' $L | tail -1)"
for v in "${V[@]}"; do n=$(echo "$v" | sed 's/--step-program //;s/ --math /-/'); $S/step.sh $E/$t-verify-$n.log $B verify-run --engine mlx --run-dir $RD --manifest-digest $D --model $M $v; echo "$t verify-run $v: rc=$? $(grep '^om-server' $E/$t-verify-$n.log | tail -1 | cut -c1-260)"; done
exit $crc
