#!/bin/bash
S=/private/tmp/claude-501/s/979507835553/scratchpad; source $S/env.sh
E=$HOME/wdo-mtest/day-659464b/serve; mkdir -p $E; cd "/Users/alexbutkovich/Atoma Engineering Lab Unified Repo/wt-mfix" || exit 1
B=$HOME/dev/targets/mtest/speed-bin/after-659464b
$S/step.sh $E/om-core-real.log cargo test --release --offline -p om-core --features mlx --test mlx_real_model -- --nocapture --test-threads=1; echo "om-core mlx_real_model rc=$?"; grep "^test \|not run" $E/om-core-real.log | head
for spec in 4bit:1:on 4bit:2:on 4bit:1:off 4bit:2:off 8bit:1:on 8bit:2:on; do IFS=: read bits d o <<< "$spec"; t=$bits-d$d-$o; v=OM_MLX_MODEL_${bits%bit}BIT; M=${!v}; R=$E/run-$t; rm -rf $R; mkdir -p $R; L=$E/$t-server.log
 sysctl -n vm.swapusage > $E/$t-client.log
 $B --engine mlx --model $M --tokenizer-dir $M --run-dir $R --listen 127.0.0.1:4878 --context 2048 --max-running 4 --pipeline-depth $d --overlap $o > $L 2>&1 & PID=$!
 for i in $(seq 120); do grep -q "listening on" $L && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
 grep -q "listening on" $L || { echo "$t: server did not start"; tail -3 $L; continue; }
 curl -s http://127.0.0.1:4878/v1/engine > $E/$t-engine.json
 python3 -I $HOME/wdo-mtest/async_replay.py . $bits 127.0.0.1:4878 $E/$t-raw.txt >> $E/$t-client.log 2>&1; crc=$?
 kill -TERM $PID; wait $PID; src=$?
 D=$(grep -o "manifest digest [0-9a-f]*" $L | awk '{print $3}')
 $S/step.sh $E/$t-verify.log $B verify-run --engine mlx --run-dir $R --manifest-digest $D --model $M; vrc=$?
 python3 -I -c 'import json,sys; j=json.load(open(sys.argv[1])); f=lambda o,k: o.get(k) if k in o else next((f(v,k) for v in o.values() if isinstance(v,dict) and f(v,k) is not None),None); print({k:f(j,k) for k in ("pipeline_depth","pipeline_depth_asked","no_step_ahead","overlap")})' $E/$t-engine.json
 echo "$t: client=$crc server=$src verify=$vrc; $(grep differing $E/$t-client.log); note: $(grep -i 'served as' $L | head -1)"; rm -rf $R
done
for p in "4bit-d1-on 4bit-d2-on" "4bit-d1-off 4bit-d2-off" "8bit-d1-on 8bit-d2-on"; do set -- $p; cmp $E/$1-raw.txt $E/$2-raw.txt && echo "$1 = $2 byte equal"; done
echo "== mutant C1"; H=native/rt/rt_qmv_rows.h; [ -z "$(git status --porcelain)" ] || { echo "tree not clean"; exit 1; }
python3 -I - <<'PY'
p="native/rt/rt_qmv_rows.h"; s=open(p).read()
a="""          for (int i = 0; i < values_per_thread; i++) {
            accum += x_thread[m][i] * wt[i];"""
assert s.count(a)==1
open(p,"w").write(s.replace(a,a.replace("int i = 0; i < values_per_thread; i++","int i = values_per_thread - 1; i >= 0; i--")))
PY
git diff > $E/mutant-c1.diff; git diff --stat
native/rt/tests/run_tests.sh test_qmv_rows > $E/mutant-c1.log 2>&1; echo "mutant rc=$? (must not be 0)"; tail -6 $E/mutant-c1.log
git checkout -q -- $H; echo "after revert, changes: $(git status --porcelain | wc -l)"
native/rt/tests/run_tests.sh test_qmv_rows > $E/mutant-c1-reverted.log 2>&1; echo "reverted rc=$?"; sysctl vm.swapusage
