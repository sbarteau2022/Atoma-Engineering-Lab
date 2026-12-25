#!/bin/bash
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
export CARGO_TARGET_DIR=$HOME/dev/targets/pr170 OUT_DIR=$HOME/dev/targets/pr170/rt-tests
S=$HOME/dev/inf1-evidence/bin; E=$HOME/wdo-mtest/pr170-2c6a700; mkdir -p $E
cd "~/Atoma Engineering Lab Unified Repo/wt-170" || exit 1
{ echo "commit $(git rev-parse HEAD)"; git status --porcelain | wc -l; date -u; sw_vers; rustc --version; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib; sysctl vm.swapusage; } > $E/env.txt 2>&1
$S/step.sh $E/run_tests.log native/rt/tests/run_tests.sh; echo "run_tests rc=$?"
$S/step.sh $E/build.log cargo build --release --offline -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || exit 1
B=$CARGO_TARGET_DIR/release/om-server; shasum -a 256 $B >> $E/env.txt
for q in 8bit 4bit; do
  M=$HOME/models/Qwen3.5-0.8B-$q; L=$E/serve-$q-server.log; RD=$CARGO_TARGET_DIR/run-$q; rm -rf $RD; mkdir -p $RD
  $B --engine mlx --model $M --tokenizer-dir $M --run-dir $RD --listen 127.0.0.1:4878 > $L 2>&1 & PID=$!
  for i in $(seq 120); do grep -q "listening on" $L && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
  if grep -q "listening on" $L; then
    curl -s -m 300 http://127.0.0.1:4878/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"Name three primary colors."}],"max_tokens":32,"temperature":0}' > $E/serve-$q-reply.json; crc=$?
    kill -TERM $PID; wait $PID; src=$?
    echo "serve $q: started; curl rc=$crc server exit=$src reply: $(python3 -I -c 'import json,sys;d=json.load(open(sys.argv[1]));print(repr(d["choices"][0]["message"]["content"])[:200], d.get("usage"))' $E/serve-$q-reply.json 2>&1)"
  else
    echo "serve $q: FAIL did not start: $(tail -3 $L)"; kill $PID 2>/dev/null
  fi
done
echo "pr170 done"
