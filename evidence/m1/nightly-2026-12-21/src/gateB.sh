#!/bin/bash
# Nightly MLX gate, 2026-12-21 (adapted from the 2026-12-19 gate). Usage: gate.sh A
W=$HOME/dev/wt-nightly-1221; T=$HOME/dev/targets/nightly-1221; L=$W-logs; H=$HOME/dev/nightly-2026-12-19-logs/harness
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
export OM_MLX_MODEL_8BIT=$HOME/models/Qwen3.5-0.8B-8bit OM_MLX_MODEL_4BIT=$HOME/models/Qwen3.5-0.8B-4bit
state(){ echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $1"; sysctl vm.swapusage; pmset -g batt | head -2; pmset -g therm; }
low(){ pmset -g batt | grep -q "Battery Power" && [ "$(pmset -g batt | grep -oE '[0-9]+%' | head -1 | tr -d %)" -lt 15 ]; }
step(){ local n=$1 log=$D/$1.log; shift
  if low; then echo "$name $n NOT-RUN (battery below 15 percent)" | tee -a $L/summary.txt; return 99; fi
  { state BEFORE; echo "== cwd $PWD head $(git rev-parse HEAD)"; git status --short | head; echo "== cmd: $*"; } > "$log"
  "$@" >> "$log" 2>&1; local rc=$?
  { state AFTER; echo "== exit $rc"; } >> "$log"
  echo "$name $n exit=$rc" | tee -a $L/summary.txt; return $rc; }
envfile(){ { echo "head=$(git rev-parse HEAD)"; date -u; sw_vers; rustc -V; c++ --version | head -1; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib; sysctl vm.swapusage hw.model hw.memsize; pmset -g batt; } > $D/env.txt 2>&1; }
CT="cargo test --release --offline --features mlx --no-fail-fast"
A(){ name=main D=$L/main; cd $W-99e1ef0 || exit 9; export CARGO_TARGET_DIR=$T-99e1ef0 OUT_DIR=$T-99e1ef0-rt; envfile
  mkdir -p $D/replay1 $D/replay2; export OM_S2_REPORT=$D/replay1
  step fetch cargo fetch --locked
  step build cargo build --release --offline -p om-server --features mlx
  step run_tests native/rt/tests/run_tests.sh
  step cargo-om-engine-sys $CT -p om-engine-sys -- --test-threads=1
  step cargo-om-server $CT -p om-server -- --nocapture --test-threads=1
  step cargo-om-drive $CT -p om-drive -- --test-threads=1
  step rows $CT -p om-server --test rows -- --nocapture --test-threads=1
  OM_S2_REPORT=$D/replay2 step mlx_server-replay2 $CT -p om-server --test mlx_server -- --nocapture --test-threads=1
  local bad=0; for r in replay1 replay2; do for b in 8bit 4bit; do echo "--- $r $b"
    python3 -I $H/compare_r033.py . $b $D/$r/$b-raw.txt || bad=1
    python3 -I scripts/verify/s2_accept.py $D/$r/$b-raw.txt . $b || bad=1
    grep -h "verify-run" $D/$r/$b-report.txt || bad=1; done; done > $D/compare-r033.txt 2>&1
  echo "main compare-r033 exit=$bad" | tee -a $L/summary.txt; }
B(){ name=pr117 D=$L/pr117; cd $W-a3676bb || exit 9; export CARGO_TARGET_DIR=$T-a3676bb OUT_DIR=$T-a3676bb-rt; envfile
  [ -z "$(ls -A $CARGO_TARGET_DIR 2>/dev/null)" ] && echo "target dir empty at start" >> $D/env.txt
  RT=native/rt/tests/run_tests.sh; local r8=0
  step fetch cargo fetch --locked
  step build cargo build --release --offline -p om-server --features mlx
  step S1e-8-native $RT test_qmv_rows test_mlx_model_executor || r8=1
  step S1e-8-rows $CT -p om-server --test rows -- --nocapture --test-threads=1 || r8=1
  step S1e-1 $RT test_exact_qmv test_mlx_exact_qmv test_mlx_step_program
  step S1e-5 $RT test_fx test_fx_qmv test_fx_kernels test_mlx_fx_qmv
  step S1e-6 $RT test_fx_ops test_fx_kernels test_mlx_fx_ops
  step S1e-9 $RT test_fx_kernels test_mlx_fx_attn test_mlx_fx_qmv
  step S1e-10 $RT test_fx_gdn test_fx_kernels test_mlx_fx_ops test_mlx_fx_gdn
  serve2
  if [ $r8 = 0 ]; then unset APPLEGPU_DIR; step S1e-7 native/rt/tools/run_rows_probe.sh $D/rows-probe; else echo "pr117 S1e-7 SKIPPED (S1e-8 failed)" | tee -a $L/summary.txt; fi; }
serve2(){ local B=$CARGO_TARGET_DIR/release/om-server E=$D/S1e-2; mkdir -p $E
  for bits in 8bit 4bit; do for math in pinned exact; do
    if low; then echo "$name S1e-2-$bits-$math NOT-RUN (battery below 15 percent)" | tee -a $L/summary.txt; continue; fi
    local t=$bits-$math v=OM_MLX_MODEL_${bits%bit}BIT; local M=${!v} RD=$T-a3676bb-run-$t S=$E/$t-server.log; rm -rf $RD; mkdir -p $RD
    $B --engine mlx --model $M --tokenizer-dir $M --run-dir $RD --listen 127.0.0.1:4878 --context 2048 --max-running 4 --overlap off --step-program compiled --math $math > $S 2>&1 & local PID=$!
    for i in $(seq 180); do grep -q "listening on" $S && break; kill -0 $PID 2>/dev/null || break; sleep 1; done
    grep -q "listening on" $S || { echo "$name S1e-2-$t server did not start" | tee -a $L/summary.txt; kill $PID 2>/dev/null; continue; }
    curl -s http://127.0.0.1:4878/v1/engine > $E/$t-engine.json
    python3 -I evidence/m1/day-2026-12-19/src/async_replay.py . $bits 127.0.0.1:4878 $E/$t-raw.txt > $E/$t-client.log 2>&1; local crc=$?
    kill -TERM $PID; wait $PID; local src=$?
    local dg=$(grep -o "manifest digest [0-9a-f]*" $S | awk '{print $3}')
    step S1e-2-$t-verify $B verify-run --engine mlx --run-dir $RD --manifest-digest "$dg" --model $M --step-program compiled --math $math
    echo "$name S1e-2-$t client-vs-R-033=$crc server=$src $(grep differing $E/$t-client.log | cut -c1-200)" | tee -a $L/summary.txt; rm -rf $RD
  done
  python3 -I - $E/$bits-pinned-raw.txt $E/$bits-exact-raw.txt $bits > $E/$bits-exact-vs-pinned.txt 2>&1 <<'PY'
import sys
def rd(p): return {tuple(l.split(" ",2)[:2]): l.rstrip("\n").split(" ")[2:] for l in open(p) if not l.startswith("prompt")}
a,b=rd(sys.argv[1]),rd(sys.argv[2]); assert a.keys()==b.keys(), "case sets differ"
d=[k for k in a if a[k]!=b[k]]
print("%s: %d replies compared, %d differ between --math exact and --math pinned"%(sys.argv[3],len(a),len(d)))
for k in d: print(" ".join(k), "first differing token index", next((i for i,(x,y) in enumerate(zip(a[k],b[k])) if x!=y), "length"))
PY
  echo "$name S1e-2 $(head -1 $E/$bits-exact-vs-pinned.txt)" | tee -a $L/summary.txt; done; }
"$@"; echo "$1-DONE $(date -u +%H:%M:%SZ)" | tee -a $L/summary.txt
