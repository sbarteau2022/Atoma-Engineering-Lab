#!/bin/bash
# Nightly MLX gate, 2026-12-21 (adapted from the 2026-12-19 gate). Usage: gate.sh A
W=$HOME/dev/wt-nightly-1221; T=$HOME/dev/targets/nightly-1221; L=$W-logs; H=$HOME/dev/nightly-2026-12-19-logs/harness
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
export OM_MLX_MODEL_8BIT=$HOME/models/Qwen3.5-0.8B-8bit OM_MLX_MODEL_4BIT=$HOME/models/Qwen3.5-0.8B-4bit
state(){ echo "== $(date -u +%Y-%m-%dT%H:%M:%SZ) $1"; sysctl vm.swapusage; pmset -g batt | head -2; pmset -g therm; }
step(){ local n=$1 log=$D/$1.log; shift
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
"$@"; echo "$1-DONE $(date -u +%H:%M:%SZ)" | tee -a $L/summary.txt
