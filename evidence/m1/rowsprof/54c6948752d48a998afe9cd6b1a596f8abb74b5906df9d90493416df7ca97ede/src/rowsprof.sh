#!/bin/bash
# ROWS-PROF-M1 (packet rows-profile-m1-2026-12-22) at 54c69487: profiled sitting per width, then an unprofiled spot check.
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
export CARGO_TARGET_DIR=$HOME/dev/targets/rowsprof
R="~/Atoma Engineering Lab Unified Repo/wt-rp"; O=$HOME/dev/inf1-evidence/rowsprof-2026-12-22; S=$HOME/dev/inf1-evidence/bin
cd "$R" || exit 1; mkdir -p $O
git show 651cb11:ONE_MIND.md > $O/prompts
{ echo "commit $(git rev-parse HEAD)"; git status --porcelain | wc -l; date -u; sw_vers; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib $O/prompts; sysctl vm.swapusage; pmset -g batt | head -1; } > $O/env.txt 2>&1
$S/step.sh $O/build.log cargo build --release --offline -p om-server --features mlx; r=$?; echo "build rc=$r"; [ $r = 0 ] || exit 1
B=$CARGO_TARGET_DIR/release/om-server; shasum -a 256 $B >> $O/env.txt
PORT=4879
serve() { # q mode(prof|plain) -> PID
  local m=$HOME/models/Qwen3.5-0.8B-$1 rd=/tmp/rowsprof-$1-$2 X=()
  rm -rf $rd; mkdir -p $rd; [ $2 = prof ] && X=(--step-profile)
  ! nc -z 127.0.0.1 $PORT 2>/dev/null || { echo "refused: port in use"; exit 1; }
  echo "$1 $2: $B --listen 127.0.0.1:$PORT --engine mlx --model $m --tokenizer-dir $m --run-dir $rd ${X[*]}" | sed "s|$HOME|~|g" >> $O/commands.txt
  $B --listen 127.0.0.1:$PORT --engine mlx --model $m --tokenizer-dir $m --run-dir $rd "${X[@]}" 2> $O/$1.$2.stderr & PID=$!
  for i in $(seq 120); do nc -z 127.0.0.1 $PORT 2>/dev/null && return 0; kill -0 $PID 2>/dev/null || break; sleep 1; done
  echo "$1 $2: server did not start: $(tail -2 $O/$1.$2.stderr)"; exit 1
}
for q in 8bit 4bit; do
  serve $q prof; M=Qwen3.5-0.8B-$q; J=$O/$q.jsonl; : > $J; : > $O/$q.marks
  for cell in "4000 warmup" "4000 1" "4000 2" "4000 4" "16000 1" "16000 2" "16000 4"; do
    set -- $cell; echo "$1 $2 start $(wc -l < $O/$q.prof.stderr)" >> $O/$q.marks
    python3 -I scripts/bench/inf1_client.py now $PORT $M $O/prompts $1 $2 $q-$1-$2 >> $J 2> $O/$q-$1-$2.client.err; echo "$q $1 $2: client rc=$?"
    echo "$1 $2 end $(wc -l < $O/$q.prof.stderr)" >> $O/$q.marks
  done
  kill -TERM $PID; wait $PID; echo "$q prof server exit=$?"; mv $O/$q.prof.stderr $O/$q.stderr
  sysctl vm.swapusage
  serve $q plain; J=$O/$q.plain.jsonl; : > $J
  for cell in "4000 warmup" "4000 1" "4000 2" "4000 4"; do
    set -- $cell; python3 -I scripts/bench/inf1_client.py now $PORT $M $O/prompts $1 $2 $q-$1-$2-plain >> $J 2>> $O/$q-plain.client.err; echo "$q plain $1 $2: client rc=$?"
  done
  kill -TERM $PID; wait $PID; echo "$q plain server exit=$?"
done
echo "rowsprof done"; date -u; sysctl vm.swapusage
