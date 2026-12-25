#!/bin/bash
# GPU-BUSY-M1 (packet gpu-busy-m1-2026-12-22) at 2bf0049b: 8-bit only. Profiled sitting (warm-up, 4000 B at 1, 2, 4 streams),
# then the same server without --step-profile for the token check. GPU busy: xctrace Metal System Trace if present, else
# `sudo -n powermetrics --samplers gpu_power -i 500` during the 4-stream cell; neither is forced past a password.
# Beside them, unprivileged: ioreg IOAccelerator "Device Utilization %" sampled every 0.5 s over every cell (gpu_util.tsv).
export OM_MLX_ROOT=$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx
export CARGO_TARGET_DIR=$HOME/dev/targets/gpubusy
R="$HOME/Atoma Engineering Lab Unified Repo/wt-gb"; O=$HOME/dev/inf1-evidence/gpubusy-2026-12-22
cd "$R" || exit 1; mkdir -p $O
git show 651cb11:ONE_MIND.md > $O/prompts
{ echo "commit $(git rev-parse HEAD)"; git status --porcelain | wc -l; date -u; sw_vers; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib $O/prompts; sysctl vm.swapusage; pmset -g batt | head -1; uptime; } > $O/env.txt 2>&1
B=$CARGO_TARGET_DIR/release/om-server; shasum -a 256 $B >> $O/env.txt
PORT=4879; q=8bit; M=Qwen3.5-0.8B-$q
pgrep -fl 'om-server|mlx_lm.server|llama-server|vllm' && { echo "refused: another server is running"; exit 1; }
# GPU busy probes, recorded whatever they say.
{ echo "== xcrun --find xctrace"; xcrun --find xctrace 2>&1; echo "rc=$?"; echo "== sudo -n true"; sudo -n true 2>&1; echo "rc=$?"; } > $O/gpubusy_probe.txt
gpu_sampler() { while :; do echo "$(python3 -c 'import time;print(f"{time.time():.3f}")') $(ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2)"; sleep 0.5; done; }
serve() { # mode(prof|plain) -> PID
  local m=$HOME/models/$M rd=/tmp/gpubusy-$q-$1 X=()
  rm -rf $rd; mkdir -p $rd; [ $1 = prof ] && X=(--step-profile)
  ! nc -z 127.0.0.1 $PORT 2>/dev/null || { echo "refused: port in use"; exit 1; }
  echo "$q $1: $B --listen 127.0.0.1:$PORT --engine mlx --model $m --tokenizer-dir $m --run-dir $rd ${X[*]}" | sed "s|$HOME|~|g" >> $O/commands.txt
  $B --listen 127.0.0.1:$PORT --engine mlx --model $m --tokenizer-dir $m --run-dir $rd "${X[@]}" 2> $O/$q.$1.stderr & PID=$!
  for i in $(seq 120); do nc -z 127.0.0.1 $PORT 2>/dev/null && return 0; kill -0 $PID 2>/dev/null || break; sleep 1; done
  echo "$q $1: server did not start: $(tail -2 $O/$q.$1.stderr)"; exit 1
}
serve prof; J=$O/$q.jsonl; : > $J; : > $O/$q.marks
gpu_sampler > $O/gpu_util.tsv & GS=$!
for cell in "4000 warmup" "4000 1" "4000 2" "4000 4"; do
  set -- $cell; echo "$1 $2 start $(wc -l < $O/$q.prof.stderr) $(python3 -c "import time;print(f\"{time.time():.3f}\")")" >> $O/$q.marks
  PM=""
  if [ "$2" = 4 ]; then
    sudo -n powermetrics --samplers gpu_power -i 500 > $O/powermetrics.txt 2> $O/powermetrics.err & PM=$!
  fi
  python3 -I scripts/bench/inf1_client.py now $PORT $M $O/prompts $1 $2 $q-$1-$2 >> $J 2> $O/$q-$1-$2.client.err; echo "$q $1 $2: client rc=$?"
  [ -n "$PM" ] && { kill $PM 2>/dev/null; wait $PM; echo "powermetrics rc=$?" >> $O/powermetrics.err; }
  echo "$1 $2 end $(wc -l < $O/$q.prof.stderr) $(python3 -c 'import time;print(f"{time.time():.3f}")')" >> $O/$q.marks
done
kill $GS
kill -TERM $PID; wait $PID; echo "$q prof server exit=$?"; mv $O/$q.prof.stderr $O/$q.stderr
sysctl vm.swapusage
serve plain; J=$O/$q.plain.jsonl; : > $J
for cell in "4000 warmup" "4000 1" "4000 2" "4000 4"; do
  set -- $cell; python3 -I scripts/bench/inf1_client.py now $PORT $M $O/prompts $1 $2 $q-$1-$2-plain >> $J 2>> $O/$q-plain.client.err; echo "$q plain $1 $2: client rc=$?"
done
kill -TERM $PID; wait $PID; echo "$q plain server exit=$?"
echo "gpubusy done"; date -u; sysctl vm.swapusage
