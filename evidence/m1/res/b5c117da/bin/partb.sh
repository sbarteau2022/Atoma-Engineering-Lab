#!/bin/bash
# RES-M6 part B rerun at b5c117da (copy of ../a7f3f1b5 bin/partb.sh, output dir changed): per checkpoint, arms OFF ON ON OFF, fresh server and run dir each.
# OFF = --overlap off --state-residency off; ON = --overlap on --state-residency on; both with --max-running 4.
# Server command as ROWS-PROF-M1 (inf1-evidence/bin/rowsprof.sh) without --step-profile. Client: scripts/bench/inf1_client.py, 256 tokens.
source "$(dirname "$0")/../env.sh"
R=$HOME/dev/atoma-res; O=$R/evidence/m1/res/b5c117da/partb
cd "$R" || exit 1; mkdir -p $O
git show 651cb11:ONE_MIND.md > /tmp/res-prompts || exit 1
{ echo "commit $(git rev-parse HEAD)"; echo "dirty files: $(git status --porcelain --untracked-files=no | wc -l)"; date -u; sw_vers; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib /tmp/res-prompts; sysctl vm.swapusage; pmset -g batt | head -1; pgrep -fl om-server || echo "no om-server running"; } > $O/env.txt 2>&1
cargo build --release --offline -p om-server --features mlx > $O/build.log 2>&1; r=$?; echo "build rc=$r"; [ $r = 0 ] || exit 1
B=$CARGO_TARGET_DIR/release/om-server; shasum -a 256 $B >> $O/env.txt
PORT=4879
for q in 8bit 4bit; do
  M=$HOME/models/Qwen3.5-0.8B-$q
  n=0
  for arm in OFF ON ON OFF; do
    n=$((n+1)); t=$q-$n-$arm; rd=/tmp/res-run-$t
    [ $arm = ON ] && F=(--overlap on --state-residency on) || F=(--overlap off --state-residency off)
    rm -rf $rd; mkdir -p $rd
    nc -z 127.0.0.1 $PORT 2>/dev/null && { echo "refused: port in use"; exit 1; }
    echo "$t: $B --listen 127.0.0.1:$PORT --engine mlx --model $M --tokenizer-dir $M --run-dir $rd ${F[*]} --max-running 4" | sed "s|$HOME|~|g" >> $O/commands.txt
    echo "$t swap before: $(sysctl -n vm.swapusage)" >> $O/swap.txt
    /usr/bin/time -l $B --listen 127.0.0.1:$PORT --engine mlx --model $M --tokenizer-dir $M --run-dir $rd "${F[@]}" --max-running 4 2> $O/$t.stderr & PID=$!
    up=0; for i in $(seq 180); do nc -z 127.0.0.1 $PORT 2>/dev/null && { up=1; break; }; kill -0 $PID 2>/dev/null || break; sleep 1; done
    [ $up = 1 ] || { echo "$t: server did not start: $(tail -3 $O/$t.stderr)"; exit 1; }
    J=$O/$t.jsonl; : > $J
    for cell in "4000 warmup" "4000 1" "4000 4"; do
      set -- $cell; python3 -I scripts/bench/inf1_client.py now $PORT Qwen3.5-0.8B-$q /tmp/res-prompts $1 $2 $q-$1-$2 >> $J 2>> $O/$t.client.err; echo "$t $1 $2: client rc=$?"
    done
    pkill -TERM -P $PID om-server; wait $PID; echo "$t server exit=$?"
    grep -o "manifest digest [0-9a-f]*" $O/$t.stderr | awk '{print $3}' > $O/$t.manifest-digest
    echo "$t swap after: $(sysctl -n vm.swapusage)" >> $O/swap.txt
    if [ $n = 2 ]; then  # verify-run on one ON run dir per checkpoint
      $B verify-run --engine mlx --run-dir $rd --manifest-digest $(cat $O/$t.manifest-digest) --model $M > $O/$t.verify.log 2>&1; echo "$t verify-run rc=$?" | tee -a $O/verify.txt
    fi
  done
done
echo "partb done $(date -u)"; sysctl vm.swapusage
