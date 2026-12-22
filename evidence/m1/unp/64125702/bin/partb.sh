#!/bin/bash
# UNP-M1 part B (GDB-M1b bin/partb.sh at b4e9ae9e, extended to three arms). Untimed: the m1_gate conditions are not checked.
# Per checkpoint, arms BASE PACKED NEW NEW PACKED BASE; fresh server and run dir each; --overlap on --state-residency on --max-running 4.
# BASE   = main d0faf9b8. git diff b4e9ae9e d0faf9b8 -- crates native is empty, so the GDB-M1b NEW binary (b4e9ae9e) is reused,
#          copied to ~/dev/targets/unp-base/om-server (sha256 in env.txt).
# PACKED = c0af1b27, built in worktree ~/dev/atoma-unp-packed, target ~/dev/targets/unp-packed.
# NEW    = PR 180 head 64125702, built in ~/dev/atoma-res, target ~/dev/targets/res.
# Client: scripts/bench/inf1_client.py from NEW, prompts ONE_MIND.md at 651cb11 (as GDB-M1b), SIZE 4000, streams 1 and 4, 256 tokens.
source "$(dirname "$0")/../env.sh"
R=$HOME/dev/atoma-res; RP=$HOME/dev/atoma-unp-packed; O=$HOME/dev/unp-evidence/64125702/partb
cd "$R" || exit 1; mkdir -p $O
( while sleep 600; do echo "$(date -u +%H:%M:%SZ) $(ls $O/*.jsonl 2>/dev/null | wc -l | tr -d ' ') of 12 arms started; last: $(tail -1 $O/progress.txt 2>/dev/null)" >> $O/status.txt; done ) & TICK=$!
trap "kill $TICK 2>/dev/null" EXIT
git show 651cb11:ONE_MIND.md > /tmp/unp-prompts || exit 1
cargo build --release --offline -p om-server --features mlx > $O/build-new.log 2>&1; r=$?; echo "NEW build rc=$r" | tee -a $O/progress.txt; [ $r = 0 ] || exit 1
BNEW=$CARGO_TARGET_DIR/release/om-server; BPACKED=$HOME/dev/targets/unp-packed/release/om-server; BBASE=$HOME/dev/targets/unp-base/om-server
{ echo "NEW commit $(git rev-parse HEAD) dirty: $(git status --porcelain --untracked-files=no | wc -l)"; echo "PACKED commit $(git -C $RP rev-parse HEAD) dirty: $(git -C $RP status --porcelain --untracked-files=no | wc -l)"; echo "BASE binary from b4e9ae9e (== d0faf9b8 for crates native)"; date -u; sw_vers; shasum -a 256 $OM_MLX_ROOT/lib/libmlx.dylib $OM_MLX_ROOT/lib/mlx.metallib /tmp/unp-prompts scripts/bench/inf1_client.py $BBASE $BPACKED $BNEW; sysctl vm.swapusage; pmset -g batt | head -1; pgrep -fl om-server || echo "no om-server running"; } > $O/env.txt 2>&1
PORT=4879
for q in 8bit 4bit; do
  M=$HOME/models/Qwen3.5-0.8B-$q
  n=0
  for arm in BASE PACKED NEW NEW PACKED BASE; do
    n=$((n+1)); t=$q-$n-$arm; rd=/tmp/unp-run-$t
    case $arm in NEW) B=$BNEW;; PACKED) B=$BPACKED;; BASE) B=$BBASE;; esac
    rm -rf $rd; mkdir -p $rd
    nc -z 127.0.0.1 $PORT 2>/dev/null && { echo "refused: port in use" | tee -a $O/progress.txt; exit 1; }
    echo "$t: $B --listen 127.0.0.1:$PORT --engine mlx --model $M --tokenizer-dir $M --run-dir $rd --overlap on --state-residency on --max-running 4" | sed "s|$HOME|~|g" >> $O/commands.txt
    echo "$t swap before: $(sysctl -n vm.swapusage)" >> $O/swap.txt
    T0=$(python3 -c 'import time;print(time.time())')
    /usr/bin/time -l $B --listen 127.0.0.1:$PORT --engine mlx --model $M --tokenizer-dir $M --run-dir $rd --overlap on --state-residency on --max-running 4 2> $O/$t.stderr & PID=$!
    up=0; for i in $(seq 1800); do nc -z 127.0.0.1 $PORT 2>/dev/null && { up=1; break; }; kill -0 $PID 2>/dev/null || break; sleep 0.1; done
    T1=$(python3 -c 'import time;print(time.time())')
    echo "$t start_s $(python3 -c "print(round($T1-$T0,2))")" >> $O/start.txt
    [ $up = 1 ] || { echo "$t: server did not start:"; cat $O/$t.stderr; } | tee -a $O/progress.txt
    [ $up = 1 ] || exit 1
    J=$O/$t.jsonl; : > $J
    for cell in "4000 warmup" "4000 1" "4000 4"; do
      set -- $cell; python3 -I scripts/bench/inf1_client.py now $PORT Qwen3.5-0.8B-$q /tmp/unp-prompts $1 $2 $q-$1-$2 >> $J 2>> $O/$t.client.err; echo "$t $1 $2: client rc=$?" | tee -a $O/progress.txt
    done
    pkill -TERM -P $PID om-server; wait $PID; echo "$t server exit=$?" | tee -a $O/progress.txt
    grep -o "manifest digest [0-9a-f]*" $O/$t.stderr | awk '{print $3}' > $O/$t.manifest-digest
    echo "$t swap after: $(sysctl -n vm.swapusage)" >> $O/swap.txt
    if [ $n = 3 ]; then  # verify-run on one NEW run dir per checkpoint
      $B verify-run --engine mlx --run-dir $rd --manifest-digest $(cat $O/$t.manifest-digest) --model $M > $O/$t.verify.log 2>&1; echo "$t verify-run rc=$?" | tee -a $O/verify.txt $O/progress.txt
    fi
  done
done
echo "partb done $(date -u)" | tee -a $O/progress.txt; sysctl vm.swapusage
