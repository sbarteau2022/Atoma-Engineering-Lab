#!/usr/bin/env bash
# Stand-in dry run of the PR-MLX-2 kit. Run from the worktree root.
set -u
PY=$HOME/baselines/mlx-lm/bin/python
OUT=$HOME/dev/atoma-fixtures/mlx2-dryrun
CASES=sandbox/mlx-executor/parity/cases-mlx2.txt
REF=sandbox/mlx-executor/parity/reference.py
J=scripts/verify/pr_mlx2.py
export HF_HUB_OFFLINE=1
run() { echo "\$ $*"; "$@"; rc=$?; echo "exit=$rc"; return $rc; }
for q in 8bit 4bit; do
  mkdir -p $OUT/$q/A $OUT/$q/B $OUT/$q/ref
  run $PY -I -B $REF mlx2-standin $HOME/models/Qwen3.5-0.8B-$q $CASES $OUT/$q/A $q
  run $PY -I -B $REF mlx2-standin $HOME/models/Qwen3.5-0.8B-$q $CASES $OUT/$q/B $q
  run $PY -I -B $REF mlx2 $HOME/models/Qwen3.5-0.8B-$q $CASES $OUT/$q/A $OUT/$q/ref $q
  run $PY -I -B $J judge $CASES $OUT/$q/ref/$q-reference2.txt $OUT/$q/ref $OUT/$q/A $OUT/$q/B $q $OUT/$q/$q-judgement.txt
done
run $PY -I -B $J verdict $OUT/8bit/8bit-judgement.txt $OUT/4bit/4bit-judgement.txt
