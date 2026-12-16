#!/usr/bin/env bash
# The one PR-MLX-3 run (ONE_MIND.md section 6, frozen block PR-MLX-3). Run from the worktree root, only after
# the runner and the judge are reviewed by someone other than their author.
#   run.sh ours        the eight runner processes: 2 reads x 2 checkpoints x runs A and B
#   run.sh reference   per read and checkpoint: the reference on the ids of A, then the judge; then one
#                      verdict per read
# The order is kept by running `ours`, committing its text files and hashes, and only then running
# `reference`. Nothing is rerun: an out directory that exists stops the script.
# Provenance: written for this repository from evidence/m1/mlx2/run/run.sh. Consumer: this directory's command-*.txt.
set -u
PHASE=${1:?usage: run.sh ours|reference}
PY=$HOME/baselines/mlx-lm/bin/python
OUT=$HOME/dev/atoma-fixtures/mlx3-run
P=sandbox/mlx-executor/parity
BIN=$P/target/release/sandbox-mlx-executor-parity
CASES=evidence/m1/mlx3/cases-mlx3.txt
REF=$P/reference.py
J=scripts/verify/pr_mlx3_judge.py
READS="gather-sdpa paged-decode"
export HF_HUB_OFFLINE=1
digest() { case $1 in
  8bit) echo 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
  4bit) echo b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
esac; }
run() { echo "\$ $*"; "$@"; rc=$?; echo "exit=$rc"; return $rc; }
# 33 rows of 248,320 float32 is 32,778,240 bytes a file: 120 files of ours, 156 of the reference.
space() { free=$(($(df -k "$HOME" | awk 'NR == 2 { print $4 }') * 1024)); [ "$free" -gt "$1" ] || {
  echo "refused: $free bytes free, this phase needs $1"; exit 2; }; }

if [ "$PHASE" = ours ]; then
  [ -e "$OUT" ] && { echo "refused: $OUT exists; the run is taken once"; exit 2; }
  [ -n "$(git status --porcelain)" ] && { echo "refused: the tree is not clean"; exit 2; }
  space $((276 * 32778240 + 1000000000))
  COMMIT=$(git rev-parse HEAD)
  echo "commit $COMMIT"
  shasum -a 256 "$BIN"
  for r in $READS; do for q in 8bit 4bit; do for ab in A B; do
    mkdir -p "$OUT/$r/$q/$ab"
    run $BIN mlx2 "$HOME/models/Qwen3.5-0.8B-$q" "$(digest $q)" $CASES "$OUT/$r/$q/$ab" $q $r "$COMMIT" vision_tower. || exit 1
  done; done; done
elif [ "$PHASE" = reference ]; then
  space $((156 * 32778240 + 500000000))
  for r in $READS; do
    for q in 8bit 4bit; do
      mkdir "$OUT/$r/$q/ref" || exit 2
      run "$PY" -I -B $REF mlx3 "$HOME/models/Qwen3.5-0.8B-$q" $CASES "$OUT/$r/$q/A" "$OUT/$r/$q/ref" $q || exit 2
      run "$PY" -I -B $J judge $CASES "$OUT/$r/$q/ref/$q-reference3.txt" "$OUT/$r/$q/ref" "$OUT/$r/$q/A" "$OUT/$r/$q/B" $q "$OUT/$r/$q/$q-judgement.txt"
    done
    echo "read $r"
    run "$PY" -I -B $J verdict "$OUT/$r/8bit/8bit-judgement.txt" "$OUT/$r/4bit/4bit-judgement.txt"
  done
else
  echo "usage: run.sh ours|reference"; exit 2
fi
