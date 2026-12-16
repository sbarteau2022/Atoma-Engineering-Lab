#!/usr/bin/env bash
# Packet S-2b (review s2-R15, F1): PR-MLX-3's gates on the served prefill schedule. Run from the worktree root.
#   run.sh ours        4 runner processes: 2 checkpoints x runs A and B, then the ids against the server's replies
#   run.sh reference   per checkpoint: the reference on the ids of A, then the judge; then the verdict
# The order is kept by running `ours`, committing its text files and hashes, and only then running
# `reference`. Nothing is rerun: an out directory that exists stops the script. Reference, judge and cases are
# PR-MLX-3's, unchanged. One read: the server has only the paged one.
# Provenance: written for this repository from evidence/m1/mlx3/run/run.sh. Consumer: this directory's command-*.txt.
set -u
PHASE=${1:?usage: run.sh ours|reference}
PY=$HOME/baselines/mlx-lm/bin/python
OUT=$HOME/dev/atoma-fixtures/s2b-run
P=sandbox/mlx-executor/parity
BIN=$P/target/release/sandbox-mlx-executor-parity
CASES=evidence/m1/mlx3/cases-mlx3.txt
REF=$P/reference.py
J=scripts/verify/pr_mlx3_judge.py
READS="paged-decode-served"
export HF_HUB_OFFLINE=1
digest() { case $1 in
  8bit) echo 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
  4bit) echo b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
esac; }
run() { echo "\$ $*"; "$@"; rc=$?; echo "exit=$rc"; return $rc; }
# 33 rows of 248,320 float32 is 32,778,240 bytes a file: 60 files of ours, 78 of the reference.
space() { free=$(($(df -k "$HOME" | awk 'NR == 2 { print $4 }') * 1024)); [ "$free" -gt "$1" ] || {
  echo "refused: $free bytes free, this phase needs $1"; exit 2; }; }

if [ "$PHASE" = ours ]; then
  [ -e "$OUT" ] && { echo "refused: $OUT exists; the run is taken once"; exit 2; }
  [ -n "$(git status --porcelain)" ] && { echo "refused: the tree is not clean"; exit 2; }
  space $((138 * 32778240 + 1000000000))
  COMMIT=$(git rev-parse HEAD)
  echo "commit $COMMIT"
  shasum -a 256 "$BIN"
  for r in $READS; do for q in 8bit 4bit; do for ab in A B; do
    mkdir -p "$OUT/$r/$q/$ab"
    run $BIN mlx2 "$HOME/models/Qwen3.5-0.8B-$q" "$(digest $q)" $CASES "$OUT/$r/$q/$ab" $q $r "$COMMIT" vision_tower. || exit 1
  done; done; done
  for q in 8bit 4bit; do
    run python3 -I scripts/verify/s2b_served_ids.py "$OUT/paged-decode-served/$q/A/$q-ours.txt" "evidence/m1/s2/$q-raw.txt" || exit 1
  done
elif [ "$PHASE" = reference ]; then
  space $((78 * 32778240 + 500000000))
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
