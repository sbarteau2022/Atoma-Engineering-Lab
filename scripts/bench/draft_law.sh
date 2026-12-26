#!/usr/bin/env bash
# Provenance: written in this repository for trial LAW-1 (ONE_MIND.md section 3.7.16), 2026-12-26.
# Trial LAW-1: one law for the drafting loop, counted over a recorded corpus of agent sessions.
# Needs branch fixtures/qwen35-tokenizer. No model runs; nothing is timed.
# Usage: scripts/bench/draft_law.sh <c1|c2|c3> <out dir>
# Writes <out dir>/<corpus>-fixed.txt and <out dir>/<corpus>-grow.txt. c1 is the development corpus;
# the verdict is read from c2 and c3 with: python3 -I -B scripts/verify/draft_law.py read OUT/c[23]-*.txt
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: draft_law.sh <c1|c2|c3> <out dir>" >&2
  exit 2
fi
cd "$(git rev-parse --show-toplevel)"
corpus="$1"; out="$2"
case "$corpus" in
  c1) archive=evidence/mem/corpus-c1/sessions.tgz ;;
  c2 | c3) archive="evidence/mem/corpus-$corpus/sessions.tar.xz" ;;
  *) echo "draft_law: no corpus $corpus" >&2; exit 2 ;;
esac
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out" "$work/tok" "$work/streams"
git fetch -q origin fixtures/qwen35-tokenizer
for f in tokenizer.json tokenizer_config.json; do
  git show "FETCH_HEAD:tokenizer/qwen3.5-0.8b/$f" > "$work/tok/$f"
done
python3 -I -B scripts/bench/draft_law_streams.py "$archive" 2:1:3 "$work/streams" > "$work/lists.txt"
cargo build --release --quiet --manifest-path scripts/bench/update_rule_diag/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/update_rule_diag/target}/release/update-rule-diag"
for store in fixed grow; do
  {
    echo "CELL $corpus-$store"
    cat "$work/lists.txt"
    "$bin" law "$work/tok" evidence/m1/spec-s1/summary.txt 8bit 512 0.148 \
      "$work/streams/home.list" "$work/streams/fit.list" "$work/streams/test.list" "$store"
  } > "$out/$corpus-$store.txt"
done
echo "draft_law: wrote $out/$corpus-fixed.txt and $out/$corpus-grow.txt" >&2
