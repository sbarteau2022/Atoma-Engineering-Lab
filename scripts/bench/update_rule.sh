#!/usr/bin/env bash
# Provenance: written in this repository for packet J-11 (ONE_MIND.md section 3.6.3), 2026-12-23.
# Stage 1 of PR-REG-LEARN-1 (ONE_MIND.md section 6): the regulator's update rule against the
# same build with history withheld, on real Qwen3.5-0.8B token streams. The corpora, their pin
# (commit 846f244) and their HOME / HELD-OUT split are those of scripts/bench/recall_store.sh
# (evidence/review/toroidal-recall-r22.txt part 4), built by the same lines. Needs the branch
# fixtures/qwen35-tokenizer and full history. Cost table: evidence/m1/spec-s1/summary.txt
# (ledger R-042), checkpoint 8bit, context 512; beta 0.148 (PR-REG-ACT-1 amendment).
# NOT TO BE RUN before PR-REG-LEARN-1 is frozen by a non-author.
# Usage: scripts/bench/update_rule.sh [out file]
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
pin=846f244
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git fetch -q origin fixtures/qwen35-tokenizer
mkdir -p "$work/tok"
for f in tokenizer.json tokenizer_config.json; do
  git show "FETCH_HEAD:tokenizer/qwen3.5-0.8b/$f" > "$work/tok/$f"
done
# CODE: one stream per .rs file, in path order.
code_list() {
  local list="$1"; shift
  : > "$list"
  for c in "$@"; do
    git ls-tree -r --name-only "$pin" "crates/$c" | grep '\.rs$' | sort | while read -r f; do
      out="$work/f/$(echo "$f" | tr '/' '_')"
      mkdir -p "$work/f"
      git show "$pin:$f" > "$out"
      echo "$out" >> "$list"
    done
  done
}
code_list "$work/code_home" om-sched om-drive om-ir om-server
code_list "$work/code_held" om-torus om-regulator om-harness om-dag
# PROSE: ONE_MIND.md cut at its "## " sections; even-numbered home, odd held out.
git show "$pin:ONE_MIND.md" > "$work/one_mind.md"
awk -v d="$work/sec" 'BEGIN{n=-1} /^## /{n++} n>=0{print > (d "-" sprintf("%02d", n) ".md")}' "$work/one_mind.md"
: > "$work/prose_home"; : > "$work/prose_held"
for f in "$work"/sec-*.md; do
  k=$((10#$(basename "$f" .md | sed 's/sec-//')))
  if (( k % 2 == 0 )); then echo "$f" >> "$work/prose_home"; else echo "$f" >> "$work/prose_held"; fi
done
# JSONL: one stream per line; first half home, second half held out.
git show "$pin:evidence/intake/tokenizer/tool-parity/cases.jsonl" > "$work/cases.jsonl"
n=$(wc -l < "$work/cases.jsonl")
: > "$work/jsonl_home"; : > "$work/jsonl_held"
i=0
while IFS= read -r line; do
  f="$work/j-$(printf %03d $i).jsonl"
  printf '%s\n' "$line" > "$f"
  if (( i < n / 2 )); then echo "$f" >> "$work/jsonl_home"; else echo "$f" >> "$work/jsonl_held"; fi
  i=$((i + 1))
done < "$work/cases.jsonl"
cargo build --release --quiet --manifest-path scripts/bench/update_rule/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/update_rule/target}/release/update-rule-bench"
"$bin" "$work/tok" evidence/m1/spec-s1/summary.txt 8bit 512 0.148 \
  "CODE=$work/code_home:$work/code_held" \
  "PROSE=$work/prose_home:$work/prose_held" \
  "JSONL=$work/jsonl_home:$work/jsonl_held" | tee "${1:-/dev/stdout}"
