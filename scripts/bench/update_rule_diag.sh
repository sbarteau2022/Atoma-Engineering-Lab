#!/usr/bin/env bash
# Provenance: written in this repository after R-053 (ONE_MIND.md section 3.6.3, diagnosis), 2026-12-23.
# Diagnosis after R-053, EXPLORATORY: the corpora of scripts/bench/update_rule.sh, built by the
# same lines, through scripts/bench/update_rule_diag (counters and three variants of the choice).
# About 14 minutes on 4 cores. Needs full git history and branch fixtures/qwen35-tokenizer.
# Usage: scripts/bench/update_rule_diag.sh [out file]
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
cargo build --release --quiet --manifest-path scripts/bench/update_rule_diag/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/update_rule_diag/target}/release/update-rule-diag"
"$bin" "$work/tok" evidence/m1/spec-s1/summary.txt 8bit 512 0.148 \
  "CODE=$work/code_home:$work/code_held" \
  "PROSE=$work/prose_home:$work/prose_held" \
  "JSONL=$work/jsonl_home:$work/jsonl_held" | tee "${1:-/dev/stdout}"
