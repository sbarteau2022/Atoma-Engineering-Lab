#!/usr/bin/env bash
# Provenance: written in this repository for TORUS-RECALL (evidence/review/toroidal-recall-r22.txt), 2026-12-19.
# Reruns part 6 of the card: the four read rules of the toroidal recall store on
# real Qwen3.5-0.8B token streams, HOME (leave one stream out) and HELD-OUT.
# Corpora are pinned to commit 846f244 as part 4 preregistered them. Needs the
# branch fixtures/qwen35-tokenizer. Usage: scripts/bench/recall_store.sh [out file]
# With `rel` first it reruns part 7 (arm TORUS-REL, CODE only) instead:
#   scripts/bench/recall_store.sh rel [out file]
set -euo pipefail
mode=main
if [ "${1:-}" = rel ]; then mode=rel; shift; fi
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
cargo build --release --quiet --manifest-path scripts/bench/recall_store/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/recall_store/target}/release/recall-store-bench"
if [ "$mode" = rel ]; then
  "$bin" rel "$work/tok" "$work/code_home" "$work/code_held" | tee "${1:-/dev/stdout}"
  exit 0
fi
"$bin" "$work/tok" \
  "CODE=$work/code_home:$work/code_held" \
  "PROSE=$work/prose_home:$work/prose_held" \
  "JSONL=$work/jsonl_home:$work/jsonl_held" | tee "${1:-/dev/stdout}"
