#!/usr/bin/env bash
# Provenance: written in this repository for packet J-12 (ONE_MIND.md section 6, PR-REG-VOI-1), 2026-12-23.
# PR-REG-VOI-1 (ONE_MIND.md section 6, packet J-12): the count of scripts/bench/update_rule_diag on a
# workload no count has read. Not to be run before a non-author freezes the block, except with
# --lists, which builds the stream lists, prints their sizes and digests, and runs no count.
# Needs full git history and branch fixtures/qwen35-tokenizer. No model runs; nothing is timed.
# Usage: scripts/bench/voi_rule.sh --lists
#        scripts/bench/voi_rule.sh <out file>
set -euo pipefail
if [ $# -ne 1 ]; then
  echo "usage: voi_rule.sh --lists | <out file>" >&2
  exit 2
fi
root="$(git rev-parse --show-toplevel)"
cd "$root"
pin=c8267477bedd
git cat-file -e "$pin^{commit}" || { echo "voi_rule: commit $pin is not in this clone (fetch full history)" >&2; exit 2; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/f"
# One stream per file, in path order.
file_list() {
  local list="$1"; shift
  : > "$list"
  local f out
  for f in "$@"; do
    out="$work/f/$(echo "$f" | tr '/' '_')"
    git show "$pin:$f" > "$out"
    echo "$out" >> "$list"
  done
}
crate_files() {
  local c
  for c in "$@"; do
    git ls-tree -r --name-only "$pin" "crates/$c" | grep '\.rs$' | LC_ALL=C sort
  done
}
# CODE: HOME is the store's crates of PR-REG-LEARN-1 as they are at this pin; HELD-OUT is four
# crates that are in neither list of that block.
mapfile -t code_home < <(crate_files om-sched om-drive om-ir om-server)
mapfile -t code_held < <(crate_files om-intel om-core om-discover om-code)
file_list "$work/code_home" "${code_home[@]}"
file_list "$work/code_held" "${code_held[@]}"
# PROSE: HOME is ONE_MIND.md at this pin, one stream per "## " section; HELD-OUT is every review
# record, one stream per file.
git show "$pin:ONE_MIND.md" > "$work/one_mind.md"
awk -v d="$work/sec" 'BEGIN{n=-1} /^## /{n++} n>=0{print > (d "-" sprintf("%02d", n) ".md")}' "$work/one_mind.md"
ls "$work"/sec-*.md | LC_ALL=C sort > "$work/prose_home"
mapfile -t prose_held < <(git ls-tree --name-only "$pin" evidence/review/ | grep '\.txt$' | LC_ALL=C sort)
file_list "$work/prose_held" "${prose_held[@]}"
# JSONL: the measurement records of one M1 sitting, one stream per line; first half of the lines
# HOME, second half HELD-OUT.
git show "$pin:evidence/m1/inf1d/raw.jsonl" > "$work/raw.jsonl"
n=$(wc -l < "$work/raw.jsonl")
: > "$work/jsonl_home"; : > "$work/jsonl_held"
i=0
while IFS= read -r line; do
  f="$work/j-$(printf %03d $i).jsonl"
  printf '%s\n' "$line" > "$f"
  if (( i < n / 2 )); then echo "$f" >> "$work/jsonl_home"; else echo "$f" >> "$work/jsonl_held"; fi
  i=$((i + 1))
done < "$work/raw.jsonl"
describe() {
  local name="$1" list="$2"
  [ -s "$list" ] || { echo "voi_rule: list $name is empty" >&2; exit 2; }
  echo "workload $name streams $(wc -l < "$list") bytes $(xargs cat < "$list" | wc -c) sha256 $(xargs cat < "$list" | sha256sum | cut -d' ' -f1)"
}
{
  echo "workload pin $pin"
  for l in code_home code_held prose_home prose_held jsonl_home jsonl_held; do describe "$l" "$work/$l"; done
} > "$work/workload.txt"
if [ "$1" = "--lists" ]; then
  cat "$work/workload.txt"
  exit 0
fi
git fetch -q origin fixtures/qwen35-tokenizer
mkdir -p "$work/tok"
for f in tokenizer.json tokenizer_config.json; do
  git show "FETCH_HEAD:tokenizer/qwen3.5-0.8b/$f" > "$work/tok/$f"
done
cargo build --release --quiet --manifest-path scripts/bench/update_rule_diag/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/update_rule_diag/target}/release/update-rule-diag"
{
  cat "$work/workload.txt"
  OM_VOI_PREREG=1 "$bin" "$work/tok" evidence/m1/spec-s1/summary.txt 8bit 512 0.148 \
    "CODE=$work/code_home:$work/code_held" \
    "PROSE=$work/prose_home:$work/prose_held" \
    "JSONL=$work/jsonl_home:$work/jsonl_held"
} > "$1"
echo "voi_rule: wrote $1; read it with python3 -I -B scripts/verify/voi_rule_read.py $1" >&2
