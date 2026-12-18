#!/usr/bin/env bash
# Provenance: written in this repository for LANE-RECENCY (evidence/review/lane-recency-rule.txt), 2026-12-18.
# Reruns evidence/review/lane-recency-rule.out.txt: the three match rules of
# draft lane S on real Qwen3.5-0.8B token streams, and the structural count.
# Needs the branch fixtures/qwen35-tokenizer fetched (it holds the tokenizer
# files and the baseline prompts). Usage: scripts/bench/lane_rules.sh [out file]
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
cd "$root"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
git fetch -q origin fixtures/qwen35-tokenizer
fix=FETCH_HEAD
mkdir -p "$work/tok" "$work/c"
for f in tokenizer.json tokenizer_config.json; do
  git show "$fix:tokenizer/qwen3.5-0.8b/$f" > "$work/tok/$f"
done
git show "$fix:prompts/p3.txt" > "$work/c/p3.txt"
git show "$fix:prompts/p5.txt" > "$work/c/p5.txt"
# The corpora are pinned to the commits the card names, not to the checkout.
git show 1fcaca0:crates/om-sched/src/machine.rs > "$work/c/machine-old.rs"
git show 846f244:crates/om-sched/src/machine.rs > "$work/c/machine.rs"
git show 846f244:ONE_MIND.md > "$work/c/one_mind.md"
git show 846f244:evidence/intake/tokenizer/tool-parity/cases.jsonl > "$work/c/cases.jsonl"
cargo build --release --quiet --manifest-path scripts/bench/lane_rules/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/lane_rules/target}/release/lane-rules"
"$bin" "$work/tok" \
  "P3=$work/c/p3.txt" "P5=$work/c/p5.txt" "CODE=$work/c/machine.rs" \
  "PROSE=$work/c/one_mind.md@200000" "JSONL=$work/c/cases.jsonl" \
  "EDIT=$work/c/machine-old.rs+$work/c/machine.rs" | tee "${1:-/dev/stdout}"
