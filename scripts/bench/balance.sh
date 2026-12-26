#!/usr/bin/env bash
# Provenance: written in this repository for trial BALANCE-1 (ONE_MIND.md section 3.7.17), 2026-12-26.
# Trial BALANCE-1: the holding equation as a balance, counted over recorded agent sessions.
# Needs branch fixtures/qwen35-tokenizer; p1 and p2 also need huggingface.co and a python3 with pyarrow
# (PYTHON=...). No model runs; nothing is timed.
# Usage: scripts/bench/balance.sh <c1|c2|c3|p1|p2> <out dir>
# c1, c2 and c3 were read before the criterion. The verdict is read from p1 and p2 with:
#   python3 -I -B scripts/verify/balance.py read OUT/p*-*.txt
# MODE=parity holds the rule built in om-regulator (packet POOLS) against the arm tested, at every chance.
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: balance.sh <c1|c2|c3|p1|p2> <out dir>" >&2
  exit 2
fi
cd "$(git rev-parse --show-toplevel)"
corpus="$1"; out="$2"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir -p "$out" "$work/tok" "$work/streams"
public() { # dataset, revision, file, sha256
  curl -fsSL -o "$work/sessions.parquet" "https://huggingface.co/datasets/$1/resolve/$2/$3"
  "${PYTHON:-python3}" -I -B scripts/bench/balance_corpus.py "$work/sessions.parquet" "$4" 192 "$work/sessions.tar"
  archive="$work/sessions.tar"
}
{
  case "$corpus" in
    c1) archive=evidence/mem/corpus-c1/sessions.tgz ;;
    c2 | c3) archive="evidence/mem/corpus-$corpus/sessions.tar.xz" ;;
    p1) public nebius/SWE-agent-trajectories 68195a1450865274106246d0d0296a1d6807b88e \
          data/train-00000-of-00012.parquet 5a395e8c7bb8ddc4b8f4d268506b3a0e2cf9b5ec3922600117322fe788067a13 ;;
    p2) public SWE-bench/SWE-smith-trajectories 08e109b4a59eaeebf80e4675cd125d42e7ac99a4 \
          data/tool-00000-of-00008.parquet ac76e9efe75978f83d4daec98a55604587dd58b0f1509364893b8778cbf5b487 ;;
    *) echo "balance: no corpus $corpus" >&2; exit 2 ;;
  esac
  python3 -I -B scripts/bench/draft_law_streams.py "$archive" 2:1:3 "$work/streams" | sed "s|$work/||"
} > "$work/lists.txt"
git fetch -q origin fixtures/qwen35-tokenizer
for f in tokenizer.json tokenizer_config.json; do
  git show "FETCH_HEAD:tokenizer/qwen3.5-0.8b/$f" > "$work/tok/$f"
done
cargo build --release --quiet --manifest-path scripts/bench/update_rule_diag/Cargo.toml
bin="${CARGO_TARGET_DIR:-scripts/bench/update_rule_diag/target}/release/update-rule-diag"
for store in fixed grow; do
  {
    echo "CELL $corpus-$store"
    cat "$work/lists.txt"
    "$bin" "${MODE:-balance}" "$work/tok" evidence/m1/spec-s1/summary.txt 8bit 512 0.148 \
      "$work/streams/home.list" "$work/streams/fit.list" "$work/streams/test.list" "$store"
  } > "$out/$corpus-$store.txt" &
done
wait -n; wait -n
echo "balance: wrote $out/$corpus-fixed.txt and $out/$corpus-grow.txt" >&2
