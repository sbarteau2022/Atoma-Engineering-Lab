#!/usr/bin/env bash
# Provenance: written in this repository for packet GOV-ACT (ONE_MIND.md §8.4.57), 2026-12-25.
# Scores the acting governor's rule on paper, over corpus c3: reads every packed session with
# `om-loop past-runs` (accepted runs only, in recorded order), then scores each run under the
# trigger the rule picks from the runs before it. No model is asked. A minute or two.
# Usage: governor_acting.sh OUT_DIR   (OUT_DIR must not exist)
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?usage: governor_acting.sh OUT_DIR}
[ ! -e "$out" ] || { echo "governor_acting: $out exists" >&2; exit 2; }
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -xJf evidence/mem/corpus-c3/sessions.tar.xz -C "$work"
cargo build -q --release -p om-harness-model --bin om-loop
loop=target/release/om-loop
args=()
# The recorded order is the order of the names (sessions.txt); failed first attempts are not sessions.
for run in $(find "$work" -type d -path '*/s[0-9][0-9][0-9]/run' | sort); do
    args+=(--run "$run")
    # The record was made when only a session that called `finish` could be accepted. Since then `om-loop` takes
    # the checks' word for one that did not, so such a session is given without its checks: left out, as it was.
    if [ -f "${run%/run}/verify.txt" ] && grep -qx 'outcome: Finished' "${run%/run}/loop.out"; then
        args+=(--accept "${run%/run}/verify.txt")
    fi
done
"$loop" past-runs --paper --out "$out/past-runs.txt" "${args[@]}" | tee "$out/check.txt"
for budget in 100 50 16; do
    for price in 1000 250 100; do
        "$loop" past-runs --check "$out/past-runs.txt" --window 131072 --trigger-permille 800 \
            --budget-permille "$budget" --max-output-tokens 32768 --cached-price-permille "$price" |
            sed -n "s/^check:/budget_permille=$budget/p"
    done
done | tee -a "$out/check.txt"
python3 -I -B scripts/verify/governor_acting_rules.py "$out/past-runs.txt" "$out/check.txt" | tee "$out/rules.txt"
