#!/usr/bin/env bash
# Provenance: written in this repository for packet GOV-ACT (ONE_MIND.md §8.4.57), 2026-12-25.
# What the acting governor learns from live runs that reset early beside runs that did not: reads the
# third pilot's ten sessions with `om-loop past-runs` and prints the price of every trigger and the
# choice, at three prices of a cached token. No model is asked. Seconds, after the build.
# Usage: governor_measured.sh OUT_DIR   (OUT_DIR must not exist)
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:?usage: governor_measured.sh OUT_DIR}
[ ! -e "$out" ] || { echo "governor_measured: $out exists" >&2; exit 2; }
mkdir -p "$out"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tar -xJf evidence/harness/governor-live/pilot-3.tar.xz -C "$work"
cargo build -q --release -p om-harness-model --bin om-loop
loop=target/release/om-loop
args=()
for run in $(find "$work" -type d -path '*/s[0-9][0-9][0-9]/run' | sort); do
    args+=(--run "$run" --accept "${run%/run}/verify.txt")
done
"$loop" past-runs --out "$out/past-runs.txt" "${args[@]}" | tee "$out/check.txt"
for price in 1000 250 100; do
    echo "== a cached token at $price permille"
    "$loop" past-runs --check "$out/past-runs.txt" --window 131072 --trigger-permille 800 \
        --budget-permille 50 --max-output-tokens 32768 --cached-price-permille "$price"
done | tee -a "$out/check.txt"
python3 -I -B scripts/verify/governor_measured_check.py "$out/past-runs.txt" "$out/check.txt" | tee "$out/separate.txt"
