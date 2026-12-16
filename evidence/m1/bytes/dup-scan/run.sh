#!/usr/bin/env bash
# Provenance: written in this repository for packet K-10 (ONE_MIND.md 8.4.7), 2026-12-16. Consumer: README.txt here.
# The duplicate scan of both Qwen3.5-0.8B checkpoints. Reads only; not timed. Usage: run.sh <out dir>
set -euo pipefail
OUT="$(mkdir -p "${1:?usage: run.sh <out dir>}" && cd "$1" && pwd)"
cd "$(dirname "${BASH_SOURCE[0]}")"
for q in 8 4; do
    HF_HUB_OFFLINE=1 "$HOME/baselines/mlx-lm/bin/python" -I -B dup_check.py dup_scan.py \
        "$HOME/models/Qwen3.5-0.8B-${q}bit" "${q}bit" "$OUT" > "$OUT/${q}bit-summary.txt"
done
