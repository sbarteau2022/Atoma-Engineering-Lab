#!/usr/bin/env bash
# Provenance: written in this repository for packet SV-7b, 2026-12-15 (ONE_MIND.md §8.4.9). Run by run.sh beside it.
# What each way of checking the recurrent state costs, on the state a real decode left behind: medians of 15.
# Usage: run.sh <parity binary> <scratch folder>    (prints the results; the two state dumps stay in the folder)
set -euo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$D/../../../.."
for n in 64 65; do
    "$1" decode "$HOME/models/Qwen3.5-0.8B-8bit" 7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 \
        evidence/m1/paged-sdpa/token_ids_32784.u32 1024 "$n" paged-decode "$2/p$n" vision_tower. | grep pages
done
clang++ -std=c++20 -O2 -I native/rt "$D/c.cpp" native/rt/rt_sha256.cpp -o "$2/c"
swiftc -O "$D/b.swift" -o "$2/b"
shasum -a 256 "$2/p64" "$2/p65"
python3 -I "$D/changed_blocks.py" "$2/p64" "$2/p65"
scripts/bench/m1_gate.sh "$2/gate.txt" 5
"$2/c" "$2/p64" 20201472
"$2/b" "$2/p64" 20201472
