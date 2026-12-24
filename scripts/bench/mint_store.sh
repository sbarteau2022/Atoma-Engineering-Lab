#!/usr/bin/env bash
# Provenance: written in this repository for packet J-13 (ONE_MIND.md section 6, PR-REG-MINT-1), 2026-12-24.
# PR-REG-MINT-1: the count of scripts/bench/update_rule_diag with a drafter store that takes in every
# verified reply, two passes over TEST, on the workload of scripts/bench/voi_rule.sh (no count has read it).
# Not to be run before a non-author freezes the block, except with --lists (no count).
# Several hours on four cores: start it detached (nohup), a foreground shell may be cut off.
# Usage: scripts/bench/mint_store.sh --lists
#        scripts/bench/mint_store.sh <out file>
set -euo pipefail
root="$(git rev-parse --show-toplevel)"
OM_MINT_PREREG=1 exec "$root/scripts/bench/voi_rule.sh" "$@"
