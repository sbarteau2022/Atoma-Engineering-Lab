#!/usr/bin/env bash
# The facts sheet of R-4 (packet EDGE-8, ONE_MIND.md §8.4.7 wave 7).
#
#   scripts/release/facts.sh OUT
#
# Writes OUT from ONE_MIND.md at HEAD with `om-freeze facts`: each sentence a
# claim of §9.1 that G-CLAIM passes, with its ledger row, tier and the row's
# SHA-256. Refuses on a tree with changes to ONE_MIND.md, because the sheet
# names the commit it was read at, and when G-CLAIM does not pass. The site
# copies the page and adds nothing measured of its own.
#
# Provenance: written in this repository (packet EDGE-8, 2026-12-24).
set -euo pipefail
if [ "$#" -ne 1 ]; then
  echo "usage: scripts/release/facts.sh OUT" >&2
  exit 2
fi
root="$(git rev-parse --show-toplevel)"
cd "$root"
if ! git diff --quiet HEAD -- ONE_MIND.md; then
  echo "facts.sh: ONE_MIND.md differs from HEAD; commit it first, the sheet names the commit it was read at" >&2
  exit 1
fi
commit="$(git rev-parse HEAD)"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
cargo run --quiet --package om-freeze -- facts "$commit" > "$tmp"
mv "$tmp" "$1"
trap - EXIT
echo "facts.sh: $1 from $commit ($(sha256sum "$1" | cut -d' ' -f1))"
