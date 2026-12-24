#!/usr/bin/env bash
# The facts sheet of R-4 (packet EDGE-8, ONE_MIND.md §8.4.7 wave 7).
#
#   scripts/release/facts.sh OUT
#
# Writes OUT from ONE_MIND.md as committed at HEAD with `om-freeze facts`
# (read with `git show`, never the working tree): each sentence a claim of §9.1
# that G-CLAIM passes, with its ledger row, tier and the row's SHA-256. Refuses
# when G-CLAIM does not pass. Uncommitted edits never reach the sheet, because
# the sheet names the commit it was read at. The site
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
commit="$(git rev-parse HEAD)"
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
cargo run --quiet --package om-freeze -- facts "$commit" > "$tmp"
mv "$tmp" "$1"
trap - EXIT
echo "facts.sh: $1 from $commit ($(sha256sum "$1" | cut -d' ' -f1))"
