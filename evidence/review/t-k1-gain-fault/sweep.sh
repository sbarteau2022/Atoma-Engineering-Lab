#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-16, for finding F4 of evidence/review/t-b-R15.txt. Consumer: README.txt.
# How large a change of kCircularGain run_torus_kernel.sh notices. Edits the shader and puts it back each time.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
f=native/rt/rt_torus_kernel.metal; G=700114967507363238
git diff --quiet -- "$f" || { echo "refused: $f has changes" >&2; exit 2; }
trap 'git checkout -q -- "$f"' EXIT
for k in 0 8 16 20 21 22 23 24 26 28 30; do
    sed "s/kCircularGain = ${G}L/kCircularGain = $((G + (1 << k)))L/" "$f" > "$f.new"; mv "$f.new" "$f"
    grep -q "kCircularGain = $((G + (1 << k)))L" "$f"
    rc=0; out=$(bash native/rt/tests/run_torus_kernel.sh 2>&1) || rc=$?
    echo "+2^$k exit $rc $(echo "$out" | grep ' gpu ' | head -1 || true)"
    git checkout -q -- "$f"
done
