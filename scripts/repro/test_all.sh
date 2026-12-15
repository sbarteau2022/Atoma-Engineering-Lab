#!/usr/bin/env bash
# Packet B-7. Provenance: ONE_MIND.md §8.4.7 and §9.
# Runs scripts/repro/all.sh on this tree (exit 0), then once
# more against a temporary copy of evidence/m1/bytes/SHA256SUMS whose first
# recorded hash is wrong. That run must exit non-zero and name R-023.
# The repository's evidence files are not modified.

set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
all="$here/all.sh"

if [ ! -f "$all" ]; then
    echo "test_all.sh: $all is missing" >&2
    exit 2
fi

out=$(bash "$all")
status=$?
printf '%s\n' "$out"
if [ "$status" -ne 0 ]; then
    echo "test_all.sh: all.sh on this tree exited $status, want 0" >&2
    exit 1
fi
if printf '%s\n' "$out" | grep -q '^FAIL '; then
    echo "test_all.sh: all.sh on this tree printed FAIL" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/evidence/m1/bytes"
python3 - "$repo/evidence/m1/bytes/SHA256SUMS" "$tmp/evidence/m1/bytes/SHA256SUMS" << 'PY'
import re
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
text = src.read_text()

def flip(match):
    h = match.group(0)
    first = "1" if h[0] == "0" else "0"
    return first + h[1:]

new, n = re.subn(r"[0-9a-f]{64}", flip, text, count=1)
if n != 1:
    raise SystemExit("test_all.sh: SHA256SUMS has no hash to replace")
dst.write_text(new)
PY

set +e
out2=$(bash "$all" --root "$tmp" 2>&1)
status2=$?
set -e
printf '%s\n' "$out2"
if [ "$status2" -eq 0 ]; then
    echo "test_all.sh: planted hash mismatch exited 0" >&2
    exit 1
fi
if ! printf '%s\n' "$out2" | grep -q 'FAIL R-023'; then
    echo "test_all.sh: planted failure did not name R-023" >&2
    exit 1
fi
echo "test_all.sh: ok"
