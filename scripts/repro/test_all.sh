#!/usr/bin/env bash
# Packet B-7. Provenance: ONE_MIND.md §8.4.7 and §9.
# Runs scripts/repro/all.sh on this tree (exit 0), then once
# more against a temporary copy of evidence/m1/bytes/SHA256SUMS whose first
# recorded hash is wrong. That run must exit non-zero and name R-023.
# Then once against a copy of one PR-MLX-3 judgement whose gate 2 figure at
# one position is raised over its bound while its words still say ok
# (review pr-mlx-3-run-R15): that run must exit non-zero and name R-030.
# Then once against a copy of one S-2 raw file with one token of one
# concurrent reply changed: that run must exit non-zero and name R-033.
# Then twice where `import numpy` fails: with --verdicts the run must exit
# non-zero and name R-022, R-030 and R-034, without it it says NOT RUN.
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
tmp3=$(mktemp -d)
trap 'rm -rf "$tmp" "$tmp3"' EXIT
judgement=evidence/m1/mlx3/run/paged-decode/4bit-judgement.txt
mkdir -p "$tmp3/$(dirname "$judgement")"
python3 - "$repo/$judgement" "$tmp3/$judgement" << 'PY'
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
lines = src.read_text().splitlines()
for i, line in enumerate(lines):
    t = line.split()
    if t[:1] == ["pos"] and t[16:18] == ["1a", "ok"] and float(t[13]) < float(t[15]):
        t[13] = repr(float(t[15]) * 1.01)
        lines[i] = " ".join(t)
        break
else:
    raise SystemExit("test_all.sh: the judgement has no position to plant into")
dst.write_text("\n".join(lines) + "\n")
PY

set +e
out3=$(bash "$all" --root "$tmp3" 2>&1)
status3=$?
set -e
printf '%s\n' "$out3" | grep 'R-030'
if [ "$status3" -eq 0 ]; then
    echo "test_all.sh: planted gate 2 figure exited 0" >&2
    exit 1
fi
if ! printf '%s\n' "$out3" | grep -q 'FAIL R-030'; then
    echo "test_all.sh: planted gate 2 figure did not name R-030" >&2
    exit 1
fi

tmp4=$(mktemp -d)
trap 'rm -rf "$tmp" "$tmp3" "$tmp4"' EXIT
mkdir -p "$tmp4/evidence/m1/s2"
sed -E 's/^(second 57 [0-9 ]*[0-9]) [0-9]+$/\1 1/' "$repo/evidence/m1/s2/8bit-raw.txt" > "$tmp4/evidence/m1/s2/8bit-raw.txt"
if cmp -s "$repo/evidence/m1/s2/8bit-raw.txt" "$tmp4/evidence/m1/s2/8bit-raw.txt"; then
    echo "test_all.sh: the S-2 raw file has no reply to plant into" >&2
    exit 1
fi
set +e
out4=$(bash "$all" --root "$tmp4" 2>&1)
status4=$?
set -e
printf '%s\n' "$out4" | grep 'R-033'
if [ "$status4" -eq 0 ] || ! printf '%s\n' "$out4" | grep -q 'FAIL R-033'; then
    echo "test_all.sh: a planted token in an S-2 reply did not fail R-033" >&2
    exit 1
fi
mkdir "$tmp/no-numpy"
echo "raise ModuleNotFoundError(\"No module named 'numpy'\")" > "$tmp/no-numpy/numpy.py"
if ! out=$(PYTHONPATH="$tmp/no-numpy" bash "$all") || [ "$(printf '%s\n' "$out" | grep -c '^OK R-0.. verdict reader NOT RUN (no numpy)')" -ne 3 ]; then
    echo "test_all.sh: without numpy all.sh does not say NOT RUN for three rows" >&2
    exit 1
fi
if out=$(PYTHONPATH="$tmp/no-numpy" bash "$all" --verdicts); then
    echo "test_all.sh: --verdicts without numpy exited 0" >&2
    exit 1
fi
if [ "$(printf '%s\n' "$out" | grep '^FAIL ' | cut -d' ' -f2 | tr '\n' ' ')" != "R-022 R-030 R-034 " ]; then
    echo "test_all.sh: --verdicts without numpy did not name R-022, R-030 and R-034 alone" >&2
    exit 1
fi

echo "test_all.sh: ok"
