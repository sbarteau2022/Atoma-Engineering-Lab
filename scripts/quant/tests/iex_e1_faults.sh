#!/bin/bash
# Planted faults of PR-IEX-1's exact sum: E1's CPU side, or the limit test, must name each.
# Provenance: written in this repository (2026-12-16) for PR-IEX-1's "Before the first run". Consumer: its review.
#
# Usage: iex_e1_faults.sh <checkpoint dir> <pack dir> <development cases file> <python with mlx>
#
# Runs on one development text (dev-13), arm X16, all 187 matrices. Each fault is made in a copy of the GPU side.
set -u
[ $# = 4 ] || { echo "usage: iex_e1_faults.sh <checkpoint dir> <pack dir> <cases file> <python with mlx>"; exit 2; }
ckpt=$1 pack=$2 cases=$3 py=$4
here=$(cd "$(dirname "$0")/.." && pwd) || exit 2
work=$(mktemp -d) || exit 2
trap 'rm -rf "$work"' EXIT
bad=0

copy() { rm -rf "$work/src" "$work/out"; mkdir "$work/src"; cp "$here/iex_linear.py" "$here/iex_e1_dev.py" "$work/src/"; }
change() { # <old> <new>: in iex_linear.py, exactly one place
    "$py" -I - "$work/src/iex_linear.py" "$1" "$2" <<'P' || { echo "refused: the text to change is not there exactly once"; exit 2; }
import sys
p, a, b = sys.argv[1:]
s = open(p).read()
sys.exit(1) if s.count(a) != 1 else open(p, "w").write(s.replace(a, b))
P
}
run() { "$py" -I -B "$work/src/iex_e1_dev.py" "$ckpt" "$pack" "$cases" X16 "$work/out" dev-13 > "$work/run.txt" 2>&1 || { echo "refused: the GPU side stopped"; cat "$work/run.txt"; exit 2; }; }
judge() { "$py" -I -B "$here/iex_e1_check.py" "$pack" "$work/out" > "$work/judge.txt" 2>&1; }
limits() { "$py" -I -B "$here/tests/test_iex_linear.py" "$work/src" > "$work/judge.txt" 2>&1; }
caught() { # <fault> <exit code>
    if [ "$2" = 1 ] && grep -q '^FAIL ' "$work/judge.txt"; then
        echo "caught $1"; grep -m 3 '^FAIL ' "$work/judge.txt" | sed 's/^/       /'; grep '^E1 ' "$work/judge.txt" | sed 's/^/       /'
    else
        echo "MISSED $1 (exit $2)"; sed 's/^/       /' "$work/judge.txt"; bad=1
    fi
}

copy; limits; rc=$?
sed 's/^/       /' "$work/judge.txt"
[ $rc = 0 ] && echo "ok the limit test passes on the layer as it is" || { echo "FAIL the limit test"; exit 1; }
run; judge; rc=$?
sed 's/^/       /' "$work/judge.txt"
[ $rc = 0 ] && echo "ok E1 holds on the layer as it is" || { echo "FAIL E1 on the layer as it is"; exit 1; }

"$py" -I - "$work/out/calls.txt" <<'P'
import sys
s = open(sys.argv[1]).read(); i = s.index(" sums ") + 6
open(sys.argv[1], "w").write(s[:i] + ("0" if s[i] != "0" else "1") + s[i + 1:])
P
judge; caught "one digit of one recorded digest changed" $?

copy
change 'w = self.mc[a:a + ROWS, k:k + CHUNK].astype(mx.float32)' 'w = self.mc[a:a + ROWS, k:k + CHUNK].astype(mx.float16)'
change 'mx.matmul(q[..., k:k + CHUNK], w.T)' 'mx.matmul(q[..., k:k + CHUNK].astype(mx.float16), w.T)'
run; judge; caught "the sum accumulated in float16" $?

copy
change 'self.mc = mx.array(unpack(codes, mults, width))' 'mc = unpack(codes, mults, width); SEEN.append(codes.shape); mc[3, 100] += int(SEEN.count((16, 512)) == 1 and SEEN[-1] == (16, 512)); self.mc = mx.array(mc)'
change 'ROWS = 32768' 'ROWS = 32768; SEEN = []'
run; judge; caught "one INT8 weight changed on the GPU side only" $?

copy
change 'CHUNK = 1024' 'CHUNK = 4096'
limits; caught "chunks of 4,096, whose sums pass 2^24" $?

if [ $bad = 0 ]; then echo "iex_e1_faults.sh: every fault caught"; else echo "iex_e1_faults.sh: FAILED"; fi
exit $bad
