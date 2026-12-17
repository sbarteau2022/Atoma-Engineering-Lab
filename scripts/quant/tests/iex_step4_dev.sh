#!/bin/bash
# PR-IEX-1 step 4 on development texts: the arms X16, X8, X16w and BFa, E1 through the model, E2's order map.
# Provenance: written in this repository (2026-12-17) for PR-IEX-1's "Before the first run". Consumer: its review.
#
# Usage: iex_step4_dev.sh <python with mlx> <original checkpoint> <4-bit checkpoint> <pack dir> <G32 dir of step 3> <new out dir>
#
# Logits, sums and digests stay in the out dir. None of the thirteen cases is run, and nothing here is a result.
set -u
[ $# = 6 ] || { echo "usage: iex_step4_dev.sh <python with mlx> <bf16 dir> <4bit dir> <pack dir> <G32 dir> <new out dir>"; exit 2; }
py=$1 bf16=$2 bit4=$3 pack=$4 g32=$5 out=$6
cd "$(dirname "$0")/../../.." || exit 2
judged=evidence/m1/mlx3/cases-mlx3.txt
dev=evidence/m1/verify-m/dev/cases-dev.txt
echo "commit $(git rev-parse HEAD)"
git diff --quiet HEAD -- sandbox/mlx-executor/parity scripts || { echo "refused: the tree is changed; commit it first"; exit 2; }
mkdir "$out" || exit 2
work=$(mktemp -d) || exit 2
trap 'rm -rf "$work"' EXIT
bad=0
say() { if [ "$1" = 0 ]; then echo "ok    $2"; else echo "FAIL  $2"; bad=$((bad + 1)); fi; }
run() { # <mode> <arm> <out dir> [case ...]
    local mode=$1 arm=$2 to=$3 dir=$bf16; shift 3
    [ "$arm" = A4s ] && dir=$bit4
    "$py" -I -B "${src:-scripts/quant}/iex_run.py" "$mode" "$arm" "$dir" "$pack" $judged "${file:-$dev}" "${fed:-$g32}" "$to" "$@" 2>"$work/err"
}
must() { run "$@" || { cat "$work/err"; exit 2; }; }
refused() { # <what> <words of the refusal> <run's arguments>
    local what=$1 words=$2; shift 2
    run "$@" >/dev/null; local rc=$?
    [ $rc != 0 ] && grep -q "$words" "$work/err"; say $? "refused: $what ($(tail -1 "$work/err" | cut -c1-110))"
}

echo "== the arms, the 33 rows of 8 texts"
for arm in X16 X8 X16w BFa; do must arm $arm "$out/$arm" | tail -1; done
must arm X16 "$out/X16-again" | tail -1
cmp "$out/X16/X16-arm.txt" "$out/X16-again/X16-arm.txt"; say $? "X16 twice: the same record, rows by their hashes"
"$py" -I -B scripts/quant/iex_x16w_check.py "$pack" "$out/X16w/X16w-arm.txt"; say $? "X16w's float32 weights recomputed from the pack"

echo "== distance to G32, a check of direction and not Q1"
"$py" -I - "$out" "$g32" <<'P'
import sys, numpy as np
out, g32 = sys.argv[1:]
names = [l[5:].strip() for l in open(g32 + "/G32.txt") if l.startswith("case ")]
read = lambda p: np.fromfile(p, "<f4").reshape(33, -1)
print("%-9s" % "text" + "".join("%22s" % a for a in ("X16", "X8", "X16w", "BFa")))
for n in names:
    g = read("%s/G32-%s.f32" % (g32, n)); line = "%-9s" % n
    for a in ("X16", "X8", "X16w", "BFa"):
        r = read("%s/%s/%s-%s.f32" % (out, a, a, n))
        line += "  %.4f, %2d of 33 same" % (np.abs(r - g).mean(), (r.argmax(1) == g.argmax(1)).sum())
    print(line)
P

echo "== E1 through the model"
for arm in X16 X8; do
    must sums $arm "$out/sums-$arm" dev-late
    "$py" -I -B scripts/quant/iex_e1_check.py "$pack" "$out/sums-$arm"; say $? "E1 $arm on dev-late"
done

echo "== E2"
"$py" -I -B scripts/quant/tests/test_iex_taps.py X16 "$bf16" "$pack" $judged $dev dev-13; say $? "the taps, X16"
"$py" -I -B scripts/quant/tests/test_iex_taps.py A4s "$bit4" "$pack" $judged $dev dev-13; say $? "the taps, A4s"
for arm in X16 A4s; do
    must map $arm "$out/map-$arm" dev-late dev-13 dev-1015
    for c in dev-late dev-13 dev-1015; do
        grep -A 2 "^pair $c control " "$out/map-$arm/$arm-map.txt" | tr '\n' ' ' | grep -q 'first_difference none   isolated none'
        say $? "$arm $c: token by token again differs nowhere"
    done
done
must cpu X16 "$out/cpu-X16" dev-late

echo "== refusals"
(bf16=$bit4; refused "the 4-bit checkpoint as BFa" "not the original checkpoint" arm BFa "$work/r1"; exit $bad); bad=$?
(bf16=$bit4; refused "the 4-bit checkpoint as X16" "not the original checkpoint" arm X16 "$work/r2"; exit $bad); bad=$?
(bit4=$bf16; refused "the original checkpoint as A4s" "not the 4-bit checkpoint" map A4s "$work/r3" dev-13; exit $bad); bad=$?
(file=judged; refused "the judged cases on a development G32" "not a G32 run of this case file" arm X16 "$work/r4"; exit $bad); bad=$?
refused "a folder that holds a run" "File exists" arm X16 "$out/X16"
refused "a case that is not in the file" "no case" map X16 "$work/r5" held-a

echo "== planted faults, each in a copy of the scripts"
copy() {
    rm -rf "$work/t"; mkdir -p "$work/t/scripts/quant"
    ln -s "$PWD/sandbox" "$work/t/sandbox"; ln -s "$PWD/scripts/verify" "$work/t/scripts/verify"
    cp scripts/quant/iex_run.py scripts/quant/iex_linear.py "$work/t/scripts/quant/"; src=$work/t/scripts/quant
}
change() { # <file> <old> <new>: exactly one place
    "$py" -I - "$src/$1" "$2" "$3" <<'P' || { echo "refused: the text to change is not there exactly once"; exit 2; }
import sys
p, a, b = sys.argv[1:]
s = open(p).read()
sys.exit(1) if s.count(a) != 1 else open(p, "w").write(s.replace(a, b))
P
}
e1() { # <fault> <words>
    rm -rf "$work/e1"; must sums X16 "$work/e1" dev-13 >/dev/null
    "$py" -I -B scripts/quant/iex_e1_check.py "$pack" "$work/e1" >"$work/judge"; local rc=$?
    [ $rc = 1 ] && grep -q "$2" "$work/judge" && [ -s "$work/e1/first-difference-gpu.i32" ]; say $? "E1 fails: $1"
    sed 's/^/        /' "$work/judge" | head -4
}
copy; change iex_linear.py 'w = self.mc[a:a + ROWS, k:k + CHUNK].astype(mx.float32)' 'w = self.mc[a:a + ROWS, k:k + CHUNK].astype(mx.float16)'
change iex_linear.py 'mx.matmul(q[..., k:k + CHUNK], w.T)' 'mx.matmul(q[..., k:k + CHUNK].astype(mx.float16), w.T)'
e1 "the sum accumulated in float16" "first differing call: number 0,"
copy; change iex_run.py '        setattr(owner, attribute, Embedding(layer)' '        if name.endswith("layers.9.mlp.up_proj.weight"):
            layer.exact.mc[3, 100] += 1
        setattr(owner, attribute, Embedding(layer)'
e1 "one INT8 weight changed on the GPU side only" "layers.9.mlp.up_proj.weight"
fails() { # <fault> <words>: the check fails by name, the integer sums still equal
    rm -rf "$work/e1"; must sums X16 "$work/e1" dev-13 >/dev/null
    "$py" -I -B scripts/quant/iex_e1_check.py "$pack" "$work/e1" >"$work/judge"; local rc=$?
    [ $rc = 1 ] && grep -q "$2" "$work/judge" && grep -q ", 0 call(s) differ;" "$work/judge"; say $? "check fails: $1"
    grep -E '^(FAIL|E1|outputs|looked)' "$work/judge" | sed 's/^/        /' | head -4
}
copy; change iex_run.py 'return self.exact.beta[ids][..., None] * self.exact.mc[ids].astype(mx.float32)' 'return self.exact.mc[ids].astype(mx.float32)'
fails "C1, the looked-up rows without beta" "FAIL rows "
copy; change iex_linear.py 'y = (self.beta * s) * total.astype(mx.float32)' 'y = self.beta * (s * total.astype(mx.float32))'
fails "C2, y = beta (s S) in place of (beta s) S" "FAIL rescaled "
copy; change iex_run.py 'weight = layer.exact.weight()' 'weight = layer.exact.mc.astype(mx.float32)'
rm -rf "$work/w"; must arm X16w "$work/w" >/dev/null
"$py" -I -B scripts/quant/iex_x16w_check.py "$pack" "$work/w/X16w-arm.txt" >"$work/judge"
[ $? = 1 ] && grep -q "^FAIL weight " "$work/judge"; say $? "check fails: C3, X16w's weight m c without beta"
sed 's/^/        /' "$work/judge" | tail -2
copy; change iex_run.py '0, axes[k]), self.at, self.at + n)' '0, axes[k]) * (2 if name == "05.conv1d" and n == 13 else 1), self.at, self.at + n)'
must map X16 "$work/e2" dev-13 >"$work/e2.txt"; sed 's/^/        /' "$work/e2.txt"
[ "$(grep -c 'conv1d (1)' "$work/e2.txt")" = 2 ]; say $? "E2's isolated test names the one operation whose input was changed in two ways only (one pass, pieces)"
src=

echo
if [ $bad = 0 ]; then echo "iex_step4_dev.sh: all as expected"; else echo "iex_step4_dev.sh: $bad FAILED"; fi
exit $((bad > 0))
