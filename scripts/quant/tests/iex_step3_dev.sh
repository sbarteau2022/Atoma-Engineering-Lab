#!/bin/bash
# PR-IEX-1 step 3 on development texts: the ground G32, and our engine fed ids from a file.
# Provenance: written in this repository (2026-12-16) for PR-IEX-1's "Before the first run". Consumer: its review.
#
# Usage: iex_step3_dev.sh <python with mlx> <original checkpoint> <8-bit checkpoint> <4-bit checkpoint> <new out dir>
#
# The logits (about 1.5 GB) stay in the out dir. None of the thirteen cases is run, and nothing here is a result.
# The replay's control: fed the ids PR-VERIFY-M-1's development runs chose, our engine must give the rows those runs
# recorded (evidence/m1/verify-m/dev/clean), bit for bit. They were written by another mode of the runner.
set -u
[ $# = 5 ] || { echo "usage: iex_step3_dev.sh <python with mlx> <bf16 dir> <8bit dir> <4bit dir> <new out dir>"; exit 2; }
py=$1 bf16=$2 out=$5
cd "$(dirname "$0")/../../.." || exit 2
par=sandbox/mlx-executor/parity
bin=$par/target/release/sandbox-mlx-executor-parity
judged=evidence/m1/mlx3/cases-mlx3.txt
dev=evidence/m1/verify-m/dev/cases-dev.txt
rec=evidence/m1/verify-m/dev/clean
commit=$(git rev-parse HEAD)
echo "commit $commit"
git diff --quiet HEAD -- $par scripts crates native || { echo "refused: the tree is changed; commit it first"; exit 2; }
(cd $par && cargo build --release --offline --quiet) || exit 2
mkdir "$out" "$out/g32" "$out/g32b" "$out/control" "$out/arms" "$out/faults" || exit 2
bad=0
say() { if [ "$1" = 0 ]; then echo "ok    $2"; else echo "FAIL  $2"; bad=$((bad + 1)); fi; }
digest() { sed -n 's/^weights_digest //p' "$rec/$1-A.txt"; }
fed() { # <8bit|4bit> <dir> <judged|file> <ids> <out> <label> [digest]
    "$bin" fed "$2" "${7:-$(digest "$1")}" $judged "$3" "$4" "$5" "$6" "$commit" vision_tower. 2>"$out/err"
}

echo "== the ground: weights and refusals"
"$py" -I -B scripts/quant/tests/test_iex_g32.py "$bf16" $judged $dev
say $? "test_iex_g32.py"

echo "== the ground, twice"
for d in g32 g32b; do "$py" -I -B $par/reference.py iex-g32 "$bf16" $judged $dev "$out/$d" || exit 2; done
cmp "$out/g32/G32.txt" "$out/g32b/G32.txt"; say $? "two runs of the ground are equal, ids and rows"
grep -E '^(case|one_pass_agrees)' "$out/g32/G32.txt" | paste - -

echo "== the replay against the rows PR-VERIFY-M-1's development runs recorded"
"$py" -I - "$rec" "$out/control" <<'P' || exit 2
import re, sys
rec, out = sys.argv[1:]
for label in ("8bit", "4bit"):
    t = open("%s/%s-A.txt" % (rec, label)).read()
    s = "PR-IEX-1 G32\nfrom %s-A.txt, a control and not the ground\ncases_sha256 %s\n" % (label, re.search(r"^cases_sha256 (\w+)$", t, re.M)[1])
    for name in re.findall(r"^text (\S+) \d+$", t, re.M):
        first = re.search(r"^prefill logits %s pieces \S+ id (\d+) " % re.escape(name), t, re.M)[1]
        rest = re.findall(r"^solo logits %s \d+ id (\d+) " % re.escape(name), t, re.M)
        s += "case %s\nfed32 %s\nend\n" % (name, " ".join([first] + rest[:31]))
    open("%s/%s.ids" % (out, label), "w").write(s)
P
n=0
for m in "8bit $3" "4bit $4"; do
    label=${m%% *} dir=${m#* }
    fed "$label" "$dir" $dev "$out/control/$label.ids" "$out/control" "$label" || { cat "$out/err"; exit 2; }
    while read -r _ file _ want; do
        case=${file%.solo.f32}
        got=$(shasum -a 256 "$out/control/$label-$case.f32" | cut -d' ' -f1)
        [ "$got" = "$want" ]; say $? "$label $case: 33 rows as recorded"
        n=$((n + 1))
    done < <(grep -E '^logits \S+\.solo\.f32 33 ' "$rec/$label-A.txt")
done
[ $n = 16 ]; say $? "sixteen comparisons were made ($n)"

echo "== planted faults of the replay (8-bit)"
dir=$3 ids=$out/control/8bit.ids
refused() { # <what> <its words> <case source> <ids> <label> [digest]
    fed 8bit "$dir" "$3" "$4" "$out/faults" "$5" "${6:-$(digest 8bit)}"; local st=$?
    [ $st = 2 ] && grep -q -- "$2" "$out/err"; say $? "refused, $1: $(head -1 "$out/err" | cut -c1-170)"
}
refused "the judged cases on a development run's ids" "another case file" judged "$ids" x
sed 's/^cases_sha256 ./cases_sha256 _/' "$ids" >"$out/faults/sha.ids"
refused "ids made from another case file" "another case file" $dev "$out/faults/sha.ids" x
sed '1,/^fed32/s/^fed32 [0-9]* /fed32 /' "$ids" >"$out/faults/short.ids"
refused "31 ids" "31 fed ids" $dev "$out/faults/short.ids" x
sed '1,/^fed32/s/^fed32 [0-9]* /fed32 248320 /' "$ids" >"$out/faults/range.ids"
refused "an id outside the vocabulary" "outside the vocabulary" $dev "$out/faults/range.ids" x
refused "another checkpoint" "not the one named" $dev "$ids" x "$(digest 4bit)"
# One id changed, the 17th of dev-13: rows 0 to 16 must stay and row 17 must not.
awk '/^case /{c=$2} c=="dev-13" && /^fed32/{$18=($18==11)?12:11} {print}' "$ids" >"$out/faults/one.ids"
fed 8bit "$dir" $dev "$out/faults/one.ids" "$out/faults" one || { cat "$out/err"; exit 2; }
"$py" -I - "$out" <<'P'
import sys
import numpy as np
a, b = (np.fromfile(sys.argv[1] + p, "<u4").reshape(33, -1) for p in ("/control/8bit-dev-13.f32", "/faults/one-dev-13.f32"))
first = next((i for i in range(33) if not np.array_equal(a[i], b[i])), None)
print("      first row that differs: %s" % first)
sys.exit(first != 17)
P
say $? "caught: one fed id changed moves the rows from that id on, and none before"
cmp -s "$out/control/8bit-dev-60.f32" "$out/faults/one-dev-60.f32"; say $? "and no row of another text"
refused "a directory that holds the run" "holds a run" $dev "$ids" one

echo "== the arms A8 and A4 on the ground's ids (development, not a result)"
fed 8bit "$3" $dev "$out/g32/G32.txt" "$out/arms" A8 || { cat "$out/err"; exit 2; }
fed 4bit "$4" $dev "$out/g32/G32.txt" "$out/arms" A4 || { cat "$out/err"; exit 2; }
"$py" -I - "$out" <<'P'
import sys
import numpy as np
out = sys.argv[1]
cases = [l.split()[1] for l in open(out + "/g32/G32.txt") if l.startswith("case ")]
print("      text      arm  mean |difference| from G32   same top id, of 33")
total = {"A8": 0.0, "A4": 0.0}
for c in cases:
    g = np.fromfile("%s/g32/G32-%s.f32" % (out, c), "<f4").reshape(33, -1)
    for arm in total:
        x = np.fromfile("%s/arms/%s-%s.f32" % (out, arm, c), "<f4").reshape(33, -1)
        d = float(np.mean(np.abs(x.astype(np.float64) - g)))
        total[arm] += d
        print("      %-9s %s   %.6f                     %d" % (c, arm, d, (x.argmax(1) == g.argmax(1)).sum()))
sys.exit(not total["A8"] < total["A4"])
P
say $? "the 8-bit arm lies nearer the ground than the 4-bit arm"
rm -f "$out/err"
if [ $bad = 0 ]; then echo "iex_step3_dev: all as expected"; else echo "iex_step3_dev: $bad FAILED"; fi
exit $((bad != 0))
