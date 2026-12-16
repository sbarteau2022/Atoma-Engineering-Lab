#!/usr/bin/env bash
# Provenance: written in this repository for packet U-1 (PR-VERIFY-M-1), 2026-12-16. Consumer: the review that block asks
# for before its first run; output in evidence/m1/verify-m/dev/reader-faults.txt.
# Faults planted in copies of scripts/bench/verify_m_read.py's input, which is the real output of a development run.
#   scripts/bench/tests/test_verify_m_read.sh <logits dir> <records dir> <development file>
# (what `verify_m_sitting.sh dev` wrote, runs A and B of one checkpoint at least)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
LOGITS=${1:?logits dir} REC=${2:?records dir} DEV=${3:?development file}
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
Q=$(basename "$(ls "$REC"/*-A.txt | head -1)" -A.txt); BAD=0
fresh() { # clones: an APFS copy takes no space until it is written to
    rm -rf "$W/l" "$W/r"; mkdir -p "$W/l/$Q" "$W/r"
    cp -Rc "$LOGITS/$Q/A" "$LOGITS/$Q/B" "$W/l/$Q/"; cp "$REC/$Q-A.txt" "$REC/$Q-B.txt" "$W/r/"
}
flip() { # file offset: changes one byte
    python3 -I -c 'import sys
f = open(sys.argv[1], "r+b"); f.seek(int(sys.argv[2])); b = f.read(1)[0]; f.seek(int(sys.argv[2])); f.write(bytes([b ^ 1]))' "$1" "$2"
}
rehash() { # run file: writes the changed file's hash into the record, so only the comparison can see the change
    local h; h=$(shasum -a 256 "$W/l/$Q/$1/$2" | cut -d' ' -f1)
    sed -i '' -E "s/^(logits $2 [0-9]+) .*/\1 $h/" "$W/r/$Q-$1.txt"
}
edit() { # run, sed program: must change the record
    sed -i '' -E "$2" "$W/r/$Q-$1.txt"
    ! cmp -s "$W/r/$Q-$1.txt" "$REC/$Q-$1.txt" || { echo "the edit changed nothing: $2" >&2; exit 2; }
}
both() { edit A "$1"; edit B "$1"; }
want() { # name, exit, text...
    local name=$1 exit=$2 rc=0; shift 2
    python3 -I scripts/bench/verify_m_read.py dev "$W/r" "$W/l" "$DEV" > "$W/got" 2>&1 || rc=$?
    [ "$rc" -eq "$exit" ] || { echo "FAIL $name: exit $rc, not $exit"; cat "$W/got"; BAD=1; return; }
    for t in "$@"; do
        if grep -qF -- "$t" "$W/got"; then echo "ok   $name: $t"; else echo "FAIL $name: no '$t'"; cat "$W/got"; BAD=1; fi
    done
}
C=dev-late L='^(verify logits dev-late 15 16 4 .*)'
fresh
want "as written" 0 "M=2 pass" "M=4 pass" "M=8 pass" "M=16 pass"
flip "$W/l/$Q/A/$C.s0.M4.full.f32" 1000001
want "one changed logit byte" 2 "$C.s0.M4.full.f32 is not the file the record names"
rehash A "$C.s0.M4.full.f32"
want "the same, with its hash changed too" 0 "M=4 FAIL  1:1 2:ok 3:ok 4:1" "logits row 1 differs from solo's in 1 of 248320 values" "M=8 pass"
fresh; flip "$W/l/$Q/B/$C.s15.M16.k4.f32" 77; rehash B "$C.s15.M16.k4.f32"
want "one byte of a step after a rejection" 0 "M=16 FAIL  1:ok 2:1 3:ok 4:1" "M=2 pass"
fresh; both "s/$L K [0-9a-f]{4}/\1 K 0000/"
want "one changed K/V digest" 0 "M=16 FAIL  1:ok 2:2 3:2 4:ok" "k=4: K' is not solo's after step 19"
fresh; both "s/$L R [0-9a-f]{4}/\1 R 0000/"
want "one changed state digest" 0 "M=16 FAIL  1:ok 2:2 3:2 4:ok" "k=4: R' is not solo's after step 19"
fresh; both 's/^(verify served dev-late 0 2 full .*) R [0-9a-f]{4}/\1 R 0000/'
want "one changed digest as served" 0 "M=2 FAIL  1:ok 2:ok 3:2 4:ok" "R differs as served"
fresh; both "s/^(verify logits dev-late 15 16 4 accepted) 4/\1 5/"
want "one wrong accepted length" 0 "M=16 FAIL  1:ok 2:2 3:2 4:ok" "k=4: accepted 5, not 4"
fresh; edit A "/^verify logits dev-late 15 16 4 /d"
want "one missing cell" 2 "the verify passes are not the gate's"
fresh; edit A "/^verify logits dev-late 15 16 4 /p"
want "one repeated cell" 2 "is there twice"
fresh; edit A "s/^verify logits dev-late 15 16 4 /verify logits dev-late 15 16 15 /"
want "one unexpected cell" 2 "the verify passes are not the gate's"
fresh; rm "$W/l/$Q/B/$C.s0.M8.k3.f32"
want "one missing logits file" 2 "the files on disk are not the gate's"
fresh; edit A '$d'
want "a record cut short" 2 "refused:"
# Added by the certifier (review u1-build-R15): the last row of a full pass (the one step more), and the pieces.
fresh; flip "$W/l/$Q/A/$C.s0.M4.full.f32" 3973197; rehash A "$C.s0.M4.full.f32"
want "one byte of the step after a full pass" 0 "M=4 FAIL  1:1 2:ok 3:ok 4:1" "logits row 4 differs from solo's in 1 of 248320 values"
fresh; both 's/^(prefill logits dev-late pieces) 34 /\1 33,1 /'
want "a prompt fed in other pieces" 2 "dev-late was not fed as the server feeds it"
fresh; edit B "s/$L tail same/\1 tail changed/"
want "run B differs in one word" 0 "M=16 FAIL  1:ok 2:ok 3:ok 4:1" "run B differs from run A at"
fresh; both 's/^(solo served dev-late 3 id) [0-9]+/\1 1/'
want "a served single step with another id" 1 "solo step 3's id differs as served"
fresh; both 's/^weights_digest ..../weights_digest 0000/'
want "another checkpoint" 2 "weights_digest is 0000"
# Property 0 needs the thirteen cases, so here its function alone reads the development run's solo files in the place of
# R-034's, then the same with one byte changed.
python3 -I - "$W" "$REC" "$LOGITS" "$DEV" "$Q" <<'PY' || BAD=1
import hashlib, importlib.util, os, shutil, sys
w, rec, logits, dev, q = sys.argv[1:]
spec = importlib.util.spec_from_file_location("reader", "scripts/bench/verify_m_read.py")
r = importlib.util.module_from_spec(spec); spec.loader.exec_module(r)
sha, lengths = r.read_cases(dev, "dev")
run = r.Run("%s/%s-A.txt" % (rec, q), "%s/%s/A" % (logits, q), "dev", q, "A", sha, lengths)
r.DIGESTS = {q: r.DIGESTS[q]}
def prior(change, row=5):
    names = []
    for ab in "AB":
        for c in lengths:
            n = "paged-decode-served/%s/%s/%s-%s.OURS.f32" % (q, ab, q, c)
            os.makedirs(os.path.dirname("%s/p/%s" % (w, n)), exist_ok=True)
            shutil.copyfile("%s/%s/A/%s.solo.f32" % (logits, q, c), "%s/p/%s" % (w, n))
            names.append(n)
    if change:
        with open("%s/p/%s" % (w, names[0]), "r+b") as f:
            f.seek(row * r.ROW + 9); b = f.read(1)[0]; f.seek(row * r.ROW + 9); f.write(bytes([b ^ 1]))
    with open(w + "/sums", "w") as f:
        for n in names:
            f.write("%s  %s\n" % (hashlib.sha256(open("%s/p/%s" % (w, n), "rb").read()).hexdigest(), n))
    return r.prior([run], lengths, w + "/p", w + "/sums")
# rows 0 (the prefill's) and 32 (the last step's) added by the certifier (review u1-build-R15)
ok = prior(False) is True and all(prior(True, row) is False for row in (5, 0, 32))
print("ok   property 0 holds on equal files and fails on one changed byte" if ok else "FAIL property 0")
raise SystemExit(0 if ok else 1)
PY
[ "$BAD" -eq 0 ] && echo "test_verify_m_read.sh: ok"
exit "$BAD"
