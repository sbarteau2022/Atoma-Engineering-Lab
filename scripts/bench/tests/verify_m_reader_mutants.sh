#!/usr/bin/env bash
# Provenance: written in this repository by the certifier for the review of packet U-1 (evidence/review/u1-build-R15.txt),
# 2026-12-16. Consumer: that review; output in evidence/m1/verify-m/dev/reader-mutants.txt.
# Mutants planted in scripts/bench/verify_m_read.py itself (test_verify_m_read.sh plants faults in its input). Each is
# written over the reader, test_verify_m_read.sh is run, and the reader is put back from git. Each must make the test fail.
#   scripts/bench/tests/verify_m_reader_mutants.sh <logits dir> <records dir> <development file>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
R=scripts/bench/verify_m_read.py
[ -z "$(git status --porcelain -- "$R")" ] || { echo "refused: $R has changes" >&2; exit 2; }
trap 'git checkout -- "$R"' EXIT
SURVIVED=0
plant() { # name, old text, new text (each must occur once)
    python3 -I - "$R" "$2" "$3" <<'PY'
import sys
p, old, new = sys.argv[1:]
s = open(p).read()
if s.count(old) != 1:
    raise SystemExit("the mutant's text is not there once: %r" % old)
open(p, "w").write(s.replace(old, new))
PY
    if bash scripts/bench/tests/test_verify_m_read.sh "$@" > /dev/null 2>&1; then
        echo "SURVIVED $1"; SURVIVED=1
    else
        echo "caught   $1"
    fi
    git checkout -- "$R"
}
ARGS=("$@")
m() { local name=$1 old=$2 new=$3; plant "$name" "$old" "$new" "${ARGS[@]}"; }
m "property 3 does not compare R" '("accepted", "ids", "K", "R", "then")' '("accepted", "ids", "K", "then")'
m "run B is not compared on verify lines" 'not one.startswith("run ")' 'not one.startswith(("run ", "verify "))'
m "property 0 skips the prefill row" 'off = [i for i in range(STEPS + 1)' 'off = [i for i in range(1, STEPS + 1)'
m "property 0 skips the last row" 'off = [i for i in range(STEPS + 1)' 'off = [i for i in range(STEPS)'
m "the step after a full pass is not compared" 'want = L[s:s + m + 1] if full' 'want = L[s:s + m] if full'
m "the K/V digest is not compared" 'for key in "KR":' 'for key in "R":'
m "a run passes with every width failing" 'return 0 if passed else 1' 'return 0'
m "the pieces are not checked" 'if ids_of(p["pieces"]) != ' 'if False and ids_of(p["pieces"]) != '
m "a missing file on disk is not refused" '("files on disk", {f for f in os.listdir(self.dir) if f.endswith(".f32")}, set(files))' '("files on disk", set(files), set(files))'
[ "$SURVIVED" -eq 0 ] && echo "verify_m_reader_mutants.sh: every mutant caught"
exit "$SURVIVED"
