#!/usr/bin/env bash
# Provenance: written in this repository for packet SPEC-S1 (PR-SPEC-S1), 2026-12-19, after review finding B-132-1
# (evidence/review/nightly-2026-12-19-R15.txt). Consumers: the CI step "SPEC-S1 reader: tests and mutants" in
# .github/workflows/gate.yml; output committed in evidence/review/spec-s1-reader-mutants.txt.
# Mutants planted in scripts/bench/spec_s1_read.py itself (test_spec_s1_read.sh plants faults in its input). Each is
# written over the reader, test_spec_s1_read.sh is run, and the reader is put back from git. Each must make the test fail.
# The first four are the reviewer's own (S1 to S4).
#   scripts/bench/tests/spec_s1_reader_mutants.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
R=scripts/bench/spec_s1_read.py
T=scripts/bench/tests/test_spec_s1_read.sh
[ -z "$(git status --porcelain -- "$R")" ] || { echo "refused: $R has changes" >&2; exit 2; }
OUT=$(mktemp); trap 'git checkout -- "$R"; rm -f "$OUT"' EXIT
# The reader as it is must pass first; otherwise every mutant would look caught.
bash "$T" > "$OUT" 2>&1 || { echo "refused: the test fails on the reader as it is" >&2; tail -3 "$OUT" >&2; exit 2; }
echo "ok       the reader as it is passes ($(grep -c '^ok ' "$OUT") checks)"
SURVIVED=0
m() { # name, old text (must occur once), new text
    local name=$1 old=$2 new=$3 rc=0
    python3 -I - "$R" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1:]
s = open(p).read()
if s.count(old) != 1:
    raise SystemExit("the mutant's text is not there once: %r" % old)
open(p, "w").write(s.replace(old, new))
PY
    bash "$T" > "$OUT" 2>&1 || rc=$?
    git checkout -- "$R"
    # Caught means that a check of the test said FAIL. A test that stopped for another reason says nothing.
    if [ "$rc" -eq 0 ]; then
        echo "SURVIVED $name"; SURVIVED=1
    elif grep -q '^FAIL ' "$OUT"; then
        echo "caught   $name ($(grep -c '^FAIL ' "$OUT") checks fail; first: $(grep -m1 '^FAIL ' "$OUT" | cut -d: -f1 | sed 's/^FAIL //'))"
    else
        echo "refused: the test stopped without a failed check on: $name" >&2; tail -3 "$OUT" >&2; exit 2
    fi
}
m "S1 K1: a pass of exactly M steps is no longer the kill" 'r_full >= m, void' 'r_full > m, void'
m "S2 H1: the limit is 0.80 M" '0.75 * m' '0.80 * m'
m "S3 H3: a VOID single-step timing no longer withholds it" 'v or t_void))' 'v))'
m "S4 H4: the band starts at 0.96" '0.97 <= ratio' '0.96 <= ratio'
m "H1: the limit is 0.76 M" '0.75 * m' '0.76 * m'
m "H1: exactly 0.75 M misses" 'r_full <= 0.75' 'r_full < 0.75'
m "H1: also read at 4 rows" 'if m >= 8:' 'if m >= 4:'
m "H1 to H4: one cell holding is enough" 'ok = n == len(cells) if need_all else n > 0' 'ok = n > 0'
m "K1: one cell at M is the kill" 'n == len(kill)' 'n > 0'
m "H2: the limit is 6 percent" 'back <= 0.05' 'back <= 0.06'
m "H2: exactly 5 percent misses" 'back <= 0.05' 'back < 0.05'
m "H3: the band starts at 0.94" '0.95 <= nmed' '0.94 <= nmed'
m "H3: exactly 0.95 misses" '0.95 <= nmed' '0.95 < nmed'
m "H3: the band ends at 1.06" 't <= 1.05' 't <= 1.06'
m "H3: exactly 1.05 misses" 't <= 1.05' 't < 1.05'
m "H4: the band ends at 1.04" 'ratio <= 1.03' 'ratio <= 1.04'
m "H4: exactly 1.03 misses" 'ratio <= 1.03' 'ratio < 1.03'
m "H4: exactly 0.97 misses" '0.97 <= ratio' '0.97 < ratio'
m "H4: a VOID timing without the arm no longer withholds it" 't_void or base["off"][1]' 't_void'
m "H4: a VOID timing under the arm no longer withholds it" 't_void or base["off"][1]' 'base["off"][1]'
m "VOID: the spread limit is 1.3" 'VOID_SPREAD = 1.25' 'VOID_SPREAD = 1.3'
m "VOID: the spread limit is 1.2" 'VOID_SPREAD = 1.25' 'VOID_SPREAD = 1.2'
m "VOID: a noisy single-step timing does not reach the pass lines" 'cell, void = {}, t_void' 'cell, void = {}, False'
m "VOID: a noisy pass does not reach the pass lines" 'void = void or v' 'void = void'
m "VOID: the step after a pass is not looked at" ' or nhi / nlo > VOID_SPREAD' ''
[ "$SURVIVED" -eq 0 ] && echo "spec_s1_reader_mutants.sh: every mutant caught"
exit "$SURVIVED"
