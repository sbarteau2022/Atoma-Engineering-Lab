#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18 (packet K-E4-FIX), on the pattern of
# scripts/bench/tests/verify_m_reader_mutants.sh, for findings F9 and F10 of evidence/review/ke4-rows-sweep-R15.txt.
# Consumer: the review of PR 121.
# Mutants planted in scripts/bench/qmv_rows_sweep.py and .sh themselves. Each is written over its file,
# scripts/bench/tests/test_qmv_rows_sweep.sh is run, and the file is put back from git. Each must make a check of the
# test fail. R1, R3, R4, R5, R9 and R12 are the first R15's surviving reader mutants, S2, S3, S5 and S7 its surviving
# script mutants (in its words); the others are mutants of what packet K-E4-FIX added, and, after the second R15
# (evidence/review/ke4-rows-sweep-2-R15.txt on submit/ke4-rows-sweep-2-review), its surviving test gaps (N8: the fault
# boundary, a fault at t(32) alone, the KILL-VERIFY-ONLY limit, the freeze line) and the revision 3 changes (N2, N3, N5,
# N7).
#   scripts/bench/tests/qmv_rows_sweep_mutants.sh [mutant name ...]   (default: all)
# Exit 0 every mutant run was caught, 1 one survived, 2 refused. The test takes about three minutes a run.
# shellcheck disable=SC2016  # the mutants' texts are code, written as they stand in the files
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
R=scripts/bench/qmv_rows_sweep.py S=scripts/bench/qmv_rows_sweep.sh
TEST=scripts/bench/tests/test_qmv_rows_sweep.sh
[ -z "$(git status --porcelain -- "$R" "$S" "$TEST")" ] || { echo "refused: $R, $S or $TEST has changes" >&2; exit 2; }
OUT=$(mktemp); trap 'git checkout -- "$R" "$S"; rm -f "$OUT"' EXIT
ONLY=("$@")
# The files as they are must pass first; otherwise every mutant would look caught.
bash "$TEST" > "$OUT" 2>&1 || { echo "refused: the test fails on the files as they are" >&2; tail -3 "$OUT" >&2; exit 2; }
echo "ok       the files as they are pass"
SURVIVED=0
m() { # name, file, old text (must occur once), new text
    local name=$1 file=$2 old=$3 new=$4 rc=0
    if [ "${#ONLY[@]}" -gt 0 ] && [[ " ${ONLY[*]} " != *" $name "* ]]; then return; fi
    python3 -I - "$file" "$old" "$new" <<'PY'
import sys
p, old, new = sys.argv[1:]
s = open(p).read()
if s.count(old) != 1:
    raise SystemExit("the mutant's text is not there once: %r" % old)
open(p, "w").write(s.replace(old, new))
PY
    bash "$TEST" > "$OUT" 2>&1 || rc=$?
    git checkout -- "$file"
    # Caught means that a check of the test said FAIL. A test that stopped for another reason says nothing.
    if [ "$rc" -eq 0 ]; then
        echo "SURVIVED $name"; SURVIVED=1
    elif grep -q '^FAIL ' "$OUT"; then
        echo "caught   $name"; grep '^FAIL ' "$OUT" | head -3 | sed 's/^/             /'
    else
        echo "refused: the test stopped without a failed check on: $name" >&2; tail -3 "$OUT" >&2; exit 2
    fi
}
# ---- the reader: the statistic (F9) ----
m R1 "$R" 'ratios[int(0.975 * RESAMPLES) - 1]' 'ratios[int(0.975 * RESAMPLES)]'
m R3 "$R" 'return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2' 'return sum(s) / n'
m R4 "$R" 'SEED = 20261218' 'SEED = 1'
m R5 "$R" 'RESAMPLES = 10000' 'RESAMPLES = 1000'
m R9 "$R" 'return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2' 'return s[n // 2]'
m R12 "$R" 'ratios[int(0.025 * RESAMPLES)]' 'ratios[int(0.05 * RESAMPLES)]'
m unpaired "$R" 'zip(num_medians, den_medians)' 'zip(num_medians, den_medians[::-1])'
# ---- the reader: the verdict (F2, F4, F5) ----
m pass-t8-limit "$R" 'PASS_T8 = 1.5' 'PASS_T8 = 1.625'
m pass-t32-8bit "$R" 'PASS_T32 = {4: 4.0, 8: 2.5}' 'PASS_T32 = {4: 4.0, 8: 4.0}'
m kill-at-or-above "$R" 'any(lo > KILL_K9 for lo in kill_lo)' 'any(lo >= KILL_K9 for lo in kill_lo)'
m kill-verify-limit "$R" 'KILL_K9, KILL_VERIFY = 4.0, 6.4' 'KILL_K9, KILL_VERIFY = 4.0, 6.375'
m kill-lower-bound "$R" 'lo = cells[key][1]' 'lo = cells[key][2]'
m pass-upper-bound "$R" 'if key not in faults and cells[key][2] > limit:' 'if key not in faults and cells[key][1] > limit:'
m kill-any-shape "$R" 'ff = [s for s in layer[KILL_BITS] if "feed-forward" in kind(KILL_BITS, s)]' 'ff = list(layer[KILL_BITS])'
m warm-judged "$R" 'key = (b, "cold", s, "RU", m)' 'key = (b, "warm", s, "RU", m)'
m head-judged "$R" 'layer = {b: [s for s in shapes[b] if not shapes[b][s][1]] for b in WIDTHS}' 'layer = {b: list(shapes[b]) for b in WIDTHS}'
m fault-ignored "$R" 'faults = sorted(k for k, v in cells.items() if v[2] < 1)' 'faults = []'
m fault-kill-voids "$R" 'print("Kill: %d-bit %s RU t(%d)/t(1) is a fault and is not read" % (KILL_BITS, s, KILL_M))
            continue' 'kill_lo.clear()
            break'
m frozen-ignored "$R" '    if entry is None:
        print()
        print("VERDICT: none (PR-LIN-3 is not frozen)")
        return 0' '    if False:
        return 0'
m void-ignored "$R" 'if void or ru or r or other:' 'if ru or r or other:'
m ru-over-r "$R" 'elif ru and not r:' 'elif ru:'
m gate-test-unread "$R" 'other.append("gate 1 (test_qmv_rows): FAIL %s" % name)' 'pass'
# ---- the reader: the second R15 (N2, N3, N5, N7, N8) ----
m fault-at-or-below-1 "$R" 'faults = sorted(k for k, v in cells.items() if v[2] < 1)' 'faults = sorted(k for k, v in cells.items() if v[2] <= 1)'
m fault-judged-only "$R" 'for m in ROWS[1:]:
                if (b, "cold", s, "RU", m) in faults:' 'for m in (8, 32):
                if (b, "cold", s, "RU", m) in faults:'
m fault-t8-only "$R" 'for m in ROWS[1:]:
                if (b, "cold", s, "RU", m) in faults:' 'for m in (8,):
                if (b, "cold", s, "RU", m) in faults:'
m verify-at-or-above "$R" 'any(lo > KILL_VERIFY for lo in kill_lo)' 'any(lo >= KILL_VERIFY for lo in kill_lo)'
m verify-limit-6.45 "$R" 'KILL_K9, KILL_VERIFY = 4.0, 6.4' 'KILL_K9, KILL_VERIFY = 4.0, 6.45'
m freeze-prefix-id "$R" 'if parts[0] != PREREG:' 'if not parts[0].startswith(PREREG):'
m freeze-dup-accepted "$R" 'if len(found) > 1:' 'if False:'
m freeze-commit-unchecked "$R" 'and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", parts[2]) is not None' 'and True'
m freeze-missing-unfrozen "$R" 'raise Refused("refused: no %s at %s" % (FREEZE_FILE, root))' 'return None'
m provenance-skipped "$R" '        provenance(entry, out)' '        pass'
m provenance-hash-unchecked "$R" 'if hashlib.sha256(blob).hexdigest() != hashes[f]:' 'if False:'
m provenance-ancestry-unchecked "$R" '    if rc == 1:
        raise Refused' '    if False:
        raise Refused'
m provenance-after-ignored "$R" 'if env["BEFORE"] != env["AFTER"]:' 'if False:'
m frozen-files-no-test "$R" '                "native/rt/tests/test_qmv_rows.cpp")' '                )'
m timed-parity-unread "$R" 'ru, r = ru + timed_ru, r + timed_r' 'pass'
m ru-over-q1-inverted "$R" 'interval(ones[bits, regime, shape, "RU"], ones[bits, regime, shape, "Q1"])' 'interval(ones[bits, regime, shape, "Q1"], ones[bits, regime, shape, "RU"])'
# ---- the runner (F2, F6, F7, F10) ----
m S2 "$S" '{ state BEFORE; echo "$SWAP"; } > "$OUT/env.txt"' 'state BEFORE > "$OUT/env.txt"'
m S3 "$S" 'no later run was started; see harness.log"
        finish' 'no later run was started; see harness.log"'
m S5 "$S" 'RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?' 'RC=0'
m S7 "$S" 'SWAP=$(swap_rule)' 'SWAP="swap rule skipped"'
m void-gates-time "$S" 'echo "no timed call: a gate failed (PR-LIN-3, Correctness first)" >&2
    finish' 'echo "no timed call: a gate failed (PR-LIN-3, Correctness first)" >&2'
m gates-stop-early "$S" '[ "$rc" -eq 0 ] || echo "gate 1, test_qmv_rows, failed (exit $rc): see gate_test_qmv_rows.log"' \
    '[ "$rc" -eq 0 ] || { echo "gate 1, test_qmv_rows, failed (exit $rc): see gate_test_qmv_rows.log"; return 0; }'
m stderr-dropped "$S" '2>&1 | tee -a "$OUT/harness.log"' '| tee -a "$OUT/harness.log"'
m header-unrecorded "$S" "printf '%s\\n' \"\$HEADERS\" | sed 's/^/harness: /' >> \"\$OUT/env.txt\"" 'true'
m mlx-root-not-passed "$S" 'OM_MLX_ROOT="$MLX" native/rt/tests/run_tests.sh' 'native/rt/tests/run_tests.sh'
m sources-no-test "$S" 'native/rt/rt_qmv_rows_check.h native/rt/tests/test_qmv_rows.cpp)' 'native/rt/rt_qmv_rows_check.h)'
m timed-parity-unnamed "$S" 'WHY=" on a parity failure in the timed run (PARITY-FAIL in harness.log)"' 'WHY=""'
m gates-only-exit-0 "$S" "[ -z \"\$FAILED\" ] || { printf '%s\\n' \"\$FAILED\" >&2; exit 1; }" "[ -z \"\$FAILED\" ] || printf '%s\\n' \"\$FAILED\" >&2"
[ "$SURVIVED" -eq 0 ] && echo "qmv_rows_sweep_mutants.sh: every mutant run was caught"
exit "$SURVIVED"
