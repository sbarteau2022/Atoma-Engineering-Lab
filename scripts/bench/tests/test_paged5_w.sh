#!/usr/bin/env bash
# Tests for PR-PAGED-5's runner (ONE_MIND.md section 6): the reader scripts/bench/paged5_w.py, the swap
# rule scripts/bench/swap_gate.sh, and the refusals of scripts/bench/paged5_w.sh that come before any
# Mac tool is needed. Runs on any host with bash and python3.
# Consumer: the R15 review of the runner, before the sitting.
# Provenance: written in this repository, 2026-12-18. The sittings here are made by rule, so each right
# answer is known by arithmetic; they are not measurements and no figure here is a result. The swap
# lines marked "recorded" are copied from the M1's own env records in evidence/ (named beside them).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
BAD=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; BAD=1; }

# make <dir> <python statements>: a sitting whose every check passed and whose times are set by rule.
# In the statements, `wall(ctx, arm, r)` and `gpu(ctx, arm, r)` may be redefined, `log` (the harness
# lines) and `rows` (the CSV rows) edited, and `swap` set.
make() {
    rm -rf "${W:?}/$1"; mkdir -p "$W/$1"
    python3 -I - "$W/$1" "$2" <<'PY'
import sys
out, edit = sys.argv[1:]
CTXS = [4096, 8192, 16384, 32768]
WA = ["W16_adj", "W16_scat", "W64_adj", "W64_scat"]
ARMS = WA + ["Wread16_adj", "Wread16_scat", "Wread64_adj", "Wread64_scat", "A_adj", "A_scat", "C", "B"]
BASE = {"W16_adj": (105, 52), "W16_scat": (105, 54), "W64_adj": (100, 51), "W64_scat": (100, 55),
        "Wread16_adj": (95, 47), "Wread16_scat": (95, 49), "Wread64_adj": (90, 45), "Wread64_scat": (90, 44),
        "A_adj": (120, 70), "A_scat": (125, 75), "C": (100, 50), "B": (100, 80)}
def wall(ctx, arm, r): return BASE.get(arm, (100, 50))[0]
def gpu(ctx, arm, r): return BASE.get(arm, (100, 50))[1]
swap = None
log = ["arch=applegpu_g13g warmup=5 rounds=30"]
for ctx in CTXS:
    for a in WA:
        for f in ("wrong_slot", "table_one_page_short"):
            log.append('FAULT-REFUSED ctx=%d arm=%s fault=%s reason="paged write-first: x"' % (ctx, a, f))
    for a in ARMS:
        log.append("PARITY-OK ctx=%d arm=%s blocks=64" % (ctx, a))
        if a in WA:
            log.append("POOL-OK ctx=%d arm=%s page=1 slot=0" % (ctx, a))
            log.append("REPEAT-OK ctx=%d arm=%s" % (ctx, a))
    log.append("TIMED ctx=%d arms=12 rounds=30" % ctx)
    log += ["PARITY-AFTER-OK ctx=%d arm=%s" % (ctx, a) for a in ARMS]
    log += ["POOL-AFTER-OK ctx=%d arm=%s" % (ctx, a) for a in WA]
log.append("DONE")
rows = None
exec(edit)
if rows is None:
    rows = [(ctx, a, r) for ctx in CTXS for r in range(30) for a in ARMS]
with open(out + "/harness.log", "w") as f:
    f.write("\n".join(log) + "\n")
with open(out + "/raw_samples.csv", "w") as f:
    f.write("ctx,arm,round,wall_us,build_us,encode_us,queue_us,gpu_us,tail_us,buffers\n")
    for ctx, a, r in rows:
        f.write("%d,%s,%d,%s,1,1,1,%s,1,1\n" % (ctx, a, r, wall(ctx, a, r), gpu(ctx, a, r)))
if swap is not None:
    with open(out + "/swap.txt", "w") as f:
        f.write(swap)
PY
}
# read <dir>: runs the reader; its output in $W/got, its exit code in RC.
read_sitting() { RC=0; python3 -I -B scripts/bench/paged5_w.py "$W/$1" > "$W/got" 2>&1 || RC=$?; }
want() { # name text...: every text is in the reader's output
    local name=$1; shift
    for t in "$@"; do
        if grep -qF -- "$t" "$W/got"; then ok "$name: $t"; else bad "$name: no '$t'"; fi
    done
}
lacks() { # name text: the text is not in the reader's output
    if grep -qF -- "$2" "$W/got"; then bad "$1: has '$2'"; else ok "$1: no '$2'"; fi
}
code() { if [ "$RC" -eq "$2" ]; then ok "$1: exit $RC"; else bad "$1: exit $RC, wanted $2"; fi; }

echo "--- reader: verdicts"
make pass 'swap = "swap before used_mib=512.00 at most 1 GB (x)\nswap after used_mib=600.00 at most 1 GB (x)\n"'
read_sitting pass; code "pass" 0
want "pass" "verdict: PASS." "ctx=8192 W64_adj   1.000  [1.000, 1.000]" "ctx=32768 W64_scat  1.000  [1.000, 1.000]" \
    "harness checks: 180 of 180 present" "swap record: swap before used_mib=512.00" \
    "swap record: swap after used_mib=600.00" "W64_adj wall 0.100 gpu 0.118" "W16_scat wall 0.095 gpu 0.093" \
    "ctx=8192  adj 1.020  scat 1.100" "  A_scat            125.0     75.0    1.250     1.250 to   1.250    1.500     1.500 to   1.500"
lacks "pass" "KILL"

make kill 'wall = (lambda f: lambda c, a, r: 130 if (c, a) == (32768, "W64_scat") else f(c, a, r))(wall)'
read_sitting kill; code "kill" 0
want "kill" "verdict: KILL." "ctx=32768 W64_scat  1.300  [1.300, 1.300]" "ctx=8192 W64_adj   1.000  [1.000, 1.000]"

make edge 'wall = (lambda f: lambda c, a, r: 110 if a.startswith("W64_") else f(c, a, r))(wall)'
read_sitting edge; code "upper bound exactly 1.10 passes" 0
want "upper bound exactly 1.10 passes" "verdict: PASS." "ctx=32768 W64_adj   1.100  [1.100, 1.100]"

make over 'wall = (lambda f: lambda c, a, r: 111 if (c, a) == (8192, "W64_adj") else f(c, a, r))(wall)'
read_sitting over; code "lower bound 1.11 kills" 0
want "lower bound 1.11 kills" "verdict: KILL." "ctx=8192 W64_adj   1.110  [1.110, 1.110]"

make lowedge 'wall = (lambda f: lambda c, a, r: (110 if r % 2 else 130) if (c, a) == (8192, "W64_scat") else f(c, a, r))(wall)'
read_sitting lowedge; code "lower bound exactly 1.10 does not kill" 0
want "lower bound exactly 1.10 does not kill" "verdict: INCONCLUSIVE." "ctx=8192 W64_scat  1.200  [1.100, 1.300]"

make mixed 'wall = (lambda f: lambda c, a, r: (100 if r % 2 else 120) if (c, a) == (8192, "W64_adj") else f(c, a, r))(wall)'
read_sitting mixed; code "inconclusive" 0
want "inconclusive" "verdict: INCONCLUSIVE." "ctx=8192 W64_adj   1.100  [1.000, 1.200]"
cp "$W/got" "$W/got1"; read_sitting mixed
if cmp -s "$W/got" "$W/got1"; then ok "the bootstrap is seeded: two readings are the same"; else bad "two readings differ"; fi

# The interval is the 95 percent one: with 30 distinct ratios its ends differ from the 97.5 percent ones.
# The expected ends are recomputed here from the block's procedure (seed 20261217, 10,000 resamples of the
# 30 rounds, ratio of medians, percentile).
make spread 'wall = (lambda f: lambda c, a, r: 100 + 3 * r if (c, a) == (32768, "W64_adj") else f(c, a, r))(wall)'
read_sitting spread; code "95 percent interval" 0
ENDS=$(python3 -I - <<'PY'
import random, statistics
rng = random.Random(20261217)
w = [100 + 3 * r for r in range(30)]
out = sorted(statistics.median(w[k] for k in s) / 100 for s in ([rng.choice(range(30)) for _ in range(30)] for _ in range(10000)))
print("[%.3f, %.3f] %s" % (out[249], out[9749], "differs" if (round(out[124], 3), round(out[9874], 3)) != (round(out[249], 3), round(out[9749], 3)) else "same"))
PY
)
case "$ENDS" in *differs) ok "the 95 and 97.5 percent ends differ here: $ENDS" ;; *) bad "the case does not tell 95 from 97.5 percent: $ENDS" ;; esac
want "95 percent interval" "ctx=32768 W64_adj   1.435  ${ENDS% *}"

make others 'wall = (lambda f: lambda c, a, r: 300 if c == 4096 or c == 16384 or a.startswith("W16") or a.startswith("A_") else f(c, a, r))(wall)'
read_sitting others; code "only W64 at 8,192 and 32,768 decides" 0
want "only W64 at 8,192 and 32,768 decides" "verdict: PASS."

echo "--- reader: correctness before timing"
for kind in PARITY POOL REPEAT; do
    make "f$kind" "log.insert(-3, '$kind-FAIL ctx=32768 arm=W64_scat differs'); log.remove('DONE')"
    read_sitting "f$kind"; code "$kind-FAIL" 1
    want "$kind-FAIL" "$kind-FAIL ctx=32768 arm=W64_scat differs" "verdict: PARITY-FAIL. The sitting has no timing result."
    lacks "$kind-FAIL" "deciding cells"
done
make fparity_done "log.insert(5, 'PARITY-FAIL ctx=4096 arm=C differs')"
read_sitting fparity_done; code "PARITY-FAIL even with every other line present" 1
want "PARITY-FAIL even with every other line present" "verdict: PARITY-FAIL."
make unrefused "log.insert(1, 'FAULT-NOT-REFUSED ctx=4096 arm=W64_adj fault=wrong_slot was accepted')"
read_sitting unrefused; code "a planted fault accepted" 1
want "a planted fault accepted" "FAULT-NOT-REFUSED ctx=4096 arm=W64_adj" "verdict: NO RESULT."
make nofault "log = [l for l in log if not l.startswith('FAULT-REFUSED ctx=8192 arm=W16_scat fault=table_one_page_short')]"
read_sitting nofault; code "a fault check missing" 1
want "a fault check missing" "refused: the log lacks 1 of the harness's checks" "table_one_page_short"
make nopool "log.remove('POOL-OK ctx=16384 arm=W64_adj page=1 slot=0')"
read_sitting nopool; code "a pool check missing" 1
want "a pool check missing" "refused: the log lacks 1 of the harness's checks"
make noparity "log.remove('PARITY-OK ctx=4096 arm=A_scat blocks=64')"
read_sitting noparity; code "a parity line missing" 1
want "a parity line missing" "refused: the log lacks 1"
make noafter "log.remove('PARITY-AFTER-OK ctx=32768 arm=W64_scat')"
read_sitting noafter; code "a parity check after the rounds missing" 1
want "a parity check after the rounds missing" "refused: the log lacks 1" "PARITY-AFTER-OK"
make nopoolafter "log.remove('POOL-AFTER-OK ctx=8192 arm=W16_adj')"
read_sitting nopoolafter; code "a pool check after the rounds missing" 1
want "a pool check after the rounds missing" "refused: the log lacks 1" "POOL-AFTER-OK"
make notimed "log.remove('TIMED ctx=4096 arms=12 rounds=30')"
read_sitting notimed; code "a context not timed" 1
want "a context not timed" "refused: the log lacks 1" "TIMED"
make afterfail "log.insert(-2, 'PARITY-FAIL ctx=32768 arm=W64_adj after the timed rounds: differs from B (bf16 bytes)'); log.remove('DONE')"
read_sitting afterfail; code "parity lost after the rounds" 1
want "parity lost after the rounds" "verdict: PARITY-FAIL."
make nodone "log.remove('DONE')"
read_sitting nodone; code "harness did not finish" 1
want "harness did not finish" "INCOMPLETE: the harness did not finish" "verdict: NO RESULT."
make error "log.append('HARNESS-ERROR paged5_w: no GPU interval was recorded')"
read_sitting error; code "harness error" 1
want "harness error" "HARNESS-ERROR paged5_w: no GPU interval was recorded" "INCOMPLETE"
mkdir -p "$W/empty"; read_sitting empty; code "no harness.log" 1
want "no harness.log" "has no harness.log"

echo "--- reader: the samples"
make noround "rows = [(c, a, r) for c in CTXS for r in range(30) for a in ARMS if (c, a, r) != (8192, 'B', 17)]"
read_sitting noround; code "a round missing" 1
want "a round missing" "refused: ctx=8192 arm=B does not have rounds 0..29"
make twice "rows = [(c, a, r) for c in CTXS for r in range(30) for a in ARMS] + [(4096, 'C', 3)]"
read_sitting twice; code "a round twice" 1
want "a round twice" "refused: ctx=4096 arm=C round 3 appears twice"
make extra "rows = [(c, a, r) for c in CTXS for r in range(30) for a in ARMS] + [(4096, 'R2_adj', 0)]"
read_sitting extra; code "an arm the block does not have" 1
want "an arm the block does not have" "refused: a row for ctx=4096 arm=R2_adj"
make noctx "rows = [(c, a, r) for c in CTXS for r in range(30) for a in ARMS if c != 16384]"
read_sitting noctx; code "a context missing" 1
want "a context missing" "refused: ctx=16384 arm=W16_adj does not have rounds 0..29"

echo "--- swap rule"
swap() { # name exit used text
    local rc=0 got
    got=$(printf '%b' "$4" | scripts/bench/swap_gate.sh) || rc=$?
    if [ "$rc" -eq "$2" ] && [ "$got" = "$3" ]; then ok "swap $1: exit $rc '$got'"; else bad "swap $1: exit $rc '$got', wanted $2 '$3'"; fi
}
# Recorded: evidence/metal4/m1/state-after.txt and evidence/m1/paged-page-sweep/sitting/env.txt.
swap "recorded 1159.44M" 1 "used_mib=1159.44" "vm.swapusage: total = 2048.00M  used = 1159.44M  free = 888.56M  (encrypted)\n"
swap "recorded 3089.62M" 1 "used_mib=3089.62" "vm.swapusage: total = 4096.00M  used = 3089.62M  free = 1006.38M  (encrypted)\n"
swap "1024.00M is not above" 0 "used_mib=1024.00" "vm.swapusage: total = 2048.00M  used = 1024.00M  free = 1024.00M  (encrypted)\n"
swap "1024.01M is above" 1 "used_mib=1024.01" "vm.swapusage: total = 2048.00M  used = 1024.01M  free = 1023.99M  (encrypted)\n"
swap "none in use" 0 "used_mib=0.00" "vm.swapusage: total = 0.00M  used = 0.00M  free = 0.00M  (encrypted)\n"
swap "sysctl -n form" 0 "used_mib=512.25" "total = 2048.00M  used = 512.25M  free = 1535.75M  (encrypted)\n"
swap "G suffix above" 1 "used_mib=1536.00" "vm.swapusage: total = 4.00G  used = 1.50G  free = 2.50G\n"
swap "G suffix under" 0 "used_mib=512.00" "vm.swapusage: total = 4.00G  used = 0.50G  free = 3.50G\n"
swap "empty" 2 "" ""
swap "no used field" 2 "" "vm.swapusage: total = 2048.00M\n"
swap "not a number" 2 "" "vm.swapusage: total = 2048.00M  used = lotsM  free = 1.00M\n"
swap "unknown unit" 2 "" "vm.swapusage: total = 2048.00M  used = 12.5K  free = 1.00M\n"
swap "two readings" 2 "" "used = 1.00M\nused = 2.00M\n"
swap "error text" 2 "" "sysctl: unknown oid 'vm.swapusage'\n"

echo "--- runner refusals before any Mac tool"
run() { RC=0; scripts/bench/paged5_w.sh "$@" > "$W/got" 2>&1 || RC=$?; }
run; code "no mode" 2; want "no mode" "usage: scripts/bench/paged5_w.sh"
run --fast "$W/x"; code "unknown option" 2; want "unknown option" "refused: unknown option --fast"
run --gates-only "$W/x"; code "two modes" 2; want "two modes" "refused: one mode only"
run "$W/x" "$W/y"; code "two directories" 2; want "two directories" "refused: one mode only"
for f in raw_samples.csv harness.log summary.txt; do
    mkdir -p "$W/held_$f"; : > "$W/held_$f/$f"
    run "$W/held_$f"; code "a sitting is not repeated ($f)" 2; want "a sitting is not repeated ($f)" "already holds a sitting ($f)"
    run --owner-allows-swap "$W/held_$f"; code "the owner's flag does not repeat a sitting ($f)" 2
done
if [ "$(uname -s)" != Darwin ]; then
    run "$W/fresh"; code "swap unreadable off the Mac" 1; want "swap unreadable off the Mac" "refused: sysctl vm.swapusage failed"
    if [ -e "$W/fresh" ]; then bad "the refused sitting made its directory"; else ok "the refused sitting made nothing"; fi
    run --owner-allows-swap "$W/fresh"; code "the owner's flag does not excuse an unreadable swap" 1
    want "the owner's flag does not excuse an unreadable swap" "refused: sysctl vm.swapusage failed"
    run --gates-only; code "gates-only off the Mac" 1; want "gates-only off the Mac" "refused: missing"
else
    echo "skip: the unreadable-swap cases run off the Mac only"
fi

echo
if [ "$BAD" -eq 0 ]; then echo "all passed"; else echo "FAILED"; fi
exit "$BAD"
