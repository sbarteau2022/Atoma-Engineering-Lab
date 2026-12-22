#!/usr/bin/env bash
# Provenance: written in this repository for stage OFF (PR-OFF-1), 2026-12-22, with off_restore_read.py, on the
# pattern of test_gdn_replay_read.sh. The records and their decision lines are made here, in a temporary directory,
# with times from a formula: they are reader test input and measure nothing. Each planted fault must be refused or
# judged by name, and each line must be judged as the formula makes it.
#   scripts/bench/tests/test_off_restore_read.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
READ=(python3 -I scripts/bench/off_restore_read.py)
BAD=0
make() { # file, label, rounds (0 = dry), R/C time ratio (percent, or "30,512:51" per prefix), spill ms, fault
    # A fault "spreadNNN:P,P" multiplies arm C's odd rounds by NNN/100 at those prefixes.
    python3 -I - "$@" <<'PY'
import os, sys
path, label, rounds, ratio_arg, spill_ms, fault = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], float(sys.argv[5]), sys.argv[6]
base, *over = ratio_arg.split(",")
ratio = {P: int(base) for P in (128, 512, 1024)}
ratio.update({int(k): int(v) for k, v in (o.split(":") for o in over)})
spread = None
if fault.startswith("spread") and ":" in fault:
    f, ps = fault.split(":")
    spread = (int(f[6:]), {int(x) for x in ps.split(",")})
dry = rounds == 0
keep = path[:-4] + ".decisions"
os.makedirs(keep)
H = lambda i: f"{i:064x}"
out = [f"PR-OFF-1 {'dry' if dry else 'run'}", f"checkpoint_label {label}", "weights_digest " + "ab" * 32,
       "commit " + "cd" * 20, "server_sha256 " + "ef" * 32, "ids_sha256 " + "12" * 32, f"rounds {rounds}",
       "max_running 2", "context 1280", "loads 4", "load_tokens 1024", "suffix 16", "new 16"]
n = 0
toks = "5,6,7,8"
for P in (128, 512, 1024):
    for r in range(rounds + 1):
        for arm in (("R", "C") if r % 2 == 0 else ("C", "R")):
            name = f"P{P}-r{r}-{arm}"
            deep = H(P)  # A's deepest checkpoint
            hit = P if arm == "R" else 0
            dec = ["manifest=" + "99" * 32, "opened pages=40 snapshots=44", f"queued request=1 prompt_len={P}",
                   "admitted request=1 hit_tokens=0", "finished request=1 generated=1"]
            for q in range(2, 6):
                dec += [f"queued request={q} prompt_len=1024", f"admitted request={q} hit_tokens=0"]
            evict = not (fault == "noevict" and (P, r) == (512, 3)) and fault != "noevictall"
            page = fault in ("pageevict", "pagelost")  # revision 3: the page eviction spills the run
            if evict:
                if page:
                    dec.append("evicted_pages need=2 candidates=9 victims=" + ",".join([deep, H(P - 64)]))
                else:
                    dec.append("evicted_snapshots " + ",".join([deep, H(P - 64)]))
                if arm == "R":
                    dec += ([] if fault == "nospill" and (P, r) == (512, 4) else [f"spilled hash={deep}"])
                    dec.append(f"spilled hash={H(P - 64)}")
                    if page and not (fault == "pagelost" and (P, r) == (512, 4)):
                        dec.append(f"page_spilled hash={deep}")
            else:
                hit = P  # nothing evicted: B hits the resident checkpoint
            for q in range(2, 6):
                dec.append(f"finished request={q} generated=1")
            dec.append(f"queued request=6 prompt_len={P + 16}")
            if arm == "R" and evict and not (fault == "norestore" and (P, r) == (1024, 2)):
                if page:
                    dec.append(f"page_restored request=6 hash={deep}")
                dec.append(f"restored request=6 hash={deep}")
            if arm == "R" and fault == "norestore" and (P, r) == (1024, 2):
                hit = 0
            if arm == "R" and fault == "tworestore" and (P, r) == (128, 4):
                dec.append(f"restored request=6 hash={H(P - 64)}")
            if arm == "R" and fault == "wronghash" and (P, r) == (128, 5):
                dec[-1] = f"restored request=6 hash={H(7)}"
            if fault == "shallow" and arm == "C" and (P, r) == (512, 6):
                hit = 64
            dec_hit = hit + (1 if fault == "hitmismatch" and (P, r, arm) == (128, 1, "R") else 0)
            dec += [f"admitted request=6 hit_tokens={dec_hit}", "finished request=6 generated=16"]
            open(os.path.join(keep, name + ".decisions.txt"), "w").write("\n".join(dec) + "\n")
            timed = not dry and r > 0
            c_ns = 300_000_000 + P * 400_000 + r * 1000
            ns = c_ns if arm == "C" else c_ns * ratio[P] // 100
            if fault == "spread" and arm == "C" and r % 2 and P != 128:
                ns *= 2
            if spread and arm == "C" and r % 2 and P in spread[1]:
                ns = ns * spread[0] // 100
            verify = "-" if arm == "C" else ("fail" if fault == "verify" and (P, r) == (512, 2) else "ok")
            t = toks
            if arm == "R" and fault == "tokens" and (P, r) == (128, 3):
                t = "5,6,7,9"
            if arm == "C" and fault == "ctokens" and (P, r) == (128, 3):
                t = "5,6,7,9"
            sp = ",".join([str(round(spill_ms * 1_000_000))] * 2) if (timed and arm == "R" and evict) else "-"
            rs = str(9_000_000) if (timed and arm == "R" and evict) else "-"
            line = (f"round {P} {r} {arm} ttft_ns {ns if timed else '-'} hit {hit} tokens {t} verify {verify} "
                    f"points_bytes {40403000 if arm == 'R' else 0} spill_ns {sp} restore_ns {rs} decisions {name}.decisions.txt")
            if fault == "dup" and (P, r, arm) == (128, 1, "R"):
                out.append(line); n += 1
            if fault == "missing" and (P, r, arm) == (1024, 7, "C"):
                continue
            out.append(line); n += 1
for P in (128, 512, 1024):
    out.append(f"noreuse {P} tokens {toks}"); n += 1
out.append(f"end {n}")
open(path, "w").write("\n".join(out) + "\n")
PY
}
want() { # name, exit status, text the output must hold, command...
    local name=$1 status=$2 text=$3 out rc=0; shift 3
    out=$("$@" 2>&1) || rc=$?
    if [ "$rc" -ne "$status" ] || ! grep -qF -- "$text" <<<"$out"; then
        echo "FAIL $name: exit $rc (want $status), want text: $text"; echo "$out" | tail -4; BAD=1
    else
        echo "ok   $name"
    fi
}
make "$W/dry8.txt" 8bit 0 100 10 none
want "dry record whole" 0 "8bit P=1024: dry; restored depth 1024" "${READ[@]}" "$W/dry8.txt"
want "dry H-OFF-0" 0 "H-OFF-0 HOLDS" "${READ[@]}" "$W/dry8.txt"
make "$W/a8.txt" 8bit 20 30 10 none; make "$W/a4.txt" 4bit 20 40 12 none
want "all lines hold" 0 "DECISION: --restore-points becomes the MLX default" "${READ[@]}" "$W/a8.txt" "$W/a4.txt"
want "H-OFF-1 holds" 0 "H-OFF-1 HOLDS" "${READ[@]}" "$W/a8.txt" "$W/a4.txt"
make "$W/slow.txt" 8bit 20 80 10 none
want "H-OFF-1 fails at 512" 0 "H-OFF-1 FAILS: 8bit P=512" "${READ[@]}" "$W/slow.txt" "$W/a4.txt"
want "slow decision" 0 "DECISION: it stays opt-in for memory-bound runs only" "${READ[@]}" "$W/slow.txt" "$W/a4.txt"
make "$W/spill.txt" 8bit 20 30 40 none
want "H-OFF-2 fails" 0 "H-OFF-2 FAILS" "${READ[@]}" "$W/spill.txt" "$W/a4.txt"
want "spill decision" 0 "DECISION: it stays opt-in and the spill moves off" "${READ[@]}" "$W/spill.txt" "$W/a4.txt"
make "$W/spread8.txt" 8bit 20 30 10 spread; make "$W/spread4.txt" 4bit 20 30 10 spread
want "too few cells timed" 0 "H-OFF-1 INCONCLUSIVE: 2 of 6" "${READ[@]}" "$W/spread8.txt" "$W/spread4.txt"
want "inconclusive decision" 0 "DECISION: INCONCLUSIVE" "${READ[@]}" "$W/spread8.txt" "$W/spread4.txt"
# Edges: each threshold is pinned from both sides, so a moved constant changes a line.
make "$W/e50.txt" 8bit 20 30,512:50,1024:50 10 none
want "t = 0.50 at 512 and 1024 holds" 0 "H-OFF-1 HOLDS" "${READ[@]}" "$W/e50.txt" "$W/a4.txt"
make "$W/e512.txt" 8bit 20 30,512:51 10 none
want "t just above 0.5 at 512 fails" 0 "H-OFF-1 FAILS: 8bit P=512 t=0.510" "${READ[@]}" "$W/e512.txt" "$W/a4.txt"
make "$W/e1024.txt" 8bit 20 30,1024:51 10 none
want "t just above 0.5 at 1024 fails" 0 "H-OFF-1 FAILS: 8bit P=1024 t=0.510" "${READ[@]}" "$W/e1024.txt" "$W/a4.txt"
make "$W/e128a.txt" 8bit 20 30,128:100 10 none
want "t = 1.00 at 128 holds" 0 "H-OFF-1 HOLDS" "${READ[@]}" "$W/e128a.txt" "$W/a4.txt"
make "$W/e128.txt" 8bit 20 30,128:101 10 none
want "t just above 1.0 at 128 fails" 0 "H-OFF-1 FAILS: 8bit P=128 t=1.010" "${READ[@]}" "$W/e128.txt" "$W/a4.txt"
make "$W/s15.txt" 8bit 20 30 15 none
want "spill median 15 ms holds" 0 "H-OFF-2 HOLDS" "${READ[@]}" "$W/s15.txt" "$W/a4.txt"
make "$W/s15b.txt" 8bit 20 30 15.001 none
want "spill median just above 15 ms fails" 0 "H-OFF-2 FAILS: 8bit P=128 spill median 15001000" "${READ[@]}" "$W/s15b.txt" "$W/a4.txt"
make "$W/q124a.txt" 8bit 20 30 10 spread124:512,1024; make "$W/q124b.txt" 4bit 20 30 10 spread124:512,1024
want "spread 1.24 keeps every cell" 0 "H-OFF-1 HOLDS" "${READ[@]}" "$W/q124a.txt" "$W/q124b.txt"
make "$W/q126a.txt" 8bit 20 30 10 spread126:512,1024; make "$W/q126b.txt" 4bit 20 30 10 spread126:1024
want "spread just above 1.25 voids, 3 timed cells are INCONCLUSIVE" 0 "H-OFF-1 INCONCLUSIVE: 3 of 6" \
    "${READ[@]}" "$W/q126a.txt" "$W/q126b.txt"
make "$W/q4.txt" 4bit 20 30 10 spread126:512,1024
want "4 timed cells are enough" 0 "H-OFF-1 HOLDS" "${READ[@]}" "$W/a8.txt" "$W/q4.txt"
make "$W/q2s.txt" 4bit 20 30 40 spread126:512,1024
want "H-OFF-2 is judged in a spread-VOID cell too" 0 "4bit P=512 spill median 40000000" "${READ[@]}" "$W/a8.txt" "$W/q2s.txt"
make "$W/nospill.txt" 8bit 20 30 10 nospill
want "a restore of an evicted hash never spilled fails H-OFF-0" 0 "not evicted in the load phase and spilled" \
    "${READ[@]}" "$W/nospill.txt"
make "$W/noevict.txt" 8bit 20 30 10 noevict
want "a round without eviction is VOID" 0 "VOID rounds: 2" "${READ[@]}" "$W/noevict.txt"
# Revision 3: page evictions count as evictions, a page restored unspilled fails, zero read rounds is no HOLDS.
make "$W/pg8.txt" 8bit 20 30 10 pageevict; make "$W/pg4.txt" 4bit 20 40 12 pageevict
want "page runs hold" 0 "H-OFF-0 HOLDS" "${READ[@]}" "$W/pg8.txt" "$W/pg4.txt"
want "page runs read every round" 0 "VOID rounds: 0; read rounds: 252" "${READ[@]}" "$W/pg8.txt" "$W/pg4.txt"
make "$W/pglost.txt" 8bit 20 30 10 pagelost
want "a page restored unspilled" 0 "B restored 1 page(s) the run never spilled" "${READ[@]}" "$W/pglost.txt" "$W/pg4.txt"
make "$W/void0.txt" 8bit 0 100 10 noevictall
want "zero read rounds is no HOLDS" 0 "H-OFF-0 INCONCLUSIVE: no round was read" "${READ[@]}" "$W/void0.txt"
make "$W/void20.txt" 8bit 20 30 10 noevictall
want "zero read rounds decides nothing" 0 "DECISION: INCONCLUSIVE" "${READ[@]}" "$W/void20.txt" "$W/a4.txt"
make "$W/norestore.txt" 8bit 20 30 10 norestore
want "spilled but not restored fails H-OFF-0" 0 "with no restore" "${READ[@]}" "$W/norestore.txt"
want "H-OFF-0 decision" 0 "DECISION: stage OFF stays off" "${READ[@]}" "$W/norestore.txt" "$W/a4.txt"
make "$W/two.txt" 8bit 20 30 10 tworestore
want "two restores fail H-OFF-0" 0 "2 restores for B" "${READ[@]}" "$W/two.txt"
make "$W/wrong.txt" 8bit 20 30 10 wronghash
want "a restore of another checkpoint fails H-OFF-0" 0 "not evicted in the load phase and spilled" "${READ[@]}" "$W/wrong.txt"
make "$W/verify.txt" 8bit 20 30 10 verify
want "a failed verify-run fails H-OFF-0" 0 "verify-run failed" "${READ[@]}" "$W/verify.txt"
make "$W/tokens.txt" 8bit 20 30 10 tokens
want "arm R tokens off the no-reuse run fail H-OFF-0" 0 "B's tokens differ from the no-reuse run" "${READ[@]}" "$W/tokens.txt"
make "$W/ctokens.txt" 8bit 20 30 10 ctokens
want "arm C tokens are a G-DAG-1 finding" 0 "G-DAG-1 FINDING: 8bit P=128 round 3 C" "${READ[@]}" "$W/ctokens.txt"
want "arm C tokens do not fail H-OFF-0" 0 "H-OFF-0 HOLDS" "${READ[@]}" "$W/ctokens.txt"
make "$W/shallow.txt" 8bit 20 30 10 shallow
want "a depth change is VOID" 0 "VOID rounds: 1" "${READ[@]}" "$W/shallow.txt"
make "$W/hitm.txt" 8bit 20 30 10 hitmismatch
want "reply and log hits differing is refused" 1 "is not the reply's" "${READ[@]}" "$W/hitm.txt"
make "$W/dup.txt" 8bit 20 30 10 dup
want "a repeated round is refused" 1 "a repeated round" "${READ[@]}" "$W/dup.txt"
make "$W/miss.txt" 8bit 20 30 10 missing
want "a missing round is refused" 1 "rounds missing" "${READ[@]}" "$W/miss.txt"
want "the same checkpoint twice is refused" 1 "read twice" "${READ[@]}" "$W/a8.txt" "$W/a8.txt"
printf 'PR-GDN-REPLAY-1 dry\nend 0\n' > "$W/gdn.txt"
want "a GDN record is refused" 1 "not a PR-OFF-1 record" "${READ[@]}" "$W/gdn.txt"
exit $BAD
