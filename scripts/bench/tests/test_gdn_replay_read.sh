#!/usr/bin/env bash
# Provenance: written in this repository for packet GDN-REPLAY (PR-GDN-REPLAY-1), 2026-12-21, with
# gdn_replay_read.py, on the pattern of test_spec_s1_read.sh. The records are made here, in a temporary directory,
# with times and peaks from a formula: they are reader test input and measure nothing. Each planted fault must be
# refused by name, and each line must be judged as the formula makes it.
#   scripts/bench/tests/test_gdn_replay_read.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
READ=(python3 -I scripts/bench/gdn_replay_read.py)
BAD=0
make() { # file, label, rounds (0 = dry), replay time ratio (percent), replay saving (percent of M-1 states), fault
    python3 -I - "$@" <<'PY'
import sys
path, label, rounds, ratio, save, fault = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
dry = rounds == 0
t = (lambda v: "-") if dry else str
S = 18 * 1048576
out = [f"PR-GDN-REPLAY-1 {'dry' if dry else 'run'}", f"checkpoint_label {label}", "weights_digest " + "ab" * 32,
       "commit " + "cd" * 20, "ids_sha256 " + "ef" * 32, "vocab 248320", "arch test", "attn_read paged-decode",
       "overlap on", "ignored_prefixes vision_tower.", "page_tokens 64", f"rounds {rounds}", "kernel_answer verify 11"]
if fault != "nohead":
    out.append("gdn_verify both")
n = 0
for r in range(rounds + 1):
    for p in (128, 512, 1024):
        for m in (2, 4, 8, 16):
            mid = (m - 1) // 2
            for a in ["full", "0"] + ([str(mid)] if mid else []):
                keep_ns = 40_000_000 * m + p * 1000 + r * 13
                if fault == "void" and (p, m, a) != (128, 2, "full") and r % 2:
                    keep_ns *= 2
                base = 500_000_000 + p * 4096
                for mode in ("keep", "replay"):
                    if fault == "missing" and (p, m, a, mode, r) == (512, 8, "0", "replay", 0):
                        continue
                    ns = keep_ns if mode == "keep" else keep_ns * ratio // 100
                    peak = base + m * S if mode == "keep" else base + m * S - (m - 1) * S * save // 100 - (1 if m == 2 else 0)
                    snap = "0123456789abcdef" * 4
                    if fault == "differ" and (p, m, a, mode, r) == (1024, 16, "full", "replay", 0):
                        snap = "fedcba9876543210" * 4
                    out.append(f"pass {p} {r} {m} {a} {mode} {t(ns)} next {t(30_000_000)} peak {t(peak)} snap {snap}")
                    n += 1
                    if fault == "repeat" and n == 5:
                        out.append(out[-1]); n += 1
# verify_time.rs writes the off engine's answer after the passes (line 471), as the M1 record did
if fault != "nooff":
    out.append(f"kernel_answer off {'12' if fault == 'kernel' else '11'}")
out += [f"end {n + (1 if fault == 'endcount' else 0)}"]
open(path, "w").write("\n".join(out) + "\n")
PY
}
want() { # name, exit status, text the output must hold, command...
    local name=$1 status=$2 text=$3 out rc=0; shift 3
    out=$("$@" 2>&1) || rc=$?
    if [ "$rc" -ne "$status" ] || ! grep -qF -- "$text" <<<"$out"; then
        echo "FAIL $name: exit $rc (want $status), want text: $text"; echo "$out" | tail -3; BAD=1
    else
        echo "ok   $name"
    fi
}
make "$W/dry.txt" 8bit 0 100 100 none
want "dry record whole" 0 "dry record whole" "${READ[@]}" "$W/dry.txt"
make "$W/a8.txt" 8bit 20 103 90 none; make "$W/a4.txt" 4bit 20 102 80 none
want "all lines hold" 0 "DECISION: replay becomes the MLX default" "${READ[@]}" "$W/a8.txt" "$W/a4.txt"
want "H-GR-0 line" 0 "H-GR-0 HOLDS" "${READ[@]}" "$W/a8.txt"
make "$W/slow.txt" 8bit 20 120 90 none
want "upper bound missed" 0 "H-GR-1 upper bound (M <= 8) MISSED" "${READ[@]}" "$W/slow.txt"
want "slow decision" 0 "DECISION: keep stays the default" "${READ[@]}" "$W/slow.txt"
make "$W/fast.txt" 8bit 20 90 90 none
want "lower bound missed" 0 "H-GR-1 LOWER BOUND MISSED" "${READ[@]}" "$W/fast.txt"
make "$W/nosave.txt" 8bit 20 101 20 none
want "saving missed" 0 "H-GR-2 MISSED" "${READ[@]}" "$W/nosave.txt"
make "$W/differ.txt" 8bit 20 101 90 differ
want "different commits refused" 1 "H-GR-0 fails" "${READ[@]}" "$W/differ.txt"
make "$W/missing.txt" 8bit 20 101 90 missing
want "missing mode refused" 1 "lacks a mode" "${READ[@]}" "$W/missing.txt"
make "$W/repeat.txt" 8bit 20 101 90 repeat
want "repeated pass refused" 1 "a repeated pass" "${READ[@]}" "$W/repeat.txt"
make "$W/end.txt" 8bit 20 101 90 endcount
want "end count refused" 1 "the end line counts" "${READ[@]}" "$W/end.txt"
make "$W/kernel.txt" 8bit 20 101 90 kernel
want "different kernel answers refused" 1 "different kernels" "${READ[@]}" "$W/kernel.txt"
make "$W/nooff.txt" 8bit 20 101 90 nooff
want "missing off answer refused" 1 "kernel_answer off" "${READ[@]}" "$W/nooff.txt"
make "$W/nohead.txt" 8bit 20 101 90 nohead
want "head without gdn_verify refused" 1 "gdn_verify both" "${READ[@]}" "$W/nohead.txt"
make "$W/short.txt" 8bit 3 101 90 none
want "rounds other than 20 refused" 1 "does not fit a run record" "${READ[@]}" "$W/short.txt"
make "$W/void.txt" 8bit 20 101 90 void
want "too few timed cells" 0 "DECISION: INCONCLUSIVE" "${READ[@]}" "$W/void.txt"
want "fast decision" 0 "until the byte model" "${READ[@]}" "$W/fast.txt"
want "saving decision" 0 "the saving model is wrong" "${READ[@]}" "$W/nosave.txt"
want "same checkpoint twice refused" 1 "read twice" "${READ[@]}" "$W/a8.txt" "$W/a8.txt"
sed 's/^PR-GDN-REPLAY-1 run/PR-SPEC-S1 run/' "$W/a8.txt" > "$W/spec.txt"
want "a PR-SPEC-S1 record refused" 1 "not a PR-GDN-REPLAY-1 record" "${READ[@]}" "$W/spec.txt"
exit $BAD
