#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18, with scripts/bench/qmv_rows_sweep.{sh,mm,py} (K-E4 rows sweep,
# ONE_MIND.md 3.4.5.1, K-LIN-3 item 8). No source.
# The portable half of the sweep, on any machine: the reader on sittings written here in the harness's CSV format,
# its facts mode on the recorded `om-server intel` reports of R-008's checkpoints, and the script's refusals and dry
# run (usage, checkpoints, MLX, an out dir that holds a sitting, PR-PAGED-5's swap rule). `sysctl` is replaced by a
# script on PATH that prints the line the test sets. The harness itself (.mm) runs only on the M1.
# Usage: scripts/bench/tests/test_qmv_rows_sweep.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
ROOT=$(pwd)
READER="$ROOT/scripts/bench/qmv_rows_sweep.py"
SWEEP="$ROOT/scripts/bench/qmv_rows_sweep.sh"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
pass=0 fail=0

# name, wanted exit, command..., then the texts the output must hold after `--`
want() {
    local name=$1 exit=$2 rc=0; shift 2
    local cmd=()
    while [ "$1" != -- ]; do cmd+=("$1"); shift; done
    shift
    "${cmd[@]}" > "$W/got" 2>&1 || rc=$?
    if [ "$rc" -ne "$exit" ]; then
        echo "FAIL $name: exit $rc, not $exit"; sed 's/^/     /' "$W/got" | head -40; fail=$((fail + 1)); return
    fi
    local t
    for t in "$@"; do
        if ! grep -qF -- "$t" "$W/got"; then
            echo "FAIL $name: no '$t'"; sed 's/^/     /' "$W/got" | head -40; fail=$((fail + 1)); return
        fi
    done
    pass=$((pass + 1)); echo "ok   $name"
}

# ---- the reader ------------------------------------------------------------------------------------------------
# A sitting in the harness's format. Shape 16x1024: every arm's time is t1 x ratio(M) x a factor of the round, the
# same factor for every M, so each paired ratio is exact and its interval has no width. The head shape gets noise that
# differs by M, so its intervals have width. Arguments: out dir, then edits (see the end of the program).
sitting() {
    python3 -I -B - "$@" <<'PY'
import csv, os, sys
out, edits = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
CAP = {"Q1": 32, "R": 8, "RU": 32, "X": 32}
RATIO = {"Q1": lambda m: m, "R": lambda m: 1 + (m - 1) * 0.75, "RU": lambda m: m ** 0.5, "X": lambda m: 1 + m / 8}
BASE = {"Q1": 10.0, "R": 11.0, "RU": 12.0, "X": 13.0}
SHAPES = [("16x1024", 16, 1024, "language_model.model.layers.0.linear_attn.in_proj_a"),
          ("248320x1024", 248320, 1024, "language_model.model.embed_tokens")]
for bits in (8, 4):
    if f"drop-{bits}" in edits:
        continue
    with open(os.path.join(out, f"parity_{bits}bit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "shape", "out", "cols", "name", "arm", "M", "rows_differing", "outputs_differing"])
        for shape, o, c, name in SHAPES:
            for m in (1, 2, 4, 8, 16, 32):
                for arm in ("R", "RU", "X"):
                    if m > CAP[arm] and not (arm == "R" and m == 16 and "r16-parity" in edits):
                        continue
                    rd, od = 0, 0
                    if arm == "X" and m == 16 and shape == "16x1024" and "x-differs" in edits:
                        rd, od = 3, 40
                    if arm == "RU" and m == 32 and bits == 4 and shape == "16x1024" and "ru-fails" in edits:
                        rd, od = 1, 2
                    w.writerow([bits, shape, o, c, name, arm, m, rd, od])
    if "no-raw" in edits:
        continue
    with open(os.path.join(out, f"raw_samples_{bits}bit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "shape", "out", "cols", "name", "arm", "M", "round", "gpu_us", "wall_us", "buffers"])
        for shape, o, c, name in SHAPES:
            for arm in ("Q1", "R", "RU", "X"):
                for m in (1, 2, 4, 8, 16, 32):
                    if m > CAP[arm] and not (arm == "R" and m == 16 and "r16-raw" in edits):
                        continue
                    for r in range(30):
                        if r == 29 and arm == "RU" and m == 8 and "drop-round" in edits:
                            continue
                        if shape == "16x1024":
                            g = BASE[arm] * RATIO[arm](m) * (1 + 0.05 * ((r * 7) % 11))
                        else:
                            g = 100 * BASE[arm] * RATIO[arm](m) * (1 + 0.03 * ((r * 13 + m * 5) % 7))
                        if r == 3 and arm == "X" and m == 2 and "zero-gpu" in edits:
                            g = 0
                        w.writerow([bits, shape, o, c, name, arm, m, r, repr(g), repr(g * 1.5), 1])
                        if r == 5 and arm == "Q1" and m == 4 and "twice" in edits:
                            w.writerow([bits, shape, o, c, name, arm, m, r, repr(g), repr(g * 1.5), 1])
PY
}

sitting "$W/ok"
want "a whole sitting is read" 0 python3 -I -B "$READER" read "$W/ok" -- \
    "8-bit R   8 of 8 cells equal" "4-bit RU  12 of 12 cells equal" \
    "8-bit 16x1024 (read through language_model.model.layers.0.linear_attn.in_proj_a)" \
    "4-bit 248320x1024 (read through language_model.model.embed_tokens)" \
    "32.000 [32.000, 32.000]" "2.000 [2.000, 2.000]" "5.657 [5.657, 5.657]" "above the cap" \
    "16x1024      M=1 equal; M=2 equal; M=4 equal; M=8 equal; M=16 equal; M=32 equal" "VERDICT: none."
# The paired rows of shape 16x1024: Q1 t(M)/t(1) = M, R = 1 + 0.75 (M - 1), RU = sqrt(M), X = 1 + M/8 over 1.125.
python3 -I -B - "$W/got" <<'PY' > "$W/check" 2>&1 && { pass=$((pass + 1)); echo "ok   every ratio is the one the sitting was written with; intervals hold the point"; } || { fail=$((fail + 1)); echo "FAIL ratios or intervals"; cat "$W/check"; }
import re, sys
text = open(sys.argv[1]).read()
want = {"Q1": lambda m: m, "R": lambda m: 1 + (m - 1) * 0.75, "RU": lambda m: m ** 0.5, "X": lambda m: (1 + m / 8) / 1.125}
blocks = re.split(r"\n(?=\d-bit \d+x1024 \(read through)", text)
seen = wide = 0
for b in blocks[1:]:
    head = b.split("\n", 1)[0]
    for line in b.split("\n")[2:6]:
        arm = line.split()[0]
        cells = re.findall(r"([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
        ms = [m for m in (2, 4, 8, 16, 32) if not (arm == "R" and m > 8)]
        assert len(cells) == len(ms), (head, line)
        for m, (p, lo, hi) in zip(ms, cells):
            p, lo, hi = float(p), float(lo), float(hi)
            assert lo <= p + 1e-9 and p <= hi + 1e-9, (head, arm, m, p, lo, hi)
            if head.split()[1] == "16x1024":
                assert abs(p - want[arm](m)) < 5e-4 and lo == p == hi, (head, arm, m, p, lo, hi)
            else:
                wide += hi > lo
            seen += 1
assert seen == 2 * 2 * (5 + 3 + 5 + 5), seen
assert wide > 0
print("cells", seen, "with width", wide)
PY
python3 -I -B "$READER" read "$W/ok" > "$W/again" 2>&1
cmp -s "$W/got" "$W/again" && { pass=$((pass + 1)); echo "ok   the reader gives the same output twice (seed fixed)"; } || { fail=$((fail + 1)); echo "FAIL the reader's output changed between runs"; }

sitting "$W/xd" x-differs
want "X differing from Q1 is recorded, not judged" 0 python3 -I -B "$READER" read "$W/xd" -- \
    "M=16 3 rows, 40 outputs differ" "VERDICT: none."
sitting "$W/ru" ru-fails no-raw
want "one RU row unequal is PARITY-FAIL, and no timing is read" 1 python3 -I -B "$READER" read "$W/ru" -- \
    "4-bit RU  11 of 12 cells equal" "PARITY-FAIL 4-bit 16x1024 RU M=32: 1 rows, 2 outputs differ from Q1" \
    "PARITY-FAIL: no timing result"
grep -q "VERDICT\|t(1) us" "$W/got" && { fail=$((fail + 1)); echo "FAIL timing printed after PARITY-FAIL"; } || { pass=$((pass + 1)); echo "ok   nothing of timing after PARITY-FAIL"; }
sitting "$W/dr" drop-round
want "a missing round is refused" 2 python3 -I -B "$READER" read "$W/dr" -- "RU M=8 does not have rounds 0..29"
sitting "$W/tw" twice
want "a round written twice is refused" 2 python3 -I -B "$READER" read "$W/tw" -- "round 5 twice"
sitting "$W/zg" zero-gpu
want "a round without GPU time is refused" 2 python3 -I -B "$READER" read "$W/zg" -- "round 3 has no GPU time"
sitting "$W/r16" r16-raw
want "R timed above its cap is refused" 2 python3 -I -B "$READER" read "$W/r16" -- "holds a cell the sweep does not time"
sitting "$W/r16p" r16-parity
want "R checked above its cap is refused" 2 python3 -I -B "$READER" read "$W/r16p" -- "R M=16 is beyond the arm's cap"
sitting "$W/d4" drop-4
want "a sitting without the 4-bit checkpoint is refused" 2 python3 -I -B "$READER" read "$W/d4" -- "no $W/d4/parity_4bit.csv"
sitting "$W/nr" no-raw
want "parity without timing files is refused" 2 python3 -I -B "$READER" read "$W/nr" -- "no $W/nr/raw_samples_8bit.csv"
want "the reader's usage" 2 python3 -I -B "$READER" -- "usage: qmv_rows_sweep.py"

# ---- the facts mode, on the recorded reports of R-008's checkpoints --------------------------------------------
F4=evidence/weights/m1/4bit-stdout-facts-20261213.txt F8=evidence/weights/m1/8bit-stdout-facts-20261213.txt
facts() { python3 -I -B "$READER" facts < "$1"; }
want "facts of the 4-bit checkpoint" 0 facts "$F4" -- \
    "--prefix language_model. --hidden 1024 --vocab 248320 --tied true --bits 4 --group 64"
want "facts of the 8-bit checkpoint" 0 facts "$F8" -- \
    "--prefix language_model. --hidden 1024 --vocab 248320 --tied true --bits 8 --group 64"
edited() { sed -E "$2" "$1" > "$W/facts.txt"; cmp -s "$1" "$W/facts.txt" && { echo "the edit changed nothing: $2" >&2; exit 2; }; echo "$W/facts.txt"; }
want "mixed widths are refused" 2 facts "$(edited "$F4" 's/quant_rules=0/quant_rules=3/')" -- "quant_rules=3"
want "two shards are refused" 2 facts "$(edited "$F4" 's/shards=1/shards=2/')" -- "shards=2"
want "a header whose rules fail is refused" 2 facts "$(edited "$F4" "s/the header's rules hold for this model/not loadable: x/")" -- \
    "do not say the header's rules hold"
want "a weight format at odds with the descriptor is refused" 2 facts "$(edited "$F4" 's/bits: 4, group_size/bits: 8, group_size/')" -- \
    "weight_format says 8-bit group 64, the descriptor 4-bit group 64"
want "an unstated tie is refused" 2 facts "$(edited "$F4" '/tied_embeddings=/d')" -- "tied_embeddings 0 times"
want "a tie that is neither true nor false is refused" 2 facts "$(edited "$F4" 's/tied_embeddings=true/tied_embeddings=yes/')" -- \
    "tied_embeddings=yes is neither"
want "a non-affine format is refused" 2 facts "$(edited "$F4" 's/weight_format=Affine/weight_format=Mxfp4/')" -- \
    "an affine bf16 weight_format 0 times"

# ---- the script's refusals and dry run ---------------------------------------------------------------------------
mkdir -p "$W/bin" "$W/m8" "$W/m4" "$W/mlx/include/mlx" "$W/mlx/lib" "$W/empty" "$W/tmp" "$W/held"
: > "$W/m8/model.safetensors"; : > "$W/m4/model.safetensors"
: > "$W/mlx/include/mlx/mlx.h"; : > "$W/mlx/lib/libmlx.dylib"; : > "$W/held/raw_samples_8bit.csv"
cat > "$W/bin/sysctl" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. Prints the swap line the test set.
[ "$*" = "-n vm.swapusage" ] && [ -n "${QMV_TEST_SWAP:-}" ] || exit 1
printf '%s\n' "$QMV_TEST_SWAP"
SH
chmod +x "$W/bin/sysctl"
run() { # env assignments, then arguments of the script
    env PATH="$W/bin:$PATH" TMPDIR="$W/tmp" MODEL8="$W/m8" MODEL4="$W/m4" OM_MLX_ROOT="$W/mlx" \
        QMV_TEST_SWAP="total = 4096.00M  used = 512.00M  free = 3584.00M  (encrypted)" OM_SWAP_OVERRIDE= "$@"
}
want "no arguments" 2 run "$SWEEP" -- "usage: qmv_rows_sweep.sh"
want "an unknown flag" 2 run "$SWEEP" --bogus -- "usage: qmv_rows_sweep.sh"
want "a dry run without an out dir" 2 run "$SWEEP" --dry-run -- "usage: qmv_rows_sweep.sh"
want "gates-only with an argument" 2 run "$SWEEP" --gates-only "$W/o" -- "usage: qmv_rows_sweep.sh"
want "two out dirs" 2 run "$SWEEP" "$W/o" "$W/p" -- "usage: qmv_rows_sweep.sh"
want "no 8-bit checkpoint" 2 run MODEL8="$W/empty" "$SWEEP" --dry-run "$W/o" -- "no checkpoint at $W/empty/model.safetensors"
want "no 4-bit checkpoint, in the sitting too" 2 run MODEL4="$W/empty" "$SWEEP" "$W/o" -- "no checkpoint at $W/empty/model.safetensors"
want "no MLX" 2 run OM_MLX_ROOT="$W/empty" "$SWEEP" --dry-run "$W/o" -- "no MLX at $W/empty (include/mlx/mlx.h missing)"
want "an out dir that holds a sitting" 2 run "$SWEEP" --dry-run "$W/held" -- "$W/held already holds a sitting"
want "the sitting refuses the same dir before it builds" 2 run "$SWEEP" "$W/held" -- "$W/held already holds a sitting"
want "swap at 512 MB" 0 run "$SWEEP" --dry-run "$W/o" -- "swap_used_mb=512, at most 1 GB" "dry run: nothing built, nothing run" \
    "M in 1 2 4 8 16 32 (R at most 8)"
want "swap at exactly 1 GB" 0 run QMV_TEST_SWAP="total = 2048.00M  used = 1024.00M  free = 1024.00M" "$SWEEP" --dry-run "$W/o" -- \
    "swap_used_mb=1024, at most 1 GB"
want "swap above 1 GB" 2 run QMV_TEST_SWAP="total = 4096.00M  used = 2048.50M  free = 2047.50M  (encrypted)" "$SWEEP" --dry-run "$W/o" -- \
    "swap in use is 2048.5 MB, above 1 GB"
want "swap above 1 GB, in G" 2 run QMV_TEST_SWAP="total = 4.00G  used = 1.50G  free = 2.50G" "$SWEEP" --dry-run "$W/o" -- \
    "swap in use is 1536 MB, above 1 GB"
want "swap above 1 GB on the owner's override" 0 run QMV_TEST_SWAP="total = 4096.00M  used = 3000.00M  free = 1096.00M" \
    OM_SWAP_OVERRIDE="owner, 2026-12-18: run at 3 GB" "$SWEEP" --dry-run "$W/o" -- \
    "swap_used_mb=3000, above 1 GB; started on the owner's override: owner, 2026-12-18: run at 3 GB"
want "swap unreadable" 2 run QMV_TEST_SWAP= "$SWEEP" --dry-run "$W/o" -- "the swap in use is unreadable"
want "swap in a form not known" 2 run QMV_TEST_SWAP="total = 4096.00M  used = lots  free = 1M" "$SWEEP" --dry-run "$W/o" -- \
    "the swap in use is unreadable"
if [ -e "$W/o" ] || [ -n "$(ls -A "$W/tmp")" ]; then
    fail=$((fail + 1)); echo "FAIL a dry run left files behind"; ls -la "$W/o" "$W/tmp" 2>&1 | sed 's/^/     /'
else
    pass=$((pass + 1)); echo "ok   no dry run made the out dir or built anything"
fi

echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
