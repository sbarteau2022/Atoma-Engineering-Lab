#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-18, with scripts/bench/qmv_rows_sweep.{sh,mm,py} (K-E4 rows sweep,
# ONE_MIND.md 3.4.5.1, K-LIN-3 item 8); revised the same day (packet K-E4-FIX) for PR-LIN-3 revision 2 and the first
# R15 (evidence/review/ke4-rows-sweep-R15.txt, F1, F2, F4 to F10), and again for revision 3 and the second R15
# (evidence/review/ke4-rows-sweep-2-R15.txt on submit/ke4-rows-sweep-2-review: N2, N3, N5, N7, N8). No source.
# The portable half of the sweep, on any machine:
#   1. the reader on sittings written here in the harness's formats (gate logs, matrices, parity and timing with a
#      regime column, env.txt), copied into two trees whose preregistrations.freeze lacks and holds a PR-LIN-3 line, so
#      the tests do not depend on whether the repository has frozen it; the frozen tree is a git repository whose first
#      commit holds the seven frozen files and is the one its freeze line names: the provenance of a sitting (N2),
#      correctness first, the statistic pinned against values computed here by a separate implementation, and every
#      verdict branch;
#   2. its facts mode on the recorded `om-server intel` reports of R-008's checkpoints;
#   3. the script's refusals and dry run, with `sysctl` replaced by a script on PATH;
#   4. the script's sitting and --gates-only from start to end, run unchanged in a copy of the tree in which the
#      programs it calls are replaced: clang++ (writes a stand-in harness that prints recorded gate logs and copies
#      recorded CSVs), cargo (prints the recorded intel reports), run_tests.sh, m1_gate.sh, sw_vers, pmset and sysctl.
#      git is the real one, on a copy of the tree made a git repository and frozen as in 1. The runner itself has no
#      test switch; every replaced program is named here.
# The harness itself (.mm) runs only on the M1.
# Usage: scripts/bench/tests/test_qmv_rows_sweep.sh
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 2
ROOT=$(pwd)
SWEEP="$ROOT/scripts/bench/qmv_rows_sweep.sh"
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
pass=0 fail=0

# name, wanted exit, command..., then the texts the output must hold after `--`; a text that starts with `!` must
# not be in the output.
want() {
    local name=$1 exit=$2 rc=0; shift 2
    local cmd=()
    while [ "$1" != -- ]; do cmd+=("$1"); shift; done
    shift
    "${cmd[@]}" > "$W/got" 2>&1 || rc=$?
    if [ "$rc" -ne "$exit" ]; then
        echo "FAIL $name: exit $rc, not $exit"; sed 's/^/     /' "$W/got" | head -40; fail=$((fail + 1)); return
    fi
    has "$name" "$W/got" "$@"
}
# name, file, texts as want's
has() {
    local name=$1 file=$2 t; shift 2
    for t in "$@"; do
        if [ "${t:0:1}" = "!" ]; then
            if grep -qF -- "${t:1}" "$file"; then
                echo "FAIL $name: '${t:1}' is there"; sed 's/^/     /' "$file" | head -40; fail=$((fail + 1)); return
            fi
        elif ! grep -qF -- "$t" "$file"; then
            echo "FAIL $name: no '$t'"; sed 's/^/     /' "$file" | head -40; fail=$((fail + 1)); return
        fi
    done
    pass=$((pass + 1)); echo "ok   $name"
}
check() { # name, then a command whose exit 0 is the check
    local name=$1; shift
    if "$@" > "$W/check" 2>&1; then pass=$((pass + 1)); echo "ok   $name"; else fail=$((fail + 1)); echo "FAIL $name"; sed 's/^/     /' "$W/check" | head -20; fi
}

# ---- 1. the reader -----------------------------------------------------------------------------------------------
# PR-LIN-3's frozen files, as the runner's SOURCES and the reader's FROZEN_FILES name them.
FROZEN_FILES=(scripts/bench/qmv_rows_sweep.sh scripts/bench/qmv_rows_sweep.mm scripts/bench/qmv_rows_sweep.py
              native/rt/rt_qmv_rows.h native/rt/rt_qmv_rows_ru.h native/rt/rt_qmv_rows_check.h native/rt/tests/test_qmv_rows.cpp)
G() { git -c user.name=test -c user.email=test@invalid -c commit.gpgsign=false "$@"; }
# <dir>: the frozen files and the repository's preregistrations.freeze without any PR-LIN-3 line.
tree() {
    local f
    for f in "${FROZEN_FILES[@]}"; do mkdir -p "$1/$(dirname "$f")"; cp "$ROOT/$f" "$1/$f"; done
    grep -v '^PR-LIN-3 ' "$ROOT/preregistrations.freeze" > "$1/preregistrations.freeze"
}
# <dir>: makes the tree a git repository; its first commit holds every file in it, and its second adds a PR-LIN-3 line
# naming the first (the format crates/om-freeze writes), so HEAD descends from the freeze commit.
freeze_tree() {
    G -C "$1" init -q && G -C "$1" add -A && G -C "$1" commit -qm "the frozen files" || exit 2
    printf 'PR-LIN-3 %s %s 2026-12-18\n' "$(printf '1%.0s' {1..64})" "$(G -C "$1" rev-parse HEAD)" >> "$1/preregistrations.freeze"
    G -C "$1" commit -qam "the freeze line" || exit 2
}
tree "$W/unfrozen"
tree "$W/frozen"; freeze_tree "$W/frozen"
UNFROZEN="$W/unfrozen/scripts/bench/qmv_rows_sweep.py"
FROZEN="$W/frozen/scripts/bench/qmv_rows_sweep.py"
FROZEN_C=$(G -C "$W/frozen" rev-parse HEAD~1)  # the freeze commit
FROZEN_O=$(G -C "$W/frozen" commit-tree -m "the same files, not a descendant" "$FROZEN_C^{tree}")
# What env.txt of a sitting at the frozen tree's HEAD records (the runner's `state`: commit=, then shasum -a 256).
export QMV_FX_COMMIT QMV_FX_HASHES
QMV_FX_COMMIT=$(G -C "$W/frozen" rev-parse HEAD)
QMV_FX_HASHES=$(cd "$W/frozen" && shasum -a 256 "${FROZEN_FILES[@]}")

# A sitting in the harness's formats. Layer shapes: every arm's time is base x ratio(M) x a factor of the round, the
# same factor for every M, all dyadic, so each paired ratio is exact and its interval has no width. The head gets
# noise that differs by M, so its intervals have width. The warm pass is the cold one at half the time. env.txt is a
# sitting's at the frozen tree's HEAD with the frozen files' hashes, unless an edit says otherwise. Arguments: out dir,
# then edits (see the end of the program).
sitting() {
    python3 -I -B - "$@" <<'PY'
import csv, os, sys
out, edits = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
if "no-env" not in edits:
    commit = os.environ["QMV_FX_COMMIT"]
    hashes = [l.split("  ", 1) for l in os.environ["QMV_FX_HASHES"].splitlines()]
    for e in edits:
        if e.startswith("env-commit="):
            commit = e[len("env-commit="):]
    with open(os.path.join(out, "env.txt"), "w") as f:
        for section in ("BEFORE", "AFTER"):
            if section == "AFTER" and "env-no-after" in edits:
                continue
            f.write("=== %s ===\n2026-12-18T00:00:00Z\ncommit=%s\n" % (section, commit))
            for h, path in hashes:
                if "env-drop=" + path in edits:
                    continue
                if "env-hash=" + path in edits or (section == "AFTER" and "env-after-hash=" + path in edits):
                    h = "0" * 64
                f.write("%s  %s\n" % (h, path))
            f.write("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  libmlx.dylib\n")
CAP = {"Q1": 32, "R": 8, "RU": 32, "X": 32}
RU = {1: 1.0, 2: 1.0625, 4: 1.125, 8: 1.25, 16: 1.5, 32: 2.0}
RATIO = {"Q1": lambda m: m, "R": lambda m: 1 + (m - 1) * 0.75, "RU": lambda m: RU[m], "X": lambda m: 1 + m / 8}
BASE = {"Q1": 16.0, "R": 16.0, "RU": 32.0, "X": 64.0}
P = "language_model.model."
SHAPES = [("16x1024", 16, 1024, ["layers.0.linear_attn.in_proj_a", "layers.1.linear_attn.in_proj_a"], 0),
          ("3584x1024", 3584, 1024, ["layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"], 0),
          ("1024x3584", 1024, 3584, ["layers.0.mlp.down_proj"], 0),
          ("248320x1024", 248320, 1024, ["embed_tokens"], 1)]
if "no-ffn" in edits:
    SHAPES = [(s, o, c, [n.replace("mlp.", "ffn.") for n in ns], h) for s, o, c, ns, h in SHAPES]
over, wide = {}, set()  # (bits, regime, shape, arm, M) -> ratio; cells whose time gets noise of +-25% a round
for e in edits:
    if e.startswith("ratio="):
        b, regime, shape, arm, m, v = e[len("ratio="):].split(":")
        over[int(b), regime, shape, arm, int(m)] = float(v)
    if e.startswith("wide="):
        b, regime, shape, arm, m = e[len("wide="):].split(":")
        wide.add((int(b), regime, shape, arm, int(m)))
def series(arm_i, m):
    """The pinned cells: 8-bit cold 16x1024, arms Q1 and RU, noise that differs by M and arm."""
    return [100 * m ** 0.5 + ((k * (37 + 6 * m + arm_i)) % 29) * 1.7 * m ** 0.5 + ((k * (53 + m)) % 31) * 0.9
            + (k % 3) * 0.31 for k in range(30)]
def gpu(bits, regime, shape, arm, m, r):
    if "stat" in edits and (bits, regime, shape) == (8, "cold", "16x1024") and arm in ("Q1", "RU"):
        return series(0 if arm == "Q1" else 1, m)[r]
    ratio = over.get((bits, regime, shape, arm, m), RATIO[arm](m))
    half = 0.5 if regime == "warm" else 1.0
    if shape == "248320x1024":
        return 100 * BASE[arm] * ratio * half * (1 + 0.03 * ((r * 13 + m * 5) % 7))
    noise = 1 + 0.125 * ((r * 7) % 5 - 2) if (bits, regime, shape, arm, m) in wide else 1
    return BASE[arm] * ratio * half * (1 + (r % 8) / 8) * noise
def gate_log(bits):
    if f"gate-ru={bits}" in edits or f"gate-r={bits}" in edits:
        arm = "RU" if f"gate-ru={bits}" in edits else "R"
        return ("PARITY-OK bits=%d shape=16x1024 M=1 arm=R\n"
                "PARITY-FAIL bits=%d shape=3584x1024 M=8 arm=%s rows=2 outputs=5\n"
                "PARITY-FAIL 1 cases: no timing result\n" % (bits, bits, arm))
    faults = 5 if f"gate-faults={bits}" in edits else 6
    text = "PARITY-OK bits=%d shape=16x1024 M=1 arm=R\nFAULTS bits=%d refused=%d of 6\n" % (bits, bits, faults)
    if faults == 6:
        text += "GATES-ONLY bits=%d done\n" % bits
    else:
        text += "planted fault was not refused: RU cols 256\n"
    return text
if "no-gate-test" not in edits:
    lines, failed = ["=== test_qmv_rows"], 0
    for bits in (8, 4):
        n = 3 if f"test-r={bits}" in edits else 0
        lines += ["%d-bit: %d outputs differ; 31 sums of eight depend on the order" % (bits, n),
                  "%s at_%dbit_each_row_has_the_bits_mlx_gives_it_alone" % ("FAIL" if n else "PASS", bits)]
        failed += n > 0
    for bits in (8, 4):
        n = 4 if f"test-ru={bits}" in edits else 0
        if "test-nocount" not in edits or bits != 4:
            lines.append("RU %d-bit: %d outputs differ; 120 sums of eight depend on the order" % (bits, n))
        lines.append("%s ru_at_%dbit_each_row_of_32_has_the_bits_mlx_gives_it_alone" % ("FAIL" if n else "PASS", bits))
        failed += n > 0
    lines += ["PASS ru_refuses_the_planted_faults_before_launch", "5 tests, %d failures" % failed, "",
              "=== summary: %d passed, %d failed" % (0 if failed else 1, 1 if failed else 0),
              "  %s test_qmv_rows" % ("FAIL" if failed else "PASS")]
    open(os.path.join(out, "gate_test_qmv_rows.log"), "w").write("\n".join(lines) + "\n")
for e in edits:
    if e.startswith("void="):
        open(os.path.join(out, "VOID.txt"), "a").write("VOID: " + e[5:] + "\n")
    if e.startswith("timed-pfail="):  # bits:arm, a timed run's parity failure as the harness prints it (N5)
        b, arm = e[len("timed-pfail="):].split(":")
        open(os.path.join(out, "harness.log"), "a").write(
            "arch=applegpu_g13g bits=%s\nPARITY-OK bits=%s shape=16x1024 M=1 arm=R\n"
            "PARITY-FAIL bits=%s shape=3584x1024 M=8 arm=%s rows=1 outputs=3\nPARITY-FAIL 1 cases: no timing result\n"
            % (b, b, b, arm))
for bits in (8, 4):
    if f"drop-{bits}" in edits:
        continue
    open(os.path.join(out, f"gate_harness_{bits}bit.log"), "w").write(gate_log(bits))
    with open(os.path.join(out, f"matrices_{bits}bit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "shape", "out", "cols", "name", "read", "head"])
        for shape, o, c, names, head in SHAPES:
            for i, n in enumerate(names):
                w.writerow([bits, shape, o, c, P + n, int(i == 0), int(head or ("two-heads" in edits and i == 0 and o == 16))])
    with open(os.path.join(out, f"parity_{bits}bit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "shape", "out", "cols", "name", "arm", "M", "rows_differing", "outputs_differing"])
        for shape, o, c, names, _ in SHAPES:
            for m in (1, 2, 4, 8, 16, 32):
                for arm in ("R", "RU", "X"):
                    if m > CAP[arm] and not (arm == "R" and m == 16 and "r16-parity" in edits):
                        continue
                    rd, od = 0, 0
                    if arm == "X" and m == 16 and shape == "16x1024" and "x-differs" in edits:
                        rd, od = 3, 40
                    if arm == "RU" and m == 32 and bits == 4 and shape == "16x1024" and "ru-fails" in edits:
                        rd, od = 1, 2
                    if arm == "R" and m == 8 and bits == 8 and shape == "16x1024" and "r-fails" in edits:
                        rd, od = 1, 1
                    w.writerow([bits, shape, o, c, P + names[0], arm, m, rd, od])
    if "no-raw" in edits:
        continue
    with open(os.path.join(out, f"raw_samples_{bits}bit.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bits", "regime", "shape", "out", "cols", "name", "arm", "M", "round", "gpu_us", "wall_us", "buffers"])
        for regime in ("cold", "warm"):
            if regime == "warm" and "no-warm" in edits:
                continue
            for shape, o, c, names, _ in SHAPES:
                for arm in ("Q1", "R", "RU", "X"):
                    for m in (1, 2, 4, 8, 16, 32):
                        if m > CAP[arm] and not (arm == "R" and m == 16 and "r16-raw" in edits):
                            continue
                        for r in range(30):
                            if r == 29 and arm == "RU" and m == 8 and "drop-round" in edits:
                                continue
                            g = gpu(bits, regime, shape, arm, m, r)
                            if r == 3 and arm == "X" and m == 2 and "zero-gpu" in edits:
                                g = 0
                            w.writerow([bits, regime, shape, o, c, P + names[0], arm, m, r, repr(g), repr(g * 1.5), 1])
                            if r == 5 and arm == "Q1" and m == 4 and "twice" in edits:
                                w.writerow([bits, regime, shape, o, c, P + names[0], arm, m, r, repr(g), repr(g * 1.5), 1])
PY
}
GATES_OK="Gates (before timing): test_qmv_rows; the harness's parity and planted faults at 8 and 4 bit: all passed"

sitting "$W/ok"
want "a whole sitting is read; not frozen, so no threshold is applied" 0 python3 -I -B "$UNFROZEN" read "$W/ok" -- \
    "PR-LIN-3: not frozen (no line in preregistrations.freeze)" "$GATES_OK" \
    "8-bit R   16 of 16 cells equal" "4-bit RU  24 of 24 cells equal" \
    "cold 8-bit 16x1024 (read through language_model.model.layers.0.linear_attn.in_proj_a; layer shape)" \
    "cold 4-bit 3584x1024 (read through language_model.model.layers.0.mlp.gate_proj; layer shape; feed-forward (mlp.gate_proj, mlp.up_proj))" \
    "warm 4-bit 1024x3584 (read through language_model.model.layers.0.mlp.down_proj; layer shape; feed-forward (mlp.down_proj))" \
    "cold 4-bit 248320x1024 (read through language_model.model.embed_tokens; head: reported, not judged)" \
    "32.000 [32.000, 32.000]" "1.250 [1.250, 1.250]" "2.000 [2.000, 2.000]" "above the cap" \
    "16x1024      M=1 equal; M=2 equal; M=4 equal; M=8 equal; M=16 equal; M=32 equal" \
    "Cold over warm, median GPU time a call (reported, not judged):" "RU  M=1 2.000  M=2 2.000" \
    "RU t(1)/Q1 t(1) 2.000 [2.000, 2.000] (RU's denominator against one-row qmv_fast; reported, not judged)" \
    "RU-OVER-Q1 4 warm 1024x3584 2.000000000 2.000000000 2.000000000" \
    "VERDICT: none (PR-LIN-3 is not frozen)" "!FAULT" "!Pass:" "!Kill:" "!VERDICT: PASS" "!VERDICT: none. K-LIN-3" "!Provenance"
# The paired rows of the layer shapes: Q1 t(M)/t(1) = M, R = 1 + 0.75 (M - 1), RU as written, X = 1 + M/8 over 1.125.
ratios() {
    python3 -I -B - "$W/got" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
RU = {2: 1.0625, 4: 1.125, 8: 1.25, 16: 1.5, 32: 2.0}
want = {"Q1": lambda m: m, "R": lambda m: 1 + (m - 1) * 0.75, "RU": lambda m: RU[m], "X": lambda m: (1 + m / 8) / 1.125}
blocks = re.split(r"\n(?=(?:cold|warm) \d-bit \d+x\d+ \(read through)", text)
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
            if "248320x1024" not in head:
                assert abs(p - want[arm](m)) < 5e-4 and lo == p == hi, (head, arm, m, p, lo, hi)
            else:
                wide += hi > lo
            seen += 1
assert seen == 2 * 2 * 4 * (5 + 3 + 5 + 5), seen
assert wide > 0
print("cells", seen, "with width", wide)
PY
}
check "every ratio is the one the sitting was written with; intervals hold the point" ratios
python3 -I -B "$UNFROZEN" read "$W/ok" > "$W/again" 2>&1
check "the reader gives the same output twice (seed fixed)" cmp -s "$W/got" "$W/again"

# The statistic itself (F9). Ten cells of 8-bit cold 16x1024 (Q1 and RU, M = 2 to 32) carry noise. Their values are
# computed below by a separate implementation (statistics.median; the 251st and 9,750th of 10,000 sorted ratios of
# medians, each resample 30 round indices drawn with random.Random(20261218).randrange(30), numerator and denominator
# from the same indices), checked against the literal values written here, and the reader's CELL lines must equal them.
# The same for RU's t(1) over Q1's t(1) on that shape (N7, reported, not judged), paired by round across the two arms.
sitting "$W/stat" stat
python3 -I -B "$UNFROZEN" read "$W/stat" > "$W/stat.out" 2>&1
pinned() {
    python3 -I -B - "$W/stat.out" <<'PY'
import random, re, statistics, sys
LITERAL = {
    ("Q1", 2): (1.377207392, 1.242623081, 1.539576531),
    ("Q1", 4): (1.872638944, 1.685040879, 2.118750253),
    ("Q1", 8): (2.629301490, 2.365938450, 2.940680432),
    ("Q1", 16): (3.638980531, 3.319219946, 4.109408014),
    ("Q1", 32): (5.138794938, 4.694458779, 5.716852570),
    ("RU", 2): (1.362258374, 1.261169915, 1.487323795),
    ("RU", 4): (1.850214546, 1.710194971, 2.015738499),
    ("RU", 8): (2.609599502, 2.355756805, 2.882543775),
    ("RU", 16): (3.694876140, 3.347517730, 3.965941519),
    ("RU", 32): (5.139270055, 4.710959539, 5.558770425),
}
RU_OVER_Q1 = (1.005438132, 0.908339124, 1.125081784)
def series(arm_i, m):
    return [100 * m ** 0.5 + ((k * (37 + 6 * m + arm_i)) % 29) * 1.7 * m ** 0.5 + ((k * (53 + m)) % 31) * 0.9
            + (k % 3) * 0.31 for k in range(30)]
rng = random.Random(20261218)
draws = []
for _ in range(10000):
    draws.append([rng.randrange(30) for _ in range(30)])
cells = {(a, int(m)): tuple(map(float, v)) for a, m, *v in
         re.findall(r"^CELL 8 cold 16x1024 (Q1|RU) (\d+) (\S+) (\S+) (\S+)$", open(sys.argv[1]).read(), re.M)}
assert set(cells) == set(LITERAL), sorted(cells)
for (arm, m), lit in LITERAL.items():
    num, den = series(1 if arm == "RU" else 0, m), series(1 if arm == "RU" else 0, 1)
    ratios = sorted(statistics.median([num[i] for i in d]) / statistics.median([den[i] for i in d]) for d in draws)
    mine = (statistics.median(num) / statistics.median(den), ratios[250], ratios[9749])
    for what, a, b, c in zip(("point", "lower", "upper"), mine, lit, cells[arm, m]):
        assert abs(a - b) < 5e-9, ("this test's own value is not the literal", arm, m, what, a, b)
        assert abs(c - b) < 5e-9, ("the reader's value", arm, m, what, c, "is not", b)
num, den = series(1, 1), series(0, 1)
ratios = sorted(statistics.median([num[i] for i in d]) / statistics.median([den[i] for i in d]) for d in draws)
mine = (statistics.median(num) / statistics.median(den), ratios[250], ratios[9749])
got = re.findall(r"^RU-OVER-Q1 8 cold 16x1024 (\S+) (\S+) (\S+)$", open(sys.argv[1]).read(), re.M)
assert len(got) == 1, got
for what, a, b, c in zip(("point", "lower", "upper"), mine, RU_OVER_Q1, map(float, got[0])):
    assert abs(a - b) < 5e-9, ("this test's own RU over Q1 is not the literal", what, a, b)
    assert abs(c - b) < 5e-9, ("the reader's RU over Q1", what, c, "is not", b)
print("10 cells and RU over Q1: point, lower and upper equal to the separate computation and the literals")
PY
}
check "the statistic is pinned: ratio of medians, paired percentile bootstrap, 10,000 resamples, seed 20261218" pinned

sitting "$W/xd" x-differs
want "X differing from Q1 is recorded, not judged" 0 python3 -I -B "$FROZEN" read "$W/xd" -- \
    "M=16 3 rows, 40 outputs differ" "VERDICT: PASS"
sitting "$W/dr" drop-round
want "a missing round is refused" 2 python3 -I -B "$UNFROZEN" read "$W/dr" -- "RU M=8 does not have rounds 0..29"
sitting "$W/nw" no-warm
want "a sitting without its warm pass is refused" 2 python3 -I -B "$UNFROZEN" read "$W/nw" -- "warm 16x1024 Q1 M=1 does not have rounds 0..29"
sitting "$W/tw" twice
want "a round written twice is refused" 2 python3 -I -B "$UNFROZEN" read "$W/tw" -- "round 5 twice"
sitting "$W/zg" zero-gpu
want "a round without GPU time is refused" 2 python3 -I -B "$UNFROZEN" read "$W/zg" -- "round 3 has no GPU time"
sitting "$W/r16" r16-raw
want "R timed above its cap is refused" 2 python3 -I -B "$UNFROZEN" read "$W/r16" -- "holds a cell the sweep does not time"
sitting "$W/r16p" r16-parity
want "R checked above its cap is refused" 2 python3 -I -B "$UNFROZEN" read "$W/r16p" -- "R M=16 is beyond the arm's cap"
sitting "$W/d4" drop-4
want "a sitting without the 4-bit checkpoint has no 4-bit gate: no timing is read" 1 python3 -I -B "$FROZEN" read "$W/d4" -- \
    "GATE-FAIL gates 2 and 3 at 4 bit: no gate_harness_4bit.log" "VERDICT: VOID" "!t(1) us"
sitting "$W/nr" no-raw
want "parity without timing files is refused" 2 python3 -I -B "$UNFROZEN" read "$W/nr" -- "no $W/nr/raw_samples_8bit.csv"
sitting "$W/th" two-heads
want "two head shapes are refused" 2 python3 -I -B "$UNFROZEN" read "$W/th" -- "marks 2 head shapes, not one"
want "the reader's usage" 2 python3 -I -B "$UNFROZEN" -- "usage: qmv_rows_sweep.py"

# ---- correctness first (F2, F6): what stops timing, and the verdict it gives ----
sitting "$W/gru" gate-ru=8
want "an RU parity failure in the 8-bit gate log is RU-NOT-BITWISE, and no timing is read" 1 python3 -I -B "$FROZEN" read "$W/gru" -- \
    "PARITY-FAIL gate 2 at 8 bit: RU 3584x1024 M=8: 2 rows, 5 outputs differ from Q1" \
    "No timing is read (PR-LIN-3, Correctness first)." "VERDICT: RU-NOT-BITWISE (RU's rows differ from one-row calls on the M1 at 8-bit" \
    "!t(1) us" "!CELL"
want "the same, not frozen: no verdict, and still no timing" 1 python3 -I -B "$UNFROZEN" read "$W/gru" -- \
    "PARITY-FAIL gate 2 at 8 bit" "VERDICT: none (PR-LIN-3 is not frozen)" "!t(1) us" "!RU-NOT-BITWISE"
sitting "$W/tru" test-ru=4
want "an RU failure in test_qmv_rows is RU-NOT-BITWISE at that width" 1 python3 -I -B "$FROZEN" read "$W/tru" -- \
    "PARITY-FAIL gate 1 (test_qmv_rows): RU 4-bit: 4 outputs differ from one-row calls" \
    "GATE-FAIL gate 1 (test_qmv_rows): FAIL ru_at_4bit_each_row_of_32_has_the_bits_mlx_gives_it_alone" \
    "VERDICT: RU-NOT-BITWISE (RU's rows differ from one-row calls on the M1 at 4-bit" "!t(1) us"
sitting "$W/gr" gate-r=4
want "an R parity failure in a gate log is VOID" 1 python3 -I -B "$FROZEN" read "$W/gr" -- \
    "PARITY-FAIL gate 2 at 4 bit: R 3584x1024 M=8" "VERDICT: VOID" "!RU-NOT-BITWISE" "!t(1) us"
sitting "$W/trr" test-r=8 gate-ru=4
want "R and RU both failing is VOID, not RU-NOT-BITWISE" 1 python3 -I -B "$FROZEN" read "$W/trr" -- \
    "PARITY-FAIL gate 1 (test_qmv_rows): R 8-bit: 3 outputs differ" "PARITY-FAIL gate 2 at 4 bit: RU" \
    "R fails too, so the reference is in question" "VERDICT: VOID"
sitting "$W/gf" gate-faults=4
want "a planted fault not refused is VOID" 1 python3 -I -B "$FROZEN" read "$W/gf" -- \
    "GATE-FAIL gates 2 and 3 at 4 bit: gate_harness_4bit.log does not say 'FAULTS bits=4 refused=6 of 6'" "VERDICT: VOID"
sitting "$W/ngt" no-gate-test
want "a sitting without the test_qmv_rows log is VOID" 1 python3 -I -B "$FROZEN" read "$W/ngt" -- \
    "GATE-FAIL gate 1 (test_qmv_rows): no gate_test_qmv_rows.log" "VERDICT: VOID"
sitting "$W/tnc" test-nocount
want "a test_qmv_rows log without its RU 4-bit count is VOID" 1 python3 -I -B "$FROZEN" read "$W/tnc" -- \
    "its RU 4-bit count is there 0 times, not once" "VERDICT: VOID"
sitting "$W/vd" "void=therm_gate exit 1 after the sitting"
want "VOID.txt: no timing is read, whatever the rest holds" 1 python3 -I -B "$FROZEN" read "$W/vd" -- \
    "VOID: therm_gate exit 1 after the sitting" "VERDICT: VOID" "!t(1) us"
sitting "$W/gruf" gate-ru=8 gate-faults=4
want "an RU parity failure beside a gate failure that is not parity is still RU-NOT-BITWISE (N4)" 1 python3 -I -B "$FROZEN" read "$W/gruf" -- \
    "GATE-FAIL gates 2 and 3 at 4 bit" "PARITY-FAIL gate 2 at 8 bit: RU" "VERDICT: RU-NOT-BITWISE (RU's rows differ from one-row calls on the M1 at 8-bit:"
# N5: the harness repeats the parity check in each timed run and stops there on a failure, before timing; the runner
# then writes VOID.txt. The reader reads the PARITY-FAIL lines of harness.log before it honours VOID.txt.
sitting "$W/tpf" "void=the harness stopped (exit 1) at 8 bit on a parity failure in the timed run (PARITY-FAIL in harness.log); no later run was started; see harness.log" \
    timed-pfail=8:RU
want "a timed run's RU parity failure, the harness stopped and VOID.txt written: RU-NOT-BITWISE (N5)" 1 python3 -I -B "$FROZEN" read "$W/tpf" -- \
    "$GATES_OK" "Parity repeated in the timed runs (harness.log): 1 failures" "VOID: the harness stopped (exit 1) at 8 bit on a parity failure" \
    "PARITY-FAIL timed run at 8 bit (harness.log): RU 3584x1024 M=8: 1 rows, 3 outputs differ from Q1" \
    "VERDICT: RU-NOT-BITWISE (RU's rows differ from one-row calls on the M1 at 8-bit:" "!t(1) us"
sitting "$W/tpr" "void=the harness stopped (exit 1) at 4 bit on a parity failure in the timed run" timed-pfail=4:R
want "a timed run's R parity failure: VOID (N5)" 1 python3 -I -B "$FROZEN" read "$W/tpr" -- \
    "PARITY-FAIL timed run at 4 bit (harness.log): R 3584x1024 M=8" "VERDICT: VOID" "!RU-NOT-BITWISE"
sitting "$W/ru" ru-fails
want "an RU row unequal in a parity file, no VOID.txt (not what the runner writes; its path is above and in 4): RU-NOT-BITWISE" 1 python3 -I -B "$FROZEN" read "$W/ru" -- \
    "$GATES_OK" "4-bit RU  23 of 24 cells equal" \
    "PARITY-FAIL parity_4bit.csv: RU 16x1024 M=32: 1 rows, 2 outputs differ from Q1" "VERDICT: RU-NOT-BITWISE" "!t(1) us"
sitting "$W/rf" r-fails
want "an R row unequal in a timed run's parity is VOID" 1 python3 -I -B "$FROZEN" read "$W/rf" -- \
    "PARITY-FAIL parity_8bit.csv: R 16x1024 M=8: 1 rows, 1 outputs differ from Q1" "VERDICT: VOID" "!t(1) us"

# ---- the verdict (F4, F5): each branch of PR-LIN-3's Pass, Kill line and Measurement fault, on the cold pass ----
verdict() { # name, wanted verdict text, then edits; further texts after --
    local name=$1 v=$2 d; shift 2
    d="$W/v$((pass + fail))"
    local edits=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do edits+=("$1"); shift; done
    [ $# -gt 0 ] && shift
    sitting "$d" ${edits[@]+"${edits[@]}"}
    want "$name" 0 python3 -I -B "$FROZEN" read "$d" -- "$v" "$@"
}
verdict "every RU bound within the lines is PASS" "VERDICT: PASS (H-LIN-3 holds" -- "PR-LIN-3: frozen at $FROZEN_C" \
    "Provenance: the sitting ran at $QMV_FX_COMMIT, the freeze commit or a descendant, with the 7 frozen files as they are at $FROZEN_C" \
    "!FAULT" "!Pass:"
verdict "t(8)/t(1) exactly 1.5 and t(32)/t(1) exactly 2.5 at 8 bit still pass (at most)" "VERDICT: PASS" \
    ratio=8:cold:16x1024:RU:8:1.5 ratio=8:cold:3584x1024:RU:32:2.5 ratio=4:cold:1024x3584:RU:32:4.0
verdict "t(8)/t(1) above 1.5 on one layer shape is INCONCLUSIVE" "VERDICT: INCONCLUSIVE" ratio=8:cold:16x1024:RU:8:1.625 -- \
    "Pass: 8-bit 16x1024 RU t(8)/t(1) upper bound 1.625 is above 1.5"
verdict "t(32)/t(1) above 2.5 at 8 bit is INCONCLUSIVE" "VERDICT: INCONCLUSIVE" ratio=8:cold:1024x3584:RU:32:2.625 -- \
    "Pass: 8-bit 1024x3584 RU t(32)/t(1) upper bound 2.625 is above 2.5"
verdict "t(32)/t(1) of 3.5 is within 4.0 at 4 bit" "VERDICT: PASS" ratio=4:cold:16x1024:RU:32:3.5
verdict "t(32)/t(1) above 4.0 at 4 bit is INCONCLUSIVE" "VERDICT: INCONCLUSIVE" ratio=4:cold:16x1024:RU:32:4.125
verdict "the head is not judged" "VERDICT: PASS" ratio=4:cold:248320x1024:RU:8:7 ratio=8:cold:248320x1024:RU:32:30
verdict "the warm pass is not judged" "VERDICT: PASS" ratio=4:warm:3584x1024:RU:8:7 ratio=8:warm:16x1024:RU:32:9
verdict "R is not judged" "VERDICT: PASS" ratio=4:cold:3584x1024:R:8:9
verdict "a lower bound above 4.0 on a feed-forward shape at 4 bit is KILL-K9" "VERDICT: KILL-K9" \
    ratio=4:cold:1024x3584:RU:8:4.5 -- "Kill: 4-bit 1024x3584 RU t(8)/t(1) lower bound 4.500"
verdict "the Kill line reads the lower bound: a cell at 4.0 whose interval spans 4.0 does not kill" "VERDICT: INCONCLUSIVE" \
    ratio=4:cold:1024x3584:RU:8:4.0 wide=4:cold:1024x3584:RU:8 -- "Kill: 4-bit 1024x3584 RU t(8)/t(1) lower bound 3."
verdict "Pass reads the upper bound: a cell at 1.5 whose interval spans 1.5 does not pass" "VERDICT: INCONCLUSIVE" \
    ratio=8:cold:16x1024:RU:8:1.5 wide=8:cold:16x1024:RU:8 -- "Pass: 8-bit 16x1024 RU t(8)/t(1) upper bound 1."
verdict "6.390625, just under 6.4, is KILL-K9, not KILL-VERIFY-ONLY" "VERDICT: KILL-K9" ratio=4:cold:3584x1024:RU:8:6.390625
verdict "exactly 6.4 is not above 6.4: KILL-K9 (N8)" "VERDICT: KILL-K9" ratio=4:cold:3584x1024:RU:8:6.4 -- \
    "Kill: 4-bit 3584x1024 RU t(8)/t(1) lower bound 6.400"
verdict "6.40625, just above 6.4, is KILL-VERIFY-ONLY (N8)" "VERDICT: KILL-VERIFY-ONLY" ratio=4:cold:3584x1024:RU:8:6.40625
verdict "a lower bound above 6.4 is KILL-VERIFY-ONLY" "VERDICT: KILL-VERIFY-ONLY" ratio=4:cold:3584x1024:RU:8:6.5
verdict "exactly 4.0 is not above 4.0: no kill, and Pass fails" "VERDICT: INCONCLUSIVE" ratio=4:cold:3584x1024:RU:8:4.0
verdict "the Kill line is read at 4 bit only" "VERDICT: INCONCLUSIVE" ratio=8:cold:3584x1024:RU:8:5
verdict "the Kill line is read on feed-forward shapes only" "VERDICT: INCONCLUSIVE" ratio=4:cold:16x1024:RU:8:5
verdict "a judged RU cell whose upper bound is below 1 is a FAULT and Pass is unavailable" "VERDICT: INCONCLUSIVE" \
    ratio=8:cold:16x1024:RU:8:0.75 -- "FAULT 8-bit cold 16x1024 RU M=8: upper bound 0.750 is below 1" \
    "Pass: 8-bit 16x1024 RU t(8)/t(1) is a fault: Pass is unavailable at 8 bit"
verdict "a fault at RU t(4), which shares t(1) with the judged cells, makes Pass unavailable (N3)" "VERDICT: INCONCLUSIVE" \
    ratio=8:cold:16x1024:RU:4:0.75 -- "FAULT 8-bit cold 16x1024 RU M=4" \
    "Pass: 8-bit 16x1024 RU t(4)/t(1) is a fault: Pass is unavailable at 8 bit"
verdict "a fault at RU t(2) does the same (N3)" "VERDICT: INCONCLUSIVE" ratio=4:cold:1024x3584:RU:2:0.75 -- \
    "Pass: 4-bit 1024x3584 RU t(2)/t(1) is a fault: Pass is unavailable at 4 bit"
verdict "a fault at RU t(16) does the same (N3)" "VERDICT: INCONCLUSIVE" ratio=8:cold:3584x1024:RU:16:0.75 -- \
    "Pass: 8-bit 3584x1024 RU t(16)/t(1) is a fault: Pass is unavailable at 8 bit"
verdict "a fault at RU t(32) alone makes Pass unavailable (N8)" "VERDICT: INCONCLUSIVE" ratio=8:cold:1024x3584:RU:32:0.75 -- \
    "Pass: 8-bit 1024x3584 RU t(32)/t(1) is a fault: Pass is unavailable at 8 bit" "!Kill: 4-bit 1024x3584 RU t(8)/t(1) is a fault"
verdict "an upper bound of exactly 1 is not a fault (N8)" "VERDICT: PASS" ratio=8:cold:16x1024:RU:4:1.0 -- "!FAULT"
verdict "faults of another arm, of the head and of the warm pass leave Pass" "VERDICT: PASS" ratio=4:cold:3584x1024:Q1:2:0.5 \
    ratio=8:cold:248320x1024:RU:4:0.5 ratio=8:warm:16x1024:RU:8:0.5 -- \
    "FAULT 4-bit cold 3584x1024 Q1 M=2" "FAULT 8-bit cold 248320x1024 RU M=4" "FAULT 8-bit warm 16x1024 RU M=8" "!Pass:"
verdict "a FAULT does not void the Kill line read from other cells" "VERDICT: KILL-K9" \
    ratio=4:cold:16x1024:RU:32:0.75 ratio=4:cold:3584x1024:RU:8:0.75 ratio=4:cold:1024x3584:RU:8:4.5 -- \
    "Kill: 4-bit 3584x1024 RU t(8)/t(1) is a fault and is not read" "Kill: 4-bit 1024x3584 RU t(8)/t(1) lower bound 4.500"
sitting "$W/nf" no-ffn
want "frozen, a checkpoint without feed-forward matrices is refused: the Kill line cannot be read" 2 \
    python3 -I -B "$FROZEN" read "$W/nf" -- "no 4-bit shape holds mlp.gate_proj, mlp.up_proj, mlp.down_proj"
mkdir -p "$W/badfreeze/scripts/bench"; cp "$FROZEN" "$W/badfreeze/scripts/bench/"
printf 'PR-LIN-3 %s\n' "$(printf '1%.0s' {1..64})" > "$W/badfreeze/preregistrations.freeze"
want "a PR-LIN-3 line not in om-freeze's format is refused" 2 python3 -I -B "$W/badfreeze/scripts/bench/qmv_rows_sweep.py" read "$W/ok" -- \
    "line 1 names PR-LIN-3 but is not id, SHA-256, commit and date"
# The freeze line (N8): the id is matched whole, one line only, the commit field checked, and no file is a refusal.
H1=$(printf '1%.0s' {1..64}) H2=$(printf '2%.0s' {1..64})
printf 'PR-LIN-30 %s %s 2026-12-18\nPR-LIN-3b %s %s 2026-12-18\n' "$H1" "$H2" "$H1" "$H2" > "$W/badfreeze/preregistrations.freeze"
want "PR-LIN-30 and PR-LIN-3b are other ids: PR-LIN-3 is not frozen" 0 python3 -I -B "$W/badfreeze/scripts/bench/qmv_rows_sweep.py" read "$W/ok" -- \
    "PR-LIN-3: not frozen (no line in preregistrations.freeze)" "VERDICT: none (PR-LIN-3 is not frozen)"
printf 'PR-LIN-3 %s %s 2026-12-18\nPR-LIN-3 %s %s 2026-12-18\n' "$H1" "$H2" "$H1" "$H2" > "$W/badfreeze/preregistrations.freeze"
want "two PR-LIN-3 lines are refused" 2 python3 -I -B "$W/badfreeze/scripts/bench/qmv_rows_sweep.py" read "$W/ok" -- \
    "holds 2 lines for PR-LIN-3"
printf 'PR-LIN-3 %s %s 2026-12-18\n' "$H1" "2222zz" > "$W/badfreeze/preregistrations.freeze"
want "a PR-LIN-3 line whose commit is not a commit id is refused" 2 python3 -I -B "$W/badfreeze/scripts/bench/qmv_rows_sweep.py" read "$W/ok" -- \
    "line 1 names PR-LIN-3 but is not id, SHA-256, commit and date"
rm "$W/badfreeze/preregistrations.freeze"
want "no preregistrations.freeze is refused, not read as unfrozen" 2 python3 -I -B "$W/badfreeze/scripts/bench/qmv_rows_sweep.py" read "$W/ok" -- \
    "refused: no preregistrations.freeze at" "!VERDICT"

# ---- provenance (N2): a frozen sitting is read only if it ran the frozen files, at the freeze commit or after ----
prov() { # name, refusal text, then edits
    local name=$1 t=$2 d="$W/p$((pass + fail))"; shift 2
    sitting "$d" "$@"
    want "$name" 2 python3 -I -B "$FROZEN" read "$d" -- "$t" "!VERDICT" "!Gates (before timing)"
}
prov "no env.txt: refused" "env.txt, so the sitting's commit and files are unknown" no-env
prov "test_qmv_rows.cpp (gate 1) changed: refused" \
    "the sitting ran native/rt/tests/test_qmv_rows.cpp with SHA-256 $(printf '0%.0s' {1..64}), not the frozen file's" \
    env-hash=native/rt/tests/test_qmv_rows.cpp
prov "the reader changed: refused" "the sitting ran scripts/bench/qmv_rows_sweep.py with SHA-256" env-hash=scripts/bench/qmv_rows_sweep.py
prov "a file changed during the sitting: refused" "differ BEFORE and AFTER the sitting" env-after-hash=native/rt/rt_qmv_rows_ru.h
prov "a frozen file missing from env.txt: refused" "gives the SHA-256 of native/rt/rt_qmv_rows_check.h 0 times, not once" \
    env-drop=native/rt/rt_qmv_rows_check.h
prov "no AFTER section: refused" "env.txt has the sections ['BEFORE'], not BEFORE then AFTER" env-no-after
prov "a commit that does not descend from the freeze commit: refused" "does not descend from PR-LIN-3's freeze commit $FROZEN_C" \
    "env-commit=$FROZEN_O"
prov "a commit git does not know: refused" "git cannot relate the sitting's commit" "env-commit=$(printf 'a%.0s' {1..40})"
prov "a VOID sitting is held to its provenance too" "the sitting ran native/rt/rt_qmv_rows.h" "void=therm_gate exit 1" \
    env-hash=native/rt/rt_qmv_rows.h
sitting "$W/pfc" "env-commit=$FROZEN_C"
want "a sitting at the freeze commit itself is read" 0 python3 -I -B "$FROZEN" read "$W/pfc" -- "Provenance: the sitting ran at $FROZEN_C" "VERDICT: PASS"
sitting "$W/pne" no-env
want "not frozen, env.txt is not read" 0 python3 -I -B "$UNFROZEN" read "$W/pne" -- "VERDICT: none (PR-LIN-3 is not frozen)" "!Provenance"

# ---- 2. the facts mode, on the recorded reports of R-008's checkpoints ------------------------------------------
F4=evidence/weights/m1/4bit-stdout-facts-20261213.txt F8=evidence/weights/m1/8bit-stdout-facts-20261213.txt
facts() { python3 -I -B "$UNFROZEN" facts < "$1"; }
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

# ---- 3. the script's refusals and dry run -------------------------------------------------------------------------
mkdir -p "$W/bin" "$W/m8" "$W/m4" "$W/mlx/include/mlx" "$W/mlx/lib" "$W/empty" "$W/tmp" "$W/held" "$W/held2"
: > "$W/m8/model.safetensors"; : > "$W/m4/model.safetensors"
: > "$W/mlx/include/mlx/mlx.h"; : > "$W/mlx/lib/libmlx.dylib"; : > "$W/held/raw_samples_8bit.csv"; : > "$W/held2/VOID.txt"
cat > "$W/bin/sysctl" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. Prints the swap line the test
# set for `sysctl -n vm.swapusage`, and a line naming the query for any other.
if [ "$*" = "-n vm.swapusage" ]; then [ -n "${QMV_TEST_SWAP:-}" ] || exit 1; printf '%s\n' "$QMV_TEST_SWAP"; exit 0; fi
echo "sysctl (test run): $*"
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
want "a VOID sitting is a sitting: its dir is refused" 2 run "$SWEEP" "$W/held2" -- "$W/held2 already holds a sitting"
want "swap at 512 MB" 0 run "$SWEEP" --dry-run "$W/o" -- "swap_used_mb=512, at most 1 GB" "dry run: nothing built, nothing run" \
    "M in 1 2 4 8 16 32 (R at most 8)" "gates first, all of them at both widths" "a cold pass (256 MiB flush read before every call), then a warm pass"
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
    fail=$((fail + 1)); echo "FAIL a dry run left files behind"; find "$W/o" "$W/tmp" 2>&1 | sed 's/^/     /'
else
    pass=$((pass + 1)); echo "ok   no dry run made the out dir or built anything"
fi

# ---- 4. the sitting and --gates-only, start to end (F2, F6, F7, F10, N2, N5) -------------------------------------
# A copy of the files the runner reads or hashes, the runner and the reader unchanged, made a git repository and frozen
# as in 1 (its first commit is the freeze commit, HEAD adds the freeze line), and these programs replaced:
#   on PATH: clang++ (copies the stand-in harness to the -o path), cargo (prints R-008's recorded intel report for the
#     model dir named), sw_vers, pmset (`-g therm` prints QMV_SIT_THERM), sysctl (above);
#   in the tree: native/rt/tests/run_tests.sh and scripts/bench/m1_gate.sh.
# Every program writes one line to QMV_SIT_CALLS when called, so the order of the gates and the runs is checked.
# The stand-in harness prints the recorded gate log of QMV_SIT_FIXTURE (a dir `sitting` wrote) and exits 1 when that
# log does not end the gates; timed, it prints its header and a line on stderr, stops with exit 1 at a width listed in
# QMV_SIT_STOP, and otherwise copies that width's recorded matrices and parity CSVs to the paths it is given; then, as
# the harness does, it prints a PARITY-FAIL line for each row of R or RU the parity file shows unequal and stops with
# exit 1 before timing, and otherwise copies the timing CSV.
T="$W/rtree"
mkdir -p "$T/scripts/bench" "$T/native/rt/tests" "$T/evidence/m1/paged-sdpa" "$W/sbin" "$W/sittmp"
tree "$T"
cp "$ROOT/scripts/bench/therm_gate.sh" "$T/scripts/bench/"
: > "$T/evidence/m1/paged-sdpa/token_ids_32784.u32"
cat > "$T/native/rt/tests/run_tests.sh" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of run_tests.sh: notes
# its arguments and OM_MLX_ROOT, prints the recorded test_qmv_rows log, and exits as that log says.
echo "run_tests $* OM_MLX_ROOT=${OM_MLX_ROOT:-unset}" >> "$QMV_SIT_CALLS"
cat "$QMV_SIT_FIXTURE/gate_test_qmv_rows.log"
grep -q '^=== summary: 1 passed, 0 failed$' "$QMV_SIT_FIXTURE/gate_test_qmv_rows.log"
SH
cat > "$T/scripts/bench/m1_gate.sh" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of m1_gate.sh.
echo "m1_gate $*" >> "$QMV_SIT_CALLS"
echo "m1_gate (test run): ${QMV_SIT_M1:-PASSED}" >> "$1"
[ "${QMV_SIT_M1:-PASSED}" = PASSED ]
SH
cat > "$W/harness" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of the harness built
# from qmv_rows_sweep.mm: recorded gate logs and CSVs, no measurement.
set -u
bits="" mode=timed csv="" parity="" matrices=""
while [ $# -gt 0 ]; do
    case $1 in
        --bits) bits=$2; shift ;;
        --csv) csv=$2; shift ;;
        --parity) parity=$2; shift ;;
        --matrices) matrices=$2; shift ;;
        --gates-only) mode=gates ;;
        --model | --ids | --prefix | --hidden | --vocab | --group | --tied) shift ;;
        *) echo "harness (test run): unknown argument $1" >&2; exit 2 ;;
    esac
    shift
done
echo "harness $bits $mode" >> "$QMV_SIT_CALLS"
echo "arch=testrun bits=$bits group=64 prefix=language_model. hidden=1024 vocab=248320 tied=true warmup=5 rounds=30 flush_bytes=268435456 regimes=cold,warm"
if [ "$mode" = gates ]; then
    cat "$QMV_SIT_FIXTURE/gate_harness_${bits}bit.log"
    grep -q "^GATES-ONLY bits=$bits done$" "$QMV_SIT_FIXTURE/gate_harness_${bits}bit.log"
    exit
fi
echo "a line on stderr from the harness at $bits bit" >&2
case " ${QMV_SIT_STOP:-} " in *" $bits "*) echo "planted fault was not refused: the test's stop at $bits bit" >&2; exit 1 ;; esac
cp "$QMV_SIT_FIXTURE/matrices_${bits}bit.csv" "$matrices"
cp "$QMV_SIT_FIXTURE/parity_${bits}bit.csv" "$parity"
fails=$(awk -F, 'NR > 1 && ($6 == "R" || $6 == "RU") && $8 > 0 {
    printf "PARITY-FAIL bits=%s shape=%s M=%s arm=%s rows=%s outputs=%s\n", $1, $2, $7, $6, $8, $9 }' "$parity")
if [ -n "$fails" ]; then
    printf '%s\n' "$fails" "PARITY-FAIL $(printf '%s\n' "$fails" | wc -l | tr -d ' ') cases: no timing result"
    exit 1
fi
cp "$QMV_SIT_FIXTURE/raw_samples_${bits}bit.csv" "$csv"
echo "DONE bits=$bits"
SH
cat > "$W/sbin/clang++" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of clang++: copies the
# test's harness to the -o path.
if [ "$*" = --version ]; then echo "clang (test run)"; exit 0; fi
while [ $# -gt 0 ]; do [ "$1" = -o ] && { cp "$QMV_SIT_HARNESS" "$2"; chmod +x "$2"; echo "build" >> "$QMV_SIT_CALLS"; exit 0; }; shift; done
echo "clang++ (test run): no -o" >&2; exit 2
SH
cat > "$W/sbin/cargo" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of
# `cargo run -q --offline -p om-server -- intel --model <dir>`: R-008's recorded report for the dir's width.
[ "$1 $2 $3 $4 $5 $6 $7" = "run -q --offline -p om-server -- intel" ] && [ "$8" = --model ] || { echo "cargo (test run): $*" >&2; exit 2; }
case $9 in
    */m8) cat "$QMV_SIT_FACTS8" ;;
    */m4) cat "$QMV_SIT_FACTS4" ;;
    *) echo "cargo (test run): no report for $9" >&2; exit 1 ;;
esac
SH
cat > "$W/sbin/sw_vers" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of sw_vers.
echo "ProductName: (test run)"
SH
cat > "$W/sbin/pmset" <<'SH'
#!/usr/bin/env bash
# Provenance: written by scripts/bench/tests/test_qmv_rows_sweep.sh for one test run. In place of pmset: `-g therm`
# prints QMV_SIT_THERM, `-g batt` a line on AC power.
case "$*" in
    "-g therm") printf '%s\n' "${QMV_SIT_THERM:-Note: No thermal warning level has been recorded}" ;;
    "-g batt") echo "Now drawing from 'AC Power'" ;;
    *) echo "pmset (test run): $*" >&2; exit 2 ;;
esac
SH
cp "$W/bin/sysctl" "$W/sbin/sysctl"
chmod +x "$T/native/rt/tests/run_tests.sh" "$T/scripts/bench/m1_gate.sh" "$W/harness" "$W/sbin/"*
freeze_tree "$T"
T_C=$(G -C "$T" rev-parse HEAD~1) T_H=$(G -C "$T" rev-parse HEAD)
RUNNER="$T/scripts/bench/qmv_rows_sweep.sh"
sit() { # fixture dir, then env assignments and arguments of the script
    local fx=$1; shift
    : > "$W/calls"
    env PATH="$W/sbin:$PATH" TMPDIR="$W/sittmp" MODEL8="$W/m8" MODEL4="$W/m4" OM_MLX_ROOT="$W/mlx" \
        QMV_TEST_SWAP="total = 4096.00M  used = 512.00M  free = 3584.00M  (encrypted)" OM_SWAP_OVERRIDE= \
        QMV_SIT_CALLS="$W/calls" QMV_SIT_FIXTURE="$fx" QMV_SIT_HARNESS="$W/harness" \
        QMV_SIT_FACTS8="$ROOT/$F8" QMV_SIT_FACTS4="$ROOT/$F4" "$@"
}
calls() { # name, then the wanted lines of the calls file, in order, after the build
    local name=$1; shift
    printf '%s\n' build "$@" > "$W/want-calls"
    if cmp -s "$W/want-calls" "$W/calls"; then pass=$((pass + 1)); echo "ok   $name"
    else fail=$((fail + 1)); echo "FAIL $name"; diff "$W/want-calls" "$W/calls" | sed 's/^/     /'; fi
}
GATE_CALLS=("run_tests test_qmv_rows OM_MLX_ROOT=$W/mlx" "harness 8 gates" "harness 4 gates")

sitting "$W/fx-ok"
want "a whole sitting: gates, then timing, then the reader" 0 sit "$W/fx-ok" "$RUNNER" "$W/s-ok" -- "VERDICT: PASS"
calls "every gate, both widths, before m1_gate and the first timed call" "${GATE_CALLS[@]}" "m1_gate $W/s-ok/gate.txt 60" \
    "harness 8 timed" "harness 4 timed"
has "the gate logs are in the sitting dir" "$W/s-ok/gate_harness_4bit.log" "GATES-ONLY bits=4 done"
has "test_qmv_rows's log is in the sitting dir" "$W/s-ok/gate_test_qmv_rows.log" "=== summary: 1 passed, 0 failed"
has "harness.log keeps stderr as well as stdout (F7)" "$W/s-ok/harness.log" "a line on stderr from the harness at 8 bit" \
    "a line on stderr from the harness at 4 bit" "DONE bits=4"
has "env.txt records the harness's header, flush bytes and regimes (F1)" "$W/s-ok/env.txt" \
    "harness: arch=testrun bits=8 " "harness: arch=testrun bits=4 " "flush_bytes=268435456 regimes=cold,warm" \
    "swap_used_mb=512, at most 1 GB" "=== BEFORE ===" "=== AFTER ==="
has "summary.txt is the reader's" "$W/s-ok/summary.txt" "$GATES_OK" "VERDICT: PASS" \
    "Provenance: the sitting ran at $T_H, the freeze commit or a descendant, with the 7 frozen files as they are at $T_C"
has "env.txt records the commit and test_qmv_rows.cpp's hash, before and after (N2)" "$W/s-ok/env.txt" "commit=$T_H" \
    "$(cd "$T" && shasum -a 256 native/rt/tests/test_qmv_rows.cpp)"
check "env.txt holds the commit and the seven hashes twice" test "$(grep -c -e "^commit=$T_H$" -e '  native/rt/tests/test_qmv_rows.cpp$' "$W/s-ok/env.txt")" = 4
check "a clean sitting has no VOID.txt" test ! -e "$W/s-ok/VOID.txt"
want "the same dir again is refused" 2 sit "$W/fx-ok" "$RUNNER" "$W/s-ok" -- "already holds a sitting"

sitting "$W/fx-gru" gate-ru=8
want "an RU parity failure in the 8-bit gate: VOID, no timing, RU-NOT-BITWISE" 1 sit "$W/fx-gru" "$RUNNER" "$W/s-gru" -- \
    "VOID: gates 2 and 3, the harness's parity and planted faults at 8 bit, failed (exit 1)" \
    "no timed call: a gate failed" "VERDICT: RU-NOT-BITWISE"
calls "after a gate failure every gate still runs, and nothing else" "${GATE_CALLS[@]}"
check "no timing file after a gate failure" test -z "$(ls "$W/s-gru"/raw_samples_* "$W/s-gru"/parity_* 2>/dev/null)"
has "VOID.txt names the failed gate" "$W/s-gru/VOID.txt" "at 8 bit, failed (exit 1): see gate_harness_8bit.log" "!4 bit"
has "summary.txt holds the verdict of a VOID sitting" "$W/s-gru/summary.txt" "VERDICT: RU-NOT-BITWISE"

sitting "$W/fx-tr" test-r=4
want "test_qmv_rows failing: VOID" 1 sit "$W/fx-tr" "$RUNNER" "$W/s-tr" -- \
    "VOID: gate 1, test_qmv_rows, failed (exit 1): see gate_test_qmv_rows.log" "VERDICT: VOID"
calls "test_qmv_rows failing still runs both widths' gates, and nothing else" "${GATE_CALLS[@]}"

want "the harness stopping at 8 bit: VOID, and the 4-bit run is not started" 1 sit "$W/fx-ok" env QMV_SIT_STOP=8 "$RUNNER" "$W/s-st" -- \
    "VOID: the harness stopped (exit 1) at 8 bit; no later run was started" "VERDICT: VOID"
calls "nothing runs after the harness stops" "${GATE_CALLS[@]}" "m1_gate $W/s-st/gate.txt 60" "harness 8 timed"
has "harness.log keeps the stopped harness's stderr" "$W/s-st/harness.log" "planted fault was not refused: the test's stop at 8 bit"

sitting "$W/fx-tpf" ru-fails
want "the harness stopping on an RU parity failure in a timed run: VOID.txt, and the verdict RU-NOT-BITWISE (N5)" 1 \
    sit "$W/fx-tpf" "$RUNNER" "$W/s-tpf" -- \
    "VOID: the harness stopped (exit 1) at 4 bit on a parity failure in the timed run (PARITY-FAIL in harness.log); no later run was started" \
    "PARITY-FAIL timed run at 4 bit (harness.log): RU 16x1024 M=32: 1 rows, 2 outputs differ from Q1" "VERDICT: RU-NOT-BITWISE" "!t(1) us"
calls "the 8-bit run is timed, the 4-bit run stops on its parity" "${GATE_CALLS[@]}" "m1_gate $W/s-tpf/gate.txt 60" \
    "harness 8 timed" "harness 4 timed"
has "summary.txt holds RU-NOT-BITWISE" "$W/s-tpf/summary.txt" "VERDICT: RU-NOT-BITWISE"
sitting "$W/fx-tpr" r-fails
want "the harness stopping on an R parity failure in a timed run: VOID (N5)" 1 sit "$W/fx-tpr" "$RUNNER" "$W/s-tpr" -- \
    "VOID: the harness stopped (exit 1) at 8 bit on a parity failure in the timed run" "VERDICT: VOID" "!RU-NOT-BITWISE"
printf '// a change after the freeze\n' >> "$T/native/rt/tests/test_qmv_rows.cpp"
want "a sitting whose test_qmv_rows.cpp is not the frozen one: the reader refuses, no verdict (N2)" 2 sit "$W/fx-ok" "$RUNNER" "$W/s-pv" -- \
    "refused: the sitting ran native/rt/tests/test_qmv_rows.cpp with SHA-256" "!VERDICT"
G -C "$T" checkout -q -- native/rt/tests/test_qmv_rows.cpp
has "summary.txt holds the refusal" "$W/s-pv/summary.txt" "not the frozen file's"
want "a speed limit after the sitting: VOID" 1 sit "$W/fx-ok" env QMV_SIT_THERM="CPU_Speed_Limit = 80" "$RUNNER" "$W/s-th" -- \
    "VOID: therm_gate exit 1 after the sitting" "VERDICT: VOID" "!VERDICT: PASS"
has "VOID.txt names the thermal limit" "$W/s-th/VOID.txt" "therm_gate exit 1"

want "swap above 1 GB without the owner's words: refused before anything runs" 2 sit "$W/fx-ok" \
    env QMV_TEST_SWAP="total = 4096.00M  used = 2048.50M  free = 2047.50M" "$RUNNER" "$W/s-sw" -- "swap in use is 2048.5 MB, above 1 GB"
calls "nothing runs when the swap rule refuses"
want "swap above 1 GB on the owner's words: the sitting runs" 0 sit "$W/fx-ok" \
    env QMV_TEST_SWAP="total = 4096.00M  used = 3000.00M  free = 1096.00M" OM_SWAP_OVERRIDE="owner, 2026-12-18: go at 3 GB" \
    "$RUNNER" "$W/s-so" -- "VERDICT: PASS"
has "env.txt records the owner's words" "$W/s-so/env.txt" "swap_used_mb=3000, above 1 GB; started on the owner's override: owner, 2026-12-18: go at 3 GB"

want "m1_gate never passing: refused, nothing timed" 1 sit "$W/fx-ok" env QMV_SIT_M1=REFUSED "$RUNNER" "$W/s-m1" -- \
    "the gate never passed" "nothing was timed"
calls "after m1_gate refuses, no timed run" "${GATE_CALLS[@]}" "m1_gate $W/s-m1/gate.txt 60"
want "a dir m1_gate refused holds no sitting, so it runs again" 0 sit "$W/fx-ok" "$RUNNER" "$W/s-m1" -- "VERDICT: PASS"

want "--gates-only: the three gates, their logs, no timing" 0 sit "$W/fx-ok" "$RUNNER" --gates-only -- \
    "=== gate_test_qmv_rows.log" "=== gate_harness_8bit.log" "GATES-ONLY bits=4 done" \
    "gates: test_qmv_rows, and parity and planted faults at 8 and 4 bit, all passed"
calls "--gates-only calls the gates and nothing else" "${GATE_CALLS[@]}"
HM="$W/home/baselines/mlx-lm/lib/python3.12/site-packages/mlx"
mkdir -p "$HM/include/mlx" "$HM/lib"; : > "$HM/include/mlx/mlx.h"; : > "$HM/lib/libmlx.dylib"
want "--gates-only with OM_MLX_ROOT unset uses the default MLX" 0 sit "$W/fx-ok" env -u OM_MLX_ROOT HOME="$W/home" "$RUNNER" --gates-only -- \
    "all passed"
calls "test_qmv_rows is given the MLX the harness was built against (F6)" "run_tests test_qmv_rows OM_MLX_ROOT=$HM" \
    "harness 8 gates" "harness 4 gates"
sitting "$W/fx-g8" gate-faults=8
want "--gates-only with a failure at 8 bit: exit 1, and the 4-bit gate still runs" 1 sit "$W/fx-g8" "$RUNNER" --gates-only -- \
    "FAULTS bits=8 refused=5 of 6" "GATES-ONLY bits=4 done" "the harness's parity and planted faults at 8 bit, failed (exit 1)"
calls "--gates-only with a failure still calls every gate" "${GATE_CALLS[@]}"

echo "$pass passed, $fail failed"
[ "$fail" -eq 0 ]
