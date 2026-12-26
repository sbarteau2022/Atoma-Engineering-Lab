#!/usr/bin/env bash
# Provenance: written in this repository for the H-ROWS-SPILL question (ONE_MIND.md, ledger R-042), 2026-12-21.
#
# Builds native/rt/tools/rows_probe.mm with the Command Line Tools' clang (no Xcode) and runs it: every
# rt_qmv_rows pipeline for ROWS 1..16 at 4 and 8 bits, timed alone on the GPU, with its threadgroup limit.
# Usage: native/rt/tools/run_rows_probe.sh [OUT_DIR] [extra rows_probe arguments...]
#   OUT_DIR defaults to evidence/m1/rows-probe/<UTC timestamp>.
# Env: CXX (default clang++); OM_MLX_ROOT or MLX_ROOT naming an MLX 0.32.5 install whose include/ holds
#      mlx/backend/metal/kernels/utils.h (default vendor/mlx). Only those headers are read; nothing links MLX.
#      APPLEGPU_DIR: a checkout of dougallj/applegpu (read at 28dd804). When set, every pipeline's serialized binary
#      in OUT_DIR/archives is disassembled with its compiler_explorer.py (which builds its two helper tools with the
#      Command Line Tools on first use) and stack_store / stack_load instructions, the spill code, are counted into
#      rows_probe.csv with the highest rN register named. When unset, the columns say not_run and this is printed.
# Exit: 0 ok; 3 a pipeline's output did not match the CPU reference (times written, not evidence); other codes are
#      named on stderr as "rows_probe: error E_...".
set -euo pipefail

fail() {
    echo "run_rows_probe: error $1: $2" >&2
    exit "${3:-1}"
}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

[ "$(uname -s)" = Darwin ] || fail E_NOT_MACOS "needs macOS with a Metal GPU (uname -s is $(uname -s))"
CXX=${CXX:-clang++}
command -v "$CXX" >/dev/null 2>&1 || fail E_NO_COMPILER "$CXX not found; install the Command Line Tools (xcode-select --install)"
MLX=${OM_MLX_ROOT:-${MLX_ROOT:-vendor/mlx}}
UTILS="$MLX/include/mlx/backend/metal/kernels/utils.h"
[ -f "$UTILS" ] || fail E_NO_MLX_HEADERS "$UTILS missing; set OM_MLX_ROOT to the MLX install (include/ and lib/)"
# H-ROWS-SPILL is a question about the kernel R-042 timed (x_thread[ROWS][...], launched at up to 8 rows), not about
# the weight-stationary kernel that replaced it in b6880a8 (its cost is G3's timed question). The probe therefore
# reads that body from git at R-042's commit, whatever the checkout holds. ROWS_PROBE_COMMIT=HEAD probes the block
# kernel instead: pass `--arms served`, since it has no array for the half arm (E_HALF_VARIANT otherwise).
BODY_COMMIT=${ROWS_PROBE_COMMIT:-659464b}

MLX_VERSION="unknown"
if [ -f "$MLX/include/mlx/version.h" ]; then
    MLX_VERSION=$(grep -E 'define MLX_VERSION_(MAJOR|MINOR|PATCH)' "$MLX/include/mlx/version.h" | awk '{printf "%s.", $3}' | sed 's/\.$//')
fi
if [ "$MLX_VERSION" != "0.32.5" ]; then
    echo "run_rows_probe: warning: MLX headers are $MLX_VERSION, the served path was measured on 0.32.5" >&2
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT=${1:-evidence/m1/rows-probe/$STAMP}
shift || true
mkdir -p "$OUT" || fail E_OUT_DIR "cannot create $OUT"
HEADER="$OUT/rt_qmv_rows.$BODY_COMMIT.h"
git show "$BODY_COMMIT:native/rt/rt_qmv_rows.h" > "$HEADER" 2>/dev/null \
    || fail E_NO_KERNEL_HEADER "git show $BODY_COMMIT:native/rt/rt_qmv_rows.h failed (fetch the history: git fetch --unshallow)"

BUILD=${TMPDIR:-/tmp}/rows-probe-build
mkdir -p "$BUILD"
"$CXX" -std=c++17 -O2 -Wall -Wextra -fobjc-arc native/rt/tools/rows_probe.mm -o "$BUILD/rows_probe" \
    -framework Metal -framework Foundation || fail E_COMPILE "clang++ failed on native/rt/tools/rows_probe.mm"

GIT_HEAD=$(git rev-parse HEAD 2>/dev/null || echo unknown)
if [ "$GIT_HEAD" != unknown ] && [ -n "$(git status --porcelain -- native/rt 2>/dev/null)" ]; then
    GIT_HEAD="$GIT_HEAD-dirty"
fi

{
    echo "utc: $STAMP"
    echo "git_head: $GIT_HEAD"
    echo "kernel_body: native/rt/rt_qmv_rows.h at $BODY_COMMIT ($(git rev-parse "$BODY_COMMIT"), sha256 $(shasum -a 256 "$HEADER" | cut -d' ' -f1))"
    echo "os: $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    echo "hw: $(sysctl -n hw.model) $(sysctl -n machdep.cpu.brand_string) $(($(sysctl -n hw.memsize) / 1073741824))GB"
    echo "compiler: $("$CXX" --version | head -1)"
    echo "mlx_headers: $MLX ($MLX_VERSION)"
    echo "power: $(pmset -g batt | head -1)"
    echo "loadavg: $(sysctl -n vm.loadavg)"
    echo "archives: $OUT/archives"
    echo "applegpu: ${APPLEGPU_DIR:-unset}$( [ -n "${APPLEGPU_DIR:-}" ] && git -C "$APPLEGPU_DIR" rev-parse --short HEAD 2>/dev/null | sed 's/^/ at /')"
    echo "args: $*"
} > "$OUT/env.txt"

set +e
"$BUILD/rows_probe" --out "$OUT" --header "$HEADER" --mlx-include "$MLX/include" --git-head "$GIT_HEAD" \
    --archive-dir "$OUT/archives" "$@"
rc=$?
set -e
echo "loadavg_end: $(sysctl -n vm.loadavg)" >> "$OUT/env.txt"
if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
    fail E_PROBE_EXIT "rows_probe exited $rc (named error above)" "$rc"
fi

# ---- spill count from the compiled binaries (applegpu), joined into rows_probe.csv on archive_file (last column)
DIS="$OUT/disasm.csv"
echo "archive_file,stack_store,stack_load,max_gpr,status" > "$DIS"
if [ -z "${APPLEGPU_DIR:-}" ]; then
    echo "run_rows_probe: APPLEGPU_DIR unset: binaries not disassembled, stack_store/stack_load not counted" >&2
    DIS_NOTE="APPLEGPU_DIR unset: no disassembly; stack_store, stack_load and max_gpr are not_run"
else
    [ -f "$APPLEGPU_DIR/compiler_explorer.py" ] || fail E_APPLEGPU_MISSING "$APPLEGPU_DIR/compiler_explorer.py not found"
    command -v python3 >/dev/null 2>&1 || fail E_NO_PYTHON "python3 is needed by applegpu's compiler_explorer.py"
    make -s -C "$APPLEGPU_DIR/compiler_explorer_tools" >/dev/null || fail E_APPLEGPU_BUILD "make in $APPLEGPU_DIR/compiler_explorer_tools failed"
    mkdir -p "$OUT/disasm"
    export APPLEGPU_DIR OUT
    # One disassembly per binary, in parallel; each writes disasm/<archive>.txt and one CSV line to disasm/<archive>.row
    NCPU=$(sysctl -n hw.ncpu 2>/dev/null || echo 4)
    find "$OUT/archives" -name '*.metallib' -print0 | xargs -0 -n 1 -P "$NCPU" bash -c '
        f=$1; b=$(basename "$f"); t="$OUT/disasm/${b%.metallib}.txt"
        if python3 "$APPLEGPU_DIR/compiler_explorer.py" "$f" > "$t" 2>&1 && grep -q "shader" "$t"; then
            st=$(grep -c "stack_store" "$t" || true); ld=$(grep -c "stack_load" "$t" || true)
            mx=$(grep -oE "(^|[^A-Za-z0-9_])r[0-9]+" "$t" | grep -oE "[0-9]+$" | sort -n | tail -1)
            echo "$b,$st,$ld,${mx:-na},ok" > "$OUT/disasm/${b%.metallib}.row"
        else
            echo "$b,na,na,na,E_DISASM" > "$OUT/disasm/${b%.metallib}.row"
        fi' _ || fail E_DISASM_RUN "the disassembly loop failed"
    cat "$OUT"/disasm/*.row >> "$DIS" 2>/dev/null || true
    rm -f "$OUT"/disasm/*.row
    bad=$(grep -c ",E_DISASM$" "$DIS" || true)
    DIS_NOTE="applegpu $(git -C "$APPLEGPU_DIR" rev-parse --short HEAD 2>/dev/null || echo unknown): $(($(wc -l < "$DIS") - 1)) binaries, $bad not disassembled (E_DISASM; see disasm/)"
    [ "$bad" -eq 0 ] || echo "run_rows_probe: warning E_DISASM: $bad binaries did not disassemble, see $OUT/disasm/" >&2
fi
awk -F, -v OFS=, 'NR == FNR { if (FNR > 1) d[$1] = $2 OFS $3 OFS $4; next }
    FNR == 1 { print $0, "stack_store", "stack_load", "max_gpr"; next }
    { v = ($NF in d) ? d[$NF] : "not_run,not_run,not_run"; print $0, v }' "$DIS" "$OUT/rows_probe.csv" > "$OUT/rows_probe.csv.tmp"
mv "$OUT/rows_probe.csv.tmp" "$OUT/rows_probe.csv"

# The first ROWS with spill code, per arm, bits and shape (columns by name from the header).
{
    echo
    echo "== disassembly (stack_store / stack_load = spill code): $DIS_NOTE"
    awk -F, 'FNR == 1 { for (i = 1; i <= NF; i++) c[$i] = i; next }
        { k = $c["arm"] " bits " $c["bits"] " " $c["shape"]; if (!(k in seen)) { seen[k] = 1; order[++n] = k }
          s = $c["stack_store"]; r = $c["rows"] + 0
          if (s ~ /^[0-9]+$/ && s + 0 > 0 && (!(k in first) || r < first[k])) first[k] = r
          if (s ~ /^[0-9]+$/) counted[k] = 1
          line[k] = line[k] sprintf(" %d:%s/%s", r, s, $c["max_gpr"]) }
        END { for (i = 1; i <= n; i++) { k = order[i]
              printf "  %-28s first ROWS with stack_store: %s\n", k, (k in first) ? first[k] : ((k in counted) ? "none" : "not counted")
              printf "    rows:stack_store/max_gpr%s\n", line[k] } }' "$OUT/rows_probe.csv"
} >> "$OUT/summary.txt"
tail -n +1 "$OUT/summary.txt" | sed -n '/== disassembly/,$p'

case $rc in
    0) echo "run_rows_probe: done, results in $OUT (summary.txt, rows_probe.csv, samples.csv, disasm.csv)" ;;
    3) fail E_CHECK_MISMATCH "a pipeline's output did not match the CPU reference; see $OUT/summary.txt" 3 ;;
esac
