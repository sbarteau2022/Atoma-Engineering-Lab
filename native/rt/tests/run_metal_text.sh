#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-23, thread "Audit the repo and README adversarially").
# Writes the Metal text of every custom kernel the runtime launches, on Linux, without Metal.
# Usage: OM_MLX_ROOT=<mlx wheel's package directory> native/rt/tests/run_metal_text.sh <new or empty directory>
#
# The MLX suites are built with metal_text_capture.cpp between them and MLX's metal_kernel, and run: each launch
# writes the text MLX would hand to Apple's compiler and returns zeros. The suites' own checks therefore fail and
# their exit codes are not read (a crash or a hang is: it ends the capture). What decides this script is coverage:
# every kernel name passed to metal_kernel or gpu_kernel (rt_mlx_kernel.h) under native/rt must have been captured at least once.
# scripts/ci/metal_compile.sh compiles the directory on a Mac.
set -euo pipefail
[ "$#" -eq 1 ] || { echo "usage: run_metal_text.sh <directory for the .metal files>" >&2; exit 2; }
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
[ "$(uname -s)" = Linux ] || { echo "run_metal_text.sh runs on Linux (its link step is GNU ld's --wrap)" >&2; exit 2; }
: "${OM_MLX_ROOT:?run_metal_text.sh needs OM_MLX_ROOT, MLX CPU 0.32.5}"
for part in include/mlx/mlx.h lib/libmlx.so; do
    [ -f "$OM_MLX_ROOT/$part" ] || { echo "OM_MLX_ROOT does not hold MLX's C++ library (missing=$OM_MLX_ROOT/$part)" >&2; exit 1; }
done
mkdir -p "$1"
text=$(cd "$1" && pwd)
[ -z "$(ls -A "$text")" ] || { echo "the output directory is not empty (dir=$text)" >&2; exit 2; }

CXX=${CXX:-c++}
OUT_DIR=${OUT_DIR:-${TMPDIR:-/tmp}/rt-metal-text}
mkdir -p "$OUT_DIR"
SYMBOL=_ZN3mlx4core4fast12metal_kernelERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt6vectorIS7_SaIS7_EESE_S9_S9_bbRKNS1_14CompileOptionsE
FLAGS=(-std=c++20 -O1 -Wall -Wextra -Werror -pthread -DRT_TESTING -DRT_HAVE_MLX_EXECUTOR -DRT_MLX_DEVICE_CPU -DRT_METAL_TEXT
    -Inative/rt -Inative/rt/tests -isystem "$OM_MLX_ROOT/include")
LINK=(-L"$OM_MLX_ROOT/lib" -lmlx -Wl,-rpath,"$OM_MLX_ROOT/lib" -Wl,--wrap="$SYMBOL")
STEP="rt_engine.cpp rt_mlx_model_executor.cpp rt_paged_sdpa.cpp rt_reference_executor.cpp rt_position.cpp rt_attention_reference.cpp rt_page_pool.cpp rt_content_tag.cpp rt_snapshot_store.cpp rt_embed_pool.cpp rt_plan_validator.cpp rt_sha256.cpp"

for suite in test_qmv_rows test_mlx_pmath test_mlx_exact_qmv test_mlx_fx_qmv test_mlx_fx_ops test_mlx_fx_attn test_mlx_fx_gdn metal_text_paged test_mlx_step_program test_mlx_fx_step; do
    case "$suite" in metal_text_paged) srcs=rt_paged_sdpa.cpp ;; test_mlx_step_program | test_mlx_fx_step) srcs=$STEP ;; *) srcs="" ;; esac
    files=(native/rt/tests/metal_text_capture.cpp "native/rt/tests/$suite.cpp")
    for s in $srcs; do files+=("native/rt/$s"); done
    "$CXX" "${FLAGS[@]}" "${files[@]}" "${LINK[@]}" -o "$OUT_DIR/$suite"
    code=0
    RT_METAL_TEXT_DIR="$text" timeout 600 "$OUT_DIR/$suite" >"$OUT_DIR/$suite.log" 2>&1 || code=$?
    if [ "$code" -gt 1 ] || grep -q 'metal text capture:' "$OUT_DIR/$suite.log"; then
        tail -20 "$OUT_DIR/$suite.log" >&2
        echo "$suite did not finish its capture (exit=$code)" >&2
        exit 1
    fi
    # The paged driver checks its own calls, so its result does count.
    if [ "$suite" = metal_text_paged ] && [ "$code" -ne 0 ]; then cat "$OUT_DIR/$suite.log" >&2; exit 1; fi
    echo "$suite: $(find "$text" -name '*.metal' | wc -l) kernel texts so far"
done

python3 -I - "$text" <<'PY'
import pathlib, re, sys
got = [p.name for p in pathlib.Path(sys.argv[1]).glob("*.metal")]
want = {}
for path in sorted([*pathlib.Path("native/rt").glob("*.h"), *pathlib.Path("native/rt").glob("*.cpp"),
                    *pathlib.Path("native/rt/tests").glob("test_mlx_*.cpp")]):
    if path.name == "rt_mlx_kernel.h":
        continue  # gpu_kernel itself, which passes its caller's name on
    code = re.sub(r"//[^\n]*", "", path.read_text())
    for call in re.finditer(r"\b(?:metal|gpu)_kernel\s*\(\s*", code):
        name = re.match(r'"(\w+)"\s*(\+)?', code[call.end():])
        if not name:
            sys.exit(f"{path}: a metal_kernel or gpu_kernel call whose name is not written at the call; the coverage check cannot read it")
        # A name built at run time is a stem ("..._r" + the row count).
        want[name[1]] = (path, bool(name[2]))
if not want:
    sys.exit("no kernel call found under native/rt")
missing = 0
others = sorted(want, key=len, reverse=True)
for name, (path, stem) in sorted(want.items()):
    # The longest declared name a file begins with owns it: rt_qmv_rows does not count rt_qmv_rows_ru's texts.
    mine = [g for g in got if next((o for o in others if g.startswith("custom_kernel_" + o)), None) == name]
    print(f"  {len(mine):4d}  {name}{'*' if stem else ''}")
    if not mine:
        missing += 1
        print(f"NOT CAPTURED: {name} ({path}): no suite launches it, so nothing compiles it", file=sys.stderr)
print(f"{len(got)} kernel texts, {len(want)} kernels, {missing} not captured")
sys.exit(1 if missing else 0)
PY
