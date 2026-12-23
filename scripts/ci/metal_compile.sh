#!/usr/bin/env bash
# Provenance: written in this repository (2026-12-23, thread "Audit the repo and README adversarially").
# Compiles every kernel text run_metal_text.sh captured, with Apple's Metal compiler, on a Mac with Xcode.
# Usage: scripts/ci/metal_compile.sh <directory of .metal files> <MLX source tree at the pinned commit>
#
# The compiler runs offline, so any Mac does, Intel included: no Apple GPU is needed and no kernel is run. This
# proves that Apple's compiler accepts the text. It says nothing about values, pipeline limits or speed.
# Each text is compiled as MLX compiles it: MLX's own `utils` preamble, made by MLX's own script, then the kernel.
# Two planted breaks, the two that reached the M1 in December 2026, must be refused or the run fails.
set -euo pipefail
[ "$#" -eq 2 ] || { echo "usage: metal_compile.sh <text directory> <mlx source>" >&2; exit 2; }
text=$(cd "$1" && pwd)
mlx=$(cd "$2" && pwd)
MLX_COMMIT=cfc675e9e59cb6ee29a647cf8fe87ef844eff879 # v0.32.5
STD=${METAL_STD:-metal3.2}
[ "$(git -C "$mlx" rev-parse HEAD)" = "$MLX_COMMIT" ] || { echo "the MLX source is not v0.32.5 (want=$MLX_COMMIT)" >&2; exit 1; }
xcrun -sdk macosx metal --version
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

bash "$mlx/mlx/backend/metal/make_compiled_preamble.sh" "$work/jit" "${CXX:-c++}" "$mlx" utils ""
awk '/R"preamble\($/ { on = 1; next } /^\)preamble";$/ { on = 0 } on { print }' "$work/jit/utils.cpp" >"$work/utils.metal"
grep -q 'metal_stdlib' "$work/utils.metal" || { echo "MLX's utils preamble was not made" >&2; exit 1; }

compile() { # <kernel text> <log>
    { cat "$work/utils.metal"; echo '#line 1 "kernel"'; cat "$1"; } >"$2.metal"
    xcrun -sdk macosx metal -std="$STD" -w -c "$2.metal" -o "$2.air" >"$2.log" 2>&1
}
export -f compile
export work STD

one=$(find "$text" -name 'custom_kernel_rt_fx_requant_*.metal' | sort | head -1)
[ -n "$one" ] || { echo "no captured text to plant a break in (rt_fx_requant)" >&2; exit 1; }
plant() { # <what> <sed program> <words the compiler must say>
    sed "$2" "$one" >"$work/planted.txt"
    ! cmp -s "$one" "$work/planted.txt" || { echo "the planted break changed nothing: $1" >&2; exit 1; }
    if compile "$work/planted.txt" "$work/planted"; then echo "NOT REFUSED: $1" >&2; exit 1; fi
    grep -q "$3" "$work/planted.log" || { echo "refused for another reason: $1" >&2; cat "$work/planted.log" >&2; exit 1; }
    echo "refused as it must be: $1"
}
compile "$one" "$work/unplanted" || { echo "the text the breaks are planted in does not compile" >&2; cat "$work/unplanted.log" >&2; exit 1; }
plant "a local named half" 's/const int ex = e_x\[v\];/&  int half = 0;/' "half"
plant "a constant input cast to device" 's/const device int32_t\* e_x/const constant int32_t* e_x/; s/const int ex = e_x\[v\];/& const device int* c = (const device int*)e_x;/' "address space"

n=$(find "$text" -name '*.metal' | wc -l | tr -d ' ')
# One broken text goes through the same loop as the real ones, so a loop that compiles nothing cannot read as a pass.
mkdir "$work/in"
find "$text" -name '*.metal' -exec cp {} "$work/in/" \;
cp "$work/planted.txt" "$work/in/planted_break.metal"
find "$work/in" -name '*.metal' -print0 | xargs -0 -P "$(sysctl -n hw.ncpu)" -n 1 bash -c '
    b=$(basename "$1" .metal)
    if compile "$1" "$work/k.$b" && [ -s "$work/k.$b.air" ]; then touch "$work/k.$b.ok"; else touch "$work/k.$b.failed"; fi
    rm -f "$work/k.$b.metal" "$work/k.$b.air"' _
[ -e "$work/k.planted_break.failed" ] || { echo "the broken text in the loop was not refused" >&2; exit 1; }
rm "$work/k.planted_break.failed"
ok=$(find "$work" -maxdepth 1 -name 'k.*.ok' | wc -l | tr -d ' ')
for f in "$work"/k.*.failed; do
    [ -e "$f" ] || continue
    echo "DOES NOT COMPILE: $(basename "$f" .failed)"
    head -20 "${f%.failed}.log"
done
echo "$ok of $n kernel texts compile ($STD)"
[ "$n" -gt 0 ] && [ "$ok" -eq "$n" ]
