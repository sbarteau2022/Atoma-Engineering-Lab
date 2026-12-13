#!/usr/bin/env bash
# M1 row-invariance scoping probe. Usage: scripts/bench/row_invariance.sh [--smoke] [--no-cost]
# Builds native/rt/tests/probe_row_invariance.cpp, waits for a quiet machine, takes the GPU lock
# (/tmp/rt-gpu-lock.sh, name m1) around the run and always releases it.
# Output: evidence/rt-m1/row_invariance.out (JSON lines + summary tables) and row_invariance.env.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH="$HOME/.cargo/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
MLX_ROOT=vendor/mlx; OUT=${TMPDIR:-/tmp}/rt-tests; mkdir -p "$OUT" evidence/rt-m1
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Inative/rt -isystem "$MLX_ROOT/include" \
    native/rt/tests/probe_row_invariance.cpp native/rt/rt_paged_sdpa.cpp native/rt/rt_qmv_rows.cpp -o "$OUT/probe_row_invariance" \
    -L"$MLX_ROOT/lib" -lmlx -Wl,-rpath,"$(cd "$MLX_ROOT/lib" && pwd)" 2>&1 | grep -v "ld: warning" || true
[ -x "$OUT/probe_row_invariance" ] || { echo "BUILD-FAILED"; exit 1; }

util() { ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | head -1 | cut -d= -f2; }
quiet() {
    local waited=0
    until pmset -g batt | awk 'NR==1' | grep -q "AC Power" \
        && awk -v l="$(sysctl -n vm.loadavg | awk '{print $2}')" 'BEGIN{exit !(l < 3.0)}' \
        && awk -v u="$(util)" 'BEGIN{exit !(u+0 < 10)}'; do
        [ $waited -ge 600 ] && { echo "ENV-INVALID: machine not quiet after 600 s"; return 1; }
        sleep 10; waited=$((waited + 10))
    done
}

sh /tmp/rt-gpu-lock.sh acquire m1
trap 'sh /tmp/rt-gpu-lock.sh release m1' EXIT
quiet
{
    echo "date_utc $(date -u +%FT%TZ)"; echo "os $(sw_vers | tr '\n' ' ')"; echo "cpu $(sysctl -n machdep.cpu.brand_string)"
    echo "power $(pmset -g batt | head -1)"; echo "loadavg $(sysctl -n vm.loadavg)"; echo "gpu_util_pct $(util)"
    echo "git $(git rev-parse --short HEAD) $(git branch --show-current)"; echo "cc $(clang++ --version | head -1)"
} > "${ROW_ENV:-evidence/rt-m1/row_invariance.env}"
"$OUT/probe_row_invariance" "$@" 2>&1 | tee "${ROW_OUT:-evidence/rt-m1/row_invariance.out}"
