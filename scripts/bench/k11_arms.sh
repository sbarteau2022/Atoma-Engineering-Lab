#!/usr/bin/env bash
# Provenance: written in this repository for packet K-11 arms (a) and (b) (ONE_MIND.md 8.4.7), 2026-12-16.
# Arm (b), the CPU head share, and K-10's condense arms were removed (DEL-2); R-031 and R-032 reproduce at 3b735b7.
# bus_share.sh's sitting (same meter, gate, inputs, window and reader) with the arms of K-11 beside main's
# step and mlx-lm. Three rounds; every second round runs the arms in the reverse order.
# Usage: scripts/bench/k11_arms.sh <out dir> <our arms, as decode_loop.rs names them ...>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT="${1:?usage: k11_arms.sh <out dir> <arm ...>}"; shift
[ "$#" -gt 0 ] || { echo "refused: no arm named" >&2; exit 2; }
[ ! -e "$OUT/bus.log" ] || { echo "refused: $OUT already holds a sitting" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "refused: the tree is not clean" >&2; exit 2; }
mkdir -p "$OUT"
PY="$HOME/baselines/mlx-lm/bin/python"
P=sandbox/mlx-executor/parity
BIN=$P/target/release/sandbox-mlx-executor-parity
IDS=evidence/m1/paged-sdpa/token_ids_32784.u32
PROMPT=1024 NEW=256 ROUNDS=3
export OM_MLX_ROOT="${OM_MLX_ROOT:-$HOME/baselines/mlx-lm/lib/python3.12/site-packages/mlx}" HF_HUB_OFFLINE=1
(cd $P && CARGO_TARGET_DIR="$PWD/target" cargo build --offline --release)
METER="${TMPDIR:-/tmp}/bus_meter"
clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fobjc-arc scripts/bench/bus_meter.mm -framework Metal \
    -framework Foundation -o "$METER"
state() {
    echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sw_vers; uname -a; echo "commit=$(git rev-parse HEAD)"
    shasum -a 256 scripts/bench/bus_meter.mm scripts/bench/k11_arms.sh scripts/bench/bus_share_mlxlm.py "$BIN"
    "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'
    sysctl vm.loadavg vm.swapusage hw.memsize; pmset -g batt; pmset -g therm
}
scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed, see $OUT/gate.txt" >&2; exit 1; }
state BEFORE > "$OUT/env.txt"
"$METER" sample 20 > "$OUT/bus.log" &
SAMPLER=$!
trap 'kill $SAMPLER 2> /dev/null || true' EXIT
now() { "$PY" -I -c 'import time; print(time.clock_gettime_ns(time.CLOCK_UPTIME_RAW))'; }
run() { echo "arm $1"; shift; "$@"; kill -0 $SAMPLER || { echo "the meter stopped" >&2; exit 1; }; }
ARMS=("$@" mlx-lm)
{
    run known "$METER" known 4
    for r in $(seq $ROUNDS); do
        sleep 2; T=$(now); sleep 4; echo "arm idle"; echo "idle $T $(now)"
        for q in 8 4; do
            case $q in
                8) D=7c337305ca5f3e0bd72b1e44a7e76d1d73052ffbfddb85e071b24c232c509d93 ;;
                4) D=b4e3f20b0fa40db5736291506428343ad0c1ea2fb9a376472a8c6ef4d547e469 ;;
            esac
            M="$HOME/models/Qwen3.5-0.8B-${q}bit"
            for i in $(seq 0 $((${#ARMS[@]} - 1))); do
                [ $((r % 2)) -eq 1 ] || i=$((${#ARMS[@]} - 1 - i))
                a="${ARMS[$i]}"
                if [ "$a" = mlx-lm ]; then
                    run "mlx-lm-${q}bit" "$PY" -I -B scripts/bench/bus_share_mlxlm.py "$M" $IDS $PROMPT $NEW
                else
                    run "$a-${q}bit" $BIN decode "$M" $D $IDS $PROMPT $NEW "$a" - vision_tower.
                fi
            done
        done
    done
} > "$OUT/runs.log"
kill $SAMPLER; trap - EXIT
state AFTER >> "$OUT/env.txt"
RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
[ "$RC" -eq 0 ] || { echo "VOID: therm_gate exit $RC after the sitting" | tee "$OUT/VOID.txt" >&2; exit 1; }
python3 scripts/bench/bus_share.py "$OUT" "$1" > "$OUT/summary.txt"
cat "$OUT/summary.txt"
