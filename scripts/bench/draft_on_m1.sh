#!/usr/bin/env bash
# Packet DRAFT-ON, the second timing (evidence/metal4/draft-on/PREREG-2.txt): replies with drafting off, with the default, whose prices the engine
# measures as it opens, and off again, the three taking turns on every prompt in one process; mlx-lm's beside them. One stream, seven rounds, and
# four, three rounds; mlx-lm in the first three of each. The first timing gave each arm a process: this file at commit b32f7822.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/draft-m1.yml. Reader: draft_read.py.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<checkpoint folder> scripts/bench/draft_on_m1.sh 8bit|4bit <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 2 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -x "${PY:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 6p "$0" >&2; exit 2; }
mkdir -p "$2"; OUT=$(cd "$2" && pwd)
export OM_STEP_PROMPTS=$PWD/evidence/metal4/draft-on/prompts-2.txt OM_STEP_NEW=256 OM_STEP_STOP="248044 248046" OM_STEP_MODEL=$MODEL
OURS=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency)
"${OURS[@]}" --no-run
{
    echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OM_STEP_PROMPTS")"; uname -srm
    "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'
} | tee "$OUT/env.txt"
for r in 1 2 3 4 5 6 7; do
    for n in 1 4; do
        [ $r -le 3 ] || [ $n = 1 ] || continue
        mkdir -p "$OUT/$n"
        for a in ours mlxlm; do
            cmd=("${OURS[@]}" draft_stream -- --ignored --nocapture --test-threads=1)
            if [ $a = mlxlm ]; then
                [ $r -le 3 ] || continue
                cmd=("$PY" scripts/bench/draft_mlxlm.py "$MODEL" "$OM_STEP_PROMPTS")
            fi
            echo "$(date -u +%H:%M:%SZ) $n $a-r$r"
            OM_STEP_STREAMS=$n OM_STEP_DRAFT="off counted off" "${cmd[@]}" 2> "$OUT/$n/$a-r$r.stderr" > "$OUT/said" ||
                { tail -20 "$OUT/$n/$a-r$r.stderr" "$OUT/said" >&2; exit 1; }
            grep '^{' "$OUT/said" > "$OUT/$n/$a-r$r.jsonl"; rm "$OUT/said"
        done
    done
done
python3 -I scripts/bench/draft_read.py turns "$1" "$OUT" | tee "$OUT/summary.txt"
