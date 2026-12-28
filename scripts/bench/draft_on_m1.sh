#!/usr/bin/env bash
# Packet DRAFT-ON (evidence/metal4/draft-on/PREREG.txt): replies with drafting off and with the default, whose prices the engine measures as it
# opens, and mlx-lm's, in process, one stream and four, three rounds, the order turned round in the second.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/draft-m1.yml. Reader: draft_read.py.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<checkpoint folder> scripts/bench/draft_on_m1.sh 8bit|4bit <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 2 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -x "${PY:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 5p "$0" >&2; exit 2; }
mkdir -p "$2"; OUT=$(cd "$2" && pwd)
export OM_STEP_PROMPTS=$PWD/evidence/metal4/draft-on/prompts.txt OM_STEP_NEW=256 OM_STEP_STOP="248044 248046" OM_STEP_MODEL=$MODEL
OURS=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency)
"${OURS[@]}" --no-run
{
    echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OM_STEP_PROMPTS")"; uname -srm
    "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'
} | tee "$OUT/env.txt"
for r in 1 2 3; do
    [ $r = 2 ] && order="mlxlm counted off" || order="off counted mlxlm"
    for n in 1 4; do
        mkdir -p "$OUT/$n"
        for a in $order; do
            cmd=("${OURS[@]}" draft_stream -- --ignored --nocapture --test-threads=1)
            [ $a != mlxlm ] || cmd=("$PY" scripts/bench/draft_mlxlm.py "$MODEL" "$OM_STEP_PROMPTS")
            echo "$(date -u +%H:%M:%SZ) $n $a-r$r"
            OM_STEP_STREAMS=$n OM_STEP_DRAFT=$a "${cmd[@]}" 2> "$OUT/$n/$a-r$r.stderr" > "$OUT/said" ||
                { tail -20 "$OUT/$n/$a-r$r.stderr" "$OUT/said" >&2; exit 1; }
            grep '^{' "$OUT/said" > "$OUT/$n/$a-r$r.jsonl"; rm "$OUT/said"
        done
    done
done
python3 -I scripts/bench/draft_read.py default "$1" "$OUT" | tee "$OUT/summary.txt"
