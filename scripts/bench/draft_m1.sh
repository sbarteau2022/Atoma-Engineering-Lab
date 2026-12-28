#!/usr/bin/env bash
# Packet DRAFT-M1, stage 2 (evidence/metal4/draft-m1/PREREG.txt): takes the prices of a drafted step on this machine, then times replies
# with drafting off, copying, and the counted rule, and mlx-lm's, in process, three rounds, the order turned round in the second.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/draft-m1.yml up to commit 025311f3. Reader: draft_read.py.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<checkpoint folder> scripts/bench/draft_m1.sh 8bit|4bit <weights digest> <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 3 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -x "${PY:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 5p "$0" >&2; exit 2; }
mkdir -p "$3"; OUT=$(cd "$3" && pwd)
export OM_STEP_PROMPTS=$PWD/evidence/metal4/draft-m1/prompts.txt OM_STEP_NEW=256 OM_STEP_STOP="248044 248046" OM_STEP_MODEL=$MODEL
OURS=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency)
"${OURS[@]}" --no-run
{
    echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OM_STEP_PROMPTS")"; uname -srm
    "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'
} | tee "$OUT/env.txt"
cargo run --release --offline --quiet --manifest-path sandbox/mlx-executor/parity/Cargo.toml -- verify-time "$MODEL" "$2" \
    evidence/m1/paged-sdpa/token_ids_32784.u32 "$OUT/price.txt" "$1" "$(git rev-parse HEAD)" 20 vision_tower. > "$OUT/price.log"
PRICES=$(python3 -I scripts/bench/draft_read.py --prices "$OUT/price.txt")
echo "$PRICES" | tee "$OUT/prices.txt"
for r in 1 2 3; do
    [ $r = 2 ] && order="mlxlm counted lookup off" || order="off lookup counted mlxlm"
    for a in $order; do
        cmd=("${OURS[@]}" draft_stream -- --ignored --nocapture --test-threads=1)
        [ $a != mlxlm ] || cmd=("$PY" scripts/bench/draft_mlxlm.py "$MODEL" "$OM_STEP_PROMPTS")
        [ $a = counted ] && lane=counted:$PRICES || lane=$a
        echo "$(date -u +%H:%M:%SZ) $a-r$r"
        OM_STEP_DRAFT=$lane "${cmd[@]}" 2> "$OUT/$a-r$r.stderr" > "$OUT/said" || { tail -20 "$OUT/$a-r$r.stderr" "$OUT/said" >&2; exit 1; }
        grep '^{' "$OUT/said" > "$OUT/$a-r$r.jsonl"; rm "$OUT/said"
    done
done
python3 -I scripts/bench/draft_read.py "$1" "$OUT" | tee "$OUT/summary.txt"
