#!/usr/bin/env bash
# Packet DRAFT-ON, the third timing (evidence/metal4/draft-on/PREREG-3.txt): replies with drafting off, with the server's default as the engine opens
# it, and off again, the three taking turns on every prompt in one process. 8 bit: three rounds with one stream, five with four. 4 bit: three with one.
# The first timing, each arm a process: this file at commit b32f7822. The second, with mlx-lm beside it: at 0bca62fe.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/draft-m1.yml. Reader: draft_read.py.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx> MODEL=<checkpoint folder> scripts/bench/draft_on_m1.sh 8bit|4bit <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 2 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -x "${PY:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 6p "$0" >&2; exit 2; }
mkdir -p "$2"; OUT=$(cd "$2" && pwd)
export OM_STEP_PROMPTS=$PWD/evidence/metal4/draft-on/prompts-2.txt OM_STEP_NEW=256 OM_STEP_STOP="248044 248046" OM_STEP_MODEL=$MODEL
OURS=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency)
"${OURS[@]}" --no-run
{
    echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OM_STEP_PROMPTS")"; uname -srm
    "$PY" -I -c 'import mlx.core as mx; print("mlx", mx.__version__, mx.device_info())'
} | tee "$OUT/env.txt"
for r in 1 2 3 4 5; do
    for n in 1 4; do
        case $1-$n-$r in 8bit-4-* | *-1-[123]) ;; *) continue ;; esac
        mkdir -p "$OUT/$n"
        echo "$(date -u +%H:%M:%SZ) $n r$r"
        OM_STEP_STREAMS=$n OM_STEP_DRAFT="off default off" "${OURS[@]}" draft_stream -- --ignored --nocapture --test-threads=1 \
            2> "$OUT/$n/ours-r$r.stderr" > "$OUT/said" || { tail -20 "$OUT/$n/ours-r$r.stderr" "$OUT/said" >&2; exit 1; }
        grep '^{' "$OUT/said" > "$OUT/$n/ours-r$r.jsonl"; rm "$OUT/said"
    done
done
python3 -I scripts/bench/draft_read.py turns "$1" "$OUT" | tee "$OUT/summary.txt"
