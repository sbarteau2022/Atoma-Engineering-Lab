#!/usr/bin/env bash
# Packet ROWS-FEW (evidence/metal4/rows-few/PREREG-2.txt): whole steps of 2, 3, 4 and 8 streams, and the prices of a draft's check, with rt_qmv_rows
# and with the kernel of few rows, the arms taking turns in one process.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/metal-few.yml. Reader: rows_few_read.py.
# Usage: OM_MLX_ROOT=<mlx> MODEL=<checkpoint folder> [ARMS="now few again"] [ROUNDS=10] scripts/bench/rows_few_m1.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 5p "$0" >&2; exit 2; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd)
# 256 tokens each of the four longest prompts, then the 256 that follow, so that the streams of a pass start decoding together.
P=evidence/metal4/draft-on/prompts-2.txt
{ awk 'NF >= 800 { NF = 256; print; if (++n == 4) exit }' $P
  awk 'NF >= 800 { s = $257; for (i = 258; i <= 512; i++) s = s " " $i; print s; if (++n == 4) exit }' $P; } > "$OUT/prompts.txt"
[ "$(awk 'NF == 256' "$OUT/prompts.txt" | wc -l)" -eq 8 ]
export OM_STEP_PROMPTS=$OUT/prompts.txt OM_STEP_NEW=${NEW:-64} OM_STEP_MODEL=$MODEL OM_ROWS_ROUNDS=${ROUNDS:-10}
export OM_ROWS_ARMS=${ARMS:-now few again}
{ echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OUT/prompts.txt") arms=$OM_ROWS_ARMS rounds=$OM_ROWS_ROUNDS new=$OM_STEP_NEW"; uname -srm; } | tee "$OUT/env.txt"
cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency rows_turns -- --ignored --nocapture --test-threads=1 \
    2> "$OUT/stderr.txt" > "$OUT/said.jsonl" || { tail -20 "$OUT/stderr.txt" "$OUT/said.jsonl" >&2; exit 1; }
python3 -I scripts/bench/rows_few_read.py "$OUT/said.jsonl" | tee "$OUT/summary.txt"
