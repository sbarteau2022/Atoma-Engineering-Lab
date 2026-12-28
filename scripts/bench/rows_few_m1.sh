#!/usr/bin/env bash
# Packet ROWS-FEW (evidence/metal4/rows-few/PREREG.txt): whole steps of 2, 3 and 4 streams, and the prices of a draft's check, with each form of the
# kernel of 2 to 4 rows, the arms taking turns in one process.
# Provenance: written in this repository, 2026-12-28. Caller: .github/workflows/metal-few.yml. Reader: rows_few_read.py.
# Usage: OM_MLX_ROOT=<mlx> MODEL=<checkpoint folder> [ARMS="now again .."] [ROUNDS=5] scripts/bench/rows_few_m1.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 1 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -d "${MODEL:-}" ] || { sed -n 5p "$0" >&2; exit 2; }
mkdir -p "$1"; OUT=$(cd "$1" && pwd)
# The first 256 tokens of the four longest prompts, so that the streams of a pass start decoding together.
awk 'NF >= 800 { NF = 256; print; if (++n == 4) exit }' evidence/metal4/draft-on/prompts-2.txt > "$OUT/prompts.txt"
[ "$(wc -l < "$OUT/prompts.txt")" -eq 4 ]
export OM_STEP_PROMPTS=$OUT/prompts.txt OM_STEP_NEW=${NEW:-64} OM_STEP_MODEL=$MODEL OM_ROWS_ROUNDS=${ROUNDS:-5}
export OM_ROWS_ARMS=${ARMS:-now held narrow once narrow-once pairs pairs-once library again}
{ echo "commit=$(git rev-parse HEAD) prompts=$(git hash-object "$OUT/prompts.txt") arms=$OM_ROWS_ARMS rounds=$OM_ROWS_ROUNDS new=$OM_STEP_NEW"; uname -srm; } | tee "$OUT/env.txt"
cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency rows_turns -- --ignored --nocapture --test-threads=1 \
    2> "$OUT/stderr.txt" > "$OUT/said.jsonl" || { tail -20 "$OUT/stderr.txt" "$OUT/said.jsonl" >&2; exit 1; }
python3 -I scripts/bench/rows_few_read.py "$OUT/said.jsonl" | tee "$OUT/summary.txt"
