#!/usr/bin/env bash
# Provenance: written in this repository for trial UPDATE-1 (ONE_MIND.md section 3.7.19), 2026-12-26.
# Trial UPDATE-1 (ONE_MIND 3.7.19): rules for when a harness may change itself, replayed
# on public recorded outcomes. Fetches the pinned files, checks them, builds the outcome
# table and runs the replay. No model runs. About five minutes, most of it the download.
#
# Usage: self_update.sh OUT [fit|test]      OUT gets the results; the data goes to OUT/data
# Needs python3 with pyarrow for the table (PY=/path/to/python).
set -euo pipefail
OUT=${1:?usage: self_update.sh OUT [fit|test]}
SIDE=${2:-test}
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd)
HF=https://huggingface.co/datasets
TB=$HF/yoonholee/terminalbench-trajectories/resolve/04e8940f5b6736a7ce8d22224fe2f2af74163ed2/data
SK=$HF/benchflow/skillsbench-leaderboard/resolve/f104580363a9642563593c475620196ecd36687d/analysis/skillsbench/v1.1/official-selected
mkdir -p "$OUT/data"

fetch() { # url file sha256
    [ -s "$OUT/data/$2" ] || curl -fsSL --retry 3 -o "$OUT/data/$2" "$1"
    echo "$3  $OUT/data/$2" | sha256sum -c --quiet || { echo "self_update: $2 is not the pinned file" >&2; exit 1; }
}
fetch "$TB/train-00000-of-00002.parquet" 0.parquet e95bc8dc9f3e1b2f3c6c383d0a060064205d87e93e9ac9541847d1c511effdfa
fetch "$TB/train-00001-of-00002.parquet" 1.parquet 00d61614054bedcbadda9974cef30fe1e07d1701e7126edfa210f99840ae99b2
fetch "$SK/selected_runs.jsonl" selected_runs.jsonl 54dbaff8fd8aae8a191dd734bcf8e9c8d088fb38d92e94088cc5453fd429205e

"$PY" -I "$HERE/self_update_replay.py" table "$OUT/data/0.parquet" "$OUT/data/1.parquet" "$OUT/data/table.tsv"
echo "5ebac81b283ff6bbd226d98fa8a796db4af4fa0d14062f2ebd4bf1d598436a1f  $OUT/data/table.tsv" | sha256sum -c --quiet
python3 -I "$HERE/self_update_replay.py" run "$OUT/data/table.tsv" "$SIDE" "$OUT/$SIDE.txt"
python3 -I "$HERE/self_update_replay.py" rare "$OUT/data/table.tsv" "$OUT/rare.txt"
python3 -I "$HERE/self_update_replay.py" skills "$OUT/data/selected_runs.jsonl" "$OUT/skills.txt"
