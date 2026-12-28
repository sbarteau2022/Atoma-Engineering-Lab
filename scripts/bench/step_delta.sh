#!/usr/bin/env bash
# PR-STEP-DELTA (evidence/metal4/step-delta/PREREG.txt), a probe branch only. After scripts/bench/qmv_tile_step.sh.
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<checkpoint> BASE=<commit> scripts/bench/step_delta.sh <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$1"; OUT=$(cd "$1" && pwd); W=$(mktemp -d)
clang++ -std=c++20 -O2 -Wall -Wextra -fobjc-arc -dynamiclib scripts/bench/gpu_clock.mm -framework Metal -framework Foundation -o "$W/clock.dylib"
git show 651cb11:ONE_MIND.md > "$W/text"
RT_SHARE=none "$PY" scripts/bench/rows_share_inproc.py --prompts "$MODEL" "$W/text" 4000 8 > "$W/ids"
# base is this tree with the executor of BASE.
git worktree add -q --detach "$W/base" HEAD
git -C "$W/base" checkout -q "$BASE" -- native/rt/rt_mlx_model_executor.cpp
if git -C "$W/base" diff --quiet HEAD; then echo "step_delta: base is delta" >&2; exit 1; fi
run() { # arm run
    local at=$PWD; [ "${1%-off}" = base ] && at=$W/base
    echo "$(date -u +%H:%M:%SZ) $1-r$2"
    (cd "$at" && env OM_HASH="$( [ "$1" = "${1%-off}" ] && echo on || echo off )" CARGO_TARGET_DIR="$W/target-${1%-off}" OM_STEP_STREAMS="1 8" OM_STEP_PIECE=64 OM_STEP_PAGE=64 OM_STEP_NEW=128 \
        OM_STEP_PROMPTS="$W/ids" OM_STEP_MODEL="$MODEL" RT_SHARE=none \
        CARGO_TARGET_AARCH64_APPLE_DARWIN_RUNNER="env DYLD_INSERT_LIBRARIES=$W/clock.dylib OM_GPU_CLOCK=$OUT/$1-r$2.gpu" \
        cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency step_stream -- \
        --ignored --nocapture --test-threads=1) 2> "$OUT/$1-r$2.stderr" > "$W/said" \
        || { tail -20 "$OUT/$1-r$2.stderr" "$W/said" >&2; exit 1; }
    grep chunk_ns "$W/said" > "$OUT/$1-r$2.jsonl"
    grep -q 'gpu_clock: on' "$OUT/$1-r$2.stderr"
}
ARMS=(base delta delta-off base-off)
for r in 1 2 3 4 5 6 7 8; do
    if [ $((r % 2)) = 1 ]; then for a in "${ARMS[@]}"; do run "$a" $r; done
    else for ((i = 3; i >= 0; i--)); do run "${ARMS[i]}" $r; done; fi
done
python3 -I - "$OUT" <<'PY'
import glob, json, sys
texts = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.jsonl")):
    for r in map(json.loads, open(f)):
        texts.setdefault((r["label"], r["stream"]), {}).setdefault(r["text"], []).append(f.rsplit("/", 1)[1][:-6])
assert len(texts) == 9, len(texts)
bad = {k: list(v.values()) for k, v in texts.items() if len(v) > 1}
print("tokens of all runs equal:", "NO " + str(bad) if bad else "yes (9 streams, 32 runs)")
PY
python3 -I scripts/bench/gpu_clock_read.py "$OUT" | tee "$OUT/summary.txt"
grep -q "GPU at work" "$OUT/summary.txt"
