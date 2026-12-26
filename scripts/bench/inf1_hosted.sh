#!/usr/bin/env bash
# Provenance: written in this repository, 2026-12-26, after scripts/bench/inf1_m1.sh. Consumer:
# .github/workflows/m1-throughput.yml. A DIAGNOSTIC on GitHub's hosted M1, never a ledger row: it is under no frozen
# block. It takes one round of PR-INF-1-M1d's cells, with that block's arms, order, client and prompts.
#   scripts/bench/inf1_hosted.sh <out dir> <round 0-4> <om-server> <mlx-lm venv> <models dir>
# What differs from inf1_m1.sh: a virtual M1 with 3 cores and 7 GB, a machine of its own for each round, and no power or
# GPU gate. Before each server it waits, at most 10 minutes, for a 1-minute load under 3.0, and writes down what it got.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
OUT="${1:?out dir}"; R="${2:?round}"; OURS="${3:?om-server}"; VENV="${4:?venv}"; MODELS="${5:?models}"; PORT=4811
[ ! -e "$OUT" ] || { echo "refused: $OUT exists" >&2; exit 2; }
if [ $((R % 2)) -eq 0 ]; then ARMS="now mlxlm" WIDTHS="8 4"; else ARMS="mlxlm now" WIDTHS="4 8"; fi
export HF_HUB_OFFLINE=1
mkdir -p "$OUT/servers" "$OUT/runs"; OUT=$(cd "$OUT" && pwd)
W=$(mktemp -d); PID=
cleanup() { [ -z "$PID" ] || kill "$PID" 2> /dev/null || true; rm -rf "$W"; }
trap cleanup EXIT
caffeinate -dims -w $$ &
git show 651cb11:ONE_MIND.md > "$W/prompts"
{
    echo "round=$R commit=$(git rev-parse HEAD)"; sw_vers; uname -srm
    sysctl hw.model hw.memsize hw.ncpu machdep.cpu.brand_string
    shasum -a 256 "$OURS" "$W/prompts" "$OM_MLX_ROOT"/lib/{libmlx.dylib,mlx.metallib} \
        "$MODELS"/Qwen3.5-0.8B-{8,4}bit/model.safetensors
    "$VENV/bin/python" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'
} > "$OUT/env.txt"
cat "$OUT/env.txt"
echo "UNCERTIFIED: this branch serves without a parity receipt on air64_v27 (om-intel certify_bound); a speed test only"
state() { echo "=== $1 ==="; date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.loadavg vm.swapusage; pmset -g therm || true
    ps -Aro pcpu=,rss=,comm= | awk 'NR <= 5'; }
settle() { # tag
    local load end=$((SECONDS + 600))
    while load=$(sysctl -n vm.loadavg | awk '{print $2}'); ! awk -v l="$load" 'BEGIN { exit !(l < 3.0) }'; do
        [ "$SECONDS" -lt "$end" ] || { echo "$1 NOT SETTLED load=$load" >> "$OUT/gate.txt"; return 0; }
        sleep 5
    done
    echo "$1 load=$load" >> "$OUT/gate.txt"
}
for q in $WIDTHS; do
    m="$MODELS/Qwen3.5-0.8B-${q}bit"
    for a in $ARMS; do
        tag="r$R-${q}bit-$a"; settle "$tag"
        state "before $tag" >> "$OUT/states.txt"; echo "$tag hosted runner" >> "$OUT/apps.txt"
        if [ "$a" = now ]; then MODEL="Qwen3.5-0.8B-${q}bit"
            cmd=("$OURS" --listen "127.0.0.1:$PORT" --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$OUT/runs/$tag")
        else MODEL=default_model
            cmd=("$VENV/bin/mlx_lm.server" --model "$m" --host 127.0.0.1 --port $PORT --prompt-cache-size 0)
        fi
        echo "$tag: ${cmd[*]}" >> "$OUT/commands.txt"
        "${cmd[@]}" > "$OUT/servers/$tag.log" 2>&1 & PID=$!
        for _ in $(seq 240); do
            nc -z 127.0.0.1 $PORT 2> /dev/null && break
            kill -0 "$PID" 2> /dev/null || { echo "$tag ended before it opened its port" >&2; tail -20 "$OUT/servers/$tag.log" >&2; exit 1; }
            sleep 0.5
        done
        ask() { python3 -I scripts/bench/inf1_client.py "$a" $PORT "$MODEL" "$W/prompts" "$1" "$2" "$tag $1 $2"; }
        ask 4000 warmup >> "$OUT/warmups.jsonl"
        for size in 4000 16000; do for n in 1 2 4; do ask $size $n >> "$OUT/raw.jsonl"; done; done
        state "after $tag" >> "$OUT/states.txt"
        RC=0; { pmset -g therm || true; } | scripts/bench/therm_gate.sh || RC=$?
        echo "$tag therm $RC" >> "$OUT/therm.txt"
        footprint "$PID" 2> /dev/null | grep phys_footprint | sed "s/^/$tag /" >> "$OUT/footprint.txt" \
            || echo "$tag no footprint" >> "$OUT/footprint.txt"
        kill "$PID" 2> /dev/null || true
        for _ in $(seq 240); do kill -0 "$PID" 2> /dev/null || break; sleep 0.5; done
        ! kill -0 "$PID" 2> /dev/null || { echo "$tag did not stop in 120 s" >&2; exit 1; }
        RC=0; wait "$PID" || RC=$?
        echo "$tag exit $RC" >> "$OUT/commands.txt"; PID=
        echo "$tag done"
    done
done
# Our run records, replayed by the binary that wrote them, after the last timed request.
BAD=0
for q in 8 4; do
    tag="r$R-${q}bit-now"; digest=$(sed -n 's/^om-server: manifest digest //p' "$OUT/servers/$tag.log")
    if "$OURS" verify-run --engine mlx --model "$MODELS/Qwen3.5-0.8B-${q}bit" --run-dir "$OUT/runs/$tag" \
        --manifest-digest "${digest:-none}" > "$W/verify" 2>&1; then V=verified; else V=FAILED; BAD=1; fi
    echo "$tag $V $(tail -1 "$W/verify")" | tee -a "$OUT/verify-run.txt"
done
[ "$BAD" -eq 0 ]
