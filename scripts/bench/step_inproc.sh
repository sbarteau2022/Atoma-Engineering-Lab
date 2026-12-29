#!/usr/bin/env bash
# Both engines in process, where om-server does not attach (a virtual Apple GPU has no row in its kernel registry):
# ours by the test `step_stream` of crates/om-drive, mlx-lm's by rows_share_inproc.py, on the same token ids.
# Provenance: written in this repository, 2026-12-26. Readers: rows_share.py, ttft_pieces.py.
#   share  each part of a decode step computed twice, at 1, 4 and 8 streams (evidence/metal4/share-m1/PREREG.txt)
#   ttft   the first token by the length of a prompt's pieces, one stream (evidence/metal4/ttft-m1/PREREG.txt)
#   out    the step with a part left out, and with MLX's memory kept resident or not (evidence/metal4/out-m1/PREREG.txt)
#   floor  the step with the run record's state hash left out, and with MLX's command buffers left whole (evidence/metal4/floor-m1/PREREG.txt)
#   ledger the step's stages and the bytes held, from a journaled run's own times log (evidence/times/step-ledger/PREREG-M1.txt)
#   record the driver's `record` stage by part, with the state read and left unread (evidence/metal4/record-m1/PREREG.txt)
#   pass   the engine's pass with no step run ahead, by the engine's own clocks (evidence/metal4/pass-m1/PREREG.txt)
#   parts  that pass with a part left out, the record out of the way (evidence/metal4/parts-m1/PREREG.txt)
#   gdn    that pass with a recurrence kernel for one token, and with matrices grouped (evidence/metal4/gdn-m1/PREREG.txt)
#   gdn1   the same at 1 stream alone, served against packed, in nine rounds (evidence/metal4/gdn-m1/PREREG-1.txt)
#   tile   the served row kernel, MLX's own product and a full tile of 8 rows in the step (evidence/metal4/tile-m1/PREREG.txt)
#   states a step that proves the whole state and page, against one that proves what it added (evidence/metal4/state-add/PREREG.txt)
# Usage: OM_MLX_ROOT=<mlx> PY=<python with mlx-lm> MODEL=<.../Qwen3.5-0.8B-8bit> scripts/bench/step_inproc.sh share|ttft|tile|out|floor|ledger|record|pass|parts|gdn|gdn1|states <out dir>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
[ $# = 2 ] && [ -n "${OM_MLX_ROOT:-}" ] && [ -x "${PY:-}" ] && [ -d "${MODEL:-}" ] || { grep -m1 '^# Usage' "$0" >&2; exit 2; }
WIDTH=${MODEL##*-} STREAMS=${STREAMS:-"1 4 8"} PIECES=${PIECES:-"64 256 512 1024"} SIZES=${SIZES:-"4000 16000"}
mkdir -p "$2"; OUT=$(cd "$2" && pwd); W=$(mktemp -d); TREE=$PWD
trap '[ ! -e "$W/tree" ] || git worktree remove --force "$W/tree"; rm -rf "$W"' EXIT
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$W/target}
git show 651cb11:ONE_MIND.md > "$W/text"
ids() { RT_SHARE=none "$PY" scripts/bench/rows_share_inproc.py --prompts "$MODEL" "$W/text" "$1" "$2" > "$W/ids-$1"; }
{
    echo "commit=$(git rev-parse HEAD) patch=$(git hash-object scripts/bench/rows_share.patch) tile=$(git hash-object scripts/bench/rows_tile.patch) out=$(git hash-object scripts/bench/step_out.patch)"; uname -srm
    "$PY" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__, mx.device_info())'
} > "$OUT/env.txt"

one() { # name engine ids part streams piece new
    local cmd=("$PY" "$TREE/scripts/bench/$([ "$1" = "${1#mlxlm-}" ] && echo rows_share_inproc || echo step_out_mlxlm).py" "$MODEL" "$3")
    [ "$2" = mlxlm ] || cmd=(cargo test --release --offline --quiet -p om-drive --features om-drive/mlx --test mlx_residency
        step_stream -- --ignored --nocapture --test-threads=1)
    echo "$(date -u +%H:%M:%SZ) $1"
    RT_SHARE=$4 OM_STEP_STREAMS=$5 OM_STEP_PIECE=$6 OM_STEP_PAGE=$6 OM_STEP_NEW=$7 OM_STEP_PROMPTS=$3 OM_STEP_MODEL=$MODEL \
        "${cmd[@]}" 2> "$OUT/$1.stderr" > "$W/said" || { tail -20 "$OUT/$1.stderr" "$W/said" >&2; exit 1; }
    grep chunk_ns "$W/said" > "$OUT/$1.jsonl"
}

if [ "$1" = share ]; then
    # Ours is built with the probe's patch in a tree of its own; the patch is never on main.
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/rows_share.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    PARTS=(${PARTS:-none matrices head attention recurrence rotation convolution all})
    for r in 1 2; do
        order=("${PARTS[@]}")
        [ $r = 1 ] || for ((i = 0; i < ${#PARTS[@]}; i++)); do order[i]=${PARTS[${#PARTS[@]} - 1 - i]}; done
        for p in "${order[@]}"; do for e in ours mlxlm; do
            [ $e = ours ] && piece=64 || piece=2048
            one "$WIDTH-$e-r$r-$p" $e "$W/ids-${BYTES:-4000}" "$p" "$STREAMS" $piece "${NEW:-128}"
            grep -q "RT_SHARE part=$p " "$OUT/$WIDTH-$e-r$r-$p.stderr" || { echo "$e did not say it repeated $p" >&2; exit 1; }
        done; done
    done
    cd "$TREE"
    [ "${#PARTS[@]}" -lt 8 ] || python3 -I scripts/bench/rows_share.py "$OUT" | tee "$OUT/summary.txt"
elif [ "$1" = tile ]; then
    "$PY" scripts/bench/rows_tile_bits.py "$MODEL" | tee "$OUT/bits.txt"
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/rows_tile.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    for r in 1 2 3 4; do
        [ $((r % 2)) = 1 ] && order="served library tile mlxlm" || order="mlxlm tile library served"
        for a in $order; do
            [ $a = mlxlm ] && e=mlxlm piece=2048 || e=ours piece=64
            OM_ROWS=$a one "$a-r$r" $e "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-128}"
            [ $a = mlxlm ] || grep -q "OM_ROWS arm=$a\$" "$OUT/$a-r$r.stderr" || { echo "ours did not say its arm is $a" >&2; exit 1; }
        done
    done
    cd "$TREE"
    python3 -I scripts/bench/rows_tile_read.py "$OUT" | tee "$OUT/summary.txt"
elif [ "$1" = out ]; then
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_out.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    ARMS=(ours-served mlxlm-served ours-wired mlxlm-unwired ours-states mlxlm-states ours-recurrence mlxlm-recurrence
        ours-attention mlxlm-attention ours-bare mlxlm-bare)
    run() { # arm run
        [ "${1%%-*}" = ours ] && piece=64 || piece=2048
        OM_OUT=${1#*-} one "$1-r$2" "${1%%-*}" "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-128}"
        grep -q "OM_OUT arm=${1#*-}\$" "$OUT/$1-r$2.stderr" || { echo "$1 did not say its arm" >&2; exit 1; }
    }
    for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
        [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
    done; done
    # The host's part of our step. It counts the graph's nodes too, so its times are read by themselves.
    mkdir -p "$OUT/host"
    OM_OUT_PROFILE=1 run ours-served 0 && mv "$OUT"/ours-served-r0.* "$OUT/host/"
    cd "$TREE"
    { for e in ours mlxlm; do
        [ $e = ours ] && w=wired || w=unwired
        python3 -I scripts/bench/rows_tile_read.py "$OUT" $e-served $e-$w $e-states $e-recurrence $e-attention $e-bare
    done; python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-served mlxlm-served; } | tee "$OUT/summary.txt"
elif [ "$1" = floor ]; then
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_floor.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    ARMS=(ours-served mlxlm-served ours-cap mlxlm-cap ours-nohash ours-nolease)
    run() { # arm run
        [ "${1%%-*}" = ours ] && piece=64 || piece=2048
        # MLX reads the size at which it ends a command buffer once, when the process opens the device.
        unset MLX_MAX_MB_PER_BUFFER; [ "${1#*-}" != cap ] || export MLX_MAX_MB_PER_BUFFER=1000
        OM_OUT=served OM_FLOOR=${1#*-} one "$1-r$2" "${1%%-*}" "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-128}"
        [ "${1%%-*}" != ours ] || grep -q "OM_FLOOR arm=${1#*-}\$" "$OUT/$1-r$2.stderr" || { echo "$1 did not say its arm" >&2; exit 1; }
    }
    for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
        [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
    done; done
    cd "$TREE"
    { python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-served ours-cap ours-nohash ours-nolease
      python3 -I scripts/bench/rows_tile_read.py "$OUT" mlxlm-served mlxlm-cap
      python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-served mlxlm-served ours-nolease; } | tee "$OUT/summary.txt"
elif [ "$1" = record ]; then
    # PR-RECORD-M1: the floor patch's arms with a times log, and `record` split by part (step_record.patch, over it).
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_floor.patch" "$TREE/scripts/bench/step_record.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    for r in 1 2 3; do
        [ $((r % 2)) = 1 ] && order="served nolease" || order="nolease served"
        for a in $order; do
            export OM_STEP_RUN_DIR="$OUT/runs/$a-r$r"
            OM_FLOOR=$a one "ours-$a-r$r" ours "$W/ids-${BYTES:-4000}" none "$STREAMS" 64 "${NEW:-160}"
            grep -q "OM_FLOOR arm=$a\$" "$OUT/ours-$a-r$r.stderr" || { echo "ours-$a did not say its arm" >&2; exit 1; }
        done
    done
    unset OM_STEP_RUN_DIR
    { for a in served nolease; do for r in 1 2 3; do
        echo "== $a, run $r: record by part, one line a width in the order run ($STREAMS streams)"
        grep OM_RECORD_SPLIT "$OUT/ours-$a-r$r.stderr"
        for n in $STREAMS; do
            echo "== $a, run $r, $n streams"
            cargo run --release --offline --quiet -p om-report -- times "$OUT/runs/$a-r$r/streams-$n"
        done
      done; done; } > "$OUT/ledger.txt"
    for d in "$OUT"/runs/*/streams-*; do find "$d" -type f ! -name times.log -delete; done
    cd "$TREE"
    { cat "$OUT/ledger.txt"; python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-served ours-nolease; } | tee "$OUT/summary.txt"
elif [ "$1" = pass ]; then
    # PR-PASS-M1: the floor patch only, for its arm that leaves the state unread. With no step run ahead the engine's
    # call is the whole pass and its own line splits it (RT_PROFILE: build, encode, wait, write-back, host CPU, nodes).
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_floor.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    ARMS=(ours-served ours-alone ours-bare mlxlm-served)
    run() { # arm run
        [ "${1%%-*}" = ours ] && piece=64 || piece=2048
        unset OM_STEP_OVERLAP; [ "$1" = ours-served ] || export OM_STEP_OVERLAP=0
        local floor=served; [ "$1" != ours-bare ] || floor=nolease
        OM_FLOOR=$floor one "$1-r$2" "${1%%-*}" "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-160}"
        [ "${1%%-*}" != ours ] || grep -q "OM_FLOOR arm=$floor\$" "$OUT/$1-r$2.stderr" || { echo "$1 did not say its arm" >&2; exit 1; }
        [ "${1%%-*}" != ours ] || grep -q "OM_STEP overlap=$([ "$1" = ours-served ] && echo 1 || echo 0) " "$OUT/$1-r$2.stderr" ||
            { echo "$1 did not say whether a step ran ahead" >&2; exit 1; }
    }
    for r in 1 2 3; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
        [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
    done; done
    # The engine's own line counts the graph's nodes, which costs time: these runs are read for the split only.
    mkdir -p "$OUT/profile"
    for a in ours-served ours-bare; do
        OM_STEP_PROFILE=1 run $a 0
        grep RT_PROFILE "$OUT/$a-r0.stderr" > "$OUT/profile/$a.txt"; rm "$OUT/$a-r0.stderr"; mv "$OUT/$a-r0.jsonl" "$OUT/profile/"
    done
    unset OM_STEP_OVERLAP
    cd "$TREE"
    { python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-served ours-alone ours-bare mlxlm-served
      python3 -I scripts/bench/step_pass_read.py "$OUT/profile"; } | tee "$OUT/summary.txt"
elif [ "$1" = parts ]; then
    # PR-PARTS-M1: PR-OUT-M1's arms as PR-PASS-M1 times a pass: no step run ahead and the state not read.
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_floor.patch" "$TREE/scripts/bench/step_out.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    export OM_STEP_OVERLAP=0 OM_FLOOR=nolease
    ARMS=(served matrices recurrence attention bare)
    for r in 1 2 3; do
        order=("${ARMS[@]}")
        [ $((r % 2)) = 1 ] || for ((i = 0; i < ${#ARMS[@]}; i++)); do order[i]=${ARMS[${#ARMS[@]} - 1 - i]}; done
        for a in "${order[@]}"; do for e in ours mlxlm; do
            [ $e = ours ] && piece=64 || piece=2048
            OM_OUT=$a one "$e-$a-r$r" $e "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-128}"
            grep -q "OM_OUT arm=$a\$" "$OUT/$e-$a-r$r.stderr" || { echo "$e did not say its arm is $a" >&2; exit 1; }
            [ $e = mlxlm ] || { grep -q "OM_FLOOR arm=nolease\$" "$OUT/$e-$a-r$r.stderr" &&
                grep -q "OM_STEP overlap=0 " "$OUT/$e-$a-r$r.stderr"; } || { echo "ours ran a step ahead or read the state" >&2; exit 1; }
        done; done
    done
    unset OM_STEP_OVERLAP OM_FLOOR
    cd "$TREE"
    for e in ours mlxlm; do
        python3 -I scripts/bench/rows_tile_read.py "$OUT" $e-served $e-matrices $e-recurrence $e-attention $e-bare
    done | tee "$OUT/summary.txt"
elif [ "$1" = gdn ] || [ "$1" = gdn1 ]; then
    # PR-GDN-M1, timed as PR-PARTS-M1: no step run ahead and the state not read.
    git worktree add -q --detach "$W/tree" HEAD
    git -C "$W/tree" apply "$TREE/scripts/bench/step_floor.patch" "$TREE/scripts/bench/step_gdn.patch"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    cd "$W/tree"
    ARMS=(served serial packed grouped both mlxlm-served) ROUNDS=3
    [ "$1" = gdn ] || { ARMS=(served packed) ROUNDS=9 STREAMS=1 NEW=${NEW:-512}; }
    run() { # arm run
        local e=ours piece=64
        [ "$1" != mlxlm-served ] || e=mlxlm piece=2048
        # MLX picks its recurrence kernel once, when the process first uses it.
        unset MLX_GATED_DELTA_CHUNK; [ "$1" != serial ] || export MLX_GATED_DELTA_CHUNK=1
        OM_OUT=served OM_STEP_OVERLAP=0 OM_FLOOR=nolease OM_GDN=$1 one "$1-r$2" $e "$W/ids-${BYTES:-4000}" none "$STREAMS" $piece "${NEW:-128}"
        [ $e = mlxlm ] || { grep -q "OM_GDN arm=$1\$" "$OUT/$1-r$2.stderr" && grep -q "OM_FLOOR arm=nolease\$" "$OUT/$1-r$2.stderr" &&
            grep -q "OM_STEP overlap=0 " "$OUT/$1-r$2.stderr"; } || { echo "$1 did not say its arm" >&2; exit 1; }
    }
    # The first round was the slowest at 1 stream: gdn1 runs one more before it, which is not read.
    [ "$1" = gdn ] || for a in "${ARMS[@]}"; do run "$a" 0; rm "$OUT/$a-r0".*; done
    for ((r = 1; r <= ROUNDS; r++)); do for ((i = 0; i < ${#ARMS[@]}; i++)); do
        [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
    done; done
    cd "$TREE"
    { grep -h "OM_GDN check" "$OUT/packed-r1.stderr"
      python3 -I scripts/bench/rows_tile_read.py "$OUT" "${ARMS[@]}"
      [ "$1" = gdn ] || python3 -I scripts/bench/rows_pairs_read.py "$OUT" served packed; } | tee "$OUT/summary.txt"
elif [ "$1" = states ]; then
    # PR-STATE-ADD. No patch. `main` is the commit before the packet, in a tree of its own; `leaves` is this tree
    # recording as before it, `added` as it does now; each with no journal and with one at every step.
    git worktree add -q --detach "$W/tree" "${BASE:?BASE names the commit before the packet}"
    ids "${BYTES:-4000}" "${STREAMS##* }"
    ARMS=(main-plain leaves-plain added-plain main-journal leaves-journal added-journal)
    # Each tree builds in a folder of its own: in one, cargo took the first tree's native library for the second's.
    BUILT=$CARGO_TARGET_DIR
    run() { # arm run
        cd "$TREE"; export CARGO_TARGET_DIR=$BUILT; [ "${1%-*}" != main ] || { cd "$W/tree"; export CARGO_TARGET_DIR=$BUILT/main; }
        unset OM_STEP_RUN_DIR; [ "${1#*-}" = plain ] || export OM_STEP_RUN_DIR="$OUT/runs/${1%-*}-r$2"
        OM_STEP_STATES=${1%-*} one "$1-r$2" ours "$W/ids-${BYTES:-4000}" none "$STREAMS" 64 "${NEW:-160}"
        case $1 in main-*) said= ;; leaves-*) said=Leaves ;; *) said=Added ;; esac
        [ -z "$said" ] || grep -q "OM_STEP states=$said\$" "$OUT/$1-r$2.stderr" || { echo "$1 did not say its arm" >&2; exit 1; }
    }
    # The first round is the slowest: one more is run before it, which is not read.
    for a in "${ARMS[@]}"; do run "$a" 0; rm "$OUT/$a-r0".*; done; rm -rf "$OUT/runs"
    for r in 1 2 3 4; do for ((i = 0; i < ${#ARMS[@]}; i++)); do
        [ $((r % 2)) = 1 ] && run "${ARMS[i]}" $r || run "${ARMS[${#ARMS[@]} - 1 - i]}" $r
    done; done
    unset OM_STEP_RUN_DIR; cd "$TREE"; export CARGO_TARGET_DIR=$BUILT
    { for a in main leaves added; do for r in 1 2 3 4; do for n in $STREAMS; do
        echo "== $a, run $r, $n streams"
        cargo run --release --offline --quiet -p om-report -- times "$OUT/runs/$a-r$r/streams-$n"
      done; done; done; } > "$OUT/ledger.txt"
    for d in "$OUT"/runs/*/streams-*; do find "$d" -type f ! -name times.log -delete; done
    { cat "$OUT/ledger.txt"
      python3 -I scripts/bench/rows_tile_read.py "$OUT" main-plain leaves-plain added-plain
      python3 -I scripts/bench/rows_tile_read.py "$OUT" main-journal leaves-journal added-journal; } | tee "$OUT/summary.txt"
elif [ "$1" = ledger ]; then
    # No patch: the tree as it is. A journaled run and a run with no run directory by turns, three of each.
    ids "${BYTES:-4000}" "${STREAMS##* }"
    for r in 1 2 3; do
        [ $((r % 2)) = 1 ] && order="ours-plain ours-journaled" || order="ours-journaled ours-plain"
        for a in $order; do
            unset OM_STEP_RUN_DIR; [ $a = ours-plain ] || export OM_STEP_RUN_DIR="$OUT/runs/r$r"
            one "$a-r$r" ours "$W/ids-${BYTES:-4000}" none "$STREAMS" 64 "${NEW:-160}"
        done
    done
    unset OM_STEP_RUN_DIR
    { for r in 1 2 3; do for n in $STREAMS; do
        echo "== run $r, $n streams"
        cargo run --release --offline --quiet -p om-report -- times "$OUT/runs/r$r/streams-$n"
      done; done; } > "$OUT/ledger.txt"
    # The records are prompt token ids and logs of megabytes: the times logs and the tables are what is kept.
    for d in "$OUT"/runs/r*/streams-*; do find "$d" -type f ! -name times.log -delete; done
    { cat "$OUT/ledger.txt"; python3 -I scripts/bench/rows_tile_read.py "$OUT" ours-plain ours-journaled; } | tee "$OUT/summary.txt"
else
    for s in $SIZES; do ids "$s" 1; done
    for r in 1 2 3; do for s in $SIZES; do for p in $PIECES 2048; do for e in ours mlxlm; do
        # Our page is a power of two up to 1024 (rt_paged_sdpa.h), so ours has no arm at 2048.
        [ "$e-$p" = ours-2048 ] || one "$s-$e-$p-r$r" $e "$W/ids-$s" none "1 1 1" "$p" 4
    done; done; done; done
    python3 -I scripts/bench/ttft_pieces.py "$OUT" | tee "$OUT/summary.txt"
fi
