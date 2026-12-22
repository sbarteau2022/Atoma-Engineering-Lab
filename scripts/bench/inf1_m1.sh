#!/usr/bin/env bash
# Provenance: written in this repository for packet S-6 (PR-INF-1-M1), 2026-12-16, and extended for packet S-8
# (PR-INF-1-M1b). Consumer: scripts/bench/inf1_read.py. The runner R-035 was taken with is this file at 0344473.
# One sitting of PR-INF-1-M1b: om-server at two commits, mlx_lm.server and oMLX on the same requests, one at a time.
# With block m1c (PR-INF-1-M1c, 2026-12-22): one om-server arm, now, at a commit with ed03e56's engine, against the
# same two baselines; arms now, mlxlm, omlx; dry-ours runs the now arm only. With block m1d (PR-INF-1-M1d): now and
# mlxlm only, and nothing of oMLX is started, read or recorded.
#   before     A0, om-server of the commit R-035 served        after      A1, om-server of <commit>
#   nooverlap  A2, A1's binary with --overlap off              mlxlm, omlx  B and C
#   scripts/bench/inf1_m1.sh <out dir> <commit>             the sitting: 5 rounds, 12 cells an arm. Refused while the
#                                                           block is a DRAFT.
#   scripts/bench/inf1_m1.sh <out dir> <commit> dry         one round that keeps no time: counts, refusals, texts
#   scripts/bench/inf1_m1.sh <out dir> <commit> dry-ours    the same with om-server's three arms only
#   scripts/bench/inf1_m1.sh <out dir> <commit> <mode> m1c  any mode above, under PR-INF-1-M1c (m1d likewise)
#   A dry run writes no clock time, and of a server's log only om-server's counts: the servers log their speeds.
# Order: the table ORDER, and the checkpoint that goes first alternates. For each checkpoint each arm in turn passes the
# gate, starts its server, answers one discarded warm-up, runs its 6 cells and is stopped.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
USAGE="usage: inf1_m1.sh <out dir> <commit of A1, or of N under m1c> [sitting|dry|dry-ours] [m1b|m1c|m1d]"
OUT="${1:?$USAGE}"; NEW="${2:?$USAGE}"; MODE="${3:-sitting}"; BLOCK="${4:-m1b}"
# One line a round, as the block orders the arms.
ORDER=("before after nooverlap mlxlm omlx"
    "after nooverlap mlxlm omlx before"
    "nooverlap omlx before after mlxlm"
    "mlxlm before omlx nooverlap after"
    "omlx mlxlm after before nooverlap")
OLD=86da9e6 S7=dc507cc OURS_ARMS="before after nooverlap" PREREG=PR-INF-1-M1b
case $BLOCK in
    m1b) ;;
    # PR-INF-1-M1c's table: N is now, B mlxlm, C omlx.
    m1c) ORDER=("now mlxlm omlx" "mlxlm omlx now" "omlx now mlxlm" "now omlx mlxlm" "mlxlm now omlx")
        OLD= S7=ed03e56 OURS_ARMS=now PREREG=PR-INF-1-M1c ;;
    # PR-INF-1-M1d's table: N is now, B mlxlm.
    m1d) ORDER=("now mlxlm" "mlxlm now" "now mlxlm" "mlxlm now" "now mlxlm")
        OLD= S7=ed03e56 OURS_ARMS=now PREREG=PR-INF-1-M1d ;;
    *) echo "refused: block $BLOCK" >&2; exit 2 ;;
esac
case $MODE in
    sitting) DRY=() ;;
    dry) DRY=(dry) ORDER=("${ORDER[0]}") ;;
    dry-ours) DRY=(dry) ORDER=("$OURS_ARMS") ;;
    *) echo "refused: mode $MODE" >&2; exit 2 ;;
esac
# oMLX is touched only when an arm of the rounds to be run is omlx.
case " ${ORDER[*]} " in *" omlx "*) OMLX=1 ;; *) OMLX=0 ;; esac
[ -z "$OLD" ] || OLD=$(git rev-parse --verify "$OLD^{commit}")
NEW=$(git rev-parse --verify "$NEW^{commit}")
git merge-base --is-ancestor "$S7" "$NEW" && git diff --quiet "$S7" "$NEW" -- crates native Cargo.lock \
    || { echo "refused: the arm is $S7 or a later commit with its crates/, native/ and Cargo.lock, and $NEW is not" >&2; exit 2; }
[ ! -e "$OUT" ] || { echo "refused: $OUT exists" >&2; exit 2; }
[ -z "$(git status --porcelain)" ] || { echo "refused: the tree has changes, so no commit names this run" >&2; exit 2; }
if [ "$MODE" = sitting ]; then
    awk -v b="PREREG:$PREREG:BEGIN" -v e="PREREG:$PREREG:END" 'index($0, b){on=1} index($0, e){on=0} on && /^Status:/' \
        ONE_MIND.md | grep -q 'FROZEN' \
        || { echo "refused: $PREREG is not frozen, and no timed number is read before it is" >&2; exit 2; }
fi
BASE="$HOME/baselines"; MODELS="$HOME/models"; PORT=4811
export OM_MLX_ROOT="${OM_MLX_ROOT:-$BASE/mlx-lm/lib/python3.12/site-packages/mlx}" HF_HUB_OFFLINE=1
export INF1_OMLX_KEY_FILE="$BASE/omlx_api_key"
BIN="$HOME/dev/atoma-fixtures/inf1b-bin"
mlx_same() { (cd "$OM_MLX_ROOT/lib" && shasum -a 256 -c -) < evidence/m1/inf1b/mlx.sha256; }
# Reinstalling mlx-lm writes into the folder om-server loads MLX from.
mlx_same || { echo "refused: MLX is not the one named in evidence/m1/inf1b/mlx.sha256" >&2; exit 2; }
W=$(mktemp -d); PID=
cleanup() {
    [ -z "$PID" ] || kill "$PID" 2> /dev/null || true
    [ ! -e "$W/tree" ] || git worktree remove --force "$W/tree"
    rm -rf "$W"
}
trap cleanup EXIT
build() { # commit: om-server of that commit, from a tree of its own and a target folder of its own; kept by commit
    [ ! -x "$BIN/$1/om-server" ] || return 0
    git worktree add -q --detach "$W/tree" "$1"
    (cd "$W/tree" && CARGO_TARGET_DIR="$W/target" cargo build --release --offline -p om-server --features mlx)
    mkdir -p "$BIN/$1"; cp "$W/target/release/om-server" "$BIN/$1/om-server"
    git worktree remove --force "$W/tree"; rm -rf "$W/target"
}
[ -z "$OLD" ] || build "$OLD"; build "$NEW"
caffeinate -dims -w $$ &
mkdir -p "$OUT/servers" "$OUT/runs"; OUT=$(cd "$OUT" && pwd)
git show 651cb11:ONE_MIND.md > "$W/prompts"

state() {
    echo "=== $1 ==="; [ "$MODE" = dry ] || date -u +%Y-%m-%dT%H:%M:%SZ; sysctl vm.loadavg vm.swapusage; pmset -g batt; pmset -g therm
    echo "busiest:"; ps -Aro pcpu=,rss=,comm= | awk 'NR <= 5' | sed "s|$HOME|~|g"
}
apps() { ps -Axo comm= | grep -o '^/Applications/[^/]*\.app' | sort -u | tr '\n' ' '; }
if [ "$MODE" = sitting ] && [ "$(apps)" != "/Applications/Claude.app " ]; then
    echo "refused: only the Claude app may be open, and these are: $(apps)" >&2; exit 2
fi
{
    echo "block=$BLOCK mode=$MODE commit=$(git rev-parse HEAD) before=${OLD:-none} after=$NEW"; sw_vers; uname -srm
    sysctl hw.model hw.memsize kern.boottime; mlx_same
    shasum -a 256 ${OLD:+"$BIN/$OLD/om-server"} "$BIN/$NEW/om-server" "$W/prompts" \
        "$MODELS"/Qwen3.5-0.8B-{8,4}bit/model.safetensors
    [ "$MODE" != dry-ours ] || exit 0
    "$BASE/mlx-lm/bin/python" -I -c 'import mlx.core as mx, mlx_lm; print("mlx", mx.__version__, "mlx-lm", mlx_lm.__version__)'
    [ "$OMLX" = 1 ] || { echo "omlx: not an arm of this run"; exit 0; }
    echo "omlx $("$BASE/omlx/bin/omlx" --version)"
    echo "oMLX settings file, the parts that govern a request (no key, no account):"
    python3 -I -c 'import json, sys; d = json.load(open(sys.argv[1]))
for k in ("version", "server", "model", "memory", "scheduler", "cache", "sampling"): print(k, json.dumps(d.get(k), sort_keys=True))' \
        "$HOME/.omlx/settings.json" | sed "s|$HOME|~|g"
    echo "mlx_lm.server options and defaults:"; "$BASE/mlx-lm/bin/mlx_lm.server" --help
} | sed "s|$HOME|~|g" > "$OUT/env.txt"

ours() { # arm -> OURS, its binary; not 0 when the arm is not om-server
    case $1 in before) OURS="$BIN/$OLD/om-server" ;; after | nooverlap | now) OURS="$BIN/$NEW/om-server" ;; *) return 1 ;; esac
}
start() { # arm width round -> PID, MODEL
    local m="$MODELS/Qwen3.5-0.8B-${2}bit" tag="r$3-${2}bit-$1" cmd
    MODEL="Qwen3.5-0.8B-${2}bit"
    case $1 in
        before | after | nooverlap | now) ours "$1"
            cmd=("$OURS" --listen "127.0.0.1:$PORT" --engine mlx --model "$m" --tokenizer-dir "$m" --run-dir "$RUNS/$tag")
            [ "$1" != nooverlap ] || cmd+=(--overlap off) ;;
        mlxlm) cmd=("$BASE/mlx-lm/bin/mlx_lm.server" --model "$m" --host 127.0.0.1 --port $PORT --prompt-cache-size 0)
            MODEL=default_model ;;
        omlx) cmd=("$BASE/omlx/bin/omlx" serve --model-dir "$MODELS" --host 127.0.0.1 --port $PORT --memory-guard aggressive) ;;
    esac
    echo "$tag: ${cmd[*]}" | sed "s|$HOME|~|g" >> "$OUT/commands.txt"
    # By environment, so that the key is in no process list. R-010 and R-011 gave the same key as --api-key.
    if [ "$1" = omlx ]; then export OMLX_API_KEY; OMLX_API_KEY=$(cat "$INF1_OMLX_KEY_FILE"); fi
    ! nc -z 127.0.0.1 $PORT 2> /dev/null || { echo "refused: port $PORT is in use" >&2; exit 1; }
    "${cmd[@]}" > "$W/server.log" 2>&1 &
    PID=$!; unset OMLX_API_KEY
    for _ in $(seq 600); do
        nc -z 127.0.0.1 $PORT 2> /dev/null && return 0
        kill -0 "$PID" 2> /dev/null || break
        sleep 0.5
    done
    # A server that does not start is the result of its cells: the client writes the refused connections down.
    echo "$tag did not open its port" | tee -a "$OUT/commands.txt" >&2; tail -5 "$W/server.log" >&2
}
stop() { # tag
    footprint "$PID" 2> /dev/null | grep 'phys_footprint' | sed "s/^/$1 /" >> "$OUT/footprint.txt" \
        || echo "$1 no footprint: the server had ended" >> "$OUT/footprint.txt"
    kill "$PID" 2> /dev/null || true
    for _ in $(seq 240); do kill -0 "$PID" 2> /dev/null || break; sleep 0.5; done
    ! kill -0 "$PID" 2> /dev/null || { echo "refused: $1 did not stop in 120 s" >&2; exit 1; }
    wait "$PID" || echo "$1 exit $?" >> "$OUT/commands.txt"
    PID=
    # Whatever a server wrote, the key must not reach a file that is committed.
    KEY=$(cat "$INF1_OMLX_KEY_FILE") python3 -I -c 'import os, sys
t = sys.stdin.read().replace(os.environ["KEY"], "<key>").replace(os.environ["HOME"], "~"); print(t[-20000:], end="")' \
        < "$W/server.log" > "$W/clean.log"
    if [ "$MODE" = dry ]; then grep -E '^om-server: (manifest digest|run: steps|steps enqueued ahead|several sequences in one pass)' "$W/clean.log" > "$OUT/servers/$1.log" || true
    else cp "$W/clean.log" "$OUT/servers/$1.log"; fi
}

RUNS="$OUT/runs"
for r in "${!ORDER[@]}"; do
    if [ $((r % 2)) -eq 0 ]; then WIDTHS=(8 4); else WIDTHS=(4 8); fi
    for q in "${WIDTHS[@]}"; do
        for a in ${ORDER[$r]}; do
            tag="r$r-${q}bit-$a"
            if [ "$MODE" = sitting ]; then
                scripts/bench/m1_gate.sh "$OUT/gate.txt" 60 || { echo "refused: the gate never passed before $tag" >&2; exit 1; }
            fi
            state "before $tag" >> "$OUT/states.txt"; echo "$tag $(apps)" >> "$OUT/apps.txt"
            start "$a" "$q" "$r"
            ask() { python3 -I scripts/bench/inf1_client.py "$a" $PORT "$MODEL" "$W/prompts" "$1" "$2" "$tag $1 $2" ${DRY[@]+"${DRY[@]}"}; }
            ask 4000 warmup >> "$OUT/warmups.jsonl"
            for size in 4000 16000; do for n in 1 2 4; do ask $size $n >> "$OUT/raw.jsonl"; done; done
            state "after $tag" >> "$OUT/states.txt"
            RC=0; pmset -g therm | scripts/bench/therm_gate.sh || RC=$?
            echo "$tag therm $RC" >> "$OUT/therm.txt"
            stop "$tag"
            echo "$tag done"
        done
    done
done
# Our arms' run records, each replayed by the binary that wrote it, after the last timed request. The records stay in $OUT/runs and are not committed.
BAD=0
for log in "$OUT"/servers/*.log; do
    tag=$(basename "$log" .log); q=${tag#*-}; q=${q%%-*}
    ours "${tag##*-}" || continue
    digest=$(sed -n 's/^om-server: manifest digest //p' "$log")
    if "$OURS" verify-run --engine mlx --model "$MODELS/Qwen3.5-0.8B-$q" --run-dir "$RUNS/$tag" \
        --manifest-digest "${digest:-none}" > "$W/verify" 2>&1; then R=verified; else R=FAILED; BAD=1; fi
    echo "$tag $R $(tail -1 "$W/verify")" | sed "s|$HOME|~|g" >> "$OUT/verify-run.txt"
done
# A reply's error text comes from the server and goes to raw.jsonl unscrubbed, so look for the key in every file.
# Read with -f so the key is in no process list. (Added by the certifier.)
! grep -rqF -f "$INF1_OMLX_KEY_FILE" "$OUT" || { echo "refused: the oMLX key is in a file of $OUT; nothing is committed" >&2; exit 1; }
python3 -I scripts/bench/inf1_read.py "$OUT" "$BLOCK" | tee "$OUT/summary.txt"
[ "$BAD" -eq 0 ] || { echo "a run record of ours did not verify, see $OUT/verify-run.txt" >&2; exit 1; }
